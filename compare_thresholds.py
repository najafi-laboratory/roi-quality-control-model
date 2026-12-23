"""Select threshold pairs on training scores and compare them on validation.

Never opens test sessions or changes checkpoints, labels, or deployed profiles.
Place beside train.py and find_thresholds.py in the portable model package.
"""
import argparse
import csv
import hashlib
import importlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(ROOT.parent))
    __package__ = ROOT.name
from .find_thresholds import search, assess


def save_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def read_scores(path):
    with np.load(path, allow_pickle=False) as f:
        y, p = np.asarray(f['labels']), np.asarray(f['probabilities'])
        session = np.asarray(f['session'] if 'session' in f else f['sessions'])
        roi = np.asarray(f['roi'])
        checkpoint_hash = str(f['checkpoint_sha256'].item()) if 'checkpoint_sha256' in f else None
    if y.ndim != 1 or p.shape != y.shape or session.shape != y.shape or roi.shape != y.shape:
        raise ValueError('Prediction arrays must be parallel one-dimensional arrays.')
    if not len(y) or not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
        raise ValueError('Predictions must contain both binary ground-truth classes.')
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Invalid probabilities.')
    if len(set(zip(session.tolist(), roi.tolist()))) != len(y):
        raise ValueError('Duplicate session/ROI pairs.')
    return y.astype(int), p.astype(float), session, roi, checkpoint_hash


def summarize(y, p, low, high):
    result = assess(y, p, low, high)
    covered = result['predicted_good'] + result['predicted_bad']
    errors = result['incorrect_good'] + result['incorrect_bad']
    result.update(automatic_errors=errors,
                  automatic_accuracy=(covered-errors)/covered if covered else None,
                  errors_per_all_rois=errors/len(y),
                  good_recall=result['correct_good']/result['true_good'] if result['true_good'] else None,
                  bad_recall=result['correct_bad']/result['true_bad'] if result['true_bad'] else None,
                  undetermined_fraction=result['undetermined']/len(y))
    return result


def export_training(args, state, digest, destination):
    import torch
    from torch.utils.data import DataLoader
    trainer = importlib.import_module(__package__ + '.train')
    model_module = importlib.import_module(__package__ + '.cnn')
    run = state['run_config']
    profile = dict(patch_size=64, trace_length=2048, num_metrics=state['num_metrics'])
    directory = args.data_dir or Path(run['dataset_dir'])
    cache = trainer.open_dataset(directory, args.load_in_ram, profile)
    if state.get('dataset_sha256') and cache['sha256'] != state['dataset_sha256']:
        raise ValueError('Dataset contents differ from the checkpoint training dataset.')
    arrays = cache['arrays']; split = run['session_paths']
    expected = {Path(x).name for x in split['train'] + split['validation']}
    if set(arrays['session'].tolist()) != expected:
        raise ValueError('Dataset must contain exactly the original train/validation sessions.')
    names = {Path(x).name for x in split['train']}
    indices = np.flatnonzero(np.isin(arrays['session'], list(names)))
    dataset = trainer.SharedArrayDataset(arrays, indices, state['metric_mean'], state['metric_std'], False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else torch.device(args.device)
    torch.set_num_threads(args.cpu_threads)
    model = model_module.ROICNN(num_metrics=state['num_metrics'], pretrained=False, **state['config']).to(device)
    model.load_state_dict(state['model_state'], strict=True)
    model.eval()
    probabilities = []
    with torch.inference_mode():
        for i, (image, signal, metrics, labels) in enumerate(DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)):
            inputs = {k: v.to(device) for k, v in [('image', image), ('signal', signal), ('metrics', metrics)] if state['config']['use_' + k]}
            p = torch.sigmoid(model(**inputs).reshape(-1)).cpu().numpy()
            if not np.isfinite(p).all():
                raise ValueError('Nonfinite model predictions.')
            probabilities.append(p)
            if i % 50 == 0:
                print(f'Training inference: {min((i+1)*args.batch_size, len(dataset))}/{len(dataset)} ROIs; device={device}', flush=True)
    np.savez(destination, labels=arrays['labels'][indices], probabilities=np.concatenate(probabilities),
             session=arrays['session'][indices], roi=arrays['roi'][indices], checkpoint_sha256=digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--validation-predictions', type=Path, help='Default: best_validation_predictions.npz beside checkpoint.')
    parser.add_argument('--training-predictions', type=Path, help='Reuse this script\'s saved, checkpoint-bound training_predictions.npz.')
    parser.add_argument('--data-dir', type=Path, help='Existing built training/validation dataset; default from checkpoint.')
    parser.add_argument('--output', type=Path, required=True, help='New directory; never overwritten.')
    parser.add_argument('--good-targets', type=float, nargs='+', default=[.90, .95, .98, .99])
    parser.add_argument('--bad-targets', type=float, nargs='+', default=[.90, .95, .98, .99])
    parser.add_argument('--false-reject-targets', type=float, nargs='+', default=[.01, .02, .05])
    parser.add_argument('--min-auto-per-class', type=int, default=50,
                        help='Require at least this many training predictions in each automatic class.')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--load-in-ram', action='store_true')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--cpu-threads', type=int, default=4)
    args = parser.parse_args()
    if any(not 0 <= x <= 1 for x in args.good_targets + args.bad_targets + args.false_reject_targets):
        parser.error('Targets must be between zero and one.')
    if min(args.min_auto_per_class, args.batch_size, args.cpu_threads) < 1:
        parser.error('Counts must be positive.')
    import torch
    checkpoint = args.checkpoint.expanduser().resolve()
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    split = state['run_config']['session_paths']
    names = {k: {Path(x).name for x in split[k]} for k in ['train', 'validation', 'test']}
    if any(names[a] & names[b] for a,b in [('train','validation'),('train','test'),('validation','test')]):
        raise ValueError('Overlapping sessions in checkpoint split.')
    validation_file = args.validation_predictions or checkpoint.parent/'best_validation_predictions.npz'
    vy, vp, vs, vr, _ = read_scores(validation_file)
    if set(vs.tolist()) != names['validation']:
        raise ValueError('Validation predictions do not match checkpoint validation sessions.')
    # Bind the default saved predictions to the original checkpoint run's recorded split.
    record = json.loads((checkpoint.parent/'split.json').read_text())
    if 'val_indices' in record:
        with np.load(validation_file, allow_pickle=False) as f:
            if 'dataset_indices' not in f or not np.array_equal(f['dataset_indices'], record['val_indices']):
                raise ValueError('Validation prediction indices differ from the saved run split.')
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output/'comparison_config.json', dict(checkpoint=str(checkpoint), checkpoint_sha256=digest,
        validation_predictions=str(validation_file.resolve()), arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        policy='Threshold pairs optimized on training predictions only, evaluated on validation; test data never opened.',
        caveat='Validation-based selection among rows is tuning. Automatic accuracy excludes Undetermined; always consider coverage. Training minimum group size does not guarantee validation precision.'))
    training_file = args.training_predictions or args.output/'training_predictions.npz'
    if not args.training_predictions:
        export_training(args, state, digest, training_file)
    ty, tp, ts, tr, saved_hash = read_scores(training_file)
    if saved_hash != digest or set(ts.tolist()) != names['train']:
        raise ValueError('Training predictions do not match checkpoint and training sessions.')
    rows = []; details = []
    for good_target in args.good_targets:
        for bad_target in args.bad_targets:
            for reject_target in args.false_reject_targets:
                pair, _ = search(ty, tp, good_target, bad_target, reject_target, args.min_auto_per_class)
                row = dict(good_precision_target=good_target, bad_precision_target=bad_target,
                           max_false_reject_target=reject_target, status='selected' if pair else 'no_feasible_training_pair')
                detail = dict(targets=row.copy(), selected=pair)
                if pair:
                    low, high = pair['bad_threshold'], pair['good_threshold']
                    row.update(bad_threshold=low, good_threshold=high)
                    for prefix, y, p in [('train', ty, tp), ('validation', vy, vp)]:
                        result = summarize(y, p, low, high)
                        detail[prefix] = result
                        row.update({prefix+'_'+k:v for k,v in result.items()})
                    result = detail['validation']
                    row['validation_meets_targets'] = bool(result['good_precision'] is not None and result['bad_precision'] is not None and
                        result['good_precision'] >= good_target and result['bad_precision'] >= bad_target and result['false_reject_rate'] <= reject_target)
                    detail['validation_per_session'] = {str(s):summarize(vy[vs==s],vp[vs==s],low,high) for s in np.unique(vs)}
                rows.append(row); details.append(detail)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (args.output/'threshold_comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    save_json(args.output/'threshold_comparison.json', details)
    baseline = {name: {'train':summarize(ty,tp,low,high),'validation':summarize(vy,vp,low,high)} for name,low,high in [
        ('original_015_085',.15,.85)]}
    save_json(args.output/'reference_thresholds.json',baseline)
    print(f'Saved {len(rows)} combinations ({sum(r["status"]=="selected" for r in rows)} feasible on training).')
    print('Comparison:',args.output/'threshold_comparison.csv')
    print('No automatic final choice: compare validation errors AND coverage; test data were not used.')

if __name__ == '__main__':
    main()
