"""Evaluate fixed, validation-selected cutoffs on a checkpoint's reserved test sessions."""
import argparse, csv, hashlib, json, sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
if not __package__:
    root=Path(__file__).resolve().parent
    sys.path.insert(0,str(root.parent)); __package__=root.name
from .data.builder import build_dataset
from .train import SharedArrayDataset, open_dataset, pass_epoch, metrics
from .cnn import ROICNN
from .find_thresholds import assess


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--bad-threshold',type=float,required=True)
    parser.add_argument('--good-threshold',type=float,required=True)
    parser.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    args=parser.parse_args()
    if not 0<=args.bad_threshold<args.good_threshold<=1: raise ValueError('Invalid thresholds')
    torch.set_num_threads(4)
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    run=state['run_config']; split=run['session_paths']; paths=split['test']
    if not paths: raise ValueError('No reserved test sessions')
    names=[Path(p).name for p in paths]
    development={Path(p).name for p in split['train']+split['validation']}
    if len(set(names))!=len(names) or development.intersection(names): raise ValueError('Session overlap')
    args.output.mkdir(parents=True,exist_ok=False)
    provenance=dict(checkpoint=str(args.checkpoint.resolve()),checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        config=state['config'],bad_threshold=args.bad_threshold,good_threshold=args.good_threshold,
        test_sessions=paths,policy='Fixed development-selected thresholds; no fitting on test data.')
    (args.output/'evaluation_config.json').write_text(json.dumps(provenance,indent=2))
    data=args.output/'test_dataset'
    build_dataset(paths,str(data),size=64,trace_length=2048)
    cache=open_dataset(data,True,dict(patch_size=64,trace_length=2048,num_metrics=24))
    arrays=cache['arrays']
    if set(np.unique(arrays['session']))!=set(names): raise ValueError('Missing or unexpected test sessions')
    ds=SharedArrayDataset(arrays,np.arange(len(arrays['labels'])),state['metric_mean'],state['metric_std'],False)
    model=ROICNN(num_metrics=state['num_metrics'],pretrained=False,**state['config']).to(args.device)
    model.load_state_dict(state['model_state'],strict=True)
    result,y,p=pass_epoch(model,DataLoader(ds,batch_size=32,num_workers=0),torch.device(args.device),args.good_threshold,state['config'])
    session=np.asarray(arrays['session']); roi=np.asarray(arrays['roi'])
    np.savez(args.output/'test_predictions.npz',labels=y,probabilities=p,session=session,roi=roi)
    with (args.output/'test_predictions.csv').open('w',newline='') as handle:
        writer=csv.writer(handle); writer.writerow(['session','qc_roi','label','probability']); writer.writerows(zip(session,roi,y,p))
    report=dict(**provenance,three_state=assess(y,p,args.bad_threshold,args.good_threshold),
        binary_at_good_threshold=result,baseline_015_085=assess(y,p,.15,.85),
        per_session={str(s):assess(y[session==s],p[session==s],args.bad_threshold,args.good_threshold) for s in np.unique(session)})
    (args.output/'test_report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report['three_state']),flush=True)
    print('Binary metrics at Good cutoff:',json.dumps(result),flush=True)
if __name__=='__main__': main()
