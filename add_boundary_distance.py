"""Add decision-boundary distances to a copy of an original-index ROI score HDF5.

Does not run inference or change manual labels/model weights. Distance is not a
calibrated probability of correctness. Rows and original Suite2p IDs stay intact.
Default cutoffs come from boundary_thresholds.json beside this script; explicit
threshold arguments override them. Input threshold attributes are a fallback
when no model defaults can be identified.
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import tempfile
import h5py
import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def resolve_thresholds(attrs, model, thresholds_file, good_override, bad_override):
    def text(value):
        return value.decode() if isinstance(value, bytes) else str(value)
    registry_path = Path(thresholds_file).expanduser().resolve() if thresholds_file else Path(__file__).resolve().with_name('boundary_thresholds.json')
    registry = json.loads(registry_path.read_text())['models'] if registry_path.exists() else {}
    if thresholds_file and not registry_path.exists():
        raise FileNotFoundError(registry_path)
    digest = text(attrs.get('checkpoint_sha256', ''))
    detected = text(attrs.get('model_name', ''))
    selected = None
    if model:
        matches = [k for k, v in registry.items() if model == k or model in v.get('aliases', [])]
        if not matches: raise ValueError(f'Unknown model defaults: {model}. Check boundary_thresholds.json.')
        selected = matches[0]
    elif digest:
        selected = next((k for k,v in registry.items() if v.get('checkpoint_sha256') == digest), None)
    if selected is None and not model:
        selected = next((k for k,v in registry.items() if detected == k or detected in v.get('aliases', [])), None)
    defaults = registry.get(selected, {})
    if defaults.get('checkpoint_sha256') and digest and defaults['checkpoint_sha256'] != digest and (good_override is None or bad_override is None):
        raise ValueError('Score checkpoint differs from the checkpoint used to select these defaults. Supply both explicit thresholds for a different checkpoint.')
    good = good_override if good_override is not None else (defaults['good_threshold'] if defaults.get('good_threshold') is not None else attrs.get('good_threshold'))
    bad = bad_override if bad_override is not None else (defaults['bad_threshold'] if defaults.get('bad_threshold') is not None else attrs.get('bad_threshold'))
    if good is None or bad is None:
        raise ValueError('Cannot identify thresholds. Use --model ppc_vis or --model purkinje, or supply both threshold overrides.')
    return good, bad, selected, str(registry_path) if defaults else 'input score-file attributes', bool(good_override is not None or bad_override is not None)


def export(input_path, output=None, good_threshold=None, bad_threshold=None, csv_path=None, model=None, thresholds_file=None):
    source = Path(input_path).expanduser().resolve(strict=True)
    destination = Path(output).expanduser().resolve() if output else source.with_name(source.stem+'_with_boundary_distance.h5')
    if source == destination or destination.exists():
        raise FileExistsError('Output must be a new file, different from the input.')
    if 'label' in destination.name.lower():
        raise ValueError('Refusing a label-file output name.')
    table = Path(csv_path).expanduser().resolve() if csv_path else None
    if table and (table.exists() or table in [source, destination]):
        raise FileExistsError('CSV output must be a new, separate file.')
    fingerprint = sha256(source)
    with h5py.File(source, 'r') as original:
        score_key = 'probability' if 'probability' in original else 'classifier_score'
        if score_key not in original:
            raise ValueError('Input needs probability or classifier_score dataset.')
        scores = np.asarray(original[score_key], dtype=np.float64)
        if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all() or np.any((scores<0)|(scores>1)):
            raise ValueError('Scores must be a nonempty finite 1-D array in [0,1].')
        index_space = original.attrs.get('index_space', '')
        if isinstance(index_space, bytes): index_space = index_space.decode()
        id_key = 'suite2p_roi' if 'suite2p_roi' in original else 'roi'
        if id_key not in original or (id_key == 'roi' and index_space != 'suite2p_original'):
            raise ValueError('Original Suite2p IDs required: suite2p_roi, or roi with index_space=suite2p_original. QC IDs cannot be substituted.')
        if index_space and index_space != 'suite2p_original':
            raise ValueError('Input index_space conflicts with original Suite2p indexing.')
        ids = np.asarray(original[id_key])
        if ids.shape != scores.shape or ids.dtype.kind not in 'iu' or np.any(ids<0) or len(np.unique(ids)) != len(ids):
            raise ValueError('ROI IDs must be unique nonnegative integers, one per score.')
        good, bad, selected_model, defaults_source, has_override = resolve_thresholds(original.attrs, model, thresholds_file, good_threshold, bad_threshold)
        good, bad = float(good), float(bad)
        if not 0 <= bad < good <= 1:
            raise ValueError('Require 0 <= bad_threshold < good_threshold <= 1.')
        to_bad, to_good = np.abs(scores-bad), np.abs(scores-good)
        distance = np.minimum(to_bad, to_good)
        boundary = np.where(to_bad < to_good, 'bad', np.where(to_good < to_bad, 'good', 'both'))
        states = np.where(scores >= good, 'good', np.where(scores <= bad, 'bad', 'gray'))
        order = np.argsort(distance, kind='stable')
        rank = np.empty(len(scores), dtype=np.int64); rank[order] = np.arange(len(scores))
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix='.roi-boundary-', suffix='.h5', dir=destination.parent)
        os.close(fd)
        try:
            with h5py.File(temporary, 'w') as target:
                for key,value in original.attrs.items(): target.attrs[key] = value
                for key in original:
                    if key not in ['boundary_distance','nearest_boundary','boundary_review_rank']:
                        original.copy(key, target)
                # Keep canonical reader fields available, preserving all original inputs.
                if 'suite2p_roi' not in target: target['suite2p_roi'] = ids
                if 'probability' not in target: target['probability'] = scores
                if 'state' in target: del target['state']
                target.create_dataset('state', data=states.astype(object), dtype=h5py.string_dtype('utf-8'))
                target['boundary_distance'] = distance
                target.create_dataset('nearest_boundary', data=boundary.astype(object), dtype=h5py.string_dtype('utf-8'))
                target['boundary_review_rank'] = rank
                target['boundary_distance'].attrs['definition'] = 'min(abs(score-bad_threshold), abs(score-good_threshold))'
                target['boundary_distance'].attrs['interpretation'] = 'Score-space distance; not probability of correctness. Gray ROIs remain Undetermined even at large distances.'
                target['boundary_review_rank'].attrs['definition'] = 'Zero-based ascending-distance rank; ties preserve input order; rows themselves are NOT reordered.'
                target.attrs.update(index_space='suite2p_original', good_threshold=good, bad_threshold=bad,
                    boundary_distance_source=str(source), boundary_distance_source_sha256=fingerprint,
                    boundary_threshold_model=selected_model or 'unspecified',
                    boundary_threshold_defaults_source=defaults_source, boundary_threshold_has_override=has_override,
                    boundary_distance_created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    boundary_distance_is_calibrated_probability=False)
                target.flush()
            os.link(temporary, destination)  # fail rather than overwrite an existing destination
        finally:
            Path(temporary).unlink(missing_ok=True)
    if table:
        table.parent.mkdir(parents=True,exist_ok=True)
        with table.open('x',newline='') as f:
            writer=csv.writer(f);writer.writerow(['suite2p_roi','probability','state','boundary_distance','nearest_boundary','boundary_review_rank'])
            writer.writerows(zip(ids,scores,states,distance,boundary,rank))
    result=dict(output=str(destination),csv=str(table) if table else None,rois=len(scores),good_threshold=good,bad_threshold=bad,
        good=int((states=='good').sum()),bad=int((states=='bad').sum()),undetermined=int((states=='gray').sum()),
        threshold_model=selected_model,defaults_source=defaults_source,threshold_override=has_override,
        note='Sort boundary_distance ascending within state. Additional HDF5 datasets require explicit reviewer support to display.')
    print(json.dumps(result,indent=2));return destination


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True,help='Existing per-session ROI model score HDF5.')
    parser.add_argument('--output',help='New enriched HDF5; default: input stem + _with_boundary_distance.h5.')
    parser.add_argument('--model',help='Optional model hint: ppc_vis or purkinje. Normally inferred from checkpoint hash/model_name.')
    parser.add_argument('--thresholds-file',help='Optional defaults JSON; default: boundary_thresholds.json beside script.')
    parser.add_argument('--good-threshold',type=float,help='Optional override of model-default Good cutoff.')
    parser.add_argument('--bad-threshold',type=float,help='Optional override of model-default Bad cutoff.')
    parser.add_argument('--csv',dest='csv_path',help='Optional new CSV with identical row order and original ROI IDs.')
    export(**{('input_path' if k=='input' else k):v for k,v in vars(parser.parse_args()).items()})

if __name__=='__main__':main()
