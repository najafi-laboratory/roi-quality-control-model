"""Select two model-score cutoffs using labeled validation predictions only."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def load_predictions(path):
    path = Path(path)
    if path.suffix.lower() == '.npz':
        with np.load(path, allow_pickle=False) as data:
            y, p = data['labels'], data['probabilities']
            session = data['session'] if 'session' in data else (data['sessions'] if 'sessions' in data else None)
    else:
        with path.open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        y = np.array([float(r['label']) for r in rows])
        p = np.array([float(r['probability']) for r in rows])
        session = np.array([r['session'] for r in rows]) if rows and 'session' in rows[0] else None
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError('labels and probabilities must be nonempty parallel 1-D arrays.')
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Labels must be 0=Bad/1=Good and probabilities finite in [0,1].')
    if len(np.unique(y)) != 2:
        raise ValueError('Both ground-truth classes are required.')
    if session is not None and np.asarray(session).shape != y.shape:
        raise ValueError('Session array must match labels.')
    return y.astype(int), p, session


def assess(y, p, low, high):
    bad, good = p <= low, p >= high
    tb = int(((y == 0) & bad).sum()); fg = int(((y == 1) & bad).sum())
    tg = int(((y == 1) & good).sum()); fb = int(((y == 0) & good).sum())
    return dict(rois=len(y), true_good=int(y.sum()), true_bad=int((y == 0).sum()),
                predicted_good=int(good.sum()), predicted_bad=int(bad.sum()),
                undetermined=int((~(bad | good)).sum()), correct_good=tg, incorrect_good=fb,
                correct_bad=tb, incorrect_bad=fg,
                good_precision=tg/int(good.sum()) if good.any() else None,
                bad_precision=tb/int(bad.sum()) if bad.any() else None,
                false_reject_rate=fg/int(y.sum()) if y.sum() else None,
                automatic_coverage=float((bad | good).mean()))


def search(y, p, good_precision=.95, bad_precision=.95, max_false_reject=.05, min_auto=1):
    # Unique score groups keep tied scores together. Inclusive <= and >= boundaries.
    scores, inverse = np.unique(p, return_inverse=True)
    size = np.bincount(inverse); good = np.bincount(inverse, weights=y).astype(int)
    prefix_n = np.cumsum(size); prefix_g = np.cumsum(good)
    suffix_n = np.cumsum(size[::-1])[::-1]; suffix_g = np.cumsum(good[::-1])[::-1]
    valid_low = np.flatnonzero((prefix_n >= min_auto) &
        ((prefix_n-prefix_g)/prefix_n >= bad_precision-1e-12) &
        (prefix_g/y.sum() <= max_false_reject+1e-12))
    valid_high = np.flatnonzero((suffix_n >= min_auto) &
        (suffix_g/suffix_n >= good_precision-1e-12))
    candidates = []; best = None; best_key = None
    for i in valid_low:
        # For this low cutoff the earliest feasible high cutoff has maximum coverage.
        jpos = np.searchsorted(valid_high, i, side='right')
        if jpos == len(valid_high):
            continue
        j = valid_high[jpos]
        errors = int(prefix_g[i] + suffix_n[j]-suffix_g[j])
        covered = int(prefix_n[i] + suffix_n[j])
        row = dict(bad_threshold=float(scores[i]), good_threshold=float(scores[j]),
                   automatically_labeled=covered, automatic_coverage=covered/len(y),
                   errors=errors, good_precision=float(suffix_g[j]/suffix_n[j]),
                   bad_precision=float((prefix_n[i]-prefix_g[i])/prefix_n[i]),
                   false_reject_rate=float(prefix_g[i]/y.sum()))
        candidates.append(row)
        key = (covered, -errors, -int(prefix_g[i]))
        if best_key is None or key > best_key:
            best, best_key = row, key
    return best, candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--purkinje', type=Path, help='Dendrite validation NPZ or CSV.')
    parser.add_argument('--ppc-vis', type=Path, help='PPC/VIS validation NPZ or CSV.')
    parser.add_argument('--output', type=Path, required=True, help='New output directory.')
    parser.add_argument('--good-precision', type=float, default=.95)
    parser.add_argument('--bad-precision', type=float, default=.95)
    parser.add_argument('--max-false-reject', type=float, default=.05)
    parser.add_argument('--min-auto-per-class', type=int, default=1,
                        help='Minimum ROIs in each automatic class; default 1. Inspect group sizes.')
    args = parser.parse_args()
    if not (args.purkinje or args.ppc_vis):
        parser.error('Provide --purkinje and/or --ppc-vis.')
    if not all(0 <= v <= 1 for v in [args.good_precision, args.bad_precision, args.max_false_reject]) or args.min_auto_per_class < 1:
        parser.error('Targets must be in [0,1], minimum group size >=1.')
    inputs = {k: load_predictions(p) for k, p in [('purkinje', args.purkinje), ('ppc_vis', args.ppc_vis)] if p}
    args.output.mkdir(parents=True, exist_ok=False)
    reports = {}
    for name, (y, p, session) in inputs.items():
        best, candidates = search(y, p, args.good_precision, args.bad_precision,
                                  args.max_false_reject, args.min_auto_per_class)
        report = dict(status='selected' if best else 'no_feasible_pair',
                      source=str(getattr(args, name).resolve()),
                      targets=dict(good_precision=args.good_precision, bad_precision=args.bad_precision,
                                   max_false_reject=args.max_false_reject, min_auto_per_class=args.min_auto_per_class),
                      selection='Maximum automatic coverage; ties: fewer errors, then fewer Good ROIs rejected.',
                      boundary_rule='Bad: score <= bad_threshold; Good: score >= good_threshold; otherwise Undetermined.',
                      uncertainty='Point-estimate constraints only; no confidence-bound guarantee. Selection results are optimistic; assess frozen cutoffs on independent test sessions.',
                      selected=best,
                      baseline_015_085=assess(y, p, .15, .85))
        if best:
            report['metrics'] = assess(y, p, best['bad_threshold'], best['good_threshold'])
            if session is not None:
                report['per_session'] = {str(s): assess(y[session == s], p[session == s], best['bad_threshold'], best['good_threshold']) for s in np.unique(session)}
        if candidates:
            with (args.output/f'{name}_search.csv').open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(candidates[0])); writer.writeheader(); writer.writerows(candidates)
        (args.output/f'{name}_thresholds.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        reports[name] = report
        print(name, json.dumps(best) if best else 'No feasible pair. Targets were not relaxed.')
    (args.output/'threshold_summary.json').write_text(json.dumps(reports, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
