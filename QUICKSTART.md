# Train, select thresholds, and score a session

Both `ppc_vis` and `purkinje` default to image + signal + metrics.
No checkpoints or study splits are included. Use your own compatible checkpoint
or train one with `train.py` and a session split as described in the README.

For a checkpoint from `train.py`, select cutoffs on training predictions and
compare them on the original validation sessions:

```bash
python compare_thresholds.py --checkpoint /path/to/run/best_model.pt \
  --output threshold_comparison --good-targets 0.98 --bad-targets 0.90 \
  --false-reject-targets 0.05 --min-auto-per-class 50
```

The search maximizes automatic coverage subject to those training targets.
It reports validation precision, coverage, and errors for each feasible pair.
Supply multiple values per target to compare policies. For selection directly
from labeled prediction exports, use `find_thresholds.py --help`.

Set shell variables BAD_CUTOFF and GOOD_CUTOFF to the selected numerical values.
Evaluate them unchanged on the original reserved test sessions:

```bash
python evaluate_fixed_thresholds.py --checkpoint /path/to/run/best_model.pt \
  --bad-threshold "$BAD_CUTOFF" --good-threshold "$GOOD_CUTOFF" --output test_report
```

The evaluator uses the checkpoint's recorded test paths and reports pooled
and per-session results. Do not tune cutoffs on those test results.

```bash
python run.py infer --model ppc_vis --checkpoint /path/to/run/best_model.pt \
  --session /path/to/processed/session \
  --bad-threshold "$BAD_CUTOFF" --good-threshold "$GOOD_CUTOFF"
```

Use `purkinje` for dendrites. Alternatively, fill the null placeholders in
`profiles.json` with cutoffs chosen for your checkpoint. ROIs between the
cutoffs are Undetermined (`gray`). The exported `roi_model_scores.h5`
preserves original Suite2p indices and includes score, state, boundary distance,
nearest boundary, and review rank. Boundary distance is a review aid, not a
calibrated probability of correctness. For an existing score file, use
`add_boundary_distance.py --help`; it can reuse the cutoffs in the file.
