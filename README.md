# ROI Quality Control Models

[Quickstart: select cutoffs, evaluate, and score a session](QUICKSTART.md)

This repository provides preprocessing, training from scratch, ablation studies, score-only inference, and fine-tuning code for Purkinje dendrite and PPC/VIS ROI quality-control models. Pretrained weights and imaging data are not included. Inference and fine-tuning require a compatible checkpoint.

## Supported model profiles

| Profile | Expected checkpoint location | Inputs | Default score thresholds |
|---|---|---|---|
| purkinje | weights/purkinje_all.pt | image + fluorescence/neuropil signals + 24 metrics | Unset; supply both cutoffs |
| ppc_vis | weights/ppc_vis_all.pt | image + fluorescence/neuropil signals + 24 metrics | Unset; supply both cutoffs |

Pretrained checkpoints are not included in this repository. The paths in profiles.json specify where compatible checkpoints should be placed:
- weights/purkinje_all.pt
- weights/ppc_vis_all.pt

Alternatively, supply a compatible checkpoint using --checkpoint /path/to/model.pt. Checkpoints must contain the expected model weights, modality configuration, and metric normalization statistics. Arbitrary PyTorch checkpoints are not supported.

All profiles predict P(good ROI), not cell identity. Select the appropriate profile explicitly. There is no automatic classification into Purkinje versus PPC/VIS.

## Installation and portability

Use Python 3.10 or later in a suitable environment:

    python -m pip install -r /path/to/modeling_final/requirements.txt

PyTorch CPU inference works; a compatible CUDA-enabled PyTorch installation can use a GPU. No model weights are downloaded at runtime. You must supply a compatible checkpoint before running inference or fine-tuning.

requirements.txt is a clean dependency list rather than a machine-specific Conda export.

The code is portable across machines. Session locations are supplied as command-line arguments. The standalone run.py entry point works regardless of the repository folder name.

## Inference commands

From any directory, set BAD_CUTOFF and GOOD_CUTOFF to the values selected for your checkpoint:

    python /path/to/roi-qc-models/run.py infer \
      --model ppc_vis \
      --session /path/to/session \
      --bad-threshold "$BAD_CUTOFF" --good-threshold "$GOOD_CUTOFF"

For Purkinje dendrites:

    python /path/to/roi-qc-models/run.py infer \
      --model purkinje \
      --session /path/to/session \
      --bad-threshold "$BAD_CUTOFF" --good-threshold "$GOOD_CUTOFF"


Options:

    --checkpoint /path/to/compatible/best_model.pt
    --output /path/to/output/roi_model_scores.h5
    --batch-size 32
    --device auto|cpu|cuda
    --good-threshold GOOD_CUTOFF
    --bad-threshold BAD_CUTOFF
    --overwrite

The default output is <session>/roi_model_scores.h5. Existing score files are not overwritten unless --overwrite is supplied. A custom output directory is useful if the input session is read-only. The file must be placed at the reviewer session root before building the interface.

Inference never opens manual label files to get labels, never updates ROI_label.h5 or roi_manual_labels.npy, and never trains the model. It loads the selected existing model weights and checkpoint normalization, then evaluates all available QC ROIs.

## Required input layout

This initial package supports the same processed-session layout as the trained models:

    session/
      suite2p/
        plane0/
          ops.npy                  # must contain meanImg
          stat.npy                 # original Suite2p ROI rows
      qc_results/
        stat.npy                   # QC ROI rows
        fluo.npy                   # N x T
        neuropil.npy               # N x T
        masks.npy                  # 2-D ROI labels 1..N; zero is background

Each QC row must represent the same ROI across stat, fluo and neuropil. Mask label i+1 belongs to QC row i. Images/masks must share coordinates.

The original suite2p/plane0/stat.npy is used to map QC rows back to original ROI indices by exact ordered xpix/ypix arrays. Missing, ambiguous or repeated matches fail explicitly. Counts alone are never used to infer identity.

The package does not run Suite2p, generate qc_results, process raw movies, or support every external layout accepted by the reviewer. Those adapters can be added separately. The checkpoint profile should only be used on compatible inputs.

## Output consumed by adROIt-qc

The HDF5 score file contains:

- suite2p_roi: original zero-based Suite2p ROI index for each row.
- qc_roi: corresponding zero-based QC row, for audit/debugging.
- probability: P(good ROI), float32.
- state: UTF-8 good, bad or gray.
- attributes: index_space=suite2p_original, model_name, model_source,
  model_path, checkpoint_sha256, target_structure, good_threshold,
  bad_threshold, preprocessing, source session, counts and creation time.

Only QC ROIs are scored. Original ROIs not present in qc_results have no score; they are not silently labeled bad.

For the current roi-reviewer-demo:

1. Put roi_model_scores.h5 at the session root.
2. Build the reviewer using input_layout: suite2p, or auto when it selects the original Suite2p data.
3. The model probability appears under Model Derived Metrics.
4. Leave initialize_labels_from_model_scores: false to open manual labels independently.
   Set it to true only if you intentionally want the reviewer to initialize its in-memory labels from scores.

The demo reads score filenames in this priority order:
roi_model_scores.h5, roi_qc_predictions.h5, roi_predictions.h5.
Using the first filename avoids an older score file taking priority.

IMPORTANT: use original Suite2p layout for these original-index score files. The current demo score loader does not translate original indices for a filtered qc_results reviewer layout. It can display the precomputed scores without importing this model package.

The demo contains some static explanatory text describing the older dendrite model. This does not identify which model generated a file; use the exported model metadata instead.

## Preserved preprocessing

The original compatible checkpoints require the following preprocessing:
- 64 x 64 image patches: z-score mean-image channel, binary-mask channel,
  followed by division of BOTH channels by 255.
- 2048-point resampled fluorescence and neuropil traces.
- Independent robust signal normalization using median and 1.4826 * MAD,
  with standard-deviation and constant-trace fallbacks.
- The original 24 QC metrics in the original column order.
- Metric normalization using metric_mean/metric_std stored in the checkpoint.

The image division by 255 is retained intentionally for compatibility, even though
the preceding patch normalization already produces standardized values. Do not remove it for existing checkpoints without retraining and validating a new preprocessing version.

PPC/VIS inference skips image-patch construction, but still uses the QC/original ROI identity information. Purkinje inference uses every branch.

## Training from scratch and ablations

Run `train.py` directly from the repository root. `run.py` continues to dispatch only inference and fine-tuning. Fresh training initializes a new ROI classifier rather than loading an existing ROI checkpoint. The image branch can still start from ImageNet weights; this differs from fine-tuning a previously trained ROI classifier.

### Supply your own session split

Create a JSON file outside or inside your checkout with whole-session paths:

```json
{
  "train": ["/data/session_A", "/data/session_B"],
  "validation": ["/data/session_C"],
  "test": ["/data/session_D"]
}
```

Replace these example paths with labeled sessions in the required input layout above. Relative paths resolve against the JSON file's directory. Sessions must be disjoint across splits, and both Good and Bad labels must be present in the training and validation sets. Unsure and unlabeled ROIs are excluded. Choose splits by session before training; no automatic 70/15/15 split is applied. The optional test list is reserved: the trainer never builds or evaluates its data. Study-specific split files and imaging data are not distributed here.

### Commands

```bash
# Fresh PPC/VIS model
python train.py --model ppc_vis --split-file /path/to/split.json \
  --class-weight balanced --output /path/to/new_run

# Fresh dendrite model with all three modalities
python train.py --model purkinje --split-file /path/to/split.json \
  --class-weight balanced --output /path/to/new_dendrite_run

# All seven configurations, each trained independently
python train.py --model ppc_vis --split-file /path/to/split.json \
  --class-weight balanced --ablations --output /path/to/new_ablation_run
```

Configurations are `image`, `signal`, `metrics`, `image_signal`, `image_metrics`, `signal_metrics`, and `all`. `--ablations` with no names runs all seven; supply names to run a subset. `--config` and `--ablations` are mutually exclusive. All ablations share the same dataset, split and training-only metric normalization, with a fresh model initialization per configuration.

### Loss and model selection

Defaults: AdamW, learning rate 0.001, weight decay 0.0001, batch size 32, up to 25 epochs, early-stopping patience 5, seed 42. Metric normalization is fitted only on training ROIs. The image backbone follows the freezing convention described below; `--unfreeze-backbone` trains it fully. With `--image-init random`, the image backbone is trained fully.

The default `--class-weight balanced` uses binary cross-entropy with logits and `pos_weight = training Bad / training Good` (Good is label 1). This balances the classes' aggregate loss contributions; when Good is the majority it downweights its contribution. `--class-weight none` uses unweighted BCE. No resampling is applied. Validation loss is always unweighted BCE; histories also include unweighted training BCE for comparison.

The best checkpoint maximizes validation ROC-AUC, with lower validation loss breaking ties. Accuracy, precision, recall, F1 and confusion matrices use `--metric-threshold` (default 0.85); ROC-AUC uses continuous scores. This threshold is a configurable cutoff, not a calibrated probability guarantee or an optimized F2 threshold. Training metrics come from augmented training batches. Validation is used for selection, not independent final testing.

### Outputs and restart support

A single run saves `best_model.pt`, `last.pt`, `run_config.json`, `split.json`, `normalization.json`, `summary.json`, and per-epoch `history.csv`/`history.json`, plus `best_validation_predictions.npz`. Histories include loss, accuracy, precision, recall, F1, ROC-AUC, confusion matrices and epoch time. Prediction files contain labels, probabilities, session names and QC ROI indices (not original Suite2p indices). These training artifacts are distinct from the original-index HDF5 output generated by inference.

Unless `--data-dir` is supplied, the run builds training/validation arrays under `dataset/`. Ablations create one subdirectory per configuration and update root-level `ablation_results.csv`/`.json` after each completed configuration, plus comparison and learning-curve plots. Completed results remain available if a later ablation is interrupted. No checkpoints or generated arrays are committed to Git.

```bash
# Reuse previously built arrays and load them into RAM once
python train.py --model ppc_vis --split-file /path/to/split.json \
  --ablations --data-dir /path/to/existing_run/dataset --load-in-ram \
  --output /path/to/new_ablation_run --device cuda

# Resume one interrupted run in place
python train.py --model ppc_vis --split-file /path/to/split.json \
  --resume /path/to/run/last.pt --load-in-ram --device cuda

# Resume an ablation run; completed configurations are skipped
python train.py --model ppc_vis --split-file /path/to/split.json \
  --ablations --resume /path/to/ablation_run --load-in-ram --device cuda
```

On resume, retain the original model, configuration, split and optimization settings. `--epochs` is the total epoch target, not additional epochs. Resume restores optimizer and early-stopping state and, for new checkpoints, random-generator state. Dataset fingerprints are checked. RAM loading requires enough allocated host memory; `--device cuda` requires CUDA-enabled PyTorch and an allocated GPU. Run `python train.py --help` for all options.

### Use a trained checkpoint for inference

The inference profile must match the checkpoint's enabled branches. Use `ppc_vis` for all three PPC/VIS branches:

```bash
python run.py infer --model ppc_vis \
  --checkpoint /path/to/new_all_run/best_model.pt --session /path/to/session \
      --bad-threshold "$BAD_CUTOFF" --good-threshold "$GOOD_CUTOFF"
```

The `ppc_vis` profile is an architecture option, not a claim that its checkpoint has been distributed or selected as the final model. Other ablation architectures require a matching profile in `profiles.json`. Deployment cutoffs are unset. See [threshold selection and evaluation](QUICKSTART.md).

## Fine-tuning commands

Fine-tuning loads the selected EXISTING checkpoint before the first optimization step. It does not start a new randomly initialized ROI classifier.

Supply at least two labeled sessions:

    python /path/to/modeling_final/run.py finetune \
      --model ppc_vis \
      --sessions /path/to/session_A /path/to/session_B /path/to/session_C

Or supply a JSON file containing a list of session-path strings:

    python /path/to/modeling_final/run.py finetune \
      --model purkinje \
      --sessions-file /path/to/sessions.json \
      --epochs 25 --batch-size 32 --lr 0.0001

Relative paths in the JSON file resolve relative to that JSON file.

Use --checkpoint to initialize from a compatible previously fine-tuned checkpoint.
The profile must still match the checkpoint architecture and feature count.

### Supported labels

Inference needs no labels. Fine-tuning reads, but never changes:

1. <session>/ROI_label.h5, when present, takes priority.
   good_roi and bad_roi are zero-based QC indices by default.
   An explicit index_space=suite2p_original attribute is also supported.
   Conflicting, duplicate, noninteger and out-of-range indices are errors.
2. Otherwise <session>/suite2p/plane0/roi_manual_labels.npy is read.
   It must have one row per ORIGINAL Suite2p ROI:
   0=bad, 1=good, 2=unsure, NaN=unlabeled.
   Labels are mapped exactly to QC rows.

Unsure/unlabeled ROIs are excluded from training. Use finalized independent human
labels rather than treating model-generated labels as ground truth.

### Training behavior and settings

- Default: 25 epochs, batch size 32, learning rate 1e-4, AdamW weight decay 1e-4.
  The fine-tuning learning rate is lower than the original from-scratch run.
- Session-aware 20% validation split, seed 42.
- At least two sessions must contribute labels, and both classes must exist in both splits.
- Checkpoint metric normalization is retained; no normalization is fitted on validation/test data.
- Training augmentation matches the original dataset implementation; validation has no augmentation.
- Image backbone: the original freezing convention trains the adapted first convolution and
  projection while freezing other ResNet parameters. Frozen-backbone running statistics remain fixed.
  --unfreeze-backbone makes the full image backbone trainable.
- For signal+metrics there is no image backbone.
- Best epoch: highest validation ROC-AUC; lower validation loss breaks ties.
- Early stopping patience 5, configurable.
- Architecture/profile and all preprocessing stay fixed.

Other options: --weight-decay, --patience, --val-ratio, --seed, --device, --output.
New output directories are required; existing training runs are never overwritten.

### Fine-tuning outputs

By default, outputs are saved under runs/<profile>_finetune_<timestamp>/ inside the repository folder.

- dataset/: generated training arrays; no input files are modified.
- run_config.json and split.json: source model, settings and exact split.
- history.json/history.csv: training and validation loss, accuracy, precision,
  recall, F1, ROC-AUC and confusion matrices saved after every epoch.
- summary.json: metrics at the selected best epoch.
- best_model.pt: complete reusable best checkpoint.
- last.pt: final epoch checkpoint plus optimizer/early-stopping state.
- best_validation_predictions.npz: selected validation predictions.

New checkpoints retain normalization, modality flags and feature schema, so inference
can use them directly with --checkpoint. Base weights under weights/ are never modified.
This package does not automatically resume an interrupted optimizer; --checkpoint starts
a new fine-tuning run from the supplied learned weights.

Training metrics are measured on augmented batches during training.
Validation is used for selection and is not an independent final test.

## Files and provenance

- cnn.py: copied network definitions from the source model/cnn.py; unused legacy
  ROIModel wrapper removed. Layer definitions are preserved.
- data/crop.py: copied patch extraction, without its standalone self-test.
- data/builder.py: copied feature/dataset builder, with package imports, no hard-coded
  session list, and strict read-only label loading.
- data/dataset.py: copied original dataset/normalization/augmentation implementation.
- data/alignment.py: exact shared ROI mapping.
- checkpoints.py: profile-aware checkpoint loading.
- sessions.py: label-free session features.
- inference.py: score-only batched inference and original-index HDF5 export.
- train.py: fresh training and modality ablations, with explicit session splits and resume support.
- finetune.py: checkpoint-initialized single-model trainer.
- run.py: standalone command dispatch.
- profiles.json: model registry and fixed preprocessing.
- weights/: user-provided compatible checkpoints; excluded from version control.

The parent project's code is not imported. train.py supports modality ablations; automatic hyperparameter search, raw data, and reviewer generation are separate workflows. See the quickstart for threshold selection and reserved test evaluation.


## Integration with roi-reviewer-demo

This repository can generate roi_model_scores.h5 independently. Place the exported file at the reviewer session root and follow the configuration instructions above. The reviewer does not need this package or its checkpoints to display exported scores.

Optionally, copy this repository's source files into roi-reviewer-demo/model/.
Then python model/run.py infer ... works from the reviewer repository root.
Compatible checkpoints must be supplied separately.