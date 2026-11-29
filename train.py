"""Train a new ROI-QC classifier from explicitly assigned labeled sessions.

Run: python /path/to/modeling_final/train.py --model ppc_vis --split-file split.json
No existing ROI-QC checkpoint is loaded. Test sessions are reserved, never read.
"""
import argparse
import copy
import time
import csv
import datetime
import json
import os
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
# Support both direct execution and package imports, including renamed folders.
if not __package__:
    import sys
    PACKAGE_DIRECTORY = Path(__file__).resolve().parent
    sys.path.insert(0, str(PACKAGE_DIRECTORY.parent))
    __package__ = PACKAGE_DIRECTORY.name

from .checkpoints import PACKAGE_ROOT, profiles
from .cnn import ROICNN
from .data.builder import build_dataset, METRIC_NAMES
from .data.dataset import ROIQCDataset, compute_metric_stats

# Stable order used in reports and plots.
MODALITIES = {
    "image": {"use_image": True, "use_signal": False, "use_metrics": False},
    "signal": {"use_image": False, "use_signal": True, "use_metrics": False},
    "metrics": {"use_image": False, "use_signal": False, "use_metrics": True},
    "image_signal": {"use_image": True, "use_signal": True, "use_metrics": False},
    "image_metrics": {"use_image": True, "use_signal": False, "use_metrics": True},
    "signal_metrics": {"use_image": False, "use_signal": True, "use_metrics": True},
    "all": {"use_image": True, "use_signal": True, "use_metrics": True},
}


def save_csv(path, records):
    fields = list(dict.fromkeys(key for row in records for key in row))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)

def metrics(y, p, threshold):
    prediction = p >= threshold
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)),
        "confusion_matrix": confusion_matrix(y, prediction, labels=[0, 1]).tolist(),
    }

def pass_epoch(model, loader, device, threshold, config, optimizer=None, freeze_backbone=True, pos_weight=None):
    training = optimizer is not None
    model.train(training)
    if training and config["use_image"] and freeze_backbone:
        # Keep frozen ResNet normalization buffers fixed while still learning
        # its adapted first convolution and trainable projection.
        model.image_encoder.backbone.eval()
    total_loss, total_bce, ys, ps = 0.0, 0.0, [], []
    with torch.set_grad_enabled(training):
        for image, signal, scalar, labels in loader:
            labels = labels.to(device)
            inputs = {}
            if config["use_image"]:
                inputs["image"] = image.to(device)
            if config["use_signal"]:
                inputs["signal"] = signal.to(device)
            if config["use_metrics"]:
                inputs["metrics"] = scalar.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(**inputs).squeeze(1)
            bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, labels, pos_weight=pos_weight) if training else bce
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training/validation loss.")
            if training:
                loss.backward()
                optimizer.step()
            total_loss += float(loss.detach()) * labels.numel()
            total_bce += float(bce.detach()) * labels.numel()
            ys.append(labels.detach().cpu().numpy())
            ps.append(torch.sigmoid(logits.detach()).cpu().numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    result = metrics(y, p, threshold)
    result["loss"] = total_loss / len(y)
    result["unweighted_bce"] = total_bce / len(y)
    return result, y, p

class TrainingBatches:
    """Shuffle once per epoch and merge a singleton tail for BatchNorm."""
    def __init__(self, count, batch_size):
        self.count, self.batch_size = count, batch_size

    def __iter__(self):
        indices = torch.randperm(self.count).tolist()
        batches = [indices[i:i + self.batch_size] for i in range(0, self.count, self.batch_size)]
        if len(batches) > 1 and len(batches[-1]) == 1:
            batches[-2].extend(batches.pop())
        return iter(batches)

    def __len__(self):
        count = (self.count + self.batch_size - 1) // self.batch_size
        return count - int(count > 1 and self.count % self.batch_size == 1)


def read_split(filename, check_directories=True):
    manifest = Path(filename).expanduser().resolve()
    split = json.loads(manifest.read_text())
    if not isinstance(split, dict) or set(split) - {"train", "validation", "test"}:
        raise ValueError("Split JSON must have train, validation, and optional test lists.")
    result = {}
    for name in ["train", "validation", "test"]:
        values = split.get(name, [])
        if not isinstance(values, list) or not all(isinstance(p, str) and p for p in values):
            raise ValueError(f"{name} must be a list of session path strings.")
        result[name] = [str((manifest.parent / Path(p).expanduser()).resolve()) for p in values]
    if not result["train"] or not result["validation"]:
        raise ValueError("Training and validation sessions must be explicitly assigned.")
    paths = sum(result.values(), [])
    if len(set(paths)) != len(paths):
        raise ValueError("Repeated or overlapping sessions across split partitions.")
    if len({Path(p).name for p in paths}) != len(paths):
        raise ValueError("Session basenames must be unique across all partitions.")
    # Test session files are intentionally not opened, checked, or built.
    for p in result["train"] + result["validation"]:
        if check_directories and not Path(p).is_dir():
            raise FileNotFoundError(p)
    return result


DATA_FILES = ("patches", "signals", "metrics", "labels", "roi", "session")


def open_dataset(directory, in_ram, profile):
    """Read once; both splits and every ablation share these array objects."""
    import hashlib
    directory = Path(directory).expanduser().resolve()
    arrays, digest = {}, hashlib.sha256()
    print(f"Opening existing dataset: {directory} (RAM={in_ram})", flush=True)
    for name in DATA_FILES:
        array = np.load(directory / (name + ".npy"), allow_pickle=False,
                        mmap_mode=None if in_ram else "r")
        if array.dtype.hasobject:
            raise ValueError(f"Object arrays are not supported: {name}")
        digest.update(json.dumps([name, array.dtype.str, list(array.shape)]).encode())
        view = memoryview(array).cast("B")
        for start in range(0, len(view), 16 * 1024 * 1024):
            digest.update(view[start:start + 16 * 1024 * 1024])
        array.flags.writeable = False
        arrays[name] = array
    n = len(arrays["labels"])
    expected = {"patches": (n, 2, profile["patch_size"], profile["patch_size"]),
                "signals": (n, 2, profile["trace_length"]),
                "metrics": (n, profile["num_metrics"]), "labels": (n,), "roi": (n,), "session": (n,)}
    for name, shape in expected.items():
        if arrays[name].shape != shape:
            raise ValueError(f"{name} shape {arrays[name].shape} differs from required {shape}")
    if not n or not np.all(np.isin(arrays["labels"], [0, 1])):
        raise ValueError("Dataset must contain binary Good=1 / Bad=0 labels.")
    names_path = directory / "metric_names.npy"
    if names_path.exists() and not np.array_equal(np.load(names_path, allow_pickle=False), METRIC_NAMES):
        raise ValueError("Dataset metric column order differs from this trainer.")
    print(f"Dataset opened: {n:,} ROIs, {sum(a.nbytes for a in arrays.values()) / 1024**3:.2f} GiB", flush=True)
    return {"directory": directory, "arrays": arrays, "sha256": digest.hexdigest(), "in_ram": in_ram}


class SharedArrayDataset(ROIQCDataset):
    """Use the existing preprocessing unchanged, with shared RAM/memmap arrays."""
    def __init__(self, arrays, indices, mean, std, augment):
        self.patches = arrays["patches"]
        self.signals = arrays["signals"]
        self.metrics = arrays["metrics"]
        self.labels = arrays["labels"]
        self.rois = arrays["roi"]
        self.sessions = arrays["session"]
        self.indices = np.asarray(indices, dtype=np.int64)
        self.metric_mean = mean
        self.metric_std = std
        self.augment = self.signal_augment = augment


def checkpoint_path(value):
    path = Path(value).expanduser().resolve()
    return path / "last.pt" if path.is_dir() else path


def capture_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state.get("cuda") is not None and torch.cuda.is_available():
        if len(state["cuda"]) != torch.cuda.device_count():
            print("WARNING: CUDA device count changed; exact RNG continuation is unavailable.", flush=True)
        else:
            torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


def check_resume_settings(previous, current):
    # Epoch limit, device and RAM storage mode may change, but not the experiment.
    for key in ["model", "config", "session_paths", "lr", "weight_decay", "batch_size",
                "patience", "seed", "metric_threshold", "class_weight", "freeze_backbone", "preprocessing"]:
        if previous.get(key) != current.get(key):
            raise ValueError(f"Resume would change {key}; use the original setting or start a new run.")


def run(args, dataset_dir=None, dataset_cache=None):
    numeric = [args.lr, args.weight_decay, args.metric_threshold]
    if (not np.isfinite(numeric).all() or args.epochs < 1 or args.batch_size < 2
            or args.patience < 1 or args.lr <= 0 or args.weight_decay < 0
            or not 0 < args.metric_threshold < 1):
        raise ValueError("Invalid hyperparameters; training batch size must be at least 2.")
    resume = checkpoint_path(args.resume) if getattr(args, "resume", None) else None
    if resume and resume.name != "last.pt":
        raise ValueError("Resume requires last.pt (weights plus optimizer state), not best_model.pt.")
    saved = torch.load(resume, map_location="cpu", weights_only=False) if resume else None
    reuse = dataset_dir or getattr(args, "data_dir", None)
    if not reuse and saved:
        reuse = saved["run_config"]["dataset_dir"]
    split_paths = read_split(args.split_file, check_directories=not bool(reuse or dataset_cache))
    sessions = split_paths["train"] + split_paths["validation"]
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    profile = profiles()[args.model]
    config_name = getattr(args, "config", None)
    config = dict(MODALITIES[config_name] if config_name else profile["config"])
    config_name = config_name or next(n for n, flags in MODALITIES.items() if flags == config)
    pretrained = config["use_image"] and args.image_init == "imagenet"
    freeze_backbone = bool(pretrained and not args.unfreeze_backbone)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = Path(args.output).expanduser().resolve() if args.output else (
        resume.parent if resume else PACKAGE_ROOT / "runs" / (args.model + "_train_" + stamp))
    if resume and output != resume.parent:
        raise ValueError("Resume in the original checkpoint directory; omit --output or use that directory.")
    if resume:
        if not output.is_dir():
            raise FileNotFoundError(output)
    else:
        output.mkdir(parents=True, exist_ok=False)
    data_dir = Path(reuse).expanduser().resolve() if reuse else output / "dataset"
    if dataset_cache is None:
        if not reuse:
            build_dataset(sessions, str(data_dir), size=profile["patch_size"], trace_length=profile["trace_length"])
        dataset_cache = open_dataset(data_dir, getattr(args, "load_in_ram", False), profile)
    data_dir = dataset_cache["directory"]
    arrays = dataset_cache["arrays"]
    session_ids, labels = arrays["session"], arrays["labels"]
    train_names = {Path(p).name for p in split_paths["train"]}
    val_names = {Path(p).name for p in split_paths["validation"]}
    present = set(session_ids.tolist())
    if present != train_names | val_names:
        raise ValueError("Dataset session names must exactly match training + validation; no test or extra sessions allowed.")
    train_idx = np.flatnonzero(np.isin(session_ids, list(train_names)))
    val_idx = np.flatnonzero(np.isin(session_ids, list(val_names)))
    for name, indices in [("train", train_idx), ("validation", val_idx)]:
        if not len(indices) or len(np.unique(labels[indices])) != 2:
            raise ValueError(f"The {name} split needs both Good and Bad labels.")
    train_metrics = np.asarray(arrays["metrics"][train_idx], dtype=np.float32)
    mean = train_metrics.mean(axis=0).astype(np.float32)
    std = np.maximum(train_metrics.std(axis=0), 1e-6).astype(np.float32)
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Invalid training-only metric normalization.")
    state = {"config": config, "num_metrics": profile["num_metrics"], "metric_mean": mean, "metric_std": std}
    good, bad = int((labels[train_idx] == 1).sum()), int((labels[train_idx] == 0).sum())
    weight = bad / good if args.class_weight == "balanced" else 1.0
    run_config = {
        "model": args.model, "initialization": "new ROI classifier; no ROI checkpoint loaded",
        "image_initialization": args.image_init if config["use_image"] else "not applicable",
        "config": config, "configuration_name": config_name, "session_paths": split_paths,
        "dataset_dir": str(data_dir), "dataset_sha256": dataset_cache["sha256"],
        "load_in_ram": dataset_cache["in_ram"],
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "weight_decay": args.weight_decay, "patience": args.patience, "seed": args.seed,
        "metric_threshold": args.metric_threshold, "normalization": "fitted on training ROIs only",
        "freeze_backbone": freeze_backbone, "preprocessing": profile["preprocessing"],
        "torch_version": str(torch.__version__), "device": str(device), "class_weight": args.class_weight,
        "training_metrics": "online metrics from augmented training batches",
        "validation_loss": "unweighted mean binary cross-entropy",
        "selection_metric": "validation ROC-AUC; ties broken by unweighted validation loss",
        "test_policy": "reserved paths only; no test session files opened",
        "train_good": good, "train_bad": bad, "pos_weight": weight,
        "train_rois": len(train_idx), "validation_rois": len(val_idx),
        "validation_good": int((labels[val_idx] == 1).sum()), "validation_bad": int((labels[val_idx] == 0).sum()),
    }
    split = {"session_paths": split_paths, "train_sessions": sorted(train_names), "val_sessions": sorted(val_names),
             "train_indices": train_idx.tolist(), "val_indices": val_idx.tolist()}
    history, best_auc, best_loss, best_epoch, stale, start_epoch = [], -1.0, float("inf"), 0, 0, 1
    if saved:
        check_resume_settings(saved["run_config"], run_config)
        if saved["config"] != config or saved["num_metrics"] != profile["num_metrics"]:
            raise ValueError("Resume checkpoint architecture mismatch.")
        if saved.get("dataset_sha256", saved["run_config"].get("dataset_sha256")):
            if saved.get("dataset_sha256", saved["run_config"].get("dataset_sha256")) != dataset_cache["sha256"]:
                raise ValueError("Dataset content differs from the resumed checkpoint.")
        else:
            # Old checkpoints have no content digest. Limit legacy resume to the same path,
            # and verify exact split indices, class counts and normalization below.
            if Path(saved["run_config"]["dataset_dir"]).resolve() != data_dir:
                raise ValueError("Legacy resume must use the original dataset directory (no saved content hash).")
            print("WARNING: legacy checkpoint has no dataset content hash; validating its original path, split and normalization.", flush=True)
        old_split = json.loads((output / "split.json").read_text())
        if old_split != split:
            raise ValueError("Resume dataset order or split assignments differ from the original run.")
        for key in ["train_good", "train_bad", "train_rois", "validation_rois", "validation_good", "validation_bad"]:
            if saved["run_config"].get(key) != run_config[key]:
                raise ValueError(f"Resume dataset {key} changed.")
        np.testing.assert_array_equal(mean, saved["metric_mean"])
        np.testing.assert_array_equal(std, saved["metric_std"])
        checkpoint_epoch = int(saved["epoch"])
        if args.epochs < checkpoint_epoch:
            raise ValueError("--epochs is the total target, and cannot be below the checkpoint epoch.")
        history = saved.get("history") or json.loads((output / "history.json").read_text())
        if [r["epoch"] for r in history if r["epoch"] <= checkpoint_epoch] != list(range(1, checkpoint_epoch + 1)):
            raise ValueError("History is incomplete for the saved checkpoint.")
        if any(r["epoch"] > checkpoint_epoch for r in history):
            save_json(output / ("history_before_resume_" + stamp + ".json"), history)
        history = [r for r in history if r["epoch"] <= checkpoint_epoch]
        best_auc, best_loss = float(saved["best_auc"]), float(saved["val_loss"])
        best_epoch, stale, start_epoch = int(saved["best_epoch"]), int(saved["patience_counter"]), checkpoint_epoch + 1
        summary = json.loads((output / "summary.json").read_text())
        if summary["best_epoch"] != best_epoch or not (output / "best_model.pt").exists():
            raise ValueError("Best checkpoint/summary do not match last.pt; refusing an inconsistent resume.")
        run_config["resume_events"] = saved["run_config"].get("resume_events", []) + [{
            "checkpoint": str(resume), "epoch": checkpoint_epoch, "utc": stamp,
            "previous_device": saved["run_config"].get("device"), "previous_torch_version": saved["run_config"].get("torch_version")}]
    # On resume, initialize without downloading ImageNet weights; checkpoint restores them.
    model = ROICNN(num_metrics=profile["num_metrics"], pretrained=pretrained and not bool(saved),
                   freeze_backbone=freeze_backbone, **config).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    if saved:
        model.load_state_dict(saved["model_state"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state"])
    train_ds = SharedArrayDataset(arrays, train_idx, mean, std, True)
    val_ds = SharedArrayDataset(arrays, val_idx, mean, std, False)
    train_loader = DataLoader(train_ds, batch_sampler=TrainingBatches(len(train_ds), args.batch_size), num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    positive_weight = torch.tensor([weight], dtype=torch.float32, device=device)
    if saved:
        if "rng_state" in saved:
            restore_rng(saved["rng_state"])
        else:
            print("WARNING: legacy checkpoint has no RNG state; weights/optimizer/early stopping resume, but the exact random sequence cannot be recovered.", flush=True)
        print(f"Resuming {config_name} at epoch {start_epoch}; best epoch {best_epoch}, patience {stale}/{args.patience}", flush=True)
    else:
        print(f"Training a new {args.model} / {config_name} ROI classifier", flush=True)
    print("Output:", output, flush=True)
    save_json(output / "run_config.json", run_config)
    save_json(output / "split.json", split)
    save_json(output / "normalization.json", {"metric_mean": mean.tolist(), "metric_std": std.tolist(), "metric_names": METRIC_NAMES.tolist()})
    if saved:
        save_json(output / "history.json", history)
        save_csv(output / "history.csv", history)
    if stale >= args.patience:
        print("Early stopping was already reached; retaining the completed checkpoint.", flush=True)
    for epoch in range(start_epoch, args.epochs + 1):
        if stale >= args.patience:
            break
        epoch_start = time.monotonic()
        print(f"Starting {config_name} epoch {epoch}/{args.epochs}", flush=True)
        training, _, _ = pass_epoch(model, train_loader, device, args.metric_threshold, config, optimizer, freeze_backbone, positive_weight)
        validation, y, prob = pass_epoch(model, val_loader, device, args.metric_threshold, config)
        row = {"epoch": epoch, "epoch_seconds": time.monotonic() - epoch_start}
        for prefix, values in [("train", training), ("val", validation)]:
            for key, value in values.items():
                row[prefix + "_" + key] = value
        history.append(row)
        save_json(output / "history.json", history)
        save_csv(output / "history.csv", history)
        improved = validation["roc_auc"] > best_auc or (validation["roc_auc"] == best_auc and validation["loss"] < best_loss)
        if improved:
            best_auc, best_loss, best_epoch, stale = validation["roc_auc"], validation["loss"], epoch, 0
        else:
            stale += 1
        checkpoint = {"model_state": model.state_dict(), "config": config, "num_metrics": profile["num_metrics"],
                      "metric_mean": mean, "metric_std": std, "metric_names": METRIC_NAMES.tolist(),
                      "experiment": config_name, "model_profile": args.model,
                      "best_auc": best_auc, "best_epoch": best_epoch, "val_loss": best_loss,
                      "epoch": epoch, "run_config": run_config, "preprocessing": profile["preprocessing"],
                      "dataset_sha256": dataset_cache["sha256"]}
        if improved:
            temporary = output / "best_model.pt.tmp"
            torch.save(checkpoint, temporary); temporary.replace(output / "best_model.pt")
            np.savez(output / "best_validation_predictions.npz", labels=y, probabilities=prob,
                     session=session_ids[val_idx], dataset_indices=val_idx, roi=arrays["roi"][val_idx])
            save_json(output / "summary.json", {"best_epoch": best_epoch, "best_auc": best_auc,
                                               "best_val_loss": best_loss, "best_metrics": row})
        temporary = output / "last.pt.tmp"
        torch.save({**checkpoint, "optimizer_state": optimizer.state_dict(), "patience_counter": stale,
                    "rng_state": capture_rng(), "history": history}, temporary)
        temporary.replace(output / "last.pt")
        print(json.dumps(row), flush=True)
    print(f"Best validation checkpoint: {output / 'best_model.pt'}", flush=True)
    print("Validation was used for selection; use separate test sessions for final assessment.", flush=True)
    return output


def plot_ablations(root, records):
    """Rebuild comparison figures from completed trials; numerical files come first."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    completed = [r for r in records if r["status"] == "completed"]
    if not completed:
        return
    colors = dict(zip(MODALITIES, ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377", "#777777"]))
    labels = {"image": "Image", "signal": "Signal", "metrics": "Metrics",
              "image_signal": "Image + Signal", "image_metrics": "Image + Metrics",
              "signal_metrics": "Signal + Metrics", "all": "Image + Signal + Metrics"}
    keys = ["val_accuracy", "val_precision", "val_recall", "val_f1", "val_roc_auc"]
    fig, ax = plt.subplots(figsize=(16, 7))
    x = np.arange(len(keys)); width = .75 / len(completed)
    for i, row in enumerate(completed):
        ax.bar(x + (i - (len(completed) - 1) / 2) * width,
               [row[k] for k in keys], width=width,
               label=labels[row["configuration"]], color=colors[row["configuration"]])
    ax.set_xticks(x, ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"])
    ax.set_ylabel("Validation score"); ax.set_ylim(0, 1.05)
    ax.set_title("Ablations: each configuration at its best validation ROC-AUC epoch")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.1), ncol=4, frameon=False)
    fig.tight_layout()
    fig.savefig(root / "ablation_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    curves = ["train_loss", "val_loss", "val_accuracy", "val_precision", "val_f1", "val_roc_auc"]
    for row in completed:
        history = json.loads((Path(row["output_dir"]) / "history.json").read_text())
        for ax, key in zip(axes.flat, curves):
            ax.plot([r["epoch"] for r in history], [r[key] for r in history],
                    color=colors[row["configuration"]], label=row["configuration"])
            ax.set_title(key); ax.set_xlabel("Epoch")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(root / "ablation_learning_curves.png", dpi=180)
    plt.close(fig)


def run_ablations(args):
    names = args.ablations or list(MODALITIES)
    if len(names) != len(set(names)):
        raise ValueError("Repeated configurations in --ablations.")
    if (args.epochs < 1 or args.batch_size < 2 or args.patience < 1
            or not np.isfinite([args.lr, args.weight_decay, args.metric_threshold]).all()
            or args.lr <= 0 or args.weight_decay < 0 or not 0 < args.metric_threshold < 1):
        raise ValueError("Invalid hyperparameters.")
    resume_value = getattr(args, "resume", None)
    resuming = bool(resume_value)
    reuse = getattr(args, "data_dir", None)
    split = read_split(args.split_file, check_directories=not bool(reuse or resuming))
    profile = profiles()[args.model]
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    root = Path(resume_value).expanduser().resolve() if resuming else (
        Path(args.output).expanduser().resolve() if args.output else PACKAGE_ROOT / "runs" / (args.model + "_ablations_" + stamp))
    if resuming and args.output and Path(args.output).expanduser().resolve() != root:
        raise ValueError("Ablation resume uses its original root directory; omit --output.")
    if resuming:
        config_file = root / "ablation_config.json"
        original_config = json.loads(config_file.read_text())
        if original_config["session_paths"] != split:
            raise ValueError("Ablation resume session split differs from the original run.")
        old_args = original_config["arguments"]
        for key in ["model", "lr", "weight_decay", "batch_size", "patience", "seed", "metric_threshold", "class_weight", "image_init", "unfreeze_backbone"]:
            if old_args.get(key) != getattr(args, key):
                raise ValueError(f"Ablation resume changes {key}; retain the original experiment settings.")
        records = json.loads((root / "ablation_results.json").read_text())
        if not set(names).issubset({r["configuration"] for r in records}):
            raise ValueError("Resume configurations must belong to the original ablation run.")
        for row in records:
            row["output_dir"] = str(root / row["configuration"])
        original_config.setdefault("resume_events", []).append({"utc": stamp, "arguments": vars(args)})
        save_json(config_file, original_config)
    else:
        root.mkdir(parents=True, exist_ok=False)
        save_json(root / "ablation_config.json", {
            "arguments": vars(args), "configurations": {n: MODALITIES[n] for n in names},
            "session_paths": split, "preprocessing": profile["preprocessing"],
            "dataset_policy": "training and validation only; shared by every trial",
            "normalization_policy": "identical training-only normalization for every trial",
            "seed_policy": "reset before fresh initialization; restore checkpoint RNG on resume when available",
            "test_policy": "reserved, never evaluated",
        })
        records = [{"configuration": n, "status": "pending", "output_dir": str(root / n)} for n in names]

    def persist():
        save_json(root / "ablation_results.json", records)
        save_csv(root / "ablation_results.csv", records)

    persist()
    data_dir = Path(reuse).expanduser().resolve() if reuse else root / "dataset"
    if not reuse and not resuming:
        build_dataset(split["train"] + split["validation"], str(data_dir),
                      size=profile["patch_size"], trace_length=profile["trace_length"])
    cache = open_dataset(data_dir, getattr(args, "load_in_ram", False), profile)
    for name in names:
        row = next(r for r in records if r["configuration"] == name)
        if resuming and row["status"] == "completed":
            if not (root / name / "summary.json").is_file() or not (root / name / "best_model.pt").is_file():
                raise ValueError(f"Completed trial {name} is missing saved results.")
            print(f"Skipping completed ablation: {name}", flush=True)
            continue
        trial = copy.copy(args)
        trial.config, trial.output = name, str(root / name)
        trial.resume = None
        if resuming and (root / name).exists():
            last = root / name / "last.pt"
            if not last.exists():
                raise ValueError(f"{name} has an existing directory but no last.pt. Preserve/move the incomplete directory before restarting that trial.")
            trial.resume = str(last)
        previous_seconds = float(row.get("seconds") or 0)
        row["status"] = "running"; row.pop("error", None); persist()
        start = time.monotonic()
        try:
            run(trial, dataset_dir=data_dir, dataset_cache=cache)
            summary = json.loads((Path(trial.output) / "summary.json").read_text())
            history = json.loads((Path(trial.output) / "history.json").read_text())
            row.update(summary["best_metrics"])
            row.update(status="completed", best_epoch=summary["best_epoch"], epochs_completed=len(history),
                       seconds=previous_seconds + time.monotonic() - start, metric_threshold=args.metric_threshold)
            persist()
        except BaseException as exc:
            row.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                       error=f"{type(exc).__name__}: {exc}", seconds=previous_seconds + time.monotonic() - start)
            persist()
            raise
        try:
            plot_ablations(root, records)
        except Exception as exc:
            print(f"Plotting failed; saved metrics remain available: {exc}", flush=True)
    print("Ablation comparison:", root / "ablation_results.csv", flush=True)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=list(profiles()))
    configurations = parser.add_mutually_exclusive_group()
    configurations.add_argument("--config", choices=list(MODALITIES),
                                help="Train one configuration; default is the selected model profile.")
    configurations.add_argument("--ablations", nargs="*", choices=list(MODALITIES), default=None,
                                help="Train all seven, or the listed configurations, independently.")
    parser.add_argument("--split-file", required=True, help="JSON with train, validation, and optional reserved test session paths.")
    parser.add_argument("--output")
    parser.add_argument("--data-dir", help="Reuse existing builder arrays; do not rebuild sessions.")
    parser.add_argument("--load-in-ram", action="store_true", help="Read arrays once into shared RAM for all trials.")
    parser.add_argument("--resume", help="Single run: last.pt or its directory. With --ablations: original ablation root.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Original from-scratch training learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--class-weight", choices=["balanced", "none"], default="balanced",
                        help="balanced: pos_weight = training Bad / training Good.")
    parser.add_argument("--metric-threshold", type=float, default=0.85)
    parser.add_argument("--image-init", choices=["imagenet", "random"], default="imagenet",
                        help="Dendrite backbone initialization; ImageNet may download weights.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--unfreeze-backbone", action="store_true",
                        help="Train the full image backbone; default retains adapted-convolution/projection training.")
    args = parser.parse_args()
    if args.ablations is not None:
        run_ablations(args)
    else:
        run(args)

if __name__ == "__main__":
    main()
