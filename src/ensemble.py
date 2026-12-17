import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

from config import (
    FROM_SCRATCH_DIR,
    TRANSFER_DIR,
    SUBMISSION_DIR,
    VAL_SPLIT_CSV,
    SAMPLE_SUB_CSV,
    CLASSES,
    CLASS_TO_IDX,
    NUM_CLASSES,
    SEED,
)
from predict import save_submission


# discover aligned val_probs.npy and test_probs_tta.npy in self-contained model folders
def discover_models(n_val: int, n_test: int):
    candidates = [
        ("model1_baseline", "from_scratch", FROM_SCRATCH_DIR / "model1_baseline"),
        ("model1_resse", "from_scratch", FROM_SCRATCH_DIR / "model1_resse"),
        ("model2_multiscale", "from_scratch", FROM_SCRATCH_DIR / "model2_multiscale"),
        ("model3_densenet", "from_scratch", FROM_SCRATCH_DIR / "model3_densenet"),
        ("model4_convmixer", "from_scratch", FROM_SCRATCH_DIR / "model4_convmixer"),
        ("resnet50", "transfer_learning", TRANSFER_DIR / "resnet50"),
    ]
    loaded = []
    for name, bucket, folder in candidates:
        vp = folder / "val_probs.npy"
        tp = folder / "test_probs_tta.npy"
        if not (vp.exists() and tp.exists()):
            print(f"[skip] {name}: missing val_probs.npy or test_probs_tta.npy")
            continue
        val_probs = np.load(vp).astype(np.float64)
        test_probs = np.load(tp).astype(np.float64)
        if val_probs.shape != (n_val, NUM_CLASSES) or test_probs.shape != (n_test, NUM_CLASSES):
            print(f"[skip] {name}: shape mismatch val={val_probs.shape} test={test_probs.shape}")
            continue
        loaded.append((name, bucket, val_probs, test_probs))
    return loaded


# tune non-negative weights summing to 1 strictly on validation accuracy
def tune_weights(val_list: list[np.ndarray], y_true: np.ndarray, trials: int = 10000) -> np.ndarray:
    k = len(val_list)
    if k == 1:
        return np.array([1.0], dtype=np.float64)

    rng = np.random.default_rng(SEED)
    best_w = np.ones(k, dtype=np.float64) / k
    best_acc = accuracy_score(y_true, sum(w * p for w, p in zip(best_w, val_list)).argmax(axis=1))

    # check single models, uniform, and dirichlet samples
    candidates = [np.eye(k)[i] for i in range(k)]
    candidates.extend(rng.dirichlet(np.ones(k), size=trials))
    candidates.extend(rng.dirichlet(np.full(k, 3.0), size=trials // 2))
    for w in candidates:
        blend = sum(wi * p for wi, p in zip(w, val_list))
        acc = accuracy_score(y_true, blend.argmax(axis=1))
        if acc > best_acc:
            best_acc = acc
            best_w = w.copy()

    # local coordinate refinement around best weights
    for step in (0.05, 0.02, 0.01):
        improved = True
        while improved:
            improved = False
            for i in range(k):
                for delta in (step, -step):
                    w_try = best_w.copy()
                    w_try[i] = max(0.0, w_try[i] + delta)
                    if w_try.sum() <= 0:
                        continue
                    w_try /= w_try.sum()
                    blend = sum(wi * p for wi, p in zip(w_try, val_list))
                    acc = accuracy_score(y_true, blend.argmax(axis=1))
                    if acc > best_acc:
                        best_acc = acc
                        best_w = w_try
                        improved = True
    return best_w


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--trials", type=int, default=10000)
    args = parser.parse_args()

    val_df = pd.read_csv(VAL_SPLIT_CSV, dtype=str)
    sample_df = pd.read_csv(SAMPLE_SUB_CSV, dtype=str)
    y_true = np.array([CLASS_TO_IDX[lbl] for lbl in val_df["label"].tolist()], dtype=np.int64)
    image_ids = sample_df["image_id"].tolist()

    loaded = discover_models(len(val_df), len(sample_df))
    if not loaded:
        raise RuntimeError("no aligned validation/test probability files found")

    names = [x[0] for x in loaded]
    buckets = [x[1] for x in loaded]
    val_list = [x[2] for x in loaded]
    test_list = [x[3] for x in loaded]

    single_accs = {}
    print("single-model validation accuracy:")
    for name, bucket, vp in zip(names, buckets, val_list):
        acc = accuracy_score(y_true, vp.argmax(axis=1))
        single_accs[name] = float(acc)
        print(f"  {name:20s} ({bucket:17s}): {acc * 100:.2f}%")

    weights = tune_weights(val_list, y_true, trials=args.trials)
    ens_val = sum(w * p for w, p in zip(weights, val_list))
    ens_test = sum(w * p for w, p in zip(weights, test_list))
    ens_preds = ens_val.argmax(axis=1)
    ens_acc = accuracy_score(y_true, ens_preds)

    # also compute from-scratch-only ensemble for compliance reporting
    fs_idx = [i for i, b in enumerate(buckets) if b == "from_scratch"]
    fs_weights = tune_weights([val_list[i] for i in fs_idx], y_true, trials=args.trials)
    fs_val = sum(w * val_list[i] for w, i in zip(fs_weights, fs_idx))
    fs_acc = accuracy_score(y_true, fs_val.argmax(axis=1))

    print("\nensemble weights:")
    for name, w in zip(names, weights):
        print(f"  {name:20s}: {w:.4f}")
    print(f"\nfrom-scratch-only ensemble val accuracy ({len(fs_idx)} models): {fs_acc * 100:.2f}%")
    print(f"full ensemble val accuracy ({len(names)} models)           : {ens_acc * 100:.2f}%")

    report = classification_report(y_true, ens_preds, target_names=CLASSES, output_dict=True, zero_division=0)
    for cls in ("medium_residential", "dense_residential", "sparse_residential", "river", "beach", "harbor"):
        m = report[cls]
        print(f"hard-class | {cls:18s} P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1-score']:.4f}")

    out_path = SUBMISSION_DIR / "submission_ensemble.csv"
    sub = save_submission(image_ids, ens_test, out_path)
    print(f"\nverified ensemble submission saved: {out_path} ({len(sub)} rows)")
    print(sub["label"].value_counts().reindex(CLASSES, fill_value=0).to_string())

    summary = {
        "models": names,
        "buckets": buckets,
        "single_val_accs": single_accs,
        "weights": {n: float(w) for n, w in zip(names, weights)},
        "ensemble_val_acc": float(ens_acc),
        "from_scratch_only_val_acc": float(fs_acc),
        "from_scratch_only_weights": {names[i]: float(w) for w, i in zip(fs_weights, fs_idx)},
        "hard_classes": {
            cls: {k: float(v) for k, v in report[cls].items() if k != "support"}
            for cls in ("medium_residential", "dense_residential", "sparse_residential", "river", "beach", "harbor")
        },
        "classification_report": report,
        "test_class_counts": {c: int(v) for c, v in sub["label"].value_counts().reindex(CLASSES, fill_value=0).items()},
    }
    (SUBMISSION_DIR / "ensemble_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
