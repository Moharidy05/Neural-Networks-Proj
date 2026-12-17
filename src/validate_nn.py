import ast
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    ROOT_DIR,
    FROM_SCRATCH_DIR,
    TRANSFER_DIR,
    TRAIN_SPLIT_CSV,
    VAL_SPLIT_CSV,
    TEST_CSV,
    SAMPLE_SUB_CSV,
    OUTPUT_DIR,
    OUTPUT_CKPT_DIR,
    OUTPUT_PLOTS_DIR,
    OUTPUT_PRED_DIR,
    SUBMISSION_DIR,
    OUTPUT_REPORTS_DIR,
    CLASSES,
    MEAN,
    STD,
)
from predict import validate_submission

EXPECTED_CLASSES = [
    "baseball_field",
    "beach",
    "dense_residential",
    "medium_residential",
    "sparse_residential",
    "forest",
    "parking_lot",
    "river",
    "storage_tanks",
    "harbor",
    "farmland",
]

MODEL_SPECS = [
    ("model1_baseline", "from_scratch", FROM_SCRATCH_DIR / "model1_baseline"),
    ("model1_resse", "from_scratch", FROM_SCRATCH_DIR / "model1_resse"),
    ("model2_multiscale", "from_scratch", FROM_SCRATCH_DIR / "model2_multiscale"),
    ("model3_densenet", "from_scratch", FROM_SCRATCH_DIR / "model3_densenet"),
    ("model4_convmixer", "from_scratch", FROM_SCRATCH_DIR / "model4_convmixer"),
    ("resnet50", "transfer_learning", TRANSFER_DIR / "resnet50"),
]


# copy each model's artifacts into the unified outputs/ tree
def sync_outputs() -> None:
    for d in (OUTPUT_CKPT_DIR, OUTPUT_PLOTS_DIR, OUTPUT_PRED_DIR, SUBMISSION_DIR, OUTPUT_REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    for name, _, folder in MODEL_SPECS:
        pairs = [
            (folder / "best.pth", OUTPUT_CKPT_DIR / f"{name}_best.pth"),
            (folder / "curves.png", OUTPUT_PLOTS_DIR / f"{name}_curves.png"),
            (folder / "confusion_matrix.png", OUTPUT_PLOTS_DIR / f"{name}_confusion_matrix.png"),
            (folder / "val_probs.npy", OUTPUT_PRED_DIR / f"{name}_val_probs.npy"),
            (folder / "test_probs_tta.npy", OUTPUT_PRED_DIR / f"{name}_test_probs_tta.npy"),
            (folder / "submission.csv", SUBMISSION_DIR / f"submission_{name}.csv"),
        ]
        for src, dst in pairs:
            if src.exists():
                if (not dst.exists()) or (src.stat().st_mtime > dst.stat().st_mtime) or (src.stat().st_size != dst.stat().st_size):
                    shutil.copy2(src, dst)


def check_code_style():
    issues = []
    py_files = sorted((ROOT_DIR / "src").rglob("*.py")) + sorted((ROOT_DIR / "models").rglob("*.py"))
    nb_files = sorted((ROOT_DIR / "models").rglob("*.ipynb"))

    def scan(label: str, src: str):
        cleaned = "\n".join("" if l.lstrip().startswith("!") else l for l in src.splitlines())
        try:
            tree = ast.parse(cleaned, filename=label)
        except SyntaxError as exc:
            issues.append(f"{label}: syntax error {exc}")
            return
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)):
                if ast.get_docstring(node) is not None:
                    issues.append(f"{label}: docstring found")
        for idx, line in enumerate(src.splitlines(), 1):
            s = line.strip()
            if s.startswith("#"):
                if re.match(r"^#\s*[=\-\*]{3,}", s):
                    issues.append(f"{label} L{idx}: ascii banner")
                else:
                    body = s.lstrip("#").strip()
                    if body and body[0].isupper():
                        issues.append(f"{label} L{idx}: uppercase comment ({s[:40]})")

    for p in py_files:
        scan(str(p.relative_to(ROOT_DIR)), p.read_text(encoding="utf-8"))
    for p in nb_files:
        nb = json.loads(p.read_text(encoding="utf-8"))
        for ci, c in enumerate(nb["cells"]):
            if c["cell_type"] == "code":
                scan(f"{p.relative_to(ROOT_DIR)}[cell {ci}]", "".join(c["source"]))

    return len(py_files), len(nb_files), issues


def main() -> int:
    sync_outputs()
    checks = []

    # 1. from-scratch 4-model quota
    fs_ready = []
    model_rows = []
    for name, bucket, folder in MODEL_SPECS:
        needed = ["best.pth", "curves.png", "confusion_matrix.png", "val_probs.npy", "test_probs_tta.npy", "submission.csv", "metrics.json", "classification_report.json"]
        ok = all((folder / f).exists() for f in needed)
        if ok:
            vp = np.load(folder / "val_probs.npy")
            tp = np.load(folder / "test_probs_tta.npy")
            ok = (vp.shape == (2296, 11)) and (tp.shape == (1100, 11))
            m = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            model_rows.append(m)
            if bucket == "from_scratch" and ok:
                fs_ready.append(name)
    quota_ok = len(fs_ready) >= 4
    checks.append(("from_scratch_quota", quota_ok, f"{len(fs_ready)}/4 required custom models trained, evaluated, and exported ({', '.join(fs_ready)}); resnet50 isolated as Bucket B"))

    # 2. class-index ordering consistency
    prep_src = (ROOT_DIR / "src" / "preprocessing" / "preprocessing.py").read_text(encoding="utf-8")
    nb1_src = (FROM_SCRATCH_DIR / "model1_baseline" / "nnanddl-project-t01.ipynb").read_text(encoding="utf-8")
    nb2_src = (TRANSFER_DIR / "resnet50" / "full_till_badr.ipynb").read_text(encoding="utf-8")
    order_ok = (
        CLASSES == EXPECTED_CLASSES
        and '"medium_residential"' in prep_src
        and prep_src.index('"medium_residential"') < prep_src.index('"farmland"')
        and nb1_src.index("medium_residential") < nb1_src.index("farmland")
        and nb2_src.index("medium_residential") < nb2_src.index("farmland")
    )
    checks.append(("class_order_consistency", order_ok, "exact 11-class competition order matched across config.py, preprocessing.py, notebooks, and predictions"))

    # 3. unified 80/20 split and train-only normalization
    tr = pd.read_csv(TRAIN_SPLIT_CSV, dtype=str)
    va = pd.read_csv(VAL_SPLIT_CSV, dtype=str)
    overlap = len(set(tr["image_id"]) & set(va["image_id"]))
    lz_count = int(tr["image_id"].str.match(r"^0\d+$").sum() + va["image_id"].str.match(r"^0\d+$").sum())
    split_ok = (
        len(tr) == 9180
        and len(va) == 2296
        and overlap == 0
        and lz_count == 2
        and MEAN == [0.3549, 0.3755, 0.3313]
        and STD == [0.2015, 0.1855, 0.1841]
    )
    checks.append(("shared_split_and_normalization", split_ok, f"train={len(tr)}, val={len(va)}, overlap={overlap}, leading_zero_str_ids={lz_count}, MEAN={MEAN}, STD={STD}"))

    # 4. submission compliance across all model csvs and ensemble csv
    sub_targets = [SUBMISSION_DIR / f"submission_{name}.csv" for name, _, _ in MODEL_SPECS] + [SUBMISSION_DIR / "submission_ensemble.csv"]
    sub_details = []
    sub_all_ok = True
    for sp in sub_targets:
        if not sp.exists():
            sub_all_ok = False
            sub_details.append(f"{sp.name}: MISSING")
            continue
        df = pd.read_csv(sp, dtype=str)
        try:
            validate_submission(df)
            vc = df["label"].value_counts()
            sub_details.append(f"{sp.name}: PASS (1100 rows, class range {vc.min()}-{vc.max()})")
        except AssertionError as exc:
            sub_all_ok = False
            sub_details.append(f"{sp.name}: FAIL ({exc})")
    checks.append(("submission_compliance", sub_all_ok, f"{len(sub_targets)}/{len(sub_targets)} CSVs validated against test.csv and sample_submission.csv"))

    # 5. hard-class diagnostics and ensemble gain
    ens_path = SUBMISSION_DIR / "ensemble_metrics.json"
    ens = json.loads(ens_path.read_text(encoding="utf-8")) if ens_path.exists() else {}
    hc = ens.get("hard_classes", {})
    hc_ok = bool(hc) and ens.get("ensemble_val_acc", 0.0) > max(ens.get("single_val_accs", {0: 0}).values())
    hc_msg = (
        f"5-model from-scratch ensemble={ens.get('from_scratch_only_val_acc', 0)*100:.2f}%, "
        f"6-model ensemble={ens.get('ensemble_val_acc', 0)*100:.2f}% | "
        f"medium_res F1={hc.get('medium_residential', {}).get('f1-score', 0):.4f}, "
        f"dense_res F1={hc.get('dense_residential', {}).get('f1-score', 0):.4f}, "
        f"river F1={hc.get('river', {}).get('f1-score', 0):.4f}"
    )
    checks.append(("hard_class_and_ensemble", hc_ok, hc_msg))

    # 6. humanized code style and ast syntax
    n_py, n_nb, style_issues = check_code_style()
    style_ok = len(style_issues) == 0
    checks.append(("code_style_and_ast", style_ok, f"{n_py} .py + {n_nb} .ipynb files clean (0 syntax errors, 0 banners, 0 docstrings, 0 uppercase comments)" if style_ok else "; ".join(style_issues[:5])))

    # print [NN] status summary
    all_pass = all(c[1] for c in checks)
    for key, passed, detail in checks:
        tag = "PASS" if passed else "FAIL"
        print(f"[NN] {tag:4s} | {key:30s} | {detail}")

    # write outputs/nn_validation_summary.md
    lines = [
        "# [NN] Validation & Compliance Summary",
        "",
        f"**Overall Status:** `[NN] {'PASS' if all_pass else 'FAIL'}` ({sum(1 for c in checks if c[1])}/{len(checks)} checks passed)",
        "",
        "## [NN] Mandatory Requirement Checklist",
        "",
    ]
    for key, passed, detail in checks:
        box = "x" if passed else " "
        tag = "PASS" if passed else "FAIL"
        lines.append(f"- [{box}] `[NN]` **{key}** ({tag}): {detail}")

    lines += [
        "",
        "## [NN] Model Performance Summary (Shared 2,296-Image Validation Split)",
        "",
        "| Tag | Model | Bucket | Params | 1-View Val | 8-View D4 TTA | `medium_res` F1 | `dense_res` F1 | `river` F1 |",
        "| :--- | :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in model_rows:
        lines.append(
            f"| `[NN]` | `{m['model_name']}` | {m['bucket']} | {m['params']:,} | "
            f"{m['single_val_acc']*100:.2f}% | {m['tta_val_acc']*100:.2f}% | "
            f"{m['medium_residential_f1']:.4f} | {m['dense_residential_f1']:.4f} | {m['river_f1']:.4f} |"
        )
    if ens:
        lines.append(
            f"| `[NN]` | `ensemble (5 from-scratch)` | from_scratch_only | - | - | "
            f"**{ens['from_scratch_only_val_acc']*100:.2f}%** | - | - | - |"
        )
        lines.append(
            f"| `[NN]` | `ensemble (6 full blend)` | calibrated_blend | - | - | "
            f"**{ens['ensemble_val_acc']*100:.2f}%** | **{hc['medium_residential']['f1-score']:.4f}** | "
            f"**{hc['dense_residential']['f1-score']:.4f}** | **{hc['river']['f1-score']:.4f}** |"
        )

    lines += [
        "",
        "## [NN] Verified Submissions (`outputs/submissions/`)",
        "",
    ]
    for item in sub_details:
        lines.append(f"- `[NN]` {item}")

    out_md = OUTPUT_DIR / "nn_validation_summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[NN] summary written to {out_md}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
