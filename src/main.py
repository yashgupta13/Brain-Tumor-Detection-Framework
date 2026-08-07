"""
main.py — End-to-end orchestration: data → split → train → evaluate.

Replicates the sequential flow of the original notebook, calling into the
modular src/ files. Run as::

    python -m src.main            # or:  python src/main.py

Individual stages can be rerun independently by importing their modules.
"""
import os
import sys

import numpy as np

# Ensure `src` is importable regardless of how this file is launched.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (  # noqa: E402
    CLS_EPOCHS,
    SEG_EPOCHS,
    MAX_PATIENTS,
    SEVERITY_NAMES,
    artifact_path,
)
from data_loading import (  # noqa: E402
    discover_patient_dirs,
    find_training_root,
    sanity_check_first_patient,
)
from split import (  # noqa: E402
    assign_severities,
    build_splits,
    compute_severity_cutoffs,
    make_loaders,
    save_severity_cutoffs,
)
from train import (  # noqa: E402
    compute_class_weights,
    predict_area_and_severity,
    train_classifier_v2,
    train_segmentation_model,
)
from config import CLASSIFIER_WEIGHTS, UNET_WEIGHTS  # noqa: E402


def run_pipeline(data_root=None, max_patients=MAX_PATIENTS):
    # --- 1. Discover data ----------------------------------------------------
    if data_root is None:
        data_root = find_training_root()
    print("Detected DATA_ROOT:", data_root)
    print("Sample contents:", os.listdir(data_root)[:5])

    patient_dirs = discover_patient_dirs(data_root)
    sanity_check_first_patient(patient_dirs)

    # --- 2. Split patients, build slice indices, assign severities -----------
    train_si, val_si, train_areas = build_splits(patient_dirs, max_patients=max_patients)
    cutoffs = compute_severity_cutoffs(train_areas)
    assign_severities(train_si, val_si, cutoffs)
    save_severity_cutoffs(cutoffs)

    # --- 3. Datasets / loaders ------------------------------------------------
    train_ds, val_ds, train_loader, val_loader = make_loaders(
        train_si, val_si, num_workers=0)

    # --- 4. Train segmentation U-Net ------------------------------------------
    print("\n=== TRAINING SEGMENTATION (U-Net) ===")
    seg_model = train_segmentation_model(
        train_loader, val_loader, train_ds, val_ds,
        epochs=SEG_EPOCHS, lr=1e-3, save_path=artifact_path(UNET_WEIGHTS),
    )

    # --- 5. Sanity check on validation samples ---------------------------------
    print("\n=== SANITY CHECK ===")
    for i in range(3):
        img, _, label = val_ds[i]
        area_pct, sev = predict_area_and_severity(seg_model, img, cutoffs)
        print(f"Sample {i}: area={area_pct:.2f}% -> {sev} (true label {label.item()})")

    # --- 6. Train severity classifier -------------------------------------------
    print("\n=== TRAINING SEVERITY CLASSIFIER ===")
    class_weights = compute_class_weights(train_si, num_classes=len(SEVERITY_NAMES))
    cls_model = train_classifier_v2(
        train_loader, val_loader, class_weights, num_classes=len(SEVERITY_NAMES),
        epochs=CLS_EPOCHS, save_path=artifact_path(CLASSIFIER_WEIGHTS),
    )

    # --- 7. Evaluate -------------------------------------------------------------
    from evaluate import (  # noqa: PLC0415
        compute_segmentation_metrics,
        evaluate_classifier,
        get_predictions,
        plot_confusion_matrix,
        plot_roc_curves,
        save_metrics_summary,
    )
    from config import DEVICE  # noqa: PLC0415

    print("\n=== SEGMENTATION METRICS ===")
    seg_metrics = compute_segmentation_metrics(seg_model, val_loader, DEVICE)
    for k, v in seg_metrics.items():
        print(f"{k}: {v:.4f}")

    print("\n=== CLASSIFICATION METRICS ===")
    y_true, y_pred, y_probs = get_predictions(cls_model, val_loader, DEVICE)
    acc, p, r, f1, report, auc = evaluate_classifier(y_true, y_pred, y_probs)

    plot_confusion_matrix(y_true, y_pred, save_path=artifact_path("confusion_matrix.png"))
    plot_roc_curves(y_true, y_probs, present_classes=np.unique(y_true),
                    save_path=artifact_path("roc_curves.png"))
    save_metrics_summary(seg_metrics, acc, p, r, f1, report,
                         save_path=artifact_path("metrics_summary.txt"))

    print("\nSaved artifacts to", artifact_path(""))
    return seg_model, cls_model


if __name__ == "__main__":
    run_pipeline()