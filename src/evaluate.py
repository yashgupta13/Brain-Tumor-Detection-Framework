"""
evaluate.py — Model evaluation: segmentation + classification metrics.

Corresponds to sections [12], [13], [14], [15], [16] and [17] of the notebook.

Why these metrics matter for a brain-tumor model:
  * Accuracy alone is misleading with imbalanced severity classes — a model can
    score high by always predicting the majority class and still miss every
    "Very Serious" case.
  * Dice / IoU            : how well predicted tumor region overlaps the true region
  * Sensitivity (Recall)  : of actual tumor pixels/cases, how many did we catch?
                            (missing tumor = false negative = the costly clinical error)
  * Specificity           : of actual healthy pixels/cases, how many correctly cleared?
  * Precision             : of predicted positives, how many are correct?
  * F1 (macro)            : balances precision & recall across all classes equally
  * ROC-AUC               : threshold-independent separability per class
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless-safe; comment out to see plots interactively
import matplotlib.pyplot as plt
import seaborn as sns
import torch

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from config import SEVERITY_NAMES, artifact_path


# ---------------------------------------------------------------------------
# Segmentation metrics
# ---------------------------------------------------------------------------
def compute_segmentation_metrics(model, loader, device, threshold=0.5, eps=1e-7):
    model.eval()
    dices, ious, sens, specs, pix_accs = [], [], [], [], []

    with torch.no_grad():
        for imgs, masks, _ in loader:
            imgs, masks = imgs.to(device), masks.to(device)
            logits = model(imgs)
            preds = (torch.sigmoid(logits) > threshold).float()

            for p, m in zip(preds, masks):
                p_flat = p.view(-1)
                m_flat = m.view(-1)

                tp = (p_flat * m_flat).sum().item()
                fp = (p_flat * (1 - m_flat)).sum().item()
                fn = ((1 - p_flat) * m_flat).sum().item()
                tn = ((1 - p_flat) * (1 - m_flat)).sum().item()

                dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
                iou = (tp + eps) / (tp + fp + fn + eps)
                sensitivity = (tp + eps) / (tp + fn + eps)
                specificity = (tn + eps) / (tn + fp + eps)
                pixel_acc = (tp + tn) / (tp + tn + fp + fn)

                dices.append(dice); ious.append(iou)
                sens.append(sensitivity); specs.append(specificity)
                pix_accs.append(pixel_acc)

    return {
        "Dice Coefficient": np.mean(dices),
        "IoU (Jaccard)": np.mean(ious),
        "Sensitivity (Recall)": np.mean(sens),
        "Specificity": np.mean(specs),
        "Pixel Accuracy": np.mean(pix_accs),
    }


# ---------------------------------------------------------------------------
# Classification helpers
# ---------------------------------------------------------------------------
def get_predictions(model, loader, device):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for imgs, _, labels in loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
            all_probs.extend(probs)
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def evaluate_classifier(y_true, y_pred, y_probs, severity_names=SEVERITY_NAMES):
    acc = accuracy_score(y_true, y_pred)
    precision_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    report = classification_report(y_true, y_pred, target_names=severity_names,
                                   zero_division=0)

    print("===== SEVERITY CLASSIFICATION METRICS (validation set) =====")
    print(f"Accuracy:          {acc:.4f}")
    print(f"Precision (macro): {precision_macro:.4f}")
    print(f"Recall (macro):    {recall_macro:.4f}")
    print(f"F1-score (macro):  {f1_macro:.4f}")
    print("\nPer-class report:\n" + report)

    present_classes = np.unique(y_true)
    auc_ovr = None
    try:
        auc_ovr = roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro",
                                labels=present_classes)
        print(f"ROC-AUC (macro, one-vs-rest): {auc_ovr:.4f}")
    except ValueError as e:
        print("ROC-AUC skipped (needs all classes represented in validation set):", e)

    return acc, precision_macro, recall_macro, f1_macro, report, auc_ovr


# ---------------------------------------------------------------------------
# Plots + summary
# ---------------------------------------------------------------------------
def plot_confusion_matrix(y_true, y_pred, save_path=None,
                          severity_names=SEVERITY_NAMES):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(severity_names))))
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=severity_names, yticklabels=severity_names)
    plt.xlabel("Predicted Severity"); plt.ylabel("True Severity")
    plt.title("Confusion Matrix — Severity Classification")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        print("Saved", save_path)
    plt.show()


def plot_roc_curves(y_true, y_probs, present_classes=None, save_path=None,
                    severity_names=SEVERITY_NAMES):
    if present_classes is None:
        present_classes = np.unique(y_true)
    plt.figure(figsize=(7, 6))
    y_true_binarized = np.eye(len(severity_names))[y_true]
    for i, name in enumerate(severity_names):
        if i not in present_classes:
            continue
        fpr, tpr, _ = roc_curve(y_true_binarized[:, i], y_probs[:, i])
        auc_i = roc_auc_score(y_true_binarized[:, i], y_probs[:, i])
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc_i:.3f})")

    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — Severity Classes (One-vs-Rest)")
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        print("Saved", save_path)
    plt.show()


def save_metrics_summary(seg_metrics, acc, precision_macro, recall_macro, f1_macro,
                         report, save_path=None):
    save_path = save_path or artifact_path("metrics_summary.txt")
    with open(save_path, "w") as f:
        f.write("SEGMENTATION METRICS\n")
        for k, v in seg_metrics.items():
            f.write(f"{k}: {v:.4f}\n")
        f.write("\nSEVERITY CLASSIFICATION METRICS\n")
        f.write(f"Accuracy: {acc:.4f}\n")
        f.write(f"Precision (macro): {precision_macro:.4f}\n")
        f.write(f"Recall (macro): {recall_macro:.4f}\n")
        f.write(f"F1-score (macro): {f1_macro:.4f}\n")
        f.write("\n" + report)
    print("Saved", save_path)
    return save_path