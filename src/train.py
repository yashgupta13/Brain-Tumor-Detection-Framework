"""
train.py — Loss functions and training loops.

Corresponds to sections [9], [10] and [11] of the original notebook:
  * Dice loss + segmentation training loop
  * Predict area + severity sanity helper
  * Class-weighted severity classifier training w/ LR scheduling + early stop
"""
import torch
import torch.nn as nn
from collections import Counter

from config import (
    DEVICE,
    CLS_EPOCHS,
    CLS_LR,
    CLS_WEIGHT_DECAY,
    EARLY_STOPPING_PATIENCE,
    LR_FACTOR,
    LR_PATIENCE,
    SEVERITY_NAMES,
    CLASSIFIER_WEIGHTS,
    UNET_WEIGHTS,
    artifact_path,
)
from models import SeverityCNN, UNet


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------
def dice_loss(pred_logits, target, eps=1e-6):
    pred = torch.sigmoid(pred_logits)
    pred_flat = pred.view(pred.size(0), -1)
    target_flat = target.view(target.size(0), -1)
    intersection = (pred_flat * target_flat).sum(1)
    union = pred_flat.sum(1) + target_flat.sum(1)
    dice = (2 * intersection + eps) / (union + eps)
    return 1 - dice.mean()


def train_segmentation_model(train_loader, val_loader, train_ds, val_ds,
                             epochs=10, lr=1e-3, device=DEVICE, save_path=None):
    model = UNet(in_ch=1, out_ch=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for imgs, masks, _ in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = bce(logits, masks) + dice_loss(logits, masks)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * imgs.size(0)
        avg_loss = total_loss / len(train_ds)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for imgs, masks, _ in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                logits = model(imgs)
                loss = bce(logits, masks) + dice_loss(logits, masks)
                val_loss += loss.item() * imgs.size(0)
        avg_val_loss = val_loss / len(val_ds)

        print(f"Epoch {epoch+1}/{epochs} - train_loss: {avg_loss:.4f} - val_loss: {avg_val_loss:.4f}")

    if save_path:
        torch.save(model.state_dict(), save_path)
    return model


def predict_area_and_severity(model, img_tensor, cutoffs, device=DEVICE,
                              severity_names=SEVERITY_NAMES):
    """Sanity helper: segmentation -> predicted area % + binned severity."""
    from split import area_to_severity

    model.eval()
    with torch.no_grad():
        logits = model(img_tensor.unsqueeze(0).to(device))
        pred_mask = (torch.sigmoid(logits) > 0.5).float().cpu().numpy()[0, 0]
    area_pct = float(pred_mask.sum()) / pred_mask.size * 100.0
    severity_idx = area_to_severity(area_pct, cutoffs)
    return area_pct, severity_names[severity_idx]


# ---------------------------------------------------------------------------
# Severity classifier
# ---------------------------------------------------------------------------
def compute_class_weights(train_records, num_classes, device=DEVICE):
    """Inverse-frequency class weights computed from the training set ONLY."""
    train_labels = [r["severity"] for r in train_records]
    class_counts = Counter(train_labels)
    total = len(train_labels)
    weights = torch.tensor(
        [total / (num_classes * class_counts.get(i, 1)) for i in range(num_classes)],
        dtype=torch.float32,
    ).to(device)

    print("Class counts (train):", dict(sorted(class_counts.items())))
    print("Class weights:", weights.cpu().numpy())
    return weights


def train_classifier_v2(train_loader, val_loader, class_weights, num_classes=5,
                        epochs=CLS_EPOCHS, lr=CLS_LR, patience=EARLY_STOPPING_PATIENCE,
                        device=DEVICE, save_path=None):
    model = SeverityCNN(num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=CLS_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=LR_FACTOR, patience=LR_PATIENCE
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    best_val_acc = 0.0
    best_state = None
    epochs_no_improve = 0

    for epoch in range(epochs):
        model.train()
        correct, total_n, total_loss = 0, 0, 0.0
        for imgs, _, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * imgs.size(0)
            preds = logits.argmax(1)
            correct += (preds == labels).sum().item()
            total_n += labels.size(0)
        train_acc = correct / total_n

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for imgs, _, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs).argmax(1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
        val_acc = val_correct / val_total
        scheduler.step(val_acc)

        print(f"Epoch {epoch+1}/{epochs} - loss: {total_loss/total_n:.4f} "
              f"- train_acc: {train_acc:.3f} - val_acc: {val_acc:.3f} "
              f"- lr: {optimizer.param_groups[0]['lr']:.2e}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict()
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
                break

    model.load_state_dict(best_state)
    print(f"Best validation accuracy: {best_val_acc:.4f}")

    if save_path:
        torch.save(model.state_dict(), save_path)
    return model


# ---------------------------------------------------------------------------
# Convenience entry points
# ---------------------------------------------------------------------------
def train_pipeline(train_loader, val_loader, train_ds, val_ds, train_records, cutoffs):
    """Run both training stages and persist weights to the artifacts dir."""
    print("\n=== TRAINING SEGMENTATION (U-Net) ===")
    seg_model = train_segmentation_model(
        train_loader, val_loader, train_ds, val_ds,
        epochs=10, lr=1e-3, save_path=artifact_path(UNET_WEIGHTS),
    )

    print("\n=== TRAINING SEVERITY CLASSIFIER ===")
    class_weights = compute_class_weights(train_records, num_classes=5)
    severity_model = train_classifier_v2(
        train_loader, val_loader, class_weights, num_classes=5,
        save_path=artifact_path(CLASSIFIER_WEIGHTS),
    )

    # Sanity check on a few validation samples
    print("\n=== SANITY CHECK (3 validation samples) ===")
    for i in range(3):
        img, _, label = val_ds[i]
        area_pct, sev_name = predict_area_and_severity(seg_model, img, cutoffs)
        print(f"Sample {i}: predicted tumor area = {area_pct:.2f}% -> {sev_name} "
              f"(ground-truth severity: {SEVERITY_NAMES[label.item()]})")

    return seg_model, severity_model