import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from dataset import get_dataloaders
from model import PointNetMinimal


def evaluate():
    data_dir = 'data/processed'
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, val_loader = get_dataloaders(data_dir, batch_size=32)

    model = PointNetMinimal(num_classes=3).to(device)
    model.load_state_dict(torch.load('checkpoints/best_pointnet.pth', map_location=device, weights_only=True))
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for points, labels in val_loader:
            points, labels = points.to(device), labels.to(device)
            outputs = model(points)
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    cm_raw = confusion_matrix(all_labels, all_preds)
    cm_row_norm = cm_raw.astype('float') / cm_raw.sum(axis=1)[:, np.newaxis]

    cm_err_row = cm_raw.astype('float')
    np.fill_diagonal(cm_err_row, 0)
    row_sums = cm_err_row.sum(axis=1)[:, np.newaxis]
    cm_err_row = np.divide(cm_err_row, row_sums, out=np.zeros_like(cm_err_row), where=row_sums != 0)

    cm_err_col = cm_raw.astype('float')
    np.fill_diagonal(cm_err_col, 0)
    col_sums = cm_err_col.sum(axis=0)
    cm_err_col = np.divide(cm_err_col, col_sums, out=np.zeros_like(cm_err_col), where=col_sums != 0)

    classes = ['Car', 'Pedestrian', 'Cyclist']

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    sns.set_theme(style="white")

    sns.heatmap(cm_raw, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0], xticklabels=classes, yticklabels=classes)
    axes[0, 0].set_title('1. CM Biasa (Raw Counts)', fontsize=14, pad=15)
    axes[0, 0].set_ylabel('Label Asli', fontsize=12)
    axes[0, 0].set_xlabel('Label Prediksi', fontsize=12)

    sns.heatmap(cm_row_norm, annot=True, fmt='.2%', cmap='Greens', ax=axes[0, 1], xticklabels=classes,
                yticklabels=classes)
    axes[0, 1].set_title('2. CM Ternormalisasi per Baris (Recall)', fontsize=14, pad=15)
    axes[0, 1].set_ylabel('Label Asli', fontsize=12)
    axes[0, 1].set_xlabel('Label Prediksi', fontsize=12)

    sns.heatmap(cm_err_row, annot=True, fmt='.2%', cmap='Reds', ax=axes[1, 0], xticklabels=classes, yticklabels=classes)
    axes[1, 0].set_title('3. Error Ternormalisasi per Baris', fontsize=14, pad=15)
    axes[1, 0].set_ylabel('Label Asli', fontsize=12)
    axes[1, 0].set_xlabel('Label Prediksi', fontsize=12)

    sns.heatmap(cm_err_col, annot=True, fmt='.2%', cmap='Oranges', ax=axes[1, 1], xticklabels=classes,
                yticklabels=classes)
    axes[1, 1].set_title('4. Error Ternormalisasi per Kolom', fontsize=14, pad=15)
    axes[1, 1].set_ylabel('Label Asli', fontsize=12)
    axes[1, 1].set_xlabel('Label Prediksi', fontsize=12)

    plt.tight_layout(pad=3.0)
    plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
    print("Visualisasi berhasil disimpan sebagai 'confusion_matrices.png'")


if __name__ == '__main__':
    evaluate()