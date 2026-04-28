import os
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score
from dataset import get_dataloaders
from model import PointNetMinimal


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = 'data/processed'

    print(f"Mencari data di: {data_dir}")
    train_loader, val_loader = get_dataloaders(data_dir, batch_size=32)
    print("Data ditemukan! Memulai training...")

    model = PointNetMinimal(num_classes=3).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.NLLLoss()

    num_epochs = 20
    best_val_f1 = 0.0

    os.makedirs('checkpoints', exist_ok=True)

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        correct_train = 0
        total_train = 0
        all_train_preds = []
        all_train_labels = []

        for points, labels in train_loader:
            points, labels = points.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(points)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

            all_train_preds.extend(predicted.cpu().numpy())
            all_train_labels.extend(labels.cpu().numpy())

        train_acc = 100 * correct_train / total_train
        train_f1 = f1_score(all_train_labels, all_train_preds, average='macro')

        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0
        all_val_preds = []
        all_val_labels = []

        with torch.no_grad():
            for points, labels in val_loader:
                points, labels = points.to(device), labels.to(device)

                outputs = model(points)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()

                all_val_preds.extend(predicted.cpu().numpy())
                all_val_labels.extend(labels.cpu().numpy())

        val_acc = 100 * correct_val / total_val
        val_f1 = f1_score(all_val_labels, all_val_preds, average='macro')

        print(
            f"Epoch {epoch + 1}/{num_epochs} | Train Loss: {train_loss / len(train_loader):.4f} | Train Acc: {train_acc:.2f}% | Train F1: {train_f1:.4f} || Val Loss: {val_loss / len(val_loader):.4f} | Val Acc: {val_acc:.2f}% | Val F1: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), 'checkpoints/best_pointnet.pth')


if __name__ == '__main__':
    train()