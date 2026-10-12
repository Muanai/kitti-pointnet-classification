from typing import Optional, Any

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
    _MODULE_BASE = nn.Module
except ImportError:
    _HAS_TORCH = False
    _MODULE_BASE = object


class PointNetMinimal(_MODULE_BASE):
    """
    Minimal PointNet architecture for 3D object classification.
    Excludes T-Net spatial transformer networks to isolate the fundamental
    interaction between point-wise MLP capacity and point cloud density.
    """

    def __init__(self, num_classes: int = 3, dropout_rate: float = 0.3):
        if not _HAS_TORCH:
            super().__init__()
            self.num_classes = num_classes
            return

        super().__init__()
        self.num_classes = num_classes

        # Shared Point-wise MLP (1D Convolutions with kernel size 1)
        self.conv1 = nn.Conv1d(3, 64, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=1, bias=False)
        self.conv3 = nn.Conv1d(128, 1024, kernel_size=1, bias=False)

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)

        # Classification Head (Fully Connected Layers)
        self.fc1 = nn.Linear(1024, 512, bias=True)
        self.fc2 = nn.Linear(512, 256, bias=True)
        self.fc3 = nn.Linear(256, num_classes, bias=True)

        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

        self.dropout = nn.Dropout(p=dropout_rate)

        # Initialize weights with Xavier Uniform
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x, mask: Optional[Any] = None):
        """
        Forward pass.
        Args:
            x: Input tensor of shape (B, 3, N) where N is variable point count.
            mask: Optional boolean tensor of shape (B, N) where True is a physical
                  point and False is zero padding.
        Returns:
            Log-probabilities of shape (B, num_classes).
        """
        if not _HAS_TORCH:
            raise ImportError("PyTorch is required for PointNet forward pass.")

        B, C, N = x.shape

        # 1. Point-wise feature extraction
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))  # Shape: (B, 1024, N)

        # 2. Symmetric Global Max Pooling with boolean masking
        if mask is not None:
            x = x.masked_fill(~mask.unsqueeze(1), -1e9)

        x = torch.max(x, dim=2, keepdim=False)[0]  # Shape: (B, 1024)

        # 3. Classification MLP
        x = F.relu(self.bn4(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.dropout(x)
        logits = self.fc3(x)  # Shape: (B, num_classes)

        return F.log_softmax(logits, dim=1)
