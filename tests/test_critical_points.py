# tests/test_critical_points.py
import numpy as np
import torch
import torch.nn.functional as F
from src.models.pointnet import PointNetMinimal
from src.deployment.inference import predict_and_extract_critical_points

def test_critical_indices_equal_layer3_argmax_set():
    torch.manual_seed(0)
    model = PointNetMinimal(num_classes=3).eval()
    pts = np.random.RandomState(0).randn(40, 3).astype(np.float32)
    _, _, _, crit, _ = predict_and_extract_critical_points(model, pts)
    x = torch.from_numpy(pts.T).unsqueeze(0)
    with torch.no_grad():
        f1 = F.relu(model.bn1(model.conv1(x)))
        f2 = F.relu(model.bn2(model.conv2(f1)))
        f3 = F.relu(model.bn3(model.conv3(f2)))
    expected = sorted(set(torch.argmax(f3, dim=2).squeeze(0).tolist()))
    assert crit == expected
