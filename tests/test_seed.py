import numpy as np
import random
from pointnet_thesis.utils.seed import set_seed


def test_set_seed_python_random_determinism():
    set_seed(42)
    val1 = [random.random() for _ in range(10)]
    set_seed(42)
    val2 = [random.random() for _ in range(10)]
    assert val1 == val2


def test_set_seed_numpy_determinism():
    set_seed(1337)
    a = np.random.rand(10, 10)
    set_seed(1337)
    b = np.random.rand(10, 10)
    assert np.array_equal(a, b)


def test_set_seed_torch_determinism_if_available():
    try:
        import torch
        set_seed(42)
        a = torch.randn(10, 10)
        set_seed(42)
        b = torch.randn(10, 10)
        assert torch.equal(a, b)
    except ImportError:
        # Expected on environments without torch installed locally
        pass
