import pytest
from scripts.run_demo import parse_args

def test_launcher_default_args():
    args = parse_args([])
    assert args.port == 8000
    assert args.host == "127.0.0.1"
    assert args.no_browser is False

def test_launcher_custom_args():
    args = parse_args(["--port", "8080", "--host", "0.0.0.0", "--no-browser"])
    assert args.port == 8080
    assert args.host == "0.0.0.0"
    assert args.no_browser is True
