import json
import pytest
from pathlib import Path
from scripts.run_demo import parse_args, check_manifest_status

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

def test_check_manifest_status_missing(tmp_path: Path):
    avail, total, exists = check_manifest_status(tmp_path)
    assert avail == 0
    assert total == 16
    assert exists is False

def test_check_manifest_status_with_cells(tmp_path: Path):
    (tmp_path / "model1.pt").write_text("dummy")
    (tmp_path / "model2.pt").write_text("dummy")
    manifest = {
        "cells": {
            "d0_m0": {"file": "model1.pt"},
            "d1_m0": {"file": "model2.pt"},
            "d2_m0": {"file": "missing.pt"},
            "d3_m3": None
        }
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    avail, total, exists = check_manifest_status(tmp_path)
    assert avail == 2
    assert total == 16
    assert exists is True
