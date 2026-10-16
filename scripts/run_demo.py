#!/usr/bin/env python
"""
Standalone launcher for PointNet KITTI Double Sparsity 3D Studio.

Usage:
    py scripts/run_demo.py [--port 8000] [--host 127.0.0.1] [--no-browser]
"""

import sys
import argparse
import threading
import time
import webbrowser
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Self-healing: Auto-switch to project's .venv interpreter if running outside it
venv_python = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
if venv_python.exists() and Path(sys.executable).resolve() != venv_python.resolve():
    import subprocess
    cmd = [str(venv_python)] + sys.argv
    sys.exit(subprocess.call(cmd))


def parse_args(args=None):
    parser = argparse.ArgumentParser(
        description="Launch PointNet KITTI Double Sparsity 3D Evaluation Studio"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind server (default: 8000)"
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host address to bind server (default: 127.0.0.1)"
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the web browser on launch"
    )
    return parser.parse_args(args)


def open_browser_delayed(url: str, delay: float = 1.2):
    def _open():
        time.sleep(delay)
        print(f"\nOpening browser to: {url}\n")
        webbrowser.open(url)
    
    t = threading.Thread(target=_open, daemon=True)
    t.start()


def check_manifest_status(checkpoints_dir: Path = None):
    """
    Check the status of model checkpoints defined in manifest.json.
    Returns (available_count, total_cells, manifest_exists).
    """
    if checkpoints_dir is None:
        checkpoints_dir = PROJECT_ROOT / "checkpoints"
    manifest_file = checkpoints_dir / "manifest.json"
    if not manifest_file.exists():
        return 0, 16, False
    try:
        import json
        data = json.loads(manifest_file.read_text(encoding="utf-8"))
        cells = data.get("cells", {})
        available = sum(
            1 for c, meta in cells.items()
            if meta is not None and (checkpoints_dir / meta.get("file", "")).exists()
        )
        return available, 16, True
    except Exception:
        return 0, 16, False


def main():
    args = parse_args()
    
    # Check uvicorn availability
    try:
        import uvicorn
    except ImportError:
        print("Error: 'uvicorn' is required to run the studio server.")
        print("Please install it: pip install uvicorn")
        sys.exit(1)
        
    url = f"http://{args.host}:{args.port}"
    avail, total, manifest_exists = check_manifest_status()
    print("=" * 65)
    print("  PointNet KITTI Double Sparsity 3D Evaluation Studio")
    print(f"  Local URL: {url}")
    print(f"  Model Cells Available: {avail}/{total}")
    if avail == 0:
        print("  [WARNING] No trained model checkpoints found in checkpoints/manifest.json.")
        print("  Run 'python scripts/build_manifest.py' once training finishes to populate models.")
        print("  The studio will display 'Unavailable (training in progress)' badges.")
    print("  Press Ctrl+C to terminate.")
    print("=" * 65)
    
    if not args.no_browser:
        open_browser_delayed(url)
        
    uvicorn.run(
        "src.deployment.api:app",
        host=args.host,
        port=args.port,
        reload=False,
        log_level="info"
    )


if __name__ == "__main__":
    main()
