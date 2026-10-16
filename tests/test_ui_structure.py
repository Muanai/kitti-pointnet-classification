from pathlib import Path

def test_html_contains_critical_elements():
    html_path = Path("src/ui/index.html")
    assert html_path.exists(), "src/ui/index.html must exist"
    content = html_path.read_text(encoding="utf-8")
    
    critical_ids = [
        'id="canvas-baseline"',
        'id="canvas-active"',
        'id="btn-camera-sync"',
        'id="slider-data-sparsity"',
        'id="group-model-sparsity"',
        'id="toggle-critical-points"',
        'id="probability-bars"',
        'id="psi-status-badge"',
        'id="btn-upload-file"',
        'id="model-unavailable-badge"',
        'id="decision-status-badge"',
    ]
    for cid in critical_ids:
        assert cid in content, f"Missing element with {cid} in index.html"

    # Seed selector and eval-mode toggle must be removed
    assert "seed-select" not in content, "seed-select must be removed from index.html"
    assert "group-eval-mode" not in content, "group-eval-mode must be removed from index.html"

def test_css_exists_and_contains_design_tokens():
    css_path = Path("src/ui/style.css")
    assert css_path.exists(), "src/ui/style.css must exist"
    content = css_path.read_text(encoding="utf-8")
    
    assert "--bg-primary" in content
    assert "--accent-cyan" in content
    assert "--accent-gold" in content

def test_threejs_is_vendored_locally():
    ui = Path("src/ui")
    html = (ui / "index.html").read_text(encoding="utf-8")
    assert (ui / "lib" / "three.module.min.js").exists()
    assert (ui / "lib" / "OrbitControls.js").exists()
    assert "unpkg.com" not in html and "cdn" not in html.lower()

def test_camera_view_presets_toolbar_present():
    html_path = Path("src/ui/index.html")
    content = html_path.read_text(encoding="utf-8")
    for cid in [
        'id="camera-presets-toolbar"',
        'id="btn-view-iso"',
        'id="btn-view-bev"',
        'id="btn-view-side"',
        'id="btn-view-front"',
        'id="btn-view-reset"',
    ]:
        assert cid in content, f"Missing {cid} in index.html"

def test_app_js_coordinate_orientation_and_camera_views():
    js_path = Path("src/ui/app.js")
    content = js_path.read_text(encoding="utf-8")
    # Must have camera view preset function
    assert "setCameraView" in content
    # Coordinate orientation: Y must be vertical (-y in camera frame), Z must be longitudinal (z)
    # The previous bug mapped Z to Y ('positions[i * 3 + 1] = z')
    assert "positions[i * 3 + 1] = z" not in content
    assert "positions[i * 3 + 1] = -y" in content or "positions[i * 3 + 1] = -y" in content.replace(" ", "")
    assert "positions[i * 3 + 2] = z" in content or "positions[i * 3 + 2] = z" in content.replace(" ", "")

