import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// State management
const state = {
  sampleId: '',
  dataSparsityRatio: 0.5,
  dLevel: 1,
  modelSparsityLevel: 'm0',
  baselineClassName: 'Car',
  cameraSync: true,
  highlightCriticalPoints: true,
  showBoundingBox: true,
  showGrid: true,
  currentBaselinePoints: [],
  currentActivePoints: [],
  currentCriticalIndices: [],
  cellStatuses: {},
  isSyncing: false
};

const SPARSITY_RATIOS = [1.0, 0.5, 0.25, 0.125];
const SPARSITY_LABELS = [
  '100% Retained (D0 - Dense)',
  '50% Retained (D1)',
  '25% Retained (D2)',
  '12.5% Retained (D3 - Severe)'
];

// Scene objects holder
const studio = {
  baseline: { scene: null, camera: null, renderer: null, controls: null, pointsObj: null, boxObj: null, grid: null },
  active: { scene: null, camera: null, renderer: null, controls: null, pointsObj: null, boxObj: null, grid: null }
};

function initScene(canvasId) {
  const canvas = document.getElementById(canvasId);
  const width = canvas.parentElement.clientWidth;
  const height = canvas.parentElement.clientHeight || 500;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x060910);

  const camera = new THREE.PerspectiveCamera(45, width / height, 0.05, 50);
  camera.position.set(0, 1.2, 2.6);

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(width, height);

  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.05;
  controls.target.set(0, 0, 0);

  // Subtle grid
  const grid = new THREE.GridHelper(3.0, 12, 0x00e5ff, 0x152238);
  grid.position.y = -0.6;
  scene.add(grid);

  // Subtle ambient & directional lights
  scene.add(new THREE.AmbientLight(0xffffff, 0.7));
  const dirLight = new THREE.DirectionalLight(0xffffff, 0.8);
  dirLight.position.set(2, 4, 3);
  scene.add(dirLight);

  return { scene, camera, renderer, controls, grid };
}

function setupCameraSync() {
  const syncCameras = (source, target) => {
    if (!state.cameraSync || state.isSyncing) return;
    state.isSyncing = true;
    target.camera.position.copy(source.camera.position);
    target.camera.quaternion.copy(source.camera.quaternion);
    target.controls.target.copy(source.controls.target);
    target.controls.update();
    state.isSyncing = false;
  };

  studio.baseline.controls.addEventListener('change', () => {
    syncCameras(studio.baseline, studio.active);
  });

  studio.active.controls.addEventListener('change', () => {
    syncCameras(studio.active, studio.baseline);
  });
}

function createPointGeometry(points, isBaseline = false, criticalIndices = []) {
  const geometry = new THREE.BufferGeometry();
  const n = points.length;
  if (n === 0) return geometry;

  const positions = new Float32Array(n * 3);
  const colors = new Float32Array(n * 3);
  const critSet = new Set(criticalIndices);

  for (let i = 0; i < n; i++) {
    const [x, y, z] = points[i];
    positions[i * 3] = x;
    positions[i * 3 + 1] = z; // Map Z-up LiDAR to Y-up Three.js
    positions[i * 3 + 2] = -y;

    if (isBaseline) {
      // Smooth cyan to blue gradient based on height
      const hNorm = Math.min(Math.max((z + 0.5) / 1.0, 0), 1);
      colors[i * 3] = 0.0;
      colors[i * 3 + 1] = 0.6 + hNorm * 0.4;
      colors[i * 3 + 2] = 1.0;
    } else {
      if (state.highlightCriticalPoints && critSet.has(i)) {
        // Vivid glowing amber/gold for PointNet critical points
        colors[i * 3] = 1.0;
        colors[i * 3 + 1] = 0.7;
        colors[i * 3 + 2] = 0.0;
      } else {
        // Standard particle cyan
        colors[i * 3] = 0.0;
        colors[i * 3 + 1] = 0.85;
        colors[i * 3 + 2] = 0.95;
      }
    }
  }

  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  return geometry;
}

function updateBoundingBox(pane, points) {
  if (pane.boxObj) {
    pane.scene.remove(pane.boxObj);
    pane.boxObj.geometry.dispose();
    pane.boxObj = null;
  }

  if (!state.showBoundingBox || points.length === 0) return;

  const box = new THREE.Box3();
  points.forEach(([x, y, z]) => {
    box.expandByPoint(new THREE.Vector3(x, z, -y));
  });

  const helper = new THREE.Box3Helper(box, 0x00e5ff);
  helper.material.opacity = 0.25;
  helper.material.transparent = true;
  pane.scene.add(helper);
  pane.boxObj = helper;
}

function renderPoints(pane, points, isBaseline = false, criticalIndices = []) {
  if (pane.pointsObj) {
    pane.scene.remove(pane.pointsObj);
    pane.pointsObj.geometry.dispose();
    pane.pointsObj.material.dispose();
    pane.pointsObj = null;
  }

  if (points.length === 0) {
    updateBoundingBox(pane, []);
    return;
  }

  const geometry = createPointGeometry(points, isBaseline, criticalIndices);
  const material = new THREE.PointsMaterial({
    size: isBaseline ? 0.045 : (state.highlightCriticalPoints ? 0.055 : 0.045),
    vertexColors: true,
    transparent: true,
    opacity: 0.9
  });

  const pointsMesh = new THREE.Points(geometry, material);
  pane.scene.add(pointsMesh);
  pane.pointsObj = pointsMesh;

  updateBoundingBox(pane, points);
}

function updateModelButtonStates() {
  const badge = document.getElementById('model-unavailable-badge');
  const dKey = `d${state.dLevel}`;

  document.querySelectorAll('#group-model-sparsity .radio-segmented-item').forEach(btn => {
    const mVal = btn.getAttribute('data-value');
    const cellKey = `${dKey}_${mVal}`;
    const cellInfo = state.cellStatuses[cellKey];
    const isAvail = cellInfo ? cellInfo.available : true;

    btn.classList.toggle('disabled', !isAvail);
  });

  const currentCellKey = `${dKey}_${state.modelSparsityLevel}`;
  const currentCellInfo = state.cellStatuses[currentCellKey];
  const isCurrentAvail = currentCellInfo ? currentCellInfo.available : true;

  if (badge) {
    badge.style.display = isCurrentAvail ? 'none' : 'inline-block';
  }
}

// REST API calls
async function fetchHealth() {
  try {
    const res = await fetch('/api/health');
    if (res.ok) {
      const data = await res.json();
      state.cellStatuses = data.cells || {};
      updateModelButtonStates();
    }
  } catch (err) {
    console.error('Failed to fetch health/manifest status:', err);
  }
}

async function fetchSamples() {
  try {
    const res = await fetch('/api/samples');
    if (!res.ok) return;
    const samples = await res.json();
    if (!samples || samples.length === 0) return;

    const selector = document.getElementById('preset-selector');
    selector.innerHTML = '';

    samples.forEach((s, idx) => {
      const btn = document.createElement('button');
      btn.className = 'preset-btn' + (idx === 0 ? ' active' : '');
      btn.setAttribute('data-id', s.id);
      
      const isBoundary = s.point_count < 30 ? ' (Boundary)' : '';
      btn.textContent = `${s.class_name} (${s.point_count} pts${isBoundary})`;
      btn.addEventListener('click', () => {
        document.querySelectorAll('.preset-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        state.sampleId = s.id;
        fetchPrediction();
      });
      selector.appendChild(btn);
    });

    state.sampleId = samples[0].id;
    fetchPrediction();
  } catch (err) {
    console.error('Failed to load preset samples:', err);
  }
}

async function fetchPrediction() {
  if (!state.sampleId) return;

  const cellKey = `d${state.dLevel}_${state.modelSparsityLevel}`;
  const cellInfo = state.cellStatuses[cellKey];
  const isAvailable = cellInfo ? cellInfo.available : true;

  updateModelButtonStates();

  try {
    // 1. Fetch Baseline sample details for Left Viewport
    const sampleRes = await fetch(`/api/samples/${state.sampleId}`);
    if (sampleRes.ok) {
      const sampleData = await sampleRes.json();
      state.currentBaselinePoints = sampleData.points;
      state.baselineClassName = sampleData.class_name;
      renderPoints(studio.baseline, sampleData.points, true);

      document.getElementById('baseline-stats').textContent = 
        `Points: ${sampleData.raw_points} (100%) | Baseline (D0, M0) | Class: ${sampleData.class_name}`;
    }

    if (!isAvailable) {
      document.getElementById('active-stats').textContent = 
        `Cell ${cellKey.toUpperCase()} Unavailable (Training in progress on cluster)`;
      renderPoints(studio.active, []);
      resetTelemetryUnavailable();
      return;
    }

    // 2. Fetch Active Treatment Prediction
    const payload = {
      sample_id: state.sampleId,
      data_sparsity: state.dataSparsityRatio,
      model_sparsity: state.modelSparsityLevel
    };

    const predRes = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });

    if (predRes.status === 409) {
      const err = await predRes.json();
      document.getElementById('active-stats').textContent = 
        `Cell ${cellKey.toUpperCase()} Unavailable`;
      renderPoints(studio.active, []);
      resetTelemetryUnavailable();
      return;
    }

    if (!predRes.ok) {
      console.error('Prediction failed:', await predRes.text());
      return;
    }

    const data = await predRes.json();
    state.currentActivePoints = data.subsampled_points;
    state.currentCriticalIndices = data.critical_point_indices;

    renderPoints(studio.active, data.subsampled_points, false, data.critical_point_indices);

    const pct = Math.round(state.dataSparsityRatio * 100);
    document.getElementById('active-stats').textContent = 
      `Points: ${data.point_counts.subsampled} / ${data.point_counts.raw} (${pct}%) | Model: ${data.model_cell.toUpperCase()}`;

    updateTelemetry(data);
  } catch (err) {
    console.error('Network error during prediction:', err);
  }
}

function resetTelemetryUnavailable() {
  ['car', 'pedestrian', 'cyclist'].forEach(cls => {
    const valEl = document.getElementById(`val-prob-${cls}`);
    const barEl = document.getElementById(`bar-prob-${cls}`);
    const cardEl = document.getElementById(`card-prob-${cls}`);
    if (valEl) valEl.textContent = '--%';
    if (barEl) barEl.style.width = '0%';
    if (cardEl) cardEl.classList.remove('winner');
  });

  const decisionBadge = document.getElementById('decision-status-badge');
  if (decisionBadge) {
    decisionBadge.textContent = 'UNAVAILABLE';
    decisionBadge.className = 'meta-val status-flipped';
  }

  const latencyEl = document.getElementById('val-latency');
  if (latencyEl) latencyEl.textContent = '-- ms';

  const critEl = document.getElementById('val-critical-count');
  if (critEl) critEl.textContent = '-- pts';
}

function updateTelemetry(data) {
  const probs = data.probabilities;
  const classes = ['Car', 'Pedestrian', 'Cyclist'];

  classes.forEach(c => {
    const lower = c.toLowerCase();
    const val = probs[c] || 0.0;
    const pct = (val * 100).toFixed(1);

    const valEl = document.getElementById(`val-prob-${lower}`);
    const barEl = document.getElementById(`bar-prob-${lower}`);
    const cardEl = document.getElementById(`card-prob-${lower}`);

    if (valEl) valEl.textContent = `${pct}%`;
    if (barEl) barEl.style.width = `${pct}%`;

    if (cardEl) {
      if (c === data.predicted_class) {
        cardEl.classList.add('winner');
      } else {
        cardEl.classList.remove('winner');
      }
    }
  });

  const latencyEl = document.getElementById('val-latency');
  if (latencyEl) latencyEl.textContent = `${data.latency_ms} ms`;

  const critEl = document.getElementById('val-critical-count');
  if (critEl) critEl.textContent = `${data.point_counts.critical} / ${data.point_counts.subsampled} pts`;

  // Decision Status Badge: PRESERVED vs VRU MISCLASSIFIED
  const decisionBadge = document.getElementById('decision-status-badge');
  if (decisionBadge) {
    const origClass = state.baselineClassName || 'Unknown';
    const predClass = data.predicted_class;
    if (origClass === predClass || origClass.startsWith('Unknown')) {
      decisionBadge.textContent = `PRESERVED (${predClass})`;
      decisionBadge.className = 'meta-val status-preserved';
    } else {
      decisionBadge.textContent = `VRU MISCLASSIFIED (${origClass} -> ${predClass})`;
      decisionBadge.className = 'meta-val status-flipped';
    }
  }

  // Drift PSI status badge
  const psiBadge = document.getElementById('psi-status-badge');
  if (psiBadge && data.drift) {
    const status = data.drift.status;
    psiBadge.textContent = `${status} (${data.drift.psi_score})`;
    psiBadge.className = `meta-val ${status.toLowerCase()}`;
  }
}

function bindUiEvents() {
  // Data Sparsity Slider
  const slider = document.getElementById('slider-data-sparsity');
  const sliderLabel = document.getElementById('label-data-sparsity');
  slider.addEventListener('input', (e) => {
    const idx = parseInt(e.target.value, 10);
    state.dLevel = idx;
    state.dataSparsityRatio = SPARSITY_RATIOS[idx];
    sliderLabel.textContent = SPARSITY_LABELS[idx];
    updateModelButtonStates();
    fetchPrediction();
  });

  // Model Sparsity Segmented Radio Group
  document.querySelectorAll('#group-model-sparsity .radio-segmented-item').forEach(item => {
    item.addEventListener('click', (e) => {
      document.querySelectorAll('#group-model-sparsity .radio-segmented-item').forEach(i => i.classList.remove('active'));
      e.target.classList.add('active');
      state.modelSparsityLevel = e.target.getAttribute('data-value');
      document.getElementById('label-model-sparsity').textContent = e.target.textContent;
      fetchPrediction();
    });
  });

  // Camera Sync Toggle Button
  const btnSync = document.getElementById('btn-camera-sync');
  btnSync.addEventListener('click', () => {
    state.cameraSync = !state.cameraSync;
    btnSync.classList.toggle('active', state.cameraSync);
    btnSync.querySelector('.label').textContent = 
      `Camera Sync: ${state.cameraSync ? 'ON' : 'OFF'}`;
  });

  // Visual Overlays Toggles
  document.getElementById('toggle-critical-points').addEventListener('change', (e) => {
    state.highlightCriticalPoints = e.target.checked;
    renderPoints(studio.active, state.currentActivePoints, false, state.currentCriticalIndices);
  });

  document.getElementById('toggle-bounding-box').addEventListener('change', (e) => {
    state.showBoundingBox = e.target.checked;
    updateBoundingBox(studio.baseline, state.currentBaselinePoints);
    updateBoundingBox(studio.active, state.currentActivePoints);
  });

  document.getElementById('toggle-ground-grid').addEventListener('change', (e) => {
    state.showGrid = e.target.checked;
    studio.baseline.grid.visible = state.showGrid;
    studio.active.grid.visible = state.showGrid;
  });

  // Custom File Upload
  const btnUpload = document.getElementById('btn-upload-file');
  const fileInput = document.getElementById('file-upload-input');
  btnUpload.addEventListener('click', () => fileInput.click());

  fileInput.addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await fetch('/api/upload', {
        method: 'POST',
        body: formData
      });

      if (!res.ok) {
        const err = await res.json();
        alert(`Upload error: ${err.detail?.message || 'Failed to upload'}`);
        return;
      }

      const detail = await res.json();
      state.sampleId = detail.id;

      // Add temporary pill
      const selector = document.getElementById('preset-selector');
      document.querySelectorAll('.preset-btn').forEach(b => b.classList.remove('active'));
      const newBtn = document.createElement('button');
      newBtn.className = 'preset-btn active';
      newBtn.setAttribute('data-id', detail.id);
      newBtn.textContent = `Upload (${detail.raw_points} pts)`;
      selector.appendChild(newBtn);

      fetchPrediction();
    } catch (err) {
      console.error('File upload failed:', err);
    }
  });

  // Responsive Window Resize
  window.addEventListener('resize', () => {
    [studio.baseline, studio.active].forEach(pane => {
      const parent = pane.renderer.domElement.parentElement;
      const w = parent.clientWidth;
      const h = parent.clientHeight;
      pane.camera.aspect = w / h;
      pane.camera.updateProjectionMatrix();
      pane.renderer.setSize(w, h);
    });
  });
}

function animate() {
  requestAnimationFrame(animate);
  studio.baseline.controls.update();
  studio.active.controls.update();
  studio.baseline.renderer.render(studio.baseline.scene, studio.baseline.camera);
  studio.active.renderer.render(studio.active.scene, studio.active.camera);
}

// Application entrypoint
async function main() {
  studio.baseline = initScene('canvas-baseline');
  studio.active = initScene('canvas-active');

  setupCameraSync();
  bindUiEvents();
  animate();

  await fetchHealth();
  await fetchSamples();
}

window.addEventListener('DOMContentLoaded', main);
