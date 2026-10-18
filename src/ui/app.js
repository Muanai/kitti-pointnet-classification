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
  isSyncing: false,
  isModalOpen: false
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
  scene.background = new THREE.Color(0x171717);

  const camera = new THREE.PerspectiveCamera(45, width / height, 0.05, 50);
  camera.position.set(2.8, 1.8, 3.2);

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(width, height);

  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.05;
  controls.rotateSpeed = 0.75;
  controls.minDistance = 0.5;
  controls.maxDistance = 15.0;
  controls.target.set(0, 0, 0);

  // Subtle clean ground grid (Ollama technical hairline)
  const grid = new THREE.GridHelper(4.0, 16, 0x383838, 0x242424);
  grid.position.y = -0.6;
  scene.add(grid);

  // Subtle ambient & directional lights
  scene.add(new THREE.AmbientLight(0xffffff, 0.7));
  const dirLight = new THREE.DirectionalLight(0xffffff, 0.8);
  dirLight.position.set(2, 4, 3);
  scene.add(dirLight);

  return { scene, camera, renderer, controls, grid };
}

function computeObjectCentroid(points) {
  if (!points || points.length === 0) return new THREE.Vector3(0, 0, 0);
  const box = new THREE.Box3();
  points.forEach(([x, y, z]) => {
    box.expandByPoint(new THREE.Vector3(x, -y, z));
  });
  const center = new THREE.Vector3();
  box.getCenter(center);
  return center;
}

function setCameraView(viewName) {
  const center = computeObjectCentroid(state.currentBaselinePoints);
  const dist = 4.2;

  [studio.baseline, studio.active].forEach(pane => {
    if (!pane || !pane.camera || !pane.controls) return;
    pane.controls.target.copy(center);

    switch (viewName) {
      case 'bev': // Bird's Eye View (Top-Down)
        pane.camera.position.set(center.x, center.y + dist, center.z + 0.001);
        break;
      case 'side': // Side Profile (Looking from positive X)
        pane.camera.position.set(center.x + dist, center.y + 0.3, center.z);
        break;
      case 'front': // Front Silhouette (Looking from positive Z)
        pane.camera.position.set(center.x, center.y + 0.3, center.z + dist);
        break;
      case 'iso': // Isometric 3D (Default 45 deg)
      case 'reset':
      default:
        pane.camera.position.set(center.x + 2.8, center.y + 1.8, center.z + 3.2);
        break;
    }

    pane.controls.update();
  });

  // Update active button state in toolbar
  document.querySelectorAll('#camera-presets-toolbar .btn-camera-view').forEach(btn => {
    btn.classList.toggle('active', btn.getAttribute('data-view') === viewName);
  });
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
    positions[i * 3 + 1] = -y; // Upright Y-axis in Three.js
    positions[i * 3 + 2] = z;  // Longitudinal depth along ground

    if (isBaseline) {
      // Crisp silver-white point gradient with height (-y)
      const hNorm = Math.min(Math.max((-y + 0.5) / 1.5, 0), 1);
      colors[i * 3] = 0.82 + hNorm * 0.18;
      colors[i * 3 + 1] = 0.86 + hNorm * 0.14;
      colors[i * 3 + 2] = 0.94 + hNorm * 0.06;
    } else {
      if (state.highlightCriticalPoints && critSet.has(i)) {
        // Ollama semantic terminal-yellow (#ffbd2e) for critical points
        colors[i * 3] = 1.0;
        colors[i * 3 + 1] = 0.74;
        colors[i * 3 + 2] = 0.18;
      } else {
        // Crisp neutral silver-gray points
        colors[i * 3] = 0.72;
        colors[i * 3 + 1] = 0.76;
        colors[i * 3 + 2] = 0.82;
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
    box.expandByPoint(new THREE.Vector3(x, -y, z));
  });

  const helper = new THREE.Box3Helper(box, 0xffffff);
  helper.material.opacity = 0.22;
  helper.material.transparent = true;
  pane.scene.add(helper);
  pane.boxObj = helper;

  // Align ground grid to sit directly under the object
  if (pane.grid) {
    pane.grid.position.y = box.min.y;
  }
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

function isCellAvailable(dLevel, mLevel) {
  const cellKey = `d${dLevel}_${mLevel}`;
  const cellInfo = state.cellStatuses[cellKey];
  return cellInfo ? cellInfo.available : true;
}

function updateModelButtonStates() {
  const badge = document.getElementById('model-unavailable-badge');
  const dKey = `d${state.dLevel}`;

  document.querySelectorAll('#group-model-sparsity .radio-segmented-item').forEach(btn => {
    const mVal = btn.getAttribute('data-value');
    const isAvail = isCellAvailable(state.dLevel, mVal);
    btn.classList.toggle('disabled', !isAvail);
  });

  const isCurrentAvail = isCellAvailable(state.dLevel, state.modelSparsityLevel);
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

let allLoadedSamples = [];

function renderPresetsModal(samples) {
  const gridCar = document.getElementById('presets-grid-car');
  const gridPed = document.getElementById('presets-grid-pedestrian');
  const gridCyc = document.getElementById('presets-grid-cyclist');

  if (!gridCar || !gridPed || !gridCyc) return;
  gridCar.innerHTML = '';
  gridPed.innerHTML = '';
  gridCyc.innerHTML = '';

  samples.forEach(s => {
    const card = document.createElement('div');
    card.className = 'preset-modal-card' + (s.id === state.sampleId ? ' active' : '');
    card.setAttribute('data-id', s.id);

    // Determine density tag
    let densityTag = 'Medium';
    let densityClass = '';
    if (s.point_count >= 1000) {
      densityTag = 'Dense';
      densityClass = 'dense';
    } else if (s.point_count >= 400) {
      densityTag = 'Med-Dense';
    } else if (s.point_count <= 25) {
      densityTag = 'Boundary';
      densityClass = 'boundary';
    } else if (s.point_count <= 100) {
      densityTag = 'Sparse';
    }

    const dims = s.dimensions ? `${s.dimensions[0]} × ${s.dimensions[1]} × ${s.dimensions[2]}m` : '';

    let behaviorBadge = '';
    if (s.behavior === 'flip') {
      behaviorBadge = '<span class="card-behavior-badge flip" title="Correct at baseline, flips under sparsity">⚡ Sparsity Flip</span>';
    } else if (s.behavior === 'fail') {
      behaviorBadge = '<span class="card-behavior-badge fail" title="Challenging boundary failure">✕ Misclassified</span>';
    }

    card.innerHTML = `
      <div class="card-top">
        <span class="card-pts font-mono">${s.point_count} pts</span>
        <span class="card-density-badge ${densityClass}">${densityTag}</span>
      </div>
      <div class="card-bottom">
        ${behaviorBadge}
        <span class="card-dims">${dims}</span>
      </div>
    `;

    card.addEventListener('click', () => {
      selectSample(s.id);
      closePresetsModal();
    });

    if (s.class_name === 'Car') gridCar.appendChild(card);
    else if (s.class_name === 'Pedestrian') gridPed.appendChild(card);
    else if (s.class_name === 'Cyclist') gridCyc.appendChild(card);
  });
}

function selectSample(sampleId) {
  state.sampleId = sampleId;

  // Update active state in modal
  document.querySelectorAll('.preset-modal-card').forEach(c => {
    c.classList.toggle('active', c.getAttribute('data-id') === sampleId);
  });

  fetchPrediction();
}

function openPresetsModal() {
  state.isModalOpen = true;
  const modal = document.getElementById('modal-presets');
  if (modal) modal.style.display = 'flex';
}

function closePresetsModal() {
  state.isModalOpen = false;
  const modal = document.getElementById('modal-presets');
  if (modal) modal.style.display = 'none';
  if (studio.baseline.renderer && studio.baseline.scene && studio.baseline.camera) {
    studio.baseline.renderer.render(studio.baseline.scene, studio.baseline.camera);
  }
  if (studio.active.renderer && studio.active.scene && studio.active.camera) {
    studio.active.renderer.render(studio.active.scene, studio.active.camera);
  }
}

async function fetchSamples() {
  try {
    const res = await fetch('/api/samples');
    if (!res.ok) return;
    const samples = await res.json();
    if (!samples || samples.length === 0) return;
    allLoadedSamples = samples;

    renderPresetsModal(samples);

    // Keep hidden preset-selector synced for compatibility
    const selector = document.getElementById('preset-selector');
    if (selector) {
      selector.innerHTML = '';
      samples.forEach(s => {
        const btn = document.createElement('button');
        btn.className = 'preset-btn';
        btn.setAttribute('data-id', s.id);
        btn.textContent = `${s.class_name} (${s.point_count} pts)`;
        btn.addEventListener('click', () => selectSample(s.id));
        selector.appendChild(btn);
      });
    }

    // Default select first sample
    selectSample(samples[0].id);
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

      const center = computeObjectCentroid(sampleData.points);
      studio.baseline.controls.target.copy(center);
      studio.active.controls.target.copy(center);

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
  // Camera Angle View Presets
  document.querySelectorAll('#camera-presets-toolbar .btn-camera-view').forEach(btn => {
    btn.addEventListener('click', (e) => {
      const view = e.currentTarget.getAttribute('data-view');
      setCameraView(view);
    });
  });

  // Data Sparsity Slider
  const slider = document.getElementById('slider-data-sparsity');
  const sliderLabel = document.getElementById('label-data-sparsity');
  const tickItems = document.querySelectorAll('.slider-tick-item');

  const updateSliderTicks = (activeIdx) => {
    tickItems.forEach(item => {
      const idx = parseInt(item.getAttribute('data-index'), 10);
      item.classList.toggle('active', idx === activeIdx);
    });
  };

  slider.addEventListener('input', (e) => {
    const idx = parseInt(e.target.value, 10);
    state.dLevel = idx;
    state.dataSparsityRatio = SPARSITY_RATIOS[idx];
    sliderLabel.textContent = SPARSITY_LABELS[idx];
    updateSliderTicks(idx);
    updateModelButtonStates();
    fetchPrediction();
  });

  // Allow clicking on any of the 4 tick marks directly
  tickItems.forEach(item => {
    item.addEventListener('click', () => {
      const idx = parseInt(item.getAttribute('data-index'), 10);
      slider.value = idx;
      slider.dispatchEvent(new Event('input', { bubbles: true }));
    });
  });

  updateSliderTicks(state.dLevel);

  // Model Sparsity Segmented Radio Group
  document.querySelectorAll('#group-model-sparsity .radio-segmented-item').forEach(item => {
    item.addEventListener('click', (e) => {
      document.querySelectorAll('#group-model-sparsity .radio-segmented-item').forEach(i => i.classList.remove('active'));
      e.target.classList.add('active');
      state.modelSparsityLevel = e.target.getAttribute('data-value');
      const labelModel = document.getElementById('label-model-sparsity');
      if (labelModel) labelModel.textContent = e.target.textContent;
      fetchPrediction();
    });
  });

  // Camera Sync Toggle Switch (Pill with sliding knob)
  const btnSync = document.getElementById('btn-camera-sync');
  if (btnSync) {
    btnSync.addEventListener('click', () => {
      state.cameraSync = !state.cameraSync;
      btnSync.classList.toggle('active', state.cameraSync);
      btnSync.setAttribute('aria-checked', state.cameraSync ? 'true' : 'false');
      btnSync.title = state.cameraSync
        ? 'Camera sync active: viewports orbit together'
        : 'Camera sync off: viewports orbit independently';
    });
  }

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

  // Preset Modal Open & Close Triggers
  const btnOpenModal = document.getElementById('btn-open-presets');
  if (btnOpenModal) btnOpenModal.addEventListener('click', openPresetsModal);

  const btnCloseModal = document.getElementById('btn-close-presets-modal');
  if (btnCloseModal) btnCloseModal.addEventListener('click', closePresetsModal);

  const btnModalDone = document.getElementById('btn-modal-done');
  if (btnModalDone) btnModalDone.addEventListener('click', closePresetsModal);

  const modalBackdrop = document.getElementById('modal-presets');
  if (modalBackdrop) {
    modalBackdrop.addEventListener('click', (e) => {
      if (e.target === modalBackdrop) closePresetsModal();
    });
  }

  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closePresetsModal();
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
      const uploadedItem = {
        id: detail.id,
        class_name: 'Upload',
        point_count: detail.raw_points,
        dimensions: [1.0, 1.0, 1.0],
        kitti_frame: 'custom'
      };
      allLoadedSamples.unshift(uploadedItem);

      selectSample(detail.id);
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
  if (state.isModalOpen) return;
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
