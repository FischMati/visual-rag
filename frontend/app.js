/**
 * app.js — Main application logic for visual-rag frontend
 */

const API_BASE = '';

// DOM references
const uploadScreen = document.getElementById('upload-screen');
const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const loadingOverlay = document.getElementById('loading-overlay');
const errorToast = document.getElementById('error-toast');
const tooltip = document.getElementById('tooltip');
const sidebar = document.getElementById('sidebar');
const sidebarToggle = document.getElementById('sidebar-toggle');
const newUploadBtn = document.getElementById('new-upload-btn');
const canvasContainer = document.getElementById('canvas-container');

// Sidebar sections
const metaFilename = document.getElementById('meta-filename');
const metaChunks = document.getElementById('meta-chunks');
const metaModel = document.getElementById('meta-model');
const metaMethod = document.getElementById('meta-method');
const legendList = document.getElementById('legend-list');
const chunkDetail = document.getElementById('chunk-detail');
const chunkIdEl = document.getElementById('chunk-id');
const chunkClusterEl = document.getElementById('chunk-cluster');
const chunkTextEl = document.getElementById('chunk-text');

// Chunk controls
const chunkSizeSlider = document.getElementById('chunk-size-slider');
const chunkSizeValue = document.getElementById('chunk-size-value');
const overlapSlider = document.getElementById('overlap-slider');
const overlapValue = document.getElementById('overlap-value');
const reprocessBtn = document.getElementById('reprocess-btn');

let currentData = null;
let currentFile = null;

// ===== Chunk Controls =====

chunkSizeSlider.addEventListener('input', () => {
  chunkSizeValue.textContent = chunkSizeSlider.value;
  // Ensure overlap < chunk size
  const maxOverlap = parseInt(chunkSizeSlider.value) - 10;
  overlapSlider.max = Math.max(0, maxOverlap);
  if (parseInt(overlapSlider.value) >= parseInt(chunkSizeSlider.value)) {
    overlapSlider.value = Math.max(0, maxOverlap);
    overlapValue.textContent = overlapSlider.value;
  }
});

overlapSlider.addEventListener('input', () => {
  overlapValue.textContent = overlapSlider.value;
});

reprocessBtn.addEventListener('click', () => {
  reprocessDocument();
});

async function reprocessDocument() {
  showLoading(true);
  hideError();
  reprocessBtn.disabled = true;

  try {
    const response = await fetch(`${API_BASE}/api/reprocess`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        chunk_size: parseInt(chunkSizeSlider.value),
        overlap: parseInt(overlapSlider.value),
      }),
      signal: AbortSignal.timeout(300000),
    });

    if (!response.ok) {
      const errData = await response.json().catch(() => ({}));
      throw new Error(errData.detail || `Reprocess failed (${response.status})`);
    }

    const data = await response.json();
    currentData = data;
    showGraph(data);
  } catch (err) {
    showError(err.message || 'Failed to reprocess document.');
  } finally {
    showLoading(false);
    reprocessBtn.disabled = false;
  }
}

// ===== File Upload =====

dropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropZone.classList.add('dragover');
});

dropZone.addEventListener('dragleave', () => {
  dropZone.classList.remove('dragover');
});

dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('dragover');
  const files = e.dataTransfer.files;
  if (files.length > 0) handleFile(files[0]);
});

fileInput.addEventListener('change', () => {
  if (fileInput.files.length > 0) {
    handleFile(fileInput.files[0]);
  }
});

dropZone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    fileInput.click();
  }
});

function handleFile(file) {
  const ext = file.name.split('.').pop().toLowerCase();
  if (!['pdf', 'txt'].includes(ext)) {
    showError('Please upload a PDF or TXT file.');
    return;
  }
  currentFile = file;
  uploadFile(file);
}

async function uploadFile(file) {
  showLoading(true);
  hideError();

  const formData = new FormData();
  formData.append('file', file);
  formData.append('chunk_size', chunkSizeSlider.value);
  formData.append('overlap', overlapSlider.value);

  try {
    const response = await fetch(`${API_BASE}/api/upload`, {
      method: 'POST',
      body: formData,
      signal: AbortSignal.timeout(300000), // 5 min timeout for large docs
    });

    if (!response.ok) {
      const errData = await response.json().catch(() => ({}));
      throw new Error(errData.detail || `Upload failed (${response.status})`);
    }

    const data = await response.json();
    currentData = data;
    showGraph(data);
  } catch (err) {
    showError(err.message || 'Failed to connect to backend. Is it running?');
  } finally {
    showLoading(false);
  }
}

// ===== Display Graph =====

function showGraph(data) {
  uploadScreen.classList.add('hidden');
  sidebar.classList.remove('hidden');
  newUploadBtn.style.display = 'flex';

  if (!window._sceneInitialized) {
    Graph.initScene(canvasContainer);
    window._sceneInitialized = true;
    Graph.setOnNodeHover(handleNodeHover);
    Graph.setOnNodeClick(handleNodeClick);
  }

  Graph.buildGraph(data);

  if (data.metadata) {
    metaFilename.textContent = data.metadata.filename || '—';
    metaChunks.textContent = data.metadata.total_chunks || data.chunks.length;
    metaModel.textContent = data.metadata.model_used || '—';
    metaMethod.textContent = data.metadata.reduction_method || '—';
  }

  buildLegend(data.chunks);
  chunkDetail.classList.remove('visible');

  setTimeout(() => {
    Graph.onResize(canvasContainer);
  }, 100);
}

function buildLegend(chunks) {
  legendList.innerHTML = '';
  const colorMap = Graph.getColorMap();
  const counts = {};

  chunks.forEach(c => {
    counts[c.cluster_label] = (counts[c.cluster_label] || 0) + 1;
  });

  Object.keys(colorMap).forEach(label => {
    if (!counts[label]) return;
    const li = document.createElement('li');
    li.className = 'legend-item';
    li.setAttribute('role', 'listitem');
    li.innerHTML = `
      <span class="legend-color" style="background:${colorMap[label]};color:${colorMap[label]}"></span>
      <span class="legend-label">${label}</span>
      <span class="legend-count">${counts[label]}</span>
    `;
    legendList.appendChild(li);
  });
}

// ===== Node Interaction =====

function handleNodeHover(chunk, x, y) {
  if (!chunk) {
    tooltip.classList.remove('visible');
    return;
  }

  // Use summary if available, otherwise truncate raw text
  const display = chunk.summary
    ? chunk.summary
    : (chunk.text
      ? (chunk.text.length > 120 ? chunk.text.substring(0, 120) + '…' : chunk.text)
      : 'No text');

  tooltip.textContent = display;
  tooltip.classList.add('visible');

  const pad = 16;
  let left = x + pad;
  let top = y + pad;

  const tw = tooltip.offsetWidth;
  const th = tooltip.offsetHeight;
  if (left + tw > window.innerWidth - 10) left = x - tw - pad;
  if (top + th > window.innerHeight - 10) top = y - th - pad;

  tooltip.style.left = left + 'px';
  tooltip.style.top = top + 'px';
}

function handleNodeClick(chunk) {
  if (!chunk) return;

  chunkIdEl.textContent = `Chunk #${chunk.id}`;
  chunkClusterEl.textContent = chunk.cluster_label || 'Unknown';
  chunkTextEl.textContent = chunk.text || 'No text available';
  chunkDetail.classList.add('visible');
  chunkDetail.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// ===== UI Helpers =====

function showLoading(show) {
  if (show) loadingOverlay.classList.add('visible');
  else loadingOverlay.classList.remove('visible');
}

function showError(msg) {
  errorToast.textContent = msg;
  errorToast.classList.add('visible');
  clearTimeout(window._errorTimeout);
  window._errorTimeout = setTimeout(hideError, 5000);
}

function hideError() {
  errorToast.classList.remove('visible');
}

// ===== Sidebar Toggle (mobile) =====
sidebarToggle.addEventListener('click', () => {
  sidebar.classList.toggle('open');
});

// ===== New Upload =====
newUploadBtn.addEventListener('click', () => {
  Graph.clearGraph();
  uploadScreen.classList.remove('hidden');
  sidebar.classList.add('hidden');
  newUploadBtn.style.display = 'none';
  chunkDetail.classList.remove('visible');
  fileInput.value = '';
  currentData = null;
  currentFile = null;
  // Reset sliders
  chunkSizeSlider.value = 200;
  chunkSizeValue.textContent = '200';
  overlapSlider.value = 50;
  overlapValue.textContent = '50';
});

// ===== Health Check =====
async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/api/health`);
    const data = await res.json();
    if (data.status === 'ok') console.log('Backend is healthy');
  } catch {
    console.warn('Backend not reachable at', API_BASE);
  }
}

checkHealth();
