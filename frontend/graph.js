/**
 * graph.js — Three.js 3D graph renderer for visual-rag
 */

const COLORS = [
  '#00d4ff', '#a78bfa', '#f472b6', '#4dff91',
  '#fbbf24', '#fb923c', '#38bdf8', '#e879f9',
  '#34d399', '#f87171', '#818cf8', '#22d3ee'
];

const SCALE = 15;

let scene, camera, renderer, labelRenderer, controls;
let nodeMeshes = [];
let edgeLines = [];
let clusterLabels = [];
let raycaster, mouse;
let hoveredNode = null;
let selectedNode = null;
let animationId = null;
let chunks = [];
let onNodeHover = null;
let onNodeClick = null;
let colorMap = {};

function getClusterColor(label) {
  if (!(label in colorMap)) {
    const idx = Object.keys(colorMap).length % COLORS.length;
    colorMap[label] = COLORS[idx];
  }
  return colorMap[label];
}

function getColorMap() {
  return colorMap;
}

function initScene(container) {
  // Scene
  scene = new THREE.Scene();
  scene.background = new THREE.Color(0x1a1a2e);
  scene.fog = new THREE.FogExp2(0x1a1a2e, 0.008);

  // Camera
  camera = new THREE.PerspectiveCamera(
    60,
    container.clientWidth / container.clientHeight,
    0.1,
    1000
  );
  camera.position.set(30, 20, 30);

  // Renderer
  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setSize(container.clientWidth, container.clientHeight);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  container.appendChild(renderer.domElement);

  // CSS2D Label Renderer
  labelRenderer = new THREE.CSS2DRenderer();
  labelRenderer.setSize(container.clientWidth, container.clientHeight);
  labelRenderer.domElement.style.position = 'absolute';
  labelRenderer.domElement.style.top = '0';
  labelRenderer.domElement.style.left = '0';
  labelRenderer.domElement.style.pointerEvents = 'none';
  container.appendChild(labelRenderer.domElement);

  // Controls
  controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.rotateSpeed = 0.6;
  controls.zoomSpeed = 0.8;
  controls.minDistance = 5;
  controls.maxDistance = 200;

  // Lighting
  const ambient = new THREE.AmbientLight(0xffffff, 0.5);
  scene.add(ambient);

  const directional = new THREE.DirectionalLight(0xffffff, 0.6);
  directional.position.set(20, 30, 20);
  scene.add(directional);

  const backLight = new THREE.DirectionalLight(0x4488ff, 0.3);
  backLight.position.set(-20, -10, -20);
  scene.add(backLight);

  // Grid helper
  const grid = new THREE.GridHelper(80, 40, 0x2a2a4a, 0x2a2a4a);
  grid.position.y = -15;
  scene.add(grid);

  // Raycaster
  raycaster = new THREE.Raycaster();
  raycaster.params.Points = { threshold: 0.5 };
  mouse = new THREE.Vector2();

  // Events
  renderer.domElement.addEventListener('mousemove', onMouseMove, false);
  renderer.domElement.addEventListener('click', onMouseClick, false);

  window.addEventListener('resize', () => onResize(container), false);

  animate();
}

function buildGraph(data) {
  clearGraph();
  chunks = data.chunks;
  colorMap = {};

  // Assign colors
  const labels = [...new Set(chunks.map(c => c.cluster_label))];
  labels.forEach((label, i) => {
    colorMap[label] = COLORS[i % COLORS.length];
  });

  // Compute center for camera target
  let cx = 0, cy = 0, cz = 0;

  // Create nodes
  chunks.forEach(chunk => {
    const color = getClusterColor(chunk.cluster_label);
    const textLen = chunk.text ? chunk.text.length : 50;
    const radius = Math.max(0.3, Math.min(1.0, 0.3 + (textLen / 800)));

    const geometry = new THREE.SphereGeometry(radius, 24, 24);
    const material = new THREE.MeshPhongMaterial({
      color: new THREE.Color(color),
      emissive: new THREE.Color(color),
      emissiveIntensity: 0.25,
      shininess: 80,
      transparent: true,
      opacity: 0.9
    });

    const mesh = new THREE.Mesh(geometry, material);
    const x = chunk.position.x * SCALE;
    const y = chunk.position.y * SCALE;
    const z = chunk.position.z * SCALE;
    mesh.position.set(x, y, z);
    mesh.userData = { chunkId: chunk.id, chunk: chunk };

    scene.add(mesh);
    nodeMeshes.push(mesh);

    cx += x; cy += y; cz += z;
  });

  // Center camera target
  const n = chunks.length || 1;
  cx /= n; cy /= n; cz /= n;
  controls.target.set(cx, cy, cz);

  // Create edges
  if (data.edges) {
    data.edges.forEach(edge => {
      const srcChunk = chunks.find(c => c.id === edge.source);
      const tgtChunk = chunks.find(c => c.id === edge.target);
      if (!srcChunk || !tgtChunk) return;

      const similarity = edge.similarity || 0.5;
      const opacity = 0.08 + similarity * 0.25;

      const points = [
        new THREE.Vector3(
          srcChunk.position.x * SCALE,
          srcChunk.position.y * SCALE,
          srcChunk.position.z * SCALE
        ),
        new THREE.Vector3(
          tgtChunk.position.x * SCALE,
          tgtChunk.position.y * SCALE,
          tgtChunk.position.z * SCALE
        )
      ];

      const geometry = new THREE.BufferGeometry().setFromPoints(points);
      const material = new THREE.LineBasicMaterial({
        color: 0x6688aa,
        transparent: true,
        opacity: opacity,
        linewidth: 1
      });

      const line = new THREE.Line(geometry, material);
      scene.add(line);
      edgeLines.push(line);
    });
  }

  // Create cluster labels using CSS2DObject
  const clusterPositions = {};
  const clusterCounts = {};
  chunks.forEach(chunk => {
    const label = chunk.cluster_label;
    if (!clusterPositions[label]) {
      clusterPositions[label] = { x: 0, y: 0, z: 0 };
      clusterCounts[label] = 0;
    }
    clusterPositions[label].x += chunk.position.x * SCALE;
    clusterPositions[label].y += chunk.position.y * SCALE;
    clusterPositions[label].z += chunk.position.z * SCALE;
    clusterCounts[label]++;
  });

  Object.keys(clusterPositions).forEach(label => {
    const count = clusterCounts[label];
    const pos = clusterPositions[label];
    const div = document.createElement('div');
    div.className = 'cluster-label-3d';
    div.textContent = label;
    div.style.color = getClusterColor(label);

    const cssObj = new THREE.CSS2DObject(div);
    cssObj.position.set(
      pos.x / count,
      (pos.y / count) + 2.5,
      pos.z / count
    );
    scene.add(cssObj);
    clusterLabels.push(cssObj);
  });

  // Position camera
  const dist = Math.max(30, n * 1.5);
  camera.position.set(cx + dist * 0.6, cy + dist * 0.4, cz + dist * 0.6);
  controls.update();
}

function clearGraph() {
  nodeMeshes.forEach(m => {
    scene.remove(m);
    m.geometry.dispose();
    m.material.dispose();
  });
  edgeLines.forEach(l => {
    scene.remove(l);
    l.geometry.dispose();
    l.material.dispose();
  });
  clusterLabels.forEach(l => {
    scene.remove(l);
    if (l.element && l.element.parentNode) {
      l.element.parentNode.removeChild(l.element);
    }
  });
  nodeMeshes = [];
  edgeLines = [];
  clusterLabels = [];
  hoveredNode = null;
  selectedNode = null;
  chunks = [];
  colorMap = {};
}

function onMouseMove(event) {
  const rect = renderer.domElement.getBoundingClientRect();
  mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
  mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

  raycaster.setFromCamera(mouse, camera);
  const intersects = raycaster.intersectObjects(nodeMeshes);

  // Reset previous hover
  if (hoveredNode && hoveredNode !== selectedNode) {
    hoveredNode.material.emissiveIntensity = 0.25;
    hoveredNode.scale.set(1, 1, 1);
  }

  if (intersects.length > 0) {
    const mesh = intersects[0].object;
    hoveredNode = mesh;
    if (mesh !== selectedNode) {
      mesh.material.emissiveIntensity = 0.6;
      mesh.scale.set(1.3, 1.3, 1.3);
    }
    renderer.domElement.style.cursor = 'pointer';

    if (onNodeHover) {
      onNodeHover(mesh.userData.chunk, event.clientX, event.clientY);
    }
  } else {
    hoveredNode = null;
    renderer.domElement.style.cursor = 'default';
    if (onNodeHover) {
      onNodeHover(null);
    }
  }
}

function onMouseClick(event) {
  if (!hoveredNode) return;

  // Reset previous selection
  if (selectedNode) {
    selectedNode.material.emissiveIntensity = 0.25;
    selectedNode.scale.set(1, 1, 1);
  }

  selectedNode = hoveredNode;
  selectedNode.material.emissiveIntensity = 0.8;
  selectedNode.scale.set(1.5, 1.5, 1.5);

  if (onNodeClick) {
    onNodeClick(selectedNode.userData.chunk);
  }
}

function onResize(container) {
  if (!camera || !renderer || !labelRenderer) return;
  const w = container.clientWidth;
  const h = container.clientHeight;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
  labelRenderer.setSize(w, h);
}

function animate() {
  animationId = requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
  labelRenderer.render(scene, camera);
}

function setOnNodeHover(cb) { onNodeHover = cb; }
function setOnNodeClick(cb) { onNodeClick = cb; }

function destroyScene() {
  if (animationId) cancelAnimationFrame(animationId);
  clearGraph();
  if (renderer) {
    renderer.dispose();
    if (renderer.domElement && renderer.domElement.parentNode) {
      renderer.domElement.parentNode.removeChild(renderer.domElement);
    }
  }
  if (labelRenderer && labelRenderer.domElement && labelRenderer.domElement.parentNode) {
    labelRenderer.domElement.parentNode.removeChild(labelRenderer.domElement);
  }
}

// Expose API
window.Graph = {
  initScene,
  buildGraph,
  clearGraph,
  getColorMap,
  setOnNodeHover,
  setOnNodeClick,
  destroyScene,
  onResize
};
