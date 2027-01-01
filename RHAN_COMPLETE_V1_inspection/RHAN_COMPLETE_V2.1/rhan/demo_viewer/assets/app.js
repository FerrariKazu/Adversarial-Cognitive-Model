import * as THREE from 'three';
import { GaussianSplatRenderer, SplatMesh, ProceduralSplats } from 'gaussian-splat-lite';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { makeReplay } from './replay.js';

function pointsObject(points, color, size) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(points.flat(), 3));
  return new THREE.Points(geo, new THREE.PointsMaterial({ color, size }));
}

function meshObject(g, color, opacity) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(g.vertices.flat(), 3));
  geo.setIndex(g.faces.flat());
  geo.computeVertexNormals();
  return new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color, transparent: opacity < 1, opacity }));
}

function splatObject(g) {
  if (g.url) {
    return new SplatMesh({ url: g.url });
  }
  const pts = g.points || [];
  if (!pts.length) return null;
  const n = pts.length;
  const centers = new Float32Array(n * 3);
  const scales = new Float32Array(n * 3);
  const colors = new Float32Array(n * 3);
  const opacities = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    centers[i * 3] = pts[i][0];
    centers[i * 3 + 1] = pts[i][1];
    centers[i * 3 + 2] = pts[i][2];
    const size = g.splat_scale || 0.03;
    scales[i * 3] = size;
    scales[i * 3 + 1] = size;
    scales[i * 3 + 2] = size;
    opacities[i] = 1.0;
    const c = g.colors && g.colors[i];
    if (Array.isArray(c)) {
      colors[i * 3] = c[0] <= 1 && c[1] <= 1 && c[2] <= 1 ? c[0] : c[0] / 255;
      colors[i * 3 + 1] = c[0] <= 1 && c[1] <= 1 && c[2] <= 1 ? c[1] : c[1] / 255;
      colors[i * 3 + 2] = c[0] <= 1 && c[1] <= 1 && c[2] <= 1 ? c[2] : c[2] / 255;
    } else {
      colors[i * 3] = 0.6;
      colors[i * 3 + 1] = 0.8;
      colors[i * 3 + 2] = 1.0;
    }
  }
  const splats = new ProceduralSplats({ centers, scales, colors, opacities });
  return new SplatMesh({ splats });
}

async function loadByUrl(url) {
  const lower = url.toLowerCase();
  if (lower.endsWith('.obj')) return (await new OBJLoader().loadAsync(url));
  if (lower.endsWith('.ply')) {
    const geo = await new PLYLoader().loadAsync(url);
    return new THREE.Points(geo, new THREE.PointsMaterial({ color: 0xff8844, size: 0.02 }));
  }
  if (lower.endsWith('.glb') || lower.endsWith('.gltf')) {
    const gltf = await new GLTFLoader().loadAsync(url);
    return gltf.scene;
  }
  return null;
}

async function main() {
  const res = await fetch('./session.json');
  if (!res.ok) throw new Error('cannot load session.json: ' + res.status);
  const session = await res.json();
  const stage = document.getElementById('stage');

  // Splat rendering uses a custom shader, which only the classic WebGL renderer runs.
  const renderer = new THREE.WebGLRenderer({ antialias: false, preserveDrawingBuffer: true });
  renderer.setSize(innerWidth, innerHeight);
  stage.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xdde1e2);
  const camera = new THREE.PerspectiveCamera(34, innerWidth / innerHeight, 0.01, 100);
  scene.add(new THREE.AmbientLight(0xffffff, 1.6));
  const light = new THREE.DirectionalLight(0xffffff, 1.0);
  light.position.set(3, 5, 4);
  scene.add(light);
  scene.add(new GaussianSplatRenderer({ renderer }));

  const meta = session.metadata || {};
  const view = meta.view || {};
  if (meta.subtitle) document.querySelector('header p').textContent = meta.subtitle;
  const support = meta.support;
  if (meta.input_image) {
    const img = document.createElement('img');
    img.src = './' + meta.input_image;
    img.alt = 'the input photo';
    document.getElementById('observed').appendChild(img);
  } else {
    document.getElementById('photo').hidden = true;
  }

  async function objectFor(g, color, opacity) {
    if (g.format === 'splat') return splatObject(g);
    if (g.url) return loadByUrl(g.url);
    if (g.points && g.points.length) return pointsObject(g.points, color, 0.02);
    if (g.vertices && g.faces) return meshObject(g, color, opacity);
    return null;
  }
  for (const g of session.observed_geometry || []) {
    const obj = await objectFor(g, 0x17242b, 0.8);
    if (obj) scene.add(obj);
  }

  // One view at a time, so that two guesses never blend into something neither model said.
  const names = { 'triposr-splats': 'Guess 1: TripoSR', 'stable_fast_3d': 'Guess 2: Stable Fast 3D', 'shap_e': 'Guess 3: Shap-E',
                  'hunyuan3d_2mini': 'Guess 4: Hunyuan 2mini',
                  'rhan-support-map': 'What is supported', 'triposr-mesh': 'Guess 1 as mesh' };
  const nav = document.getElementById('hypotheses');
  const layers = [];
  const box = new THREE.Box3();
  for (const h of session.hypotheses || []) {
    const g = h.geometry || {};
    if (!(g.url || (g.points && g.points.length) || (g.vertices && g.faces))) continue;
    for (const p of g.points || g.vertices || []) box.expandByPoint(new THREE.Vector3(...p));
    const button = document.createElement('button');
    button.textContent = names[h.backend] || h.backend;
    button.title = h.provenance;
    button.onclick = () => show(h.backend);
    nav.appendChild(button);
    layers.push({ id: h.backend, g, obj: null, button, visible: h.visible !== false });
  }
  nav.hidden = !layers.length;
  let chosen = null;
  async function show(id) {
    chosen = id;
    for (const l of layers) {
      // Built on first use and only the chosen one stays in the scene: splat layers created together
      // did not all finish loading.
      if (l.obj && l.id !== id) scene.remove(l.obj);
      l.button.setAttribute('aria-pressed', String(l.id === id));
    }
    const layer = layers.find(l => l.id === id);
    if (!layer) return;
    layer.obj = layer.obj || await objectFor(layer.g, 0x7b8a92, 1);
    if (layer.obj && chosen === id) scene.add(layer.obj);
  }
  if (box.isEmpty()) box.set(new THREE.Vector3(-0.5, -0.5, -0.5), new THREE.Vector3(0.5, 0.5, 0.5));
  const centre = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3()).length() || 1;

  // Turntable ring: where the photo was taken from, and where to take the next one.
  const ringRadius = size * 0.55, floor = box.min.y - 0.01;
  const around = deg => new THREE.Vector3(centre.x + ringRadius * Math.sin(deg * Math.PI / 180), floor,
                                          centre.z + ringRadius * Math.cos(deg * Math.PI / 180));
  const ring = new THREE.BufferGeometry().setFromPoints(Array.from({ length: 145 }, (_, i) => around(i * 2.5)));
  if (view.ring !== false) scene.add(new THREE.Line(ring, new THREE.LineBasicMaterial({ color: 0x8a9499 })));
  const tags = [];
  function mark(deg, color, text) {
    const dot = new THREE.Mesh(new THREE.SphereGeometry(size * 0.014, 20, 12), new THREE.MeshBasicMaterial({ color }));
    dot.position.copy(around(deg));
    scene.add(dot);
    const el = document.createElement('div');
    el.className = 'tag';
    el.textContent = text;
    document.getElementById('tags').appendChild(el);
    tags.push({ el, at: dot.position });
  }
  if (meta.input_image) mark(0, 0x17242b, 'photo taken here');
  if (support) mark(support.next_view_azimuth_deg, 0xde5225, 'take the next photo here');

  if (support) {
    const n = support.other_guesses || 1, k = support.min_agree || 1;
    const parts = [['seen', 'visible in the photo', 'var(--seen)'],
                   ['agreed', n > 1 ? 'hidden, ' + k + '+ of ' + n + ' others agree' : 'hidden, models agree', 'var(--agreed)'],
                   ['disputed', n > 1 ? 'hidden, fewer agree' : 'hidden, models disagree', 'var(--disputed)']];
    for (const [key, label, color] of parts) {
      const share = Math.round(support.fractions[key] * 100);
      const shown = share === 0 && support.fractions[key] > 0 ? '<1' : share;
      const piece = document.createElement('div');
      piece.style.cssText = 'width:' + support.fractions[key] * 100 + '%;background:' + color;
      document.getElementById('bar').appendChild(piece);
      const item = document.createElement('span');
      const big = document.createElement('b');
      big.textContent = shown + '%';
      const dot = document.createElement('i');
      dot.style.background = color;
      item.append(big, dot, label);
      document.getElementById('legend').appendChild(item);
    }
    document.getElementById('support').hidden = false;
  }

  const why = document.getElementById('why');
  for (const w of session.why || []) {
    const item = document.createElement('li');
    const kind = document.createElement('b');
    kind.textContent = w.kind;
    const code = document.createElement('code');
    code.textContent = 'entry ' + w.index + ', hash ' + String(w.hash || '').slice(0, 10);
    item.append(kind, ': ' + (w.summary || ''), code);
    why.appendChild(item);
  }
  const board = session.gate_board || [];
  for (const g of board) {
    const cell = document.createElement('div');
    cell.className = 'gate ' + g.status;
    cell.textContent = g.gate;
    cell.title = g.status + (g.note ? ': ' + g.note : '');
    document.getElementById('gates').appendChild(cell);
  }
  document.getElementById('gatesum').textContent =
    'Gate board: ' + board.filter(g => g.status === 'PASS').length + ' of ' + board.length + ' passed';
  document.getElementById('uncertainty').textContent = (session.uncertainty && session.uncertainty.note) || '';

  // Orbit: drag to turn, wheel to zoom, slow spin until first touch.
  const q = new URLSearchParams(location.search);
  let yaw = Number(q.get('yaw') ?? 0.5), pitch = view.pitch ?? 0.28, radius = view.radius ?? size * 3.1, dragging = false, goal = null;
  let spin = !q.has('yaw') && !matchMedia('(prefers-reduced-motion: reduce)').matches;
  const first = layers.find(l => l.id === q.get('view')) || layers.find(l => l.visible) || layers[0];
  if (first) show(first.id);
  if (support) {
    const next = document.getElementById('next');
    next.hidden = false;
    next.onclick = () => {
      const target = support.next_view_azimuth_deg * Math.PI / 180;
      goal = yaw + Math.atan2(Math.sin(target - yaw), Math.cos(target - yaw));
      spin = false;
      show('rhan-support-map');
    };
  }
  // Replay: available when the session carries a label for every point of the support map.
  const map = (session.hypotheses || []).find(h => h.backend === 'rhan-support-map');
  const first3d = (session.hypotheses || []).find(h => h.backend === 'triposr-splats');
  let replay = null;
  const replayButton = document.getElementById('replay'), caption = document.getElementById('stagecap');
  const day = new THREE.Color(0xdde1e2), night = new THREE.Color(0x0d1b22);
  const REPLAY_SECONDS = 7;
  function endReplay() {
    if (!replay) return;
    scene.remove(replay.points);
    replay = null;
    scene.background = day;
    document.body.classList.remove('replaying');
    caption.hidden = true;
    replayButton.textContent = 'Watch it being built';
    show('rhan-support-map');
  }
  if (map && map.geometry.labels && first3d) {
    replayButton.hidden = false;
    const startReplay = frozen => {
      chosen = null;                       // so that a layer still loading is not added on top
      for (const l of layers) { if (l.obj) scene.remove(l.obj); l.button.setAttribute('aria-pressed', 'false'); }
      const points = makeReplay(first3d.geometry.points, first3d.geometry.colors, map.geometry.labels);
      points.material.uniforms.uSize.value = size * 9 * renderer.getPixelRatio();
      scene.add(points);
      replay = { points, start: performance.now(), frozen };
      document.body.classList.add('replaying');
      caption.hidden = false;
      replayButton.textContent = 'Skip';
    };
    replayButton.onclick = () => {
      if (replay) endReplay();
      else if (!matchMedia('(prefers-reduced-motion: reduce)').matches) startReplay(null);
      else show('rhan-support-map');
    };
    if (q.has('replay')) startReplay(Number(q.get('replay')));
  }
  const el = renderer.domElement;
  el.addEventListener('pointerdown', e => { dragging = true; spin = false; goal = null; el.setPointerCapture(e.pointerId); });
  el.addEventListener('pointerup', () => { dragging = false; });
  el.addEventListener('pointermove', e => {
    if (!dragging) return;
    yaw -= e.movementX * 0.008;
    pitch = Math.max(-1.4, Math.min(1.4, pitch + e.movementY * 0.008));
  });
  el.addEventListener('wheel', e => {
    e.preventDefault();
    radius = Math.max(view.radius ? 0.3 : size * 0.8, Math.min(size * 8, radius * Math.exp(e.deltaY * 0.001)));
  }, { passive: false });
  const at = new THREE.Vector3();
  renderer.setAnimationLoop(() => {
    if (spin) yaw += 0.003;
    if (goal !== null) {
      yaw += (goal - yaw) * 0.07;
      if (Math.abs(goal - yaw) < 0.002) goal = null;
    }
    const target = centre.clone();
    target.y -= view.drop ?? size * (layers.length > 4 ? 0.36 : 0.26);                        // leave room for the controls underneath
    camera.position.set(target.x + radius * Math.cos(pitch) * Math.sin(yaw), target.y + radius * Math.sin(pitch),
                        target.z + radius * Math.cos(pitch) * Math.cos(yaw));
    camera.lookAt(target);
    if (replay) {
      const seconds = (performance.now() - replay.start) / 1000;
      const progress = replay.frozen ?? seconds / REPLAY_SECONDS;
      const u = replay.points.material.uniforms;
      u.uFront.value = Math.min(1.1, progress * 1.4);
      u.uTime.value = seconds;
      scene.background = night;
      caption.textContent = progress < 0.4 ? 'Solid: what the photo saw' : 'Hologram: what the models guess';
      if (progress >= 1 && replay.frozen === null) endReplay();
    }
    renderer.render(scene, camera);
    for (const tag of tags) {
      at.copy(tag.at).project(camera);
      tag.el.style.left = (at.x + 1) / 2 * innerWidth + 'px';
      tag.el.style.top = (1 - at.y) / 2 * innerHeight + 'px';
    }
  });
  addEventListener('resize', () => {
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(innerWidth, innerHeight);
  });
  document.body.dataset.ready = '1';
}

main().catch(err => {
  console.error(err);
  const pre = document.createElement('pre');
  pre.id = 'error';
  pre.textContent = String(err);
  document.body.appendChild(pre);
});
