import * as THREE from 'three';
import { GaussianSplatRenderer, SplatMesh, ProceduralSplats } from 'gaussian-splat-lite';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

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
  scene.background = new THREE.Color(0x111111);
  const camera = new THREE.PerspectiveCamera(60, innerWidth / innerHeight, 0.01, 1000);
  camera.position.set(2, 2, 3);
  camera.lookAt(0, 0, 0);

  scene.add(new THREE.AmbientLight(0xffffff, 0.9));
  const light = new THREE.DirectionalLight(0xffffff, 1.0);
  light.position.set(5, 5, 5);
  scene.add(light);

  const splatRenderer = new GaussianSplatRenderer({ renderer });
  scene.add(splatRenderer);

  const observedDiv = document.getElementById('observed');
  const shot = session.metadata && session.metadata.input_image;
  if (shot && observedDiv) {
    const img = document.createElement('img');
    img.src = './' + shot;
    img.alt = 'input photo';
    img.style.maxWidth = '100%';
    observedDiv.appendChild(img);
  }
  for (const g of session.observed_geometry || []) {
    let obj = null;
    if (g.format === 'splat') {
      obj = splatObject(g);
    } else if (g.url) {
      obj = await loadByUrl(g.url);
    } else if (g.points && g.points.length) {
      obj = pointsObject(g.points, 0x88ccff, 0.02);
    } else if (g.vertices && g.faces) {
      obj = meshObject(g, 0x88ccff, 0.6);
    }
    if (obj) scene.add(obj);
    if (observedDiv) {
      const d = document.createElement('div');
      d.textContent = (g.id || 'observed') + ' (' + (g.format || 'points') + ')';
      observedDiv.appendChild(d);
    }
  }

  const hypDiv = document.getElementById('hypotheses');
  for (const h of session.hypotheses || []) {
    const g = h.geometry || {};
    let obj = null;
    if (g.format === 'splat') {
      obj = splatObject(g);
    } else if (g.url) {
      obj = await loadByUrl(g.url);
    } else if (g.points && g.points.length) {
      obj = pointsObject(g.points, 0xff8844, 0.025);
    } else if (g.vertices && g.faces) {
      obj = meshObject(g, 0xff8844, 0.5);
    }
    if (obj) {
      obj.visible = h.visible !== false;
      scene.add(obj);
    }
    const btn = document.createElement('button');
    btn.textContent = h.backend + ' ' + (obj && obj.visible ? 'on' : 'off');
    btn.onclick = () => {
      if (obj) obj.visible = !obj.visible;
      btn.textContent = h.backend + ' ' + (obj && obj.visible ? 'on' : 'off');
    };
    if (hypDiv) {
      hypDiv.appendChild(btn);
      const d = document.createElement('div');
      d.className = 'hypothesis';
      d.textContent = h.backend + ' (' + h.provenance + ')';
      hypDiv.appendChild(d);
    }
  }

  const whyDiv = document.getElementById('why');
  for (const w of session.why || []) {
    const d = document.createElement('div');
    d.textContent = '#' + w.index + ' ' + w.kind + ': ' + (w.summary || '') + ' [' + String(w.hash || '').slice(0, 8) + ']';
    d.style.marginBottom = '6px';
    whyDiv.appendChild(d);
  }
  const gatesDiv = document.getElementById('gates');
  for (const g of session.gate_board || []) {
    const d = document.createElement('div');
    d.className = 'gate ' + g.status;
    d.textContent = g.gate + ': ' + g.status;
    d.title = g.note || '';
    gatesDiv.appendChild(d);
  }
  const uncDiv = document.getElementById('uncertainty');
  if (session.uncertainty && uncDiv) {
    uncDiv.textContent = session.uncertainty.note || 'uncertainty';
  }

  // Orbit around the origin: drag to turn, wheel to zoom, slow spin until first touch.
  const q = new URLSearchParams(location.search);
  let yaw = Number(q.get('yaw') ?? 0.6), pitch = 0.3, radius = 2.2, dragging = false;
  let spin = !q.has('yaw');
  const el = renderer.domElement;
  el.addEventListener('pointerdown', e => { dragging = true; spin = false; el.setPointerCapture(e.pointerId); });
  el.addEventListener('pointerup', () => { dragging = false; });
  el.addEventListener('pointermove', e => {
    if (!dragging) return;
    yaw -= e.movementX * 0.008;
    pitch = Math.max(-1.4, Math.min(1.4, pitch + e.movementY * 0.008));
  });
  el.addEventListener('wheel', e => {
    e.preventDefault();
    radius = Math.max(0.4, Math.min(8, radius * Math.exp(e.deltaY * 0.001)));
  }, { passive: false });
  renderer.setAnimationLoop(() => {
    if (spin) yaw += 0.004;
    camera.position.set(radius * Math.cos(pitch) * Math.sin(yaw), radius * Math.sin(pitch),
                        radius * Math.cos(pitch) * Math.cos(yaw));
    camera.lookAt(0, 0, 0);
    renderer.render(scene, camera);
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
