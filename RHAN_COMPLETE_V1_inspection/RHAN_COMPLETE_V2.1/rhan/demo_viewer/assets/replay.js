// "Watch it being built": a sweep from the photo's camera. Solid means the photo saw it,
// hologram means a model guessed it. The order of the sweep is a presentation choice, not data.
import * as THREE from 'three';

const vertexShader = `
attribute vec3 tint;
attribute float label;
attribute float order;
uniform float uFront, uSize;
varying vec3 vTint;
varying float vLabel, vOrder, vY;
void main() {
  vTint = tint; vLabel = label; vOrder = order; vY = position.y;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * mv;
  float born = clamp((uFront - order) / 0.06, 0.0, 1.0);
  gl_PointSize = uSize / -mv.z * born;
}`;

const fragmentShader = `
uniform float uFront, uTime;
varying vec3 vTint;
varying float vLabel, vOrder, vY;
void main() {
  if (vOrder > uFront || length(gl_PointCoord - 0.5) > 0.5) discard;
  float edge = 1.0 - smoothstep(0.0, 0.07, uFront - vOrder);
  vec3 colour = vTint;
  float alpha = 1.0;
  if (vLabel > 0.5) {
    bool disputed = vLabel > 1.5;
    colour = disputed ? vec3(1.0, 0.45, 0.22) : vec3(0.22, 0.86, 0.80);
    float line = step(0.45, fract(vY * 55.0 - uTime * 1.6));
    colour *= 0.55 + 0.45 * line;
    alpha = disputed ? 0.62 + 0.25 * sin(uTime * 8.0 + vY * 45.0) : 0.82;
  }
  gl_FragColor = vec4(mix(colour, vec3(0.85, 1.0, 1.0), edge), max(alpha, edge));
}`;

export function makeReplay(points, colors, labels) {
  const n = points.length;
  const position = new Float32Array(points.flat());
  const tint = new Float32Array(n * 3), label = new Float32Array(labels), order = new Float32Array(n);
  let far = Infinity, near = -Infinity;
  for (const p of points) { far = Math.min(far, p[2]); near = Math.max(near, p[2]); }
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < 3; k++) tint[i * 3 + k] = colors[i][k] / 255;
    order[i] = (near - points[i][2]) / Math.max(near - far, 1e-6);   // the photo looked along -z
  }
  const geometry = new THREE.BufferGeometry();
  for (const [name, data, size] of [['position', position, 3], ['tint', tint, 3], ['label', label, 1], ['order', order, 1]])
    geometry.setAttribute(name, new THREE.BufferAttribute(data, size));
  const material = new THREE.ShaderMaterial({
    vertexShader, fragmentShader, transparent: true,
    uniforms: { uFront: { value: 0 }, uTime: { value: 0 }, uSize: { value: 12 } } });
  return new THREE.Points(geometry, material);
}
