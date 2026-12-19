/* RHAN replay viewer. Plays back a recorded session (window.RHAN_REPLAY). Nothing here computes a belief or a decision. */
(function () {
"use strict";
var R = window.RHAN_REPLAY;
function $(id) { return document.getElementById(id); }
function el(tag, cls, txt) { var e = document.createElement(tag); if (cls) e.className = cls; if (txt !== undefined) e.textContent = txt; return e; }

/* ---------- SHA-256 (pure JS, so it works on file:// without SubtleCrypto) ---------- */
var K = new Uint32Array([0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2]);
function utf8(s) { return new TextEncoder().encode(s); }
function sha256(str) {
  var m = utf8(str), l = m.length, n = ((l + 9 + 63) >> 6) << 6, b = new Uint8Array(n);
  b.set(m); b[l] = 0x80;
  var dv = new DataView(b.buffer); dv.setUint32(n - 8, Math.floor(l * 8 / 4294967296)); dv.setUint32(n - 4, (l * 8) >>> 0);
  var H = new Uint32Array([0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19]), w = new Uint32Array(64);
  function rr(x, c) { return (x >>> c) | (x << (32 - c)); }
  for (var o = 0; o < n; o += 64) {
    for (var i = 0; i < 16; i++) w[i] = dv.getUint32(o + i * 4);
    for (i = 16; i < 64; i++) { var s0 = rr(w[i-15],7) ^ rr(w[i-15],18) ^ (w[i-15] >>> 3), s1 = rr(w[i-2],17) ^ rr(w[i-2],19) ^ (w[i-2] >>> 10); w[i] = (w[i-16] + s0 + w[i-7] + s1) >>> 0; }
    var a = H[0], bb = H[1], c = H[2], d = H[3], e = H[4], f = H[5], g = H[6], h = H[7];
    for (i = 0; i < 64; i++) {
      var S1 = rr(e,6) ^ rr(e,11) ^ rr(e,25), ch = (e & f) ^ (~e & g), t1 = (h + S1 + ch + K[i] + w[i]) >>> 0;
      var S0 = rr(a,2) ^ rr(a,13) ^ rr(a,22), mj = (a & bb) ^ (a & c) ^ (bb & c), t2 = (S0 + mj) >>> 0;
      h = g; g = f; f = e; e = (d + t1) >>> 0; d = c; c = bb; bb = a; a = (t1 + t2) >>> 0;
    }
    H[0] += a; H[1] += bb; H[2] += c; H[3] += d; H[4] += e; H[5] += f; H[6] += g; H[7] += h;
  }
  return Array.prototype.map.call(H, function (x) { return ("00000000" + x.toString(16)).slice(-8); }).join("");
}
window.__sha256 = sha256;

/* ---------- static text ---------- */
$("title").textContent = R.title; $("scope").textContent = R.scope + " scope";
$("sub").textContent = R.steps.length + " views · " + R.classes.length + " classes · ledger " + R.ledger.head.slice(0, 12) + "…";
R.authority.forEach(function (t) { $("authority").appendChild(el("li", "", t)); });
R.limits.forEach(function (t) { $("limits").appendChild(el("li", "", t)); });
if (R.explanation) { R.explanation.paragraphs.forEach(function (t) { $("words").appendChild(el("p", "", t)); }); $("words").appendChild(el("p", "mute", R.explanation.notice)); }
var layer = R.geometry.layers[0] || null;
$("geonote").textContent = layer ? ("Geometry: " + layer.label + " — " + layer.provenance.replace(/_/g, " ").toLowerCase() + ". Decoration only; not evidence." + (layer.license_tag ? " " + layer.license_tag + "." : "") + (layer.note ? " " + layer.note : "")) : "No geometry layer in this replay: cameras, belief and ledger only.";

/* ---------- three.js scene ---------- */
var stage = $("stage"), W = function () { return window.innerWidth; }, Hh = function () { return window.innerHeight; };
var renderer = new THREE.WebGLRenderer({ antialias: true }); renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1)); renderer.setSize(W(), Hh()); stage.appendChild(renderer.domElement);
var scene = new THREE.Scene(); scene.background = new THREE.Color(0x0e1116);
var cam = new THREE.PerspectiveCamera(50, W() / Hh(), 0.01, 100);
var grid = new THREE.GridHelper(3, 12, 0x30363d, 0x21262d); grid.position.y = -0.5; scene.add(grid);
var rig = { az: 0.6, el: 0.35, dist: 2.3, taz: 0.6, tel: 0.35, tdist: 2.3 };
function placeCam() { cam.position.set(rig.dist * Math.cos(rig.el) * Math.sin(rig.az), rig.dist * Math.sin(rig.el), rig.dist * Math.cos(rig.el) * Math.cos(rig.az)); cam.lookAt(0, 0, 0); }
var drag = null, userTouched = 0;
renderer.domElement.addEventListener("pointerdown", function (e) { drag = [e.clientX, e.clientY]; renderer.domElement.setPointerCapture(e.pointerId); });
renderer.domElement.addEventListener("pointerup", function () { drag = null; });
renderer.domElement.addEventListener("pointermove", function (e) { if (!drag) return; rig.taz -= (e.clientX - drag[0]) * 0.006; rig.tel = Math.max(-1.4, Math.min(1.4, rig.tel + (e.clientY - drag[1]) * 0.006)); rig.az = rig.taz; rig.el = rig.tel; drag = [e.clientX, e.clientY]; userTouched = performance.now(); });
renderer.domElement.addEventListener("wheel", function (e) { e.preventDefault(); rig.tdist = Math.max(0.8, Math.min(6, rig.tdist * (1 + Math.sign(e.deltaY) * 0.08))); }, { passive: false });
window.addEventListener("resize", function () { renderer.setSize(W(), Hh()); cam.aspect = W() / Hh(); cam.updateProjectionMatrix(); });

var N = layer ? layer.n : 0, ptsObj = null, colAttr = null;
if (layer) {
  var g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(layer.points, 3));
  colAttr = new THREE.BufferAttribute(new Float32Array(N * 3), 3); g.setAttribute("color", colAttr);
  ptsObj = new THREE.Points(g, new THREE.PointsMaterial({ size: 0.012, vertexColors: true, sizeAttenuation: true })); scene.add(ptsObj);
}
function popcount(x) { var c = 0; while (x) { c += x & 1; x = Math.floor(x / 2); } return c; }
var RAMP = [[0.35, 0.42, 0.55], [0.35, 0.65, 1.0], [0.25, 0.85, 0.75], [0.35, 0.9, 0.4], [0.9, 0.95, 0.5]];
function paint(k, hot) {
  if (!layer) return;
  var lim = Math.pow(2, k + 1) - 1, arr = colAttr.array, M = layer.coverage_mask;
  for (var i = 0; i < N; i++) {
    var c = popcount(M[i] % (lim + 1)), r, gg, b;
    if (c === 0) { r = 0.16; gg = 0.18; b = 0.22; }
    else { var t = Math.min(c, 4), col = RAMP[t]; r = col[0]; gg = col[1]; b = col[2]; }
    if (hot) { r = Math.min(1, r + 0.5); gg *= 0.5; b *= 0.5; }
    arr[i * 3] = r; arr[i * 3 + 1] = gg; arr[i * 3 + 2] = b;
  }
  colAttr.needsUpdate = true;
}
function frustum(cx, ax, col) {
  var c = new THREE.Vector3(cx[0], cx[1], cx[2]), a = new THREE.Vector3(ax[0], ax[1], ax[2]).normalize();
  var up = Math.abs(a.y) > 0.95 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 1, 0), rgt = new THREE.Vector3().crossVectors(a, up).normalize(), u2 = new THREE.Vector3().crossVectors(rgt, a);
  var L = 0.16, hw = 0.09, hh = 0.065, f = c.clone().addScaledVector(a, L), p = [f.clone().addScaledVector(rgt, hw).addScaledVector(u2, hh), f.clone().addScaledVector(rgt, -hw).addScaledVector(u2, hh), f.clone().addScaledVector(rgt, -hw).addScaledVector(u2, -hh), f.clone().addScaledVector(rgt, hw).addScaledVector(u2, -hh)];
  var v = []; p.forEach(function (q, i) { v.push(c.x, c.y, c.z, q.x, q.y, q.z); var n = p[(i + 1) % 4]; v.push(q.x, q.y, q.z, n.x, n.y, n.z); });
  var geo = new THREE.BufferGeometry(); geo.setAttribute("position", new THREE.Float32BufferAttribute(v, 3));
  return new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: 0.9 }));
}
var frus = R.steps.map(function (s) { if (!s.camera) return null; var f = frustum(s.camera.center, s.camera.axis, 0x58a6ff); f.visible = false; scene.add(f); return f; });
var candObjs = [];
function clearCands() { candObjs.forEach(function (o) { scene.remove(o); }); candObjs = []; }
function showCands(k) {
  clearCands();
  R.candidates.forEach(function (c) {
    if (c.step !== k) return;
    c.candidates.forEach(function (cd) {
      if (!cd.center) return;
      var chosen = c.proposed === cd.cid && c.kind === "observe";
      var m = new THREE.Mesh(new THREE.SphereGeometry(chosen ? 0.028 : 0.015, 12, 12), new THREE.MeshBasicMaterial({ color: chosen ? 0xd29922 : 0x6e7681, transparent: true, opacity: chosen ? 1 : 0.55 }));
      m.position.set(cd.center[0], cd.center[1], cd.center[2]); scene.add(m); candObjs.push(m);
    });
  });
}

/* ---------- panels ---------- */
var bars = $("bars"), top8 = 8;
function drawBars(s) {
  bars.textContent = "";
  var idx = R.classes.map(function (n, i) { return i; }).sort(function (a, b) { return s.belief[b] - s.belief[a]; }).slice(0, top8);
  idx.forEach(function (i, rank) {
    var row = el("div", "bar" + (rank === 0 ? " top" : "")), t = el("div", "t"), f = el("div", "f");
    f.style.width = (100 * s.belief[i]).toFixed(1) + "%"; t.appendChild(f);
    row.appendChild(el("div", "n", R.classes[i])); row.appendChild(t); row.appendChild(el("div", "v", (100 * s.belief[i]).toFixed(1) + "%")); bars.appendChild(row);
  });
}
function drawSpend(s) {
  var budget = R.budget || (R.steps[R.steps.length - 1].spent || 1);
  $("spendfill").style.width = Math.min(100, 100 * s.spent / budget).toFixed(1) + "%";
  $("spendtxt").textContent = "spent " + s.spent.toFixed(2) + (R.budget ? " of " + R.budget : "") + " (cost units)";
}
var ledgerState = R.ledger.entries.map(function (e) { return { pre: e.preimage, status: "unchecked" }; });
var tampered = -1;
function drawTicker(upto) {
  var t = $("ticker"); t.textContent = "";
  R.ledger.entries.forEach(function (e, i) {
    if (i > upto) return;
    var st = ledgerState[i].status, row = el("div", "row" + (i === upto ? " on" : "") + (st === "bad" ? " bad" : st === "good" ? " good" : ""));
    row.textContent = "#" + e.i + " " + e.kind + "  " + e.hash.slice(0, 16) + "…  ← " + e.prev.slice(0, 8) + "…" + (st === "bad" ? "  ✗ BROKEN" : st === "good" ? "  ✓" : "");
    t.appendChild(row);
  });
  t.scrollTop = t.scrollHeight;
}
function verify() {
  var prev = R.ledger.genesis, firstBad = -1;
  R.ledger.entries.forEach(function (e, i) {
    var pre = ledgerState[i].pre, ok = pre.indexOf(e.prev + "|" + e.kind + "|" + e.i + "|") === 0 && e.prev === prev && sha256(pre) === e.hash;
    if (!ok && firstBad < 0) firstBad = i;
    ledgerState[i].status = ok && firstBad < 0 ? "good" : "bad"; prev = e.hash;
  });
  var out = $("verifyout"); out.textContent = "";
  if (firstBad < 0 && prev === R.ledger.head) out.appendChild(el("div", "okt", "✓ All " + R.ledger.entries.length + " entries re-hashed in this browser; chain intact; head " + R.ledger.head.slice(0, 16) + "…"));
  else out.appendChild(el("div", "badt", "✗ Chain broken at entry #" + (firstBad < 0 ? "head" : R.ledger.entries[firstBad].i) + ": that entry and every later one no longer verify."));
  drawTicker(R.steps[cur].ledger_entry);
}
$("verify").onclick = verify;
$("tamper").onclick = function () {
  var i = Math.min(R.ledger.entries.length - 1, Math.max(0, R.steps[cur].ledger_entry)); tampered = i;
  var pre = ledgerState[i].pre, cut = pre.indexOf("|", pre.indexOf("|", pre.indexOf("|") + 1) + 1) + 1, body = pre.slice(cut);
  var nb = body.replace(/\d/, function (d) { return d === "9" ? "1" : "9"; }); if (nb === body) nb = body + " ";
  ledgerState[i].pre = pre.slice(0, cut) + nb; verify();
};
$("reset").onclick = function () { tampered = -1; ledgerState.forEach(function (s, i) { s.pre = R.ledger.entries[i].preimage; s.status = "unchecked"; }); $("verifyout").textContent = ""; drawTicker(R.steps[cur].ledger_entry); };

/* ---------- playback ---------- */
var cur = 0, playing = false, timer = null, flashT = null;
var slider = $("slider"); slider.max = R.steps.length - 1;
function setStep(k) {
  cur = k; var s = R.steps[k]; slider.value = k;
  $("stepno").textContent = "view " + (k + 1) + " / " + R.steps.length + (s.cid >= 0 ? "  (candidate " + s.cid + ")" : "  (initial view)");
  frus.forEach(function (f, i) { if (!f) return; f.visible = i <= k; f.material.color.setHex(i === k ? 0xd29922 : 0x58a6ff); f.material.opacity = i === k ? 1 : 0.45; });
  var prevC = k > 0 ? R.steps[k - 1].contradiction : null, flash = !!s.contradiction && s.contradiction !== prevC;
  paint(k, flash); showCands(k); drawBars(s); drawSpend(s); drawTicker(s.ledger_entry);
  var dEl = $("decision"); dEl.textContent = s.decision + (s.open_set && s.open_set.state === "UNFAMILIAR" ? "  (unfamiliar part)" : ""); dEl.className = s.decision;
  $("reasons").textContent = (s.reasons || []).join(" · ") + (s.contradiction ? "  ⚠ contradiction: " + s.contradiction : "");
  if (flash) { $("flash").classList.add("on"); clearTimeout(flashT); flashT = setTimeout(function () { $("flash").classList.remove("on"); paint(cur, false); }, 1100); }
  if (s.camera && performance.now() - userTouched > 4000) { var c = s.camera.center; rig.taz = Math.atan2(c[0], c[2]); rig.tel = Math.max(-0.2, Math.min(1.0, Math.atan2(c[1], Math.hypot(c[0], c[2])) + 0.18)); }
  var fin = $("final"); if (k === R.steps.length - 1) { showFinal(); } else { fin.classList.remove("on"); }
}
function showFinal() {
  var f = R.final, fin = $("final"); fin.textContent = "";
  fin.style.borderColor = f.decision === "ACCEPT" ? "#3fb950" : f.decision === "ABSTAIN" ? "#d29922" : "#58a6ff";
  var big = el("div", "big " + f.decision, f.decision + (f.accepted_class ? " · " + f.accepted_class : "")); fin.appendChild(big);
  fin.appendChild(el("div", "sm", "after " + R.steps.length + " views, spend " + f.spent + (f.reasons.length ? " · " + f.reasons.join(" · ") : "")));
  fin.appendChild(el("div", "sm", "REPLAY of a recorded session · development scope · confidence values are unvalidated"));
  fin.classList.add("on");
}
function tick() { if (!playing) return; if (cur < R.steps.length - 1) { setStep(cur + 1); timer = setTimeout(tick, +$("speed").value); } else { playing = false; $("play").innerHTML = "&#9654;"; } }
$("play").onclick = function () { if (playing) { playing = false; clearTimeout(timer); $("play").innerHTML = "&#9654;"; return; } if (cur >= R.steps.length - 1) setStep(0); playing = true; $("play").innerHTML = "&#10074;&#10074;"; timer = setTimeout(tick, 400); };
slider.oninput = function () { playing = false; clearTimeout(timer); $("play").innerHTML = "&#9654;"; setStep(+slider.value); };

function loop() {
  var k = 0.06; rig.az += (rig.taz - rig.az) * k; rig.el += (rig.tel - rig.el) * k; rig.dist += (rig.tdist - rig.dist) * k;
  placeCam(); renderer.render(scene, cam); requestAnimationFrame(loop);
}
setStep(0); loop();
window.__rhan = { setStep: setStep, verify: verify, state: function () { return { cur: cur, ledger: ledgerState.map(function (s) { return s.status; }) }; } };
})();
