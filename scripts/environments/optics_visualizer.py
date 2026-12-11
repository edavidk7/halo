#!/usr/bin/env python3
"""Interactive 3D web visualizer for the Halo 3D Optical Black-Box environment.

Run on the host (Python 3.12 + numpy, no torch needed) or inside the Halo container:
    python3 scripts/environments/optics_visualizer.py --port 8765
"""

import argparse
import json
import pathlib
import sys
import types
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np

# Allow running directly on a host without torch by stubbing only the top-level package namespaces.
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
try:
    import torch  # noqa: F401
except ModuleNotFoundError:
    for _mod_name, _rel in (
        ("halo", "halo"),
        ("halo.environments", "halo/environments"),
        ("halo.environments.tasks", "halo/environments/tasks"),
    ):
        if _mod_name not in sys.modules:
            _pkg = types.ModuleType(_mod_name)
            _pkg.__path__ = [str(_REPO_ROOT / _rel)]
            sys.modules[_mod_name] = _pkg

from halo.environments.tasks.optics.elements import OpticalBlackBoxSpec  # noqa: E402
from halo.environments.tasks.optics.generator import Difficulty, generate_optical_box  # noqa: E402
from halo.environments.tasks.optics.simulator import LaserExperiment, trace_experiment_with_rays  # noqa: E402

_BUDGETS: dict[Difficulty, int] = {"easy": 12, "medium": 16, "hard": 20}


class _LabState:
    def __init__(self) -> None:
        self.spec: OpticalBlackBoxSpec = generate_optical_box(seed=42, difficulty="medium")
        self.seed: int = 42
        self.difficulty: Difficulty = "medium"
        self.rng: np.random.Generator = np.random.default_rng(42)
        self.uncovered: bool = False
        self.shots_taken: int = 0
        self.last_trace: dict[str, Any] | None = None

    def sample(self, difficulty: Difficulty, seed: int) -> dict[str, Any]:
        self.difficulty = difficulty
        self.seed = seed
        self.spec = generate_optical_box(seed=seed, difficulty=difficulty)
        self.rng = np.random.default_rng(seed + 1337)
        self.uncovered = False
        self.shots_taken = 0
        self.last_trace = None
        return self.summary()

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "seed": self.seed,
            "difficulty": self.difficulty,
            "noise_level": self.spec.noise_level,
            "cube_half_width_mm": self.spec.cube_half_width_mm,
            "max_experiments": _BUDGETS[self.difficulty],
            "shots_taken": self.shots_taken,
            "uncovered": self.uncovered,
        }
        if self.uncovered:
            out["spec"] = self.spec.to_dict()
        return out


_STATE = _LabState()

_HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Halo 3D Optical Black-Box Lab</title>
<style>
  :root {
    --bg: #0b0e14;
    --panel: #131823;
    --card: #1a2130;
    --border: #283247;
    --text: #e6edf7;
    --muted: #8b9bb4;
    --accent: #38bdf8;
    --danger: #f43f5e;
    --success: #22c55e;
    --warn: #f59e0b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: Inter, system-ui, -apple-system, sans-serif;
    background: var(--bg); color: var(--text);
    display: grid; grid-template-columns: 1fr 430px; height: 100vh; overflow: hidden;
  }
  #viewport { position: relative; width: 100%; height: 100%; overflow: hidden; }
  #hud {
    position: absolute; top: 14px; left: 16px; pointer-events: none;
    display: flex; flex-direction: column; gap: 6px;
  }
  .badge-row { display: flex; gap: 8px; flex-wrap: wrap; }
  .badge {
    background: rgba(19,24,35,0.86); border: 1px solid var(--border);
    padding: 5px 10px; border-radius: 6px; font-size: 12px; color: var(--text);
    backdrop-filter: blur(6px);
  }
  .badge b { color: var(--accent); }
  #hint {
    position: absolute; bottom: 12px; left: 16px; font-size: 12px; color: var(--muted);
    background: rgba(19,24,35,0.75); padding: 5px 10px; border-radius: 6px;
    border: 1px solid var(--border); pointer-events: none;
  }
  #inspector {
    position: absolute; bottom: 48px; left: 16px; max-width: 340px;
    background: rgba(19,24,35,0.94); border: 1px solid var(--accent);
    border-radius: 10px; padding: 12px 14px; display: none;
    backdrop-filter: blur(8px); box-shadow: 0 10px 28px rgba(0,0,0,0.45);
  }
  #inspector-header {
    display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 6px;
  }
  #inspector-title { font-size: 14px; font-weight: 700; color: var(--accent); }
  #inspector-close {
    background: transparent; border: none; color: var(--muted); font-size: 15px;
    padding: 0 4px; cursor: pointer;
  }
  #inspector-close:hover { color: var(--text); background: transparent; }
  #inspector-desc { font-size: 12px; color: var(--text); line-height: 1.45; margin-bottom: 8px; }
  #inspector-params {
    font-size: 11px; font-family: ui-monospace, monospace; color: #cbd5e1;
    background: #0b0e14; border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px;
  }
  .slot-item.selected { border-color: var(--accent); background: #16243a; }
  #sidebar {
    background: var(--panel); border-left: 1px solid var(--border);
    display: flex; flex-direction: column; overflow-y: auto; padding: 14px; gap: 12px;
  }
  h2 { margin: 0 0 8px 0; font-size: 13px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px;
  }
  .row { display: flex; gap: 8px; align-items: center; margin-bottom: 8px; flex-wrap: wrap; }
  .row:last-child { margin-bottom: 0; }
  button {
    background: #232d42; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 10px; font-size: 12px; font-weight: 600;
    cursor: pointer; transition: 0.15s;
  }
  button:hover { border-color: var(--accent); background: #2a3750; }
  button.active { background: var(--accent); color: #08101c; border-color: var(--accent); }
  button.primary { background: var(--accent); color: #08101c; border-color: var(--accent); flex: 1; padding: 9px; font-size: 13px; }
  button.primary:hover { filter: brightness(1.1); }
  button.uncover { background: #3b1d2e; border-color: var(--danger); color: #fda4af; flex: 1; padding: 8px; }
  button.uncover.is-open { background: #143627; border-color: var(--success); color: #86efac; }
  label { font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; width: 100%; margin-bottom: 2px; }
  label span { color: var(--text); font-family: ui-monospace, monospace; }
  input[type=range] { width: 100%; accent-color: var(--accent); margin: 0 0 6px 0; }
  input[type=number], select {
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 5px 8px; font-size: 12px;
  }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .ports-grid { display: grid; grid-template-columns: repeat(6, 1fr); gap: 5px; width: 100%; }
  #detector-canvas {
    width: 100%; height: 220px; background: #07090e; border: 1px solid var(--border);
    border-radius: 8px; display: block;
  }
  pre {
    margin: 6px 0 0 0; background: #07090e; border: 1px solid var(--border);
    border-radius: 6px; padding: 8px; font-size: 11px; color: #cbd5e1;
    max-height: 170px; overflow: auto; white-space: pre-wrap;
  }
  .slot-list { display: grid; grid-template-columns: 1fr; gap: 4px; font-size: 12px; font-family: ui-monospace, monospace; }
  .slot-item {
    display: flex; justify-content: space-between; gap: 8px; padding: 4px 6px;
    background: #0e131e; border-radius: 5px; border: 1px solid #1f293d;
  }
  .slot-item.empty { opacity: 0.45; }
  .slot-name { color: var(--accent); font-weight: 700; min-width: 56px; }
</style>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
</head>
<body>
  <div id="viewport">
    <div id="hud">
      <div class="badge-row">
        <div class="badge">Halo <b>3D Optical Black-Box</b></div>
        <div class="badge">Difficulty: <b id="hud-diff">medium</b></div>
        <div class="badge">Seed: <b id="hud-seed">42</b></div>
        <div class="badge">Shots: <b id="hud-shots">0 / 16</b></div>
        <div class="badge">State: <b id="hud-state">SEALED</b></div>
      </div>
    </div>
    <div id="inspector">
      <div id="inspector-header">
        <div id="inspector-title">Element</div>
        <button id="inspector-close" title="Close">&times;</button>
      </div>
      <div id="inspector-desc"></div>
      <div id="inspector-params"></div>
    </div>
    <div id="hint">Drag to orbit · Scroll to zoom · Right-drag to pan · Click any element when uncovered · Axes: X (red), Y (green), Z (blue)</div>
  </div>

  <div id="sidebar">
    <div class="card">
      <h2>1. Dataset Sampler</h2>
      <div class="row">
        <button class="diff-btn" data-diff="easy">Easy</button>
        <button class="diff-btn active" data-diff="medium">Medium</button>
        <button class="diff-btn" data-diff="hard">Hard</button>
        <input id="seed-input" type="number" value="42" style="width:82px" title="Random seed" />
        <button id="random-btn">Random</button>
      </div>
      <div class="row">
        <button id="sample-btn" class="primary">Sample Box</button>
        <button id="uncover-btn" class="uncover">Uncover Box</button>
      </div>
    </div>

    <div class="card">
      <h2>2. Laser &amp; Detector Controls</h2>
      <label>Input Port</label>
      <div class="ports-grid" style="margin-bottom:8px">
        <button class="port-btn active" data-port="+x">+x</button>
        <button class="port-btn" data-port="-x">-x</button>
        <button class="port-btn" data-port="+y">+y</button>
        <button class="port-btn" data-port="-y">-y</button>
        <button class="port-btn" data-port="+z">+z</button>
        <button class="port-btn" data-port="-z">-z</button>
      </div>

      <label>Wavelength <span id="val-wl">650 nm</span></label>
      <div class="row" style="margin-bottom:4px">
        <button class="wl-btn" data-wl="450" style="color:#60a5fa">450nm Blue</button>
        <button class="wl-btn" data-wl="532" style="color:#4ade80">532nm Green</button>
        <button class="wl-btn active" data-wl="650" style="color:#f87171">650nm Red</button>
      </div>
      <input id="wl-slider" type="range" min="400" max="700" step="1" value="650" />

      <div class="grid2">
        <div>
          <label>Offset u <span id="val-ou">0.0 mm</span></label>
          <input id="ou-slider" type="range" min="-11" max="11" step="0.5" value="0" />
        </div>
        <div>
          <label>Offset v <span id="val-ov">0.0 mm</span></label>
          <input id="ov-slider" type="range" min="-11" max="11" step="0.5" value="0" />
        </div>
        <div>
          <label>Tilt u <span id="val-au">0°</span></label>
          <input id="au-slider" type="range" min="-30" max="30" step="1" value="0" />
        </div>
        <div>
          <label>Tilt v <span id="val-av">0°</span></label>
          <input id="av-slider" type="range" min="-30" max="30" step="1" value="0" />
        </div>
      </div>

      <div class="grid2" style="margin-top:4px">
        <div>
          <label>Polarization</label>
          <select id="pol-mode" style="width:100%">
            <option value="linear" selected>Linear</option>
            <option value="circular_right">Circular (R)</option>
            <option value="circular_left">Circular (L)</option>
            <option value="unpolarized">Unpolarized</option>
          </select>
        </div>
        <div>
          <label>Pol Angle <span id="val-pa">0°</span></label>
          <input id="pa-slider" type="range" min="0" max="180" step="5" value="0" />
        </div>
      </div>

      <div class="grid2" style="margin-top:4px">
        <div>
          <label>Screen Dist L <span id="val-sd">100 mm</span></label>
          <input id="sd-slider" type="range" min="20" max="300" step="10" value="100" />
        </div>
        <div>
          <label>
            <span><input id="an-enable" type="checkbox" /> Analyzer</span>
            <span id="val-an">off</span>
          </label>
          <input id="an-slider" type="range" min="0" max="180" step="5" value="0" disabled />
        </div>
      </div>

      <div class="row" style="margin-top:8px">
        <button id="fire-btn" class="primary">Fire Laser</button>
        <button id="reset-beam-btn">Reset Aim</button>
      </div>
    </div>

    <div class="card">
      <h2>3. External Detector Readout (2D Screen)</h2>
      <div class="row" id="exit-port-tabs" style="margin-bottom:6px"></div>
      <canvas id="detector-canvas" width="380" height="220"></canvas>
      <pre id="obs-json">Click "Fire Laser" to take a measurement.</pre>
    </div>

    <div class="card" id="truth-card" style="display:none">
      <h2>4. Ground Truth (Uncovered)</h2>
      <div class="slot-list" id="truth-list"></div>
    </div>
  </div>

<script>
const PORT_FRAMES = {
  "+x": { n: [1,0,0], u: [0,1,0], v: [0,0,1] },
  "-x": { n: [-1,0,0], u: [0,-1,0], v: [0,0,1] },
  "+y": { n: [0,1,0], u: [-1,0,0], v: [0,0,1] },
  "-y": { n: [0,-1,0], u: [1,0,0], v: [0,0,1] },
  "+z": { n: [0,0,1], u: [1,0,0], v: [0,1,0] },
  "-z": { n: [0,0,-1], u: [1,0,0], v: [0,-1,0] },
};

function wavelengthToHex(nm) {
  let r=0, g=0, b=0;
  if (nm < 440) { r = -(nm-440)/(440-380); b = 1; }
  else if (nm < 490) { g = (nm-440)/(490-440); b = 1; }
  else if (nm < 510) { g = 1; b = -(nm-510)/(510-490); }
  else if (nm < 580) { r = (nm-510)/(580-510); g = 1; }
  else if (nm < 645) { r = 1; g = -(nm-645)/(645-580); }
  else { r = 1; }
  const toByte = x => Math.round(Math.max(0, Math.min(1, x)) * 255);
  return (toByte(r) << 16) | (toByte(g) << 8) | toByte(b);
}
function wavelengthToCss(nm) {
  return "#" + wavelengthToHex(nm).toString(16).padStart(6, "0");
}

// --- Three.js Scene ---
const container = document.getElementById("viewport");
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0e14);

const camera = new THREE.PerspectiveCamera(42, container.clientWidth / container.clientHeight, 1, 2000);
camera.position.set(175, 135, 195);
camera.up.set(0, 0, 1); // Z-up physics coordinates!

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(container.clientWidth, container.clientHeight);
renderer.setPixelRatio(window.devicePixelRatio);
container.appendChild(renderer.domElement);

const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;

scene.add(new THREE.AmbientLight(0xffffff, 0.7));
const dirLight = new THREE.DirectionalLight(0xffffff, 0.85);
dirLight.position.set(160, 120, 220);
scene.add(dirLight);
const dirLight2 = new THREE.DirectionalLight(0x7dd3fc, 0.35);
dirLight2.position.set(-140, -100, -120);
scene.add(dirLight2);

// World axes helper
const axes = new THREE.AxesHelper(95);
scene.add(axes);

// Floor grid below cube
const grid = new THREE.GridHelper(320, 16, 0x1e293b, 0x131a26);
grid.rotation.x = Math.PI / 2;
grid.position.z = -52;
scene.add(grid);

// Black-box cube shell
const cubeGeo = new THREE.BoxGeometry(100, 100, 100);
const cubeMat = new THREE.MeshStandardMaterial({
  color: 0x111622, roughness: 0.75, metalness: 0.25, transparent: true, opacity: 0.96, side: THREE.DoubleSide
});
const cubeMesh = new THREE.Mesh(cubeGeo, cubeMat);
scene.add(cubeMesh);

const cubeEdges = new THREE.LineSegments(
  new THREE.EdgesGeometry(cubeGeo),
  new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.55 })
);
scene.add(cubeEdges);

// Port rings and floating labels
function makeTextSprite(text, color="#38bdf8") {
  const c = document.createElement("canvas");
  c.width = 128; c.height = 64;
  const ctx = c.getContext("2d");
  ctx.font = "bold 36px ui-monospace, monospace";
  ctx.fillStyle = color;
  ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.fillText(text, 64, 32);
  const tex = new THREE.CanvasTexture(c);
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true }));
  sp.scale.set(22, 11, 1);
  return sp;
}

const portGroup = new THREE.Group();
scene.add(portGroup);
for (const [pname, f] of Object.entries(PORT_FRAMES)) {
  const ring = new THREE.Mesh(
    new THREE.RingGeometry(11.2, 12.6, 36),
    new THREE.MeshBasicMaterial({ color: 0x38bdf8, side: THREE.DoubleSide })
  );
  const n = new THREE.Vector3(...f.n);
  ring.position.copy(n.clone().multiplyScalar(50.3));
  ring.lookAt(n.clone().multiplyScalar(100));
  portGroup.add(ring);

  const label = makeTextSprite(pname);
  label.position.copy(n.clone().multiplyScalar(61));
  portGroup.add(label);
}

const internalElementsGroup = new THREE.Group();
const externalRaysGroup = new THREE.Group();
const internalRaysGroup = new THREE.Group();
const screensGroup = new THREE.Group();
scene.add(internalElementsGroup);
scene.add(externalRaysGroup);
scene.add(internalRaysGroup);
scene.add(screensGroup);

function clearGroup(g) {
  while (g.children.length > 0) {
    const ch = g.children[0];
    g.remove(ch);
    if (ch.geometry) ch.geometry.dispose();
  }
}

function addRayCylinder(group, start, end, colorHex, powerMw) {
  const p0 = new THREE.Vector3(...start);
  const p1 = new THREE.Vector3(...end);
  const diff = p1.clone().sub(p0);
  const len = diff.length();
  if (len < 0.05) return;
  const radius = Math.max(0.45, Math.min(1.5, 0.45 + 0.9 * Math.sqrt(Math.max(0, powerMw) / 10)));
  const geo = new THREE.CylinderGeometry(radius, radius, len, 10);
  const mat = new THREE.MeshBasicMaterial({
    color: colorHex, transparent: true, opacity: Math.max(0.28, Math.min(0.95, 0.25 + 0.7 * (powerMw / 10)))
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.copy(p0.clone().add(p1).multiplyScalar(0.5));
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), diff.normalize());
  group.add(mesh);
}

function describeElement(slotName, elem) {
  const kind = elem.kind;
  if (kind === "mirror") {
    return {
      title: `Flat Double-Sided Mirror (${slotName})`,
      desc: "Reflects incoming beams symmetrically across its surface normal with a π phase shift on s-polarization, coupling orthogonal optical axes.",
    };
  }
  if (kind === "beamsplitter") {
    const rPct = Math.round((elem.reflectance ?? 0.5) * 100);
    return {
      title: `Non-Polarizing Beamsplitter (${slotName})`,
      desc: `Splits every incident beam into two paths: ${rPct}% reflected across the normal and ${100 - rPct}% transmitted straight through, independent of polarization.`,
    };
  }
  if (kind === "polarizing_beamsplitter") {
    return {
      title: `Polarizing Beamsplitter — PBS (${slotName})`,
      desc: "Separates orthogonal linear polarizations: transmits p-polarized light (in the plane of incidence) straight through and reflects s-polarized light (perpendicular to the plane of incidence).",
    };
  }
  if (kind === "prism") {
    return {
      title: `Equilateral Dispersive Prism (${slotName})`,
      desc: "60° optical glass prism with Cauchy dispersion (n ≈ 1.525 at 450 nm blue, 1.515 at 650 nm red). Refracts shorter wavelengths more strongly than longer wavelengths and can exhibit total internal reflection.",
    };
  }
  if (kind === "lens") {
    const isConvex = (elem.focal_length_mm || 0) > 0;
    return {
      title: `${isConvex ? "Convex (Converging)" : "Concave (Diverging)"} Spherical Lens (port ${slotName})`,
      desc: isConvex
        ? "Thin positive-focal-length lens that bends off-axis parallel rays toward the optical axis and focuses collimated Gaussian beams to a waist."
        : "Thin negative-focal-length lens that bends off-axis parallel rays away from the optical axis and increases beam divergence.",
    };
  }
  if (kind === "polarizer") {
    return {
      title: `Linear Polarizer (port ${slotName})`,
      desc: "Projects the transverse electric field onto its transmission axis (Malus's law: I = I₀ cos²Δθ). Blocks light polarized perpendicular to its axis.",
    };
  }
  if (kind === "waveplate") {
    const isQwp = Math.abs((elem.retardance_deg ?? 180) - 90) < 1;
    return {
      title: `${isQwp ? "Quarter-Wave Plate (λ/4)" : "Half-Wave Plate (λ/2)"} (port ${slotName})`,
      desc: isQwp
        ? "Introduces a 90° phase shift between fast and slow axes. Converts 45° linear polarization into circular polarization (DoLP → 0) without losing power."
        : "Introduces a 180° phase shift between fast and slow axes. Rotates linear polarization by 2θ relative to the fast axis without attenuating intensity.",
    };
  }
  if (kind === "single_slit") {
    return {
      title: `Single Thin Slit (port ${slotName})`,
      desc: "Produces a 1D Fraunhofer sinc² diffraction pattern spreading perpendicular to the slit axis, with central lobe width 2(λ/a)·B and secondary maxima at ±1.43 and ±2.46 (λ/a)·B.",
    };
  }
  if (kind === "diffraction_grating") {
    return {
      title: `Transmission Diffraction Grating (port ${slotName})`,
      desc: "Splits the beam into discrete 3D diffraction orders (m = 0, ±1, ±2) perpendicular to the groove direction following sin θₘ = sin θ₀ + mλ/p (red bends more than blue).",
    };
  }
  if (kind === "pinhole") {
    return {
      title: `Circular Pinhole Aperture (port ${slotName})`,
      desc: "Attenuates the beam by aperture overlap and produces a circular 2D Airy diffraction pattern with central disk and first bright ring at radius 1.635 (λ/D)·B.",
    };
  }
  return { title: `${kind} (${slotName})`, desc: "Optical element inside the black-box." };
}

function tagInteractive(obj, slotName, elem) {
  obj.traverse(node => {
    node.userData.slotInfo = { slotName, elem };
  });
}

function showElementInspector(slotName, elem) {
  const info = describeElement(slotName, elem);
  document.getElementById("inspector-title").textContent = info.title;
  document.getElementById("inspector-desc").textContent = info.desc;
  const params = Object.entries(elem)
    .filter(([k]) => k !== "kind")
    .map(([k, v]) => `${k}: ${JSON.stringify(v)}`)
    .join("\n");
  document.getElementById("inspector-params").textContent = params || "No extra parameters";
  document.getElementById("inspector").style.display = "block";
  document.querySelectorAll(".slot-item").forEach(el => {
    el.classList.toggle("selected", el.dataset.slot === slotName);
  });
}

document.getElementById("inspector-close").onclick = () => {
  document.getElementById("inspector").style.display = "none";
  document.querySelectorAll(".slot-item").forEach(el => el.classList.remove("selected"));
};

function buildInternalElements(spec) {
  clearGroup(internalElementsGroup);
  if (!spec) return;

  // Center element
  const c = spec.center;
  if (c && c.kind !== "empty") {
    if (c.kind === "prism") {
      const side = c.side_length_mm || 24;
      const R = side / Math.sqrt(3);
      const shape = new THREE.Shape();
      const baseDeg = c.orientation_deg || 0;
      for (let k = 0; k < 3; k++) {
        const a = ((baseDeg + 60 + k * 120) * Math.PI) / 180;
        const x = R * Math.cos(a), y = R * Math.sin(a);
        if (k === 0) shape.moveTo(x, y); else shape.lineTo(x, y);
      }
      shape.closePath();
      const geo = new THREE.ExtrudeGeometry(shape, { depth: 32, bevelEnabled: false });
      geo.translate(0, 0, -16);
      const mesh = new THREE.Mesh(geo, new THREE.MeshPhysicalMaterial({
        color: 0x93c5fd, transparent: true, opacity: 0.45, roughness: 0.1, metalness: 0.1, side: THREE.DoubleSide
      }));
      if (c.prism_axis === "y") mesh.rotation.x = Math.PI / 2;
      else if (c.prism_axis === "x") mesh.rotation.y = Math.PI / 2;
      tagInteractive(mesh, "center", c);
      internalElementsGroup.add(mesh);
    } else if (c.normal) {
      const n = new THREE.Vector3(...c.normal).normalize();
      const color = c.kind === "mirror" ? 0xe2e8f0 : (c.kind === "polarizing_beamsplitter" ? 0xa78bfa : 0x2dd4bf);
      const op = c.kind === "mirror" ? 0.92 : 0.48;
      const plate = new THREE.Mesh(
        new THREE.CylinderGeometry(16, 16, 1.4, 32),
        new THREE.MeshStandardMaterial({ color, metalness: 0.7, roughness: 0.15, transparent: true, opacity: op })
      );
      plate.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), n);
      tagInteractive(plate, "center", c);
      internalElementsGroup.add(plate);
    }
  }

  // Port elements
  for (const [pname, elem] of Object.entries(spec.ports || {})) {
    if (!elem || elem.kind === "empty") continue;
    const f = PORT_FRAMES[pname];
    const n = new THREE.Vector3(...f.n);
    const u = new THREE.Vector3(...f.u);
    const v = new THREE.Vector3(...f.v);
    const pos = n.clone().multiplyScalar(elem.distance_mm || 25)
      .add(u.clone().multiplyScalar(elem.center_u_mm || 0))
      .add(v.clone().multiplyScalar(elem.center_v_mm || 0));

    const g = new THREE.Group();
    g.position.copy(pos);
    const m = new THREE.Matrix4().makeBasis(u, v, n);
    g.quaternion.setFromRotationMatrix(m);

    if (elem.kind === "lens") {
      const isConvex = (elem.focal_length_mm || 100) > 0;
      const mesh = new THREE.Mesh(
        new THREE.CylinderGeometry(11.5, 11.5, isConvex ? 2.6 : 1.4, 28),
        new THREE.MeshStandardMaterial({
          color: isConvex ? 0x38bdf8 : 0xf59e0b, transparent: true, opacity: 0.45, roughness: 0.1
        })
      );
      mesh.rotation.x = Math.PI / 2;
      g.add(mesh);
    } else if (elem.kind === "polarizer" || elem.kind === "waveplate") {
      const col = elem.kind === "polarizer" ? 0xfbbf24 : 0xe879f9;
      const disc = new THREE.Mesh(
        new THREE.RingGeometry(0.5, 11.5, 28),
        new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.35, side: THREE.DoubleSide })
      );
      g.add(disc);
      const ang = ((elem.angle_deg || 0) * Math.PI) / 180;
      const bar = new THREE.Mesh(
        new THREE.BoxGeometry(20, 0.9, 0.8),
        new THREE.MeshBasicMaterial({ color: col })
      );
      bar.rotation.z = ang;
      g.add(bar);
    } else if (elem.kind === "single_slit" || elem.kind === "diffraction_grating" || elem.kind === "pinhole") {
      const col = elem.kind === "diffraction_grating" ? 0x22d3ee : 0x64748b;
      const plate = new THREE.Mesh(
        new THREE.CircleGeometry(11.5, 28),
        new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: elem.kind === "diffraction_grating" ? 0.38 : 0.72, side: THREE.DoubleSide })
      );
      g.add(plate);
      if (elem.kind === "single_slit") {
        const slit = new THREE.Mesh(new THREE.BoxGeometry(18, 1.2, 1.0), new THREE.MeshBasicMaterial({ color: 0xffffff }));
        slit.rotation.z = ((elem.angle_deg || 0) * Math.PI) / 180;
        g.add(slit);
      } else if (elem.kind === "pinhole") {
        const hole = new THREE.Mesh(new THREE.CircleGeometry(2.0, 16), new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide }));
        hole.position.z = 0.2;
        g.add(hole);
      } else {
        const ang = ((elem.angle_deg || 0) * Math.PI) / 180;
        for (let k = -3; k <= 3; k++) {
          const line = new THREE.Mesh(new THREE.BoxGeometry(18, 0.35, 0.6), new THREE.MeshBasicMaterial({ color: 0x67e8f9 }));
          line.rotation.z = ang;
          line.position.set(-Math.sin(ang) * k * 2.5, Math.cos(ang) * k * 2.5, 0.2);
          g.add(line);
        }
      }
    }
    tagInteractive(g, pname, elem);
    internalElementsGroup.add(g);
  }
}

function renderScreens(obs, screenDist) {
  clearGroup(screensGroup);
  if (!obs || !obs.ports) return;
  for (const pname of Object.keys(obs.ports)) {
    const f = PORT_FRAMES[pname];
    const n = new THREE.Vector3(...f.n);
    const u = new THREE.Vector3(...f.u);
    const v = new THREE.Vector3(...f.v);
    const scr = new THREE.Mesh(
      new THREE.PlaneGeometry(120, 120),
      new THREE.MeshBasicMaterial({ color: 0x1e293b, transparent: true, opacity: 0.32, side: THREE.DoubleSide })
    );
    scr.position.copy(n.clone().multiplyScalar(50 + screenDist));
    const m = new THREE.Matrix4().makeBasis(u, v, n);
    scr.quaternion.setFromRotationMatrix(m);
    screensGroup.add(scr);
  }
}

function setUncoveredVisual(uncovered, spec, internalSegs) {
  cubeMat.opacity = uncovered ? 0.08 : 0.96;
  cubeMat.depthWrite = !uncovered;
  internalElementsGroup.visible = uncovered;
  internalRaysGroup.visible = uncovered;
  document.getElementById("hud-state").textContent = uncovered ? "UNCOVERED" : "SEALED";
  const btn = document.getElementById("uncover-btn");
  btn.textContent = uncovered ? "Seal Box" : "Uncover Box";
  btn.classList.toggle("is-open", uncovered);

  const truthCard = document.getElementById("truth-card");
  if (uncovered && spec) {
    buildInternalElements(spec);
    if (internalSegs) {
      clearGroup(internalRaysGroup);
      for (const seg of internalSegs) {
        addRayCylinder(internalRaysGroup, seg.start, seg.end, wavelengthToHex(seg.wavelength_nm), seg.power_mw);
      }
    }
    truthCard.style.display = "block";
    const list = document.getElementById("truth-list");
    list.innerHTML = "";
    const addRow = (name, obj) => {
      const div = document.createElement("div");
      div.className = "slot-item" + (obj.kind === "empty" ? " empty" : "");
      div.dataset.slot = name;
      const details = Object.entries(obj).filter(([k]) => k !== "kind").map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(" ");
      div.innerHTML = `<span class="slot-name">${name}</span><span><b>${obj.kind}</b> ${details}</span>`;
      if (obj.kind !== "empty") {
        div.style.cursor = "pointer";
        div.onclick = () => showElementInspector(name, obj);
      }
      list.appendChild(div);
    };
    addRow("center", spec.center);
    for (const p of ["+x", "-x", "+y", "-y", "+z", "-z"]) addRow(p, spec.ports[p]);
  } else {
    truthCard.style.display = "none";
    document.getElementById("inspector").style.display = "none";
  }
}

// --- Raycasting for clicking 3D elements when uncovered ---
const raycaster = new THREE.Raycaster();
const pointerNdc = new THREE.Vector2();
let downPos = null;

function pickInternalElement(event) {
  if (!internalElementsGroup.visible) return null;
  const rect = renderer.domElement.getBoundingClientRect();
  pointerNdc.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
  pointerNdc.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointerNdc, camera);
  const hits = raycaster.intersectObjects(internalElementsGroup.children, true);
  for (const hit of hits) {
    if (hit.object && hit.object.userData && hit.object.userData.slotInfo) {
      return hit.object.userData.slotInfo;
    }
  }
  return null;
}

renderer.domElement.addEventListener("pointerdown", e => {
  downPos = { x: e.clientX, y: e.clientY };
});
renderer.domElement.addEventListener("pointerup", e => {
  if (!downPos) return;
  const dist = Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y);
  downPos = null;
  if (dist > 5) return; // ignore orbit drags
  const picked = pickInternalElement(e);
  if (picked) {
    showElementInspector(picked.slotName, picked.elem);
  }
});
renderer.domElement.addEventListener("pointermove", e => {
  if (!internalElementsGroup.visible) {
    renderer.domElement.style.cursor = "grab";
    return;
  }
  renderer.domElement.style.cursor = pickInternalElement(e) ? "pointer" : "grab";
});

// --- 2D Detector Canvas ---
let lastObs = null;
let selectedExitPort = null;

function drawDetector2D(obs, portName) {
  const canvas = document.getElementById("detector-canvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = "#07090e";
  ctx.fillRect(0, 0, W, H);

  const cx = W / 2, cy = H / 2;
  const scale = Math.min(W, H) / 132; // -60..+60 mm fits with margin

  // Grid & screen border
  ctx.strokeStyle = "#1a2335"; ctx.lineWidth = 1;
  for (let mm = -60; mm <= 60; mm += 20) {
    ctx.beginPath(); ctx.moveTo(cx + mm * scale, cy - 60 * scale); ctx.lineTo(cx + mm * scale, cy + 60 * scale); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(cx - 60 * scale, cy - mm * scale); ctx.lineTo(cx + 60 * scale, cy - mm * scale); ctx.stroke();
  }
  ctx.strokeStyle = "#334155";
  ctx.strokeRect(cx - 60 * scale, cy - 60 * scale, 120 * scale, 120 * scale);

  ctx.fillStyle = "#64748b"; ctx.font = "10px ui-monospace, monospace";
  ctx.fillText("+u (60mm)", cx + 60 * scale - 54, cy - 4);
  ctx.fillText("+v (60mm)", cx + 4, cy - 60 * scale + 12);

  if (!obs || !portName || !obs.ports[portName]) {
    ctx.fillStyle = "#64748b"; ctx.font = "12px sans-serif"; ctx.textAlign = "center";
    ctx.fillText("No beam detected on screen", cx, cy);
    ctx.textAlign = "start";
    return;
  }

  const wl = obs.input.wavelength_nm || 650;
  const col = wavelengthToCss(wl);
  const peaks = obs.ports[portName].peaks || [];
  for (const pk of peaks) {
    const px = cx + pk.u_mm * scale;
    const py = cy - pk.v_mm * scale;
    const rx = Math.max(2.5, (pk.spot_width_u_mm / 2) * scale);
    const ry = Math.max(2.5, (pk.spot_width_v_mm / 2) * scale);
    const alpha = Math.max(0.25, Math.min(1.0, Math.sqrt(pk.intensity_mw / 10)));

    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.ellipse(px, py, rx, ry, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // Polarization double-arrow if linearly polarized
    if (pk.polarization_angle_deg !== null && pk.polarization_angle_deg !== undefined) {
      const rad = (pk.polarization_angle_deg * Math.PI) / 180;
      const len = 12 * pk.degree_of_linear_polarization;
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(px - Math.cos(rad) * len, py + Math.sin(rad) * len);
      ctx.lineTo(px + Math.cos(rad) * len, py - Math.sin(rad) * len);
      ctx.stroke();
    }
  }
}

function updateExitPortTabs(obs) {
  const tabs = document.getElementById("exit-port-tabs");
  tabs.innerHTML = "";
  const ports = Object.keys((obs && obs.ports) || {});
  if (ports.length === 0) {
    selectedExitPort = null;
    drawDetector2D(obs, null);
    return;
  }
  if (!selectedExitPort || !ports.includes(selectedExitPort)) selectedExitPort = ports[0];
  for (const p of ports) {
    const b = document.createElement("button");
    b.textContent = `Exit ${p} (${obs.ports[p].peaks.length})`;
    if (p === selectedExitPort) b.classList.add("active");
    b.onclick = () => { selectedExitPort = p; updateExitPortTabs(obs); };
    tabs.appendChild(b);
  }
  drawDetector2D(obs, selectedExitPort);
}

// --- UI State & API calls ---
let currentDiff = "medium";
let currentPort = "+x";

function bindSlider(id, valId, fmt) {
  const el = document.getElementById(id);
  const out = document.getElementById(valId);
  el.oninput = () => { out.textContent = fmt(el.value); };
}
bindSlider("wl-slider", "val-wl", v => `${v} nm`);
bindSlider("ou-slider", "val-ou", v => `${Number(v).toFixed(1)} mm`);
bindSlider("ov-slider", "val-ov", v => `${Number(v).toFixed(1)} mm`);
bindSlider("au-slider", "val-au", v => `${v}°`);
bindSlider("av-slider", "val-av", v => `${v}°`);
bindSlider("pa-slider", "val-pa", v => `${v}°`);
bindSlider("sd-slider", "val-sd", v => `${v} mm`);
bindSlider("an-slider", "val-an", v => `${v}°`);

document.getElementById("an-enable").onchange = e => {
  const s = document.getElementById("an-slider");
  s.disabled = !e.target.checked;
  document.getElementById("val-an").textContent = e.target.checked ? `${s.value}°` : "off";
};

document.querySelectorAll(".diff-btn").forEach(b => {
  b.onclick = () => {
    document.querySelectorAll(".diff-btn").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    currentDiff = b.dataset.diff;
  };
});

document.querySelectorAll(".port-btn").forEach(b => {
  b.onclick = () => {
    document.querySelectorAll(".port-btn").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    currentPort = b.dataset.port;
  };
});

document.querySelectorAll(".wl-btn").forEach(b => {
  b.onclick = () => {
    document.querySelectorAll(".wl-btn").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    document.getElementById("wl-slider").value = b.dataset.wl;
    document.getElementById("val-wl").textContent = `${b.dataset.wl} nm`;
  };
});

document.getElementById("random-btn").onclick = () => {
  document.getElementById("seed-input").value = Math.floor(Math.random() * 100000);
  sampleBox();
};

document.getElementById("reset-beam-btn").onclick = () => {
  for (const [id, v, vid, txt] of [
    ["ou-slider", 0, "val-ou", "0.0 mm"],
    ["ov-slider", 0, "val-ov", "0.0 mm"],
    ["au-slider", 0, "val-au", "0°"],
    ["av-slider", 0, "val-av", "0°"],
  ]) {
    document.getElementById(id).value = v;
    document.getElementById(vid).textContent = txt;
  }
};

async function sampleBox() {
  const seed = parseInt(document.getElementById("seed-input").value || "0", 10);
  const res = await fetch("/api/sample", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ difficulty: currentDiff, seed }),
  });
  const data = await res.json();
  document.getElementById("hud-diff").textContent = data.difficulty;
  document.getElementById("hud-seed").textContent = data.seed;
  document.getElementById("hud-shots").textContent = `${data.shots_taken} / ${data.max_experiments}`;
  clearGroup(externalRaysGroup);
  clearGroup(internalRaysGroup);
  clearGroup(screensGroup);
  setUncoveredVisual(false, null, null);
  document.getElementById("obs-json").textContent = "New box sampled. Fire laser to measure.";
  updateExitPortTabs(null);
}

async function fireLaser() {
  const anEnabled = document.getElementById("an-enable").checked;
  const payload = {
    port: currentPort,
    offset_u_mm: parseFloat(document.getElementById("ou-slider").value),
    offset_v_mm: parseFloat(document.getElementById("ov-slider").value),
    angle_u_deg: parseFloat(document.getElementById("au-slider").value),
    angle_v_deg: parseFloat(document.getElementById("av-slider").value),
    wavelength_nm: parseFloat(document.getElementById("wl-slider").value),
    polarization_mode: document.getElementById("pol-mode").value,
    polarization_angle_deg: parseFloat(document.getElementById("pa-slider").value),
    screen_distance_mm: parseFloat(document.getElementById("sd-slider").value),
    analyzer_angle_deg: anEnabled ? parseFloat(document.getElementById("an-slider").value) : null,
  };
  const res = await fetch("/api/fire", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  document.getElementById("hud-shots").textContent = `${data.shots_taken} / ${data.max_experiments}`;
  lastObs = data.observation;

  clearGroup(externalRaysGroup);
  for (const seg of data.external_segments || []) {
    addRayCylinder(externalRaysGroup, seg.start, seg.end, wavelengthToHex(seg.wavelength_nm), seg.power_mw);
  }
  clearGroup(internalRaysGroup);
  for (const seg of data.internal_segments || []) {
    addRayCylinder(internalRaysGroup, seg.start, seg.end, wavelengthToHex(seg.wavelength_nm), seg.power_mw);
  }
  renderScreens(lastObs, payload.screen_distance_mm);
  updateExitPortTabs(lastObs);
  document.getElementById("obs-json").textContent = JSON.stringify(lastObs, null, 2);
}

async function toggleUncover() {
  const res = await fetch("/api/uncover", { method: "POST" });
  const data = await res.json();
  setUncoveredVisual(data.uncovered, data.spec || null, data.internal_segments || null);
}

document.getElementById("sample-btn").onclick = sampleBox;
document.getElementById("fire-btn").onclick = fireLaser;
document.getElementById("uncover-btn").onclick = toggleUncover;

window.addEventListener("resize", () => {
  camera.aspect = container.clientWidth / container.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(container.clientWidth, container.clientHeight);
});

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}
animate();
sampleBox();
</script>
</body>
</html>
"""


class _OpticsHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            body = _HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if self.path == "/api/sample":
            data = self._read_json()
            diff = data.get("difficulty", "medium")
            seed = int(data.get("seed", 42))
            self._send_json(_STATE.sample(difficulty=diff, seed=seed))
            return

        if self.path == "/api/fire":
            data = self._read_json()
            exp = LaserExperiment(
                port=data.get("port", "+x"),
                offset_u_mm=float(data.get("offset_u_mm", 0.0)),
                offset_v_mm=float(data.get("offset_v_mm", 0.0)),
                angle_u_deg=float(data.get("angle_u_deg", 0.0)),
                angle_v_deg=float(data.get("angle_v_deg", 0.0)),
                wavelength_nm=float(data.get("wavelength_nm", 650.0)),
                polarization_mode=data.get("polarization_mode", "linear"),
                polarization_angle_deg=float(data.get("polarization_angle_deg", 0.0)),
                screen_distance_mm=float(data.get("screen_distance_mm", 100.0)),
                analyzer_angle_deg=(
                    float(data["analyzer_angle_deg"]) if data.get("analyzer_angle_deg") is not None else None
                ),
            )
            trace = trace_experiment_with_rays(_STATE.spec, exp, rng=_STATE.rng)
            _STATE.shots_taken += 1
            _STATE.last_trace = trace
            payload: dict[str, Any] = {
                "observation": trace["observation"],
                "external_segments": trace["external_segments"],
                "internal_segments": trace["internal_segments"] if _STATE.uncovered else [],
                "shots_taken": _STATE.shots_taken,
                "max_experiments": _BUDGETS[_STATE.difficulty],
            }
            self._send_json(payload)
            return

        if self.path == "/api/uncover":
            _STATE.uncovered = not _STATE.uncovered
            out = _STATE.summary()
            if _STATE.uncovered and _STATE.last_trace is not None:
                out["internal_segments"] = _STATE.last_trace["internal_segments"]
            self._send_json(out)
            return

        self.send_error(HTTPStatus.NOT_FOUND)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive 3D Optical Black-Box Visualizer")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), _OpticsHandler)
    print(f"3D Optical Black-Box Visualizer running at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
