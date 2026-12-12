// The Five 3D Observatory Scenes built in Three.js:
//   1. Cathedral (`cathedral`)  — Layer Traversal & Architecture Tower (decks, MoE router conduits,
//                                 U-Net skip bridges, x0 residual tap, attention head prisms,
//                                 logit probability crown, live streaming telemetry, diff ghost).
//   2. Stream    (`stream`)     — Residual Stream 3D PCA Trajectory (Catmull-Rom ribbons, dual
//                                 base-vs-steered trajectories + displacement vectors, velocity nodes,
//                                 active steering dose arrows).
//   3. Neurons   (`neurons`)    — Neuron Activity 3D Landscape & Interactive Surgery (instanced
//                                 topographic pillar matrix, peak unit spires, click-to-ablate/boost/
//                                 clamp surgical cages/rings, baseline ghost surface).
//   4. Cascade   (`cascade`)    — Space-Time Attention Cathedral (Tokens × Layers × Query Heads,
//                                 animated glowing attention arcs, sliding-window vs global planes,
//                                 head entropy columns).
//   5. Galaxy    (`galaxy`)     — Latent Space 3D Galaxy (soft radial glow starfield from model
//                                 embeddings or imported `latent_project` 3D store, token trajectory
//                                 comet, steering vector arrows, nearest-neighbor constellation links).

import * as THREE from "three";
import { categoryColor, heatColor } from "./palette";
import type { ScenePalette } from "./palette";
import {
  makeEmberStreamMaterial,
  makeFlowTubeMaterial,
  makeGalaxyMaterial,
  makeGoldenWispMaterial,
  makeGridFloor,
  makeHoloGridMaterial,
  makeTextSprite,
} from "./shaders";
import type {
  CameraPreset,
  ExploreMode,
  ExternalLatentCloud,
  FlowLiveFrame,
  FlowReport,
  FlowStep,
  InterventionDraft,
  NeighborLink,
  SelectionTarget,
} from "./types";

export interface PickMeta {
  title: string;
  subtitle: string;
  metrics: { k: string; v: string }[];
  selection: SelectionTarget;
  focusPoint: THREE.Vector3;
}

export interface ChaseWaypoint {
  t: number;
  depthIndex: number;
  label: string;
  sub: string;
  pos: THREE.Vector3;
}

export interface ChaseTrack {
  curve: THREE.CatmullRomCurve3;
  comet: THREE.Group;
  progressMaterials: THREE.ShaderMaterial[];
  waypoints: ChaseWaypoint[];
}

export interface BuiltScene {
  root: THREE.Group;
  animatedMaterials: THREE.ShaderMaterial[];
  /** Raycastable objects; InstancedMesh entries provide per-instance `PickMeta[]`. */
  pickables: THREE.Object3D[];
  instanceMeta: Map<THREE.InstancedMesh, PickMeta[]>;
  defaultCamera: { pos: THREE.Vector3; target: THREE.Vector3 };
  /** Smooth 3rd-person cinematic traversal spline & comet head (updated at 60fps in RAF). */
  chaseTrack?: ChaseTrack;
  dispose: () => void;
}

export interface SceneBuildInput {
  mode: ExploreMode;
  report: FlowReport | null;
  compareReport?: FlowReport | null;
  liveFrames: FlowLiveFrame[];
  step: number;
  depthIndex: number;
  interventions: InterventionDraft[];
  showGhost: boolean;
  showAlternates: boolean;
  showSkips: boolean;
  showLabels: boolean;
  attnThreshold: number;
  classFilter: string | null;
  externalCloud: ExternalLatentCloud | null;
  neighbors: NeighborLink[];
  neighborOrigin: number | null;
  palette: ScenePalette;
  pixelRatio: number;
}

function setPick(obj: THREE.Object3D, meta: PickMeta, pickables: THREE.Object3D[]): void {
  obj.userData.pick = meta;
  pickables.push(obj);
}

function disposeGroup(group: THREE.Object3D): void {
  group.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (mesh.geometry) mesh.geometry.dispose();
    const mat = mesh.material as THREE.Material | THREE.Material[] | undefined;
    if (Array.isArray(mat)) {
      for (const m of mat) {
        disposeMaterial(m);
      }
    } else if (mat) {
      disposeMaterial(mat);
    }
  });
}

function disposeMaterial(m: THREE.Material): void {
  const sm = m as THREE.SpriteMaterial;
  if (sm.map) sm.map.dispose();
  m.dispose();
}

/** Compute camera coordinates for a preset relative to the scene's default framing. */
export function cameraForPreset(
  preset: CameraPreset,
  base: { pos: THREE.Vector3; target: THREE.Vector3 },
  focusPoint?: THREE.Vector3,
): { pos: THREE.Vector3; target: THREE.Vector3 } {
  const t = base.target.clone();
  const dist = base.pos.distanceTo(base.target);
  if (preset === "focus" && focusPoint) {
    const dir = base.pos.clone().sub(base.target).normalize();
    return { pos: focusPoint.clone().addScaledVector(dir, Math.max(4.5, dist * 0.42)), target: focusPoint.clone() };
  }
  if (preset === "top") {
    return { pos: new THREE.Vector3(t.x, t.y + dist * 1.15, t.z + 0.01), target: t };
  }
  if (preset === "front") {
    return { pos: new THREE.Vector3(t.x, t.y + dist * 0.08, t.z + dist * 1.05), target: t };
  }
  if (preset === "side") {
    return { pos: new THREE.Vector3(t.x + dist * 1.05, t.y + dist * 0.12, t.z), target: t };
  }
  return { pos: base.pos.clone(), target: t };
}

/** Normalize a set of 3D coordinates into a balanced cube of radius `scale` (robust to single-step outliers). */
function normalizeBounds(points: [number, number, number][], scale = 5.4, robust = false): { center: [number, number, number]; inv: number } {
  if (!points.length) return { center: [0, 0, 0], inv: 1 };
  if (robust && points.length >= 6) {
    const xs = points.map((p) => p[0]).sort((a, b) => a - b);
    const ys = points.map((p) => p[1]).sort((a, b) => a - b);
    const zs = points.map((p) => p[2]).sort((a, b) => a - b);
    const q = (arr: number[], frac: number) => arr[Math.min(arr.length - 1, Math.max(0, Math.floor(frac * (arr.length - 1))))]!;
    const lo = 0.05;
    const hi = 0.95;
    const minX = q(xs, lo), maxX = q(xs, hi);
    const minY = q(ys, lo), maxY = q(ys, hi);
    const minZ = q(zs, lo), maxZ = q(zs, hi);
    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;
    const cz = (minZ + maxZ) * 0.5;
    const span = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-4);
    return { center: [cx, cy, cz], inv: (scale * 1.85) / span };
  }
  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let minZ = Infinity, maxZ = -Infinity;
  for (const [x, y, z] of points) {
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }
  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  const cz = (minZ + maxZ) * 0.5;
  const span = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-4);
  return { center: [cx, cy, cz], inv: (scale * 2) / span };
}

function mapCoord(pt: [number, number, number], bounds: { center: [number, number, number]; inv: number }, yOffset = 0, clampRadius?: number): THREE.Vector3 {
  let x = (pt[0] - bounds.center[0]) * bounds.inv;
  let y = (pt[1] - bounds.center[1]) * bounds.inv;
  let z = (pt[2] - bounds.center[2]) * bounds.inv;
  if (clampRadius !== undefined) {
    x = Math.max(-clampRadius, Math.min(clampRadius, x));
    y = Math.max(-clampRadius, Math.min(clampRadius, y));
    z = Math.max(-clampRadius, Math.min(clampRadius, z));
  }
  return new THREE.Vector3(x, y + yOffset, z);
}

/** Build a glowing holographic horizontal preview lattice before the first trace has run. */
function buildStandbyScene(p: ScenePalette): BuiltScene {
  const root = new THREE.Group();
  const animatedMaterials: THREE.ShaderMaterial[] = [];
  const pickables: THREE.Object3D[] = [];
  const instanceMeta = new Map<THREE.InstancedMesh, PickMeta[]>();
  root.add(makeGridFloor(p, 38, -3.7));

  const layers = 8;
  const zGap = 2.6;
  const zStart = ((layers - 1) * zGap) * 0.5;
  const paneSize = 6.2;
  const spinePts: THREE.Vector3[] = [];

  for (let i = 0; i < layers; i++) {
    const z = zStart - i * zGap;
    const px = Math.sin(i * 0.7) * 1.1;
    const py = Math.cos(i * 0.55) * 0.85;
    spinePts.push(new THREE.Vector3(px, py, z));
    const pierce = new THREE.Vector2(px / paneSize + 0.5, py / paneSize + 0.5);
    const paneMat = makeHoloGridMaterial(p.holoSky, p.holoDeep, p.goldWisp, pierce, 10, 0.95);
    animatedMaterials.push(paneMat);
    const pane = new THREE.Mesh(new THREE.PlaneGeometry(paneSize, paneSize), paneMat);
    pane.position.set(0, 0, z);
    root.add(pane);
  }

  // Enclosing sky-blue cube rails
  const cubeGeo = new THREE.BoxGeometry(paneSize + 0.16, paneSize + 0.16, (layers - 1) * zGap + 0.3);
  const cubeFrame = new THREE.LineSegments(
    new THREE.EdgesGeometry(cubeGeo),
    new THREE.LineBasicMaterial({ color: p.holoSky, transparent: true, opacity: 0.45 }),
  );
  cubeGeo.dispose();
  root.add(cubeFrame);

  // Preview golden wispy residual stream flowing front-to-back
  const curve = new THREE.CatmullRomCurve3(spinePts);
  const goldMat = makeGoldenWispMaterial(p.goldCore, p.goldWisp, 0.9, 0.55, 0, 1.38);
  animatedMaterials.push(goldMat);
  root.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 120, 0.062, 12, false), goldMat));

  return {
    root,
    animatedMaterials,
    pickables,
    instanceMeta,
    defaultCamera: { pos: new THREE.Vector3(10.8, 4.6, zStart + 8.5), target: new THREE.Vector3(0, 0, 0) },
    dispose: () => disposeGroup(root),
  };
}

// =================================================================================================
// 0. HOLO LATTICE (DEFAULT HERO MODE) — Horizontal Futuristic Holographic Sky-Blue Glass Grids
//    with HDR Bloom, Golden Wispy Residual Stream Trail, Neighboring Neurons, Alternate Stream
//    Paths, Accurate Front-to-Back Vector Coordinates, & 3rd-Person Chase Camera Track!
// =================================================================================================

function buildHoloLattice(input: SceneBuildInput): BuiltScene {
  const {
    report,
    compareReport,
    liveFrames,
    step,
    depthIndex,
    interventions,
    showGhost,
    showAlternates,
    showSkips,
    showLabels,
    palette: p,
    pixelRatio,
  } = input;

  const live = !report && liveFrames.length > 0 ? liveFrames[Math.min(step, liveFrames.length - 1)] : null;
  if (!report && !live) return buildStandbyScene(p);

  const root = new THREE.Group();
  const animatedMaterials: THREE.ShaderMaterial[] = [];
  const progressMaterials: THREE.ShaderMaterial[] = [];
  const pickables: THREE.Object3D[] = [];
  const instanceMeta = new Map<THREE.InstancedMesh, PickMeta[]>();

  const nLayers = report ? report.arch.n_layers : Math.max(1, live!.layer_max_act.length);
  const nDepths = report ? report.depths.length : nLayers + 2;
  const curStep: FlowStep | null = report ? (report.steps[Math.min(step, report.steps.length - 1)] ?? null) : null;

  // Horizontal front-to-back layout along Z (+zFront -> -zBack)
  const paneSize = 6.8;
  const halfPane = paneSize * 0.5;
  const zGap = 2.85;
  const zTotal = Math.max(1, nDepths - 1) * zGap;
  const zFront = zTotal * 0.5;
  const zOfDepth = (d: number) => zFront - d * zGap;

  // Subtle architectural floor far below the floating holographic cube prism
  root.add(makeGridFloor(p, Math.max(40, zTotal + 18), -halfPane - 1.25));

  // Normalize accurate PCA (x, y) coordinates onto each glass pane's [-2.55, +2.55] coordinate field
  const allCoords: [number, number, number][] = [];
  if (report) {
    for (const st of report.steps) {
      for (const pt of st.trajectory) allCoords.push(pt);
      if (st.base_trajectory) for (const pt of st.base_trajectory) allCoords.push(pt);
    }
  }
  if (compareReport) {
    for (const st of compareReport.steps) {
      for (const pt of st.trajectory) allCoords.push(pt);
    }
  }
  const bounds = normalizeBounds(allCoords, 2.55, true);
  const mapToPlane = (pt: [number, number, number], d: number): THREE.Vector3 => {
    const x = Math.max(-halfPane + 0.45, Math.min(halfPane - 0.45, (pt[0] - bounds.center[0]) * bounds.inv));
    const y = Math.max(-halfPane + 0.45, Math.min(halfPane - 0.45, (pt[1] - bounds.center[1]) * bounds.inv));
    const zSub = Math.max(-0.35, Math.min(0.35, (pt[2] - bounds.center[2]) * bounds.inv * 0.14));
    return new THREE.Vector3(x, y, zOfDepth(d) + zSub);
  };

  // Primary golden residual stream waypoints (exact front-to-back PCA coordinates at every depth)
  const streamPts: THREE.Vector3[] = [];
  const waypoints: ChaseWaypoint[] = [];
  for (let d = 0; d < nDepths; d++) {
    const depthName = report?.depths[d] ?? (d === 0 ? "embed" : d === nDepths - 1 ? "final_norm" : `resid_post.${d - 1}`);
    const pt: [number, number, number] = curStep?.trajectory[d] ?? [
      Math.sin(d * 0.65) * 0.8,
      Math.cos(d * 0.5) * 0.6,
      0,
    ];
    const v = curStep ? mapToPlane(pt, d) : new THREE.Vector3(pt[0], pt[1], zOfDepth(d));
    streamPts.push(v);
    const lensTop = curStep?.depth_lens[d]?.[0];
    waypoints.push({
      t: d / Math.max(1, nDepths - 1),
      depthIndex: d,
      label: depthName,
      sub: lensTop ? `"${lensTop.piece.replace(/\n/g, "↵")}" ${(lensTop.prob * 100).toFixed(0)}%` : `‖h‖ ${(curStep?.depth_norms[d] ?? live?.depth_norms[d] ?? 0).toFixed(2)}`,
      pos: v.clone(),
    });
  }

  // Enclosing cube-like optical prism wireframe & corner rails running front-to-back
  const outerGeo = new THREE.BoxGeometry(paneSize + 0.24, paneSize + 0.24, zTotal + 0.5);
  const outerEdges = new THREE.LineSegments(
    new THREE.EdgesGeometry(outerGeo),
    new THREE.LineBasicMaterial({ color: p.holoSky, transparent: true, opacity: 0.36 }),
  );
  outerGeo.dispose();
  root.add(outerEdges);

  // Map active interventions per layer for surgical highlighting on the glass grids
  const ivByLayer = new Map<number, InterventionDraft[]>();
  for (const iv of interventions) {
    if (!iv.enabled) continue;
    const arr = ivByLayer.get(iv.layer) ?? [];
    arr.push(iv);
    ivByLayer.set(iv.layer, arr);
  }

  // Global activation scale across all layers so neuron luminescence is comparable front-to-back
  let globalMaxAct = 0.05;
  if (curStep) {
    for (const la of curStep.layers) {
      if (la.max_act > globalMaxAct) globalMaxAct = la.max_act;
    }
  }

  // 1. Build each horizontal layer's futuristic holographic sky-blue glass grid + neuron lattice!
  const gridCols = 8;
  const gridRows = 6;
  const nodeGeo = new THREE.OctahedronGeometry(0.11, 0);
  const dummy = new THREE.Object3D();
  const tmpCol = new THREE.Color();

  for (let d = 0; d < nDepths; d++) {
    const z = zOfDepth(d);
    const depthName = report?.depths[d] ?? (d === 0 ? "embed" : d === nDepths - 1 ? "final_norm" : `resid_post.${d - 1}`);
    const layerIdx = d >= 1 && d <= nLayers ? d - 1 : -1;
    const la = layerIdx >= 0 ? curStep?.layers[layerIdx] ?? null : null;
    const isFocused = depthIndex === d;
    const dimmed = depthIndex >= 0 && depthIndex !== d;
    const piercePt = streamPts[d] ?? new THREE.Vector3(0, 0, z);
    const pierceUv = new THREE.Vector2(piercePt.x / paneSize + 0.5, piercePt.y / paneSize + 0.5);

    // Nearly transparent holographic glass pane with bright sky-blue HDR gridlines & golden pierce ripple
    const paneMat = makeHoloGridMaterial(
      p.holoSky,
      p.holoDeep,
      p.goldWisp,
      pierceUv,
      12,
      dimmed ? 0.45 : isFocused ? 1.55 : 1.08,
    );
    animatedMaterials.push(paneMat);
    const pane = new THREE.Mesh(new THREE.PlaneGeometry(paneSize, paneSize), paneMat);
    pane.position.set(0, 0, z);
    const lensTop = curStep?.depth_lens[d]?.[0];
    setPick(
      pane,
      {
        title: `${depthName} · Holo Grid`,
        subtitle: lensTop ? `Lens top-1: "${lensTop.piece.replace(/\n/g, "↵")}" (${(lensTop.prob * 100).toFixed(1)}%)` : `Depth ${d}`,
        metrics: [
          { k: "vec (PC1,PC2)", v: curStep?.trajectory[d] ? `${curStep.trajectory[d]![0].toFixed(2)}, ${curStep.trajectory[d]![1].toFixed(2)}` : "—" },
          { k: "‖resid‖₂", v: (curStep?.depth_norms[d] ?? live?.depth_norms[d] ?? 0).toFixed(3) },
          ...(la ? [{ k: "sparsity", v: `${(la.sparsity * 100).toFixed(1)}%` }] : []),
          ...((curStep?.depth_deltas[d] ?? 0) > 1e-4 ? [{ k: "Δ vs base", v: (curStep?.depth_deltas[d] ?? 0).toFixed(4) }] : []),
        ],
        selection: { kind: "layer", layer: layerIdx, depthIndex: d },
        focusPoint: piercePt.clone(),
      },
      pickables,
    );
    root.add(pane);

    // Crisp luminous outer glass frame border
    const frameGeo = new THREE.PlaneGeometry(paneSize + 0.04, paneSize + 0.04);
    const frameLines = new THREE.LineSegments(
      new THREE.EdgesGeometry(frameGeo),
      new THREE.LineBasicMaterial({
        color: isFocused ? p.goldCore : p.holoSky,
        transparent: true,
        opacity: dimmed ? 0.25 : isFocused ? 0.98 : 0.72,
      }),
    );
    frameGeo.dispose();
    frameLines.position.set(0, 0, z);
    root.add(frameLines);

    // Layer label perched crisply above the holographic pane
    if (showLabels) {
      const shortName = depthName.replace("resid_post.", "L");
      const predStr = lensTop ? ` · "${lensTop.piece.replace(/\n/g, "↵")}"` : "";
      const lbl = makeTextSprite(`${shortName}${predStr}`, isFocused ? p.goldCore : p.holoSky, p.raised, isFocused ? 0.42 : 0.32, isFocused);
      lbl.position.set(0, halfPane + 0.48, z);
      root.add(lbl);
    }

    // Organized Neuron Lattice Nodes & Neighboring Neuron Synaptic Filaments on each Layer's Glass Plane!
    if (la) {
      const bins = la.bins;
      const nNodes = Math.min(gridCols * gridRows, bins.length);
      if (nNodes > 0) {
        const nodeMat = new THREE.MeshBasicMaterial({
          transparent: true,
          opacity: dimmed ? 0.25 : 0.92,
          toneMapped: false,
        });
        const inst = new THREE.InstancedMesh(nodeGeo, nodeMat, nNodes);
        const metas: PickMeta[] = [];
        const widthEst = report?.arch.is_moe
          ? report.arch.moe_hidden_dim * report.arch.n_experts_active + report.arch.shared_hidden_dim
          : Math.max(1, report?.arch.hidden_dim ?? 256);

        for (let i = 0; i < nNodes; i++) {
          const gx = i % gridCols;
          const gy = Math.floor(i / gridCols);
          const nx = ((gx + 0.5) / gridCols - 0.5) * (paneSize - 0.9);
          const ny = ((gy + 0.5) / gridRows - 0.5) * (paneSize - 0.9);
          const val = bins[i] ?? 0;
          const frac = Math.min(1, Math.abs(val) / globalMaxAct);
          const scale = 0.35 + frac * 1.45;
          dummy.position.set(nx, ny, z + (val >= 0 ? 0.04 : -0.04));
          dummy.scale.set(scale, scale, scale);
          dummy.rotation.set(0, 0, Math.PI * 0.25);
          dummy.updateMatrix();
          inst.setMatrixAt(i, dummy.matrix);

          // Sky-blue dormant lattice -> radiant gold/coral firing neurons!
          if (frac > 0.55) {
            tmpCol.copy(p.goldWisp).lerp(p.goldCore, (frac - 0.55) / 0.45).multiplyScalar(1.18);
          } else {
            tmpCol.copy(p.holoDeep).lerp(p.holoSky, 0.3 + frac * 0.9).multiplyScalar(0.62 + frac * 0.42);
          }
          inst.setColorAt(i, tmpCol);

          const unitStart = Math.floor((i / nNodes) * widthEst);
          const hit = la.top_neurons.find((nh) => Math.abs(nh.index - unitStart) <= Math.ceil(widthEst / nNodes));
          metas.push({
            title: `L${layerIdx} · ${hit ? `${hit.target}${hit.expert !== undefined ? `.e${hit.expert}` : ""}[${hit.index}]` : `Neuron Bin ${i}`}`,
            subtitle: "Click to Ablate / Boost / Clamp",
            metrics: [
              { k: "act", v: (hit?.value ?? val).toFixed(4) },
              { k: "layer sparsity", v: `${(la.sparsity * 100).toFixed(1)}%` },
            ],
            selection: {
              kind: "neuron",
              layer: layerIdx,
              target: hit?.target ?? "ffn",
              expert: hit?.expert,
              index: hit?.index ?? unitStart,
              value: hit?.value ?? val,
              baseValue: hit?.base_value,
            },
            focusPoint: new THREE.Vector3(nx, ny, z),
          });
        }
        inst.instanceMatrix.needsUpdate = true;
        if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
        instanceMeta.set(inst, metas);
        pickables.push(inst);
        root.add(inst);
      }

      // Neighboring top firing neurons arranged as clickable glowing beacons around the stream piercing point
      const topNeighbors = la.top_neurons.slice(0, 6);
      const layerIvs = ivByLayer.get(layerIdx) ?? [];
      topNeighbors.forEach((nh, ni) => {
        const angle = (ni / Math.max(1, topNeighbors.length)) * Math.PI * 2 + layerIdx * 0.45;
        const rad = 0.72 + (ni % 2) * 0.48;
        const nx = Math.max(-halfPane + 0.35, Math.min(halfPane - 0.35, piercePt.x + Math.cos(angle) * rad));
        const ny = Math.max(-halfPane + 0.35, Math.min(halfPane - 0.35, piercePt.y + Math.sin(angle) * rad));
        const nPos = new THREE.Vector3(nx, ny, z);
        const frac = Math.min(1, Math.abs(nh.value) / globalMaxAct);
        const editedIv = layerIvs.find(
          (iv) => (iv.kind === "ablate" || iv.kind === "boost" || iv.kind === "clamp") && iv.target === nh.target && iv.expert === nh.expert && iv.indices.includes(nh.index),
        );

        const beaconCol = editedIv?.kind === "ablate"
          ? p.error.clone().multiplyScalar(1.35)
          : editedIv?.kind === "boost"
            ? p.goldCore.clone().multiplyScalar(1.38)
            : editedIv?.kind === "clamp"
              ? p.holoSky.clone().multiplyScalar(1.35)
              : p.goldWisp.clone().lerp(p.holoSky, 0.35).multiplyScalar(0.95 + frac * 0.42);

        const beacon = new THREE.Mesh(
          new THREE.SphereGeometry(0.08 + frac * 0.08, 12, 12),
          new THREE.MeshBasicMaterial({ color: beaconCol, toneMapped: false }),
        );
        beacon.position.copy(nPos);
        setPick(
          beacon,
          {
            title: `L${layerIdx} Neighbor Neuron ${nh.target}${nh.expert !== undefined ? `.e${nh.expert}` : ""}[${nh.index}]`,
            subtitle: editedIv ? `EDITED: ${editedIv.kind.toUpperCase()}` : "Click for direct neuron surgery",
            metrics: [
              { k: "act", v: nh.value.toFixed(4) },
              ...(nh.base_value !== undefined ? [{ k: "base", v: nh.base_value.toFixed(4) }] : []),
            ],
            selection: {
              kind: "neuron",
              layer: layerIdx,
              target: nh.target,
              expert: nh.expert,
              index: nh.index,
              value: nh.value,
              baseValue: nh.base_value,
            },
            focusPoint: nPos.clone(),
          },
          pickables,
        );
        root.add(beacon);

        // Delicate glowing synaptic filament connecting the residual stream piercing point to this firing neuron!
        if (!dimmed) {
          const filPts = [piercePt, nPos.clone().lerp(piercePt, 0.5).add(new THREE.Vector3(0, 0, 0.14)), nPos];
          const filGeo = new THREE.BufferGeometry().setFromPoints(new THREE.QuadraticBezierCurve3(filPts[0]!, filPts[1]!, filPts[2]!).getPoints(12));
          root.add(
            new THREE.Line(
              filGeo,
              new THREE.LineBasicMaterial({
                color: editedIv?.kind === "ablate" ? p.error : p.goldWisp,
                transparent: true,
                opacity: 0.25 + frac * 0.45,
                blending: THREE.AdditiveBlending,
              }),
            ),
          );
        }
      });

      // Persistent clickable 3D surgical markers for EVERY active neuron edit on this layer
      // (ensures ablated units remain visible and inspectable even after dropping to 0.0!)
      const shownIds = new Set(topNeighbors.map((nh) => `${nh.target}:${nh.expert ?? "d"}:${nh.index}`));
      const widthForMarker = report?.arch.is_moe
        ? Math.max(1, report.arch.moe_hidden_dim)
        : Math.max(1, report?.arch.hidden_dim ?? 256);
      for (const iv of layerIvs) {
        if (iv.kind !== "ablate" && iv.kind !== "boost" && iv.kind !== "clamp") continue;
        for (const u of iv.indices.slice(0, 8)) {
          const key = `${iv.target}:${iv.expert ?? "d"}:${u}`;
          const alreadyDrawnIdx = topNeighbors.findIndex(
            (nh) => nh.target === iv.target && nh.expert === iv.expert && nh.index === u,
          );
          let mPos: THREE.Vector3;
          if (alreadyDrawnIdx >= 0) {
            const angle = (alreadyDrawnIdx / Math.max(1, topNeighbors.length)) * Math.PI * 2 + layerIdx * 0.45;
            const rad = 0.72 + (alreadyDrawnIdx % 2) * 0.48;
            mPos = new THREE.Vector3(
              Math.max(-halfPane + 0.35, Math.min(halfPane - 0.35, piercePt.x + Math.cos(angle) * rad)),
              Math.max(-halfPane + 0.35, Math.min(halfPane - 0.35, piercePt.y + Math.sin(angle) * rad)),
              z + 0.06,
            );
          } else {
            const uFrac = (u % widthForMarker) / widthForMarker;
            const mx = (uFrac - 0.5) * (paneSize - 1.1);
            const my = (((u * 7) % 13) / 12 - 0.5) * (paneSize - 1.4);
            mPos = new THREE.Vector3(mx, my, z + 0.06);
          }
          const ringCol = iv.kind === "ablate" ? p.error : iv.kind === "boost" ? p.goldCore : p.holoSky;
          const ring = new THREE.Mesh(
            new THREE.TorusGeometry(0.19, 0.024, 8, 24),
            new THREE.MeshBasicMaterial({ color: ringCol.clone().multiplyScalar(1.3), toneMapped: false }),
          );
          ring.position.copy(mPos);
          if (!shownIds.has(key)) {
            setPick(
              ring,
              {
                title: `L${layerIdx} Edited ${iv.target}${iv.expert !== undefined ? `.e${iv.expert}` : ""}[${u}]`,
                subtitle: `ACTIVE SURGERY: ${iv.kind.toUpperCase()}`,
                metrics: [
                  { k: "edit", v: iv.kind === "boost" ? `×${iv.factor.toFixed(1)}` : iv.kind === "clamp" ? `=${iv.value.toFixed(2)}` : "=0 (ablated)" },
                ],
                selection: { kind: "neuron", layer: layerIdx, target: iv.target, expert: iv.expert, index: u, value: iv.kind === "ablate" ? 0 : iv.kind === "clamp" ? iv.value : 0 },
                focusPoint: mPos.clone(),
              },
              pickables,
            );
          }
          root.add(ring);
        }
      }

      // MoE active expert holographic pods perched along the right edge of this glass layer!
      if (report?.arch.is_moe && la.router) {
        const selMap = new Map<number, number>();
        la.router.selected.forEach((ex, idx) => selMap.set(ex, la.router!.weights[idx] ?? 0.25));
        const forcedSet = new Set(layerIvs.filter((iv) => iv.kind === "force_experts").flatMap((iv) => iv.experts));
        const bannedSet = new Set(layerIvs.filter((iv) => iv.kind === "ban_experts").flatMap((iv) => iv.experts));
        for (let e = 0; e < report.arch.n_experts; e++) {
          const active = selMap.has(e);
          const wt = selMap.get(e) ?? 0;
          const isForced = forcedSet.has(e);
          const isBanned = bannedSet.has(e);
          const ey = ((e / Math.max(1, report.arch.n_experts - 1)) - 0.5) * (paneSize - 0.8);
          const exPos = new THREE.Vector3(halfPane + 0.52, ey, z);
          const podCol = isBanned
            ? p.error.clone().multiplyScalar(1.3)
            : isForced
              ? p.goldCore.clone().multiplyScalar(1.35)
              : active
                ? p.moe.clone().multiplyScalar(1.18)
                : p.holoDeep;
          const pod = new THREE.Mesh(
            new THREE.BoxGeometry(active || isForced ? 0.22 : 0.12, active || isForced ? 0.22 : 0.12, active || isForced ? 0.22 : 0.12),
            new THREE.MeshBasicMaterial({ color: podCol, transparent: true, opacity: active || isForced || isBanned ? 0.94 : 0.34, toneMapped: false }),
          );
          pod.position.copy(exPos);
          setPick(
            pod,
            {
              title: `L${layerIdx} · MoE Expert E${e}`,
              subtitle: isForced ? "FORCED ROUTE" : isBanned ? "BANNED ROUTE" : active ? `Active gate ${(wt * 100).toFixed(1)}%` : "Inactive",
              metrics: [{ k: "gate", v: wt.toFixed(4) }],
              selection: { kind: "expert", layer: layerIdx, expert: e, weight: wt, selected: active, logit: la.router.logits[e] },
              focusPoint: exPos.clone(),
            },
            pickables,
          );
          root.add(pod);
          if (active && !dimmed) {
            const eCurve = new THREE.QuadraticBezierCurve3(
              piercePt,
              new THREE.Vector3((piercePt.x + exPos.x) * 0.5, (piercePt.y + exPos.y) * 0.5, z + 0.25),
              exPos,
            );
            root.add(
              new THREE.Line(
                new THREE.BufferGeometry().setFromPoints(eCurve.getPoints(14)),
                new THREE.LineBasicMaterial({ color: isForced ? p.goldWisp : p.moe, transparent: true, opacity: 0.22 + wt * 0.42, blending: THREE.AdditiveBlending }),
              ),
            );
          }
        }
      }
    }
  }

  // 2. U-Net Horizontal Skip Bridges arcing gracefully over the top of the holographic lattice
  if (showSkips && report?.arch.unet_skips && nLayers >= 4) {
    const half = Math.floor(nLayers / 2);
    for (let i = 0; i < half; i++) {
      const partner = nLayers - 1 - i;
      if (partner <= i) continue;
      const zA = zOfDepth(i + 1);
      const zB = zOfDepth(partner + 1);
      const archY = halfPane + 0.9 + (half - i) * 0.45;
      const skipCurve = new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(-halfPane * 0.55 + i * 0.3, halfPane, zA),
        new THREE.Vector3(-halfPane * 0.55 + i * 0.3, archY, (zA + zB) * 0.5),
        new THREE.Vector3(-halfPane * 0.55 + i * 0.3, halfPane, zB),
      );
      const skipMat = makeFlowTubeMaterial(p.holoSky, p.focus, 0.36, 0.65, i * 0.22, true);
      animatedMaterials.push(skipMat);
      root.add(new THREE.Mesh(new THREE.TubeGeometry(skipCurve, 32, 0.022, 8, false), skipMat));
    }
  }

  // 3. GOLDEN, WISPY, GLOWING RESIDUAL STREAM TRAIL (Core + 3 Braided Wisps + Ember Particle Stream!)
  const mainCurve = new THREE.CatmullRomCurve3(streamPts);

  // 3a. Molten golden core filament
  const coreMat = makeGoldenWispMaterial(p.goldCore, p.goldWisp, 0.94, 0.55, 0.0, 1.48);
  animatedMaterials.push(coreMat);
  progressMaterials.push(coreMat);
  root.add(new THREE.Mesh(new THREE.TubeGeometry(mainCurve, nDepths * 20, 0.064, 14, false), coreMat));

  // 3b. Three gossamer braided golden wispy outer ribbons
  const wispConfigs = [
    { amp: 0.19, freq: 3.2, phase: 0.0, rad: 0.025, op: 0.44, hdr: 1.18 },
    { amp: 0.27, freq: 2.4, phase: 2.1, rad: 0.019, op: 0.32, hdr: 1.04 },
    { amp: 0.34, freq: 1.8, phase: 4.2, rad: 0.015, op: 0.24, hdr: 0.92 },
  ];
  for (const wc of wispConfigs) {
    const sampleCount = Math.max(48, nDepths * 12);
    const wispPts: THREE.Vector3[] = [];
    for (let i = 0; i <= sampleCount; i++) {
      const t = i / sampleCount;
      const base = mainCurve.getPointAt(t);
      const envelope = Math.sin(t * Math.PI);
      const ang = t * Math.PI * 2 * wc.freq + wc.phase;
      wispPts.push(
        new THREE.Vector3(
          base.x + Math.cos(ang) * wc.amp * (0.35 + 0.65 * envelope),
          base.y + Math.sin(ang) * wc.amp * (0.35 + 0.65 * envelope),
          base.z,
        ),
      );
    }
    const wCurve = new THREE.CatmullRomCurve3(wispPts);
    const wMat = makeGoldenWispMaterial(p.goldCore, p.goldWisp, wc.op, 0.48, wc.phase, wc.hdr);
    animatedMaterials.push(wMat);
    progressMaterials.push(wMat);
    root.add(new THREE.Mesh(new THREE.TubeGeometry(wCurve, sampleCount * 2, wc.rad, 8, false), wMat));
  }

  // 3c. Drifting golden ember particles along the residual stream
  const emberCount = 240;
  const ePos = new Float32Array(emberCount * 3);
  const eParam = new Float32Array(emberCount);
  const eSeed = new Float32Array(emberCount);
  const eSize = new Float32Array(emberCount);
  for (let i = 0; i < emberCount; i++) {
    const t = i / (emberCount - 1);
    const bp = mainCurve.getPointAt(t);
    const s1 = Math.sin(i * 12.9898) * 43758.5453;
    const s2 = Math.sin(i * 78.233) * 19341.123;
    const r1 = s1 - Math.floor(s1);
    const r2 = s2 - Math.floor(s2);
    const ang = r1 * Math.PI * 2;
    const rad = 0.08 + r2 * 0.42;
    ePos[i * 3] = bp.x + Math.cos(ang) * rad;
    ePos[i * 3 + 1] = bp.y + Math.sin(ang) * rad;
    ePos[i * 3 + 2] = bp.z + (r1 - 0.5) * 0.35;
    eParam[i] = t;
    eSeed[i] = r1;
    eSize[i] = 0.65 + r2 * 1.15;
  }
  const emberGeo = new THREE.BufferGeometry();
  emberGeo.setAttribute("position", new THREE.BufferAttribute(ePos, 3));
  emberGeo.setAttribute("aParam", new THREE.BufferAttribute(eParam, 1));
  emberGeo.setAttribute("aSeed", new THREE.BufferAttribute(eSeed, 1));
  emberGeo.setAttribute("aSize", new THREE.BufferAttribute(eSize, 1));
  const emberMat = makeEmberStreamMaterial(p.goldCore, p.goldWisp, pixelRatio);
  animatedMaterials.push(emberMat);
  progressMaterials.push(emberMat);
  root.add(new THREE.Points(emberGeo, emberMat));

  // 3d. Luminous Golden Comet Head (glides smoothly along `mainCurve` at 60fps in Viewport3D!)
  const comet = new THREE.Group();
  const cometCore = new THREE.Mesh(
    new THREE.SphereGeometry(0.14, 18, 18),
    new THREE.MeshBasicMaterial({ color: p.goldCore.clone().multiplyScalar(1.55), toneMapped: false }),
  );
  const cometRing = new THREE.Mesh(
    new THREE.TorusGeometry(0.28, 0.018, 10, 32),
    new THREE.MeshBasicMaterial({ color: p.goldWisp.clone().multiplyScalar(1.35), transparent: true, opacity: 0.85, toneMapped: false }),
  );
  comet.add(cometCore, cometRing);
  comet.position.copy(streamPts[streamPts.length - 1] ?? new THREE.Vector3());
  root.add(comet);

  // 3e. Active Steering Vector Dose arrows rendered directly at their dosed glass pane!
  if (report) {
    for (const dv of report.dose_vectors) {
      const matchDepth = report.depths.findIndex((dn) => dn === dv.site);
      const origin = (matchDepth >= 0 && streamPts[matchDepth]) ? streamPts[matchDepth]! : streamPts[Math.floor(nDepths / 2)] ?? new THREE.Vector3();
      const vec = new THREE.Vector3(dv.dir[0] * dv.scale * bounds.inv, dv.dir[1] * dv.scale * bounds.inv, 0);
      const len = Math.max(0.75, Math.min(2.6, vec.length()));
      if (vec.lengthSq() > 1e-8) {
        const dir = vec.clone().normalize();
        root.add(new THREE.ArrowHelper(dir, origin, len, p.busy.getHex(), 0.28, 0.15));
        if (showLabels) {
          const sp = makeTextSprite(`${dv.label} (${dv.scale >= 0 ? "+" : ""}${dv.scale.toFixed(1)})`, p.busy, p.raised, 0.32, true);
          sp.position.copy(origin).addScaledVector(dir, len + 0.36);
          root.add(sp);
        }
      }
    }
  }

  // 4. COMPARISON OVERLAY, BASELINE DIFF GHOST, & ALTERNATE STREAM PATHS (each independently toggleable!)
  if (report) {
    // 4a. Pinned Run B comparison stream (vivid violet-cyan wispy twin + layer divergence rungs!)
    if (compareReport && compareReport.steps.length > 0) {
      const cmpStep = compareReport.steps[Math.min(step, compareReport.steps.length - 1)]!;
      const cmpPts = cmpStep.trajectory.slice(0, nDepths).map((pt, d) => mapToPlane(pt, d));
      if (cmpPts.length >= 2) {
        const cmpCurve = new THREE.CatmullRomCurve3(cmpPts);
        const cmpMat = makeGoldenWispMaterial(p.focus, p.moe, 0.82, 0.45, 1.3, 1.25);
        animatedMaterials.push(cmpMat);
        progressMaterials.push(cmpMat);
        root.add(new THREE.Mesh(new THREE.TubeGeometry(cmpCurve, nDepths * 16, 0.044, 10, false), cmpMat));

        // Divergence bridge rungs between Run A (gold) and Run B (violet-cyan)
        for (let d = 0; d < Math.min(streamPts.length, cmpPts.length); d++) {
          const dist = streamPts[d]!.distanceTo(cmpPts[d]!);
          if (dist > 0.12) {
            root.add(
              new THREE.Line(
                new THREE.BufferGeometry().setFromPoints([streamPts[d]!, cmpPts[d]!]),
                new THREE.LineBasicMaterial({ color: p.error, transparent: true, opacity: 0.65, blending: THREE.AdditiveBlending }),
              ),
            );
          }
        }
      }
    }

    // 4b. Unedited baseline alternate path when interventions/doses are active
    if (showGhost && report.compare_base && curStep?.base_trajectory?.length) {
      const basePts = curStep.base_trajectory.slice(0, nDepths).map((pt, d) => mapToPlane(pt, d));
      if (basePts.length >= 2) {
        const baseCurve = new THREE.CatmullRomCurve3(basePts);
        const baseMat = makeFlowTubeMaterial(p.holoSky, p.text, 0.42, 0.5, 0.8, true);
        animatedMaterials.push(baseMat);
        root.add(new THREE.Mesh(new THREE.TubeGeometry(baseCurve, nDepths * 14, 0.03, 8, false), baseMat));
      }
    }

    // 4c. Neighboring / alternate sequence token paths weaving subtly through the same horizontal lattice
    if (showAlternates) {
      const activeIdx = Math.min(step, report.steps.length - 1);
      const fromStep = Math.max(0, activeIdx - 5);
      for (let si = fromStep; si < activeIdx; si++) {
        const altSt = report.steps[si];
        if (!altSt || altSt.trajectory.length < 2) continue;
        const altPts = altSt.trajectory.slice(0, nDepths).map((pt, d) => mapToPlane(pt, d));
        const altCurve = new THREE.CatmullRomCurve3(altPts);
        const fade = 0.12 + 0.18 * ((si - fromStep + 1) / Math.max(1, activeIdx - fromStep));
        root.add(
          new THREE.Line(
            new THREE.BufferGeometry().setFromPoints(altCurve.getPoints(nDepths * 8)),
            new THREE.LineBasicMaterial({ color: p.holoSky, transparent: true, opacity: fade, blending: THREE.AdditiveBlending }),
          ),
        );
      }
    }
  }

  // 5. Rear Logit Exit Portal: top-5 predicted next-token glowing holographic bars behind final_norm
  const exitZ = zOfDepth(nDepths - 1) - 1.35;
  const preds = curStep?.top_logits.slice(0, 5) ?? (live?.top_pred ? [live.top_pred] : []);
  preds.forEach((pr, idx) => {
    const py = (2 - idx) * 0.92;
    const barLen = 0.35 + pr.prob * 2.8;
    const col = idx === 0 ? p.goldCore.clone().multiplyScalar(1.32) : p.holoSky.clone().multiplyScalar(1.05);
    const bar = new THREE.Mesh(
      new THREE.BoxGeometry(barLen, 0.24, 0.12),
      new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.9, toneMapped: false }),
    );
    bar.position.set(barLen * 0.5 - 1.4, py, exitZ);
    setPick(
      bar,
      {
        title: `Logit #${idx + 1}: "${pr.piece.replace(/\n/g, "↵")}"`,
        subtitle: `${(pr.prob * 100).toFixed(2)}% probability (#${pr.id})`,
        metrics: [
          { k: "prob", v: `${(pr.prob * 100).toFixed(2)}%` },
          { k: "log-prob", v: pr.logprob.toFixed(3) },
        ],
        selection: { kind: "token", step: curStep?.step ?? 0, token: pr.id, piece: pr.piece },
        focusPoint: new THREE.Vector3(0, py, exitZ),
      },
      pickables,
    );
    root.add(bar);
    if (showLabels) {
      const sp = makeTextSprite(`"${pr.piece.replace(/\n/g, "↵")}" ${(pr.prob * 100).toFixed(0)}%`, idx === 0 ? p.goldCore : p.holoSky, p.raised, idx === 0 ? 0.4 : 0.3, idx === 0);
      sp.position.set(barLen - 0.5, py, exitZ);
      root.add(sp);
    }
  });

  return {
    root,
    animatedMaterials,
    pickables,
    instanceMeta,
    chaseTrack: { curve: mainCurve, comet, progressMaterials, waypoints },
    defaultCamera: {
      pos: new THREE.Vector3(11.6, 4.8, zFront + 9.2),
      target: new THREE.Vector3(0, 0, zFront * 0.15),
    },
    dispose: () => disposeGroup(root),
  };
}

// =================================================================================================
// 1. CATHEDRAL — Layer Traversal & Architecture Tower (supports both full report AND live frames!)
// =================================================================================================

function buildCathedral(input: SceneBuildInput): BuiltScene {
  const { report, liveFrames, step, depthIndex, interventions, showGhost, showSkips, showLabels, palette: p } = input;
  const root = new THREE.Group();
  const animatedMaterials: THREE.ShaderMaterial[] = [];
  const pickables: THREE.Object3D[] = [];
  const instanceMeta = new Map<THREE.InstancedMesh, PickMeta[]>();

  // If streaming live before report finishes, render live telemetry tower!
  const live = !report && liveFrames.length > 0 ? liveFrames[Math.min(step, liveFrames.length - 1)] : null;
  if (!report && !live) return buildStandbyScene(p);

  const nLayers = report ? report.arch.n_layers : Math.max(1, live!.layer_max_act.length);
  const isMoe = report ? report.arch.is_moe : live!.router_selected.some((r) => r.length > 0);
  const nExperts = report ? report.arch.n_experts : Math.max(8, ...live!.router_selected.flat().map((e) => e + 1));
  const nHeads = report ? report.arch.n_heads : 5;
  const hasUnet = report ? report.arch.unet_skips : false;
  const hasX0 = report ? report.arch.x0_residual : false;
  const hasAnchor = report ? report.arch.has_anchor : false;
  const curStep: FlowStep | null = report ? (report.steps[Math.min(step, report.steps.length - 1)] ?? null) : null;

  const floorGap = 1.45;
  const baseY = 0.65;
  const topY = baseY + (nLayers + 1) * floorGap;
  root.add(makeGridFloor(p, 32, -0.02));

  // Normalize norms across depths for visual scale
  const norms = curStep ? curStep.depth_norms : (live?.depth_norms ?? []);
  const deltas = curStep ? curStep.depth_deltas : (live?.depth_deltas ?? []);
  const maxNorm = Math.max(1e-3, ...norms);
  const maxDelta = Math.max(1e-3, ...deltas);

  // 1. Central Residual Stream Spine Conduit (embed -> L0..LN-1 -> final_norm)
  const spinePts: THREE.Vector3[] = [];
  for (let d = 0; d <= nLayers + 1; d++) {
    spinePts.push(new THREE.Vector3(0, baseY + d * floorGap, 0));
  }
  const spineCurve = new THREE.CatmullRomCurve3(spinePts);
  const spineMat = makeFlowTubeMaterial(p.accent, p.focus, 0.62, 1.35, 0, false);
  animatedMaterials.push(spineMat);
  const spineMesh = new THREE.Mesh(new THREE.TubeGeometry(spineCurve, nLayers * 8, 0.12, 16, false), spineMat);
  root.add(spineMesh);

  // Embed floor disc (depth 0)
  const embedRadius = 2.1;
  const embedGeo = new THREE.CylinderGeometry(embedRadius, embedRadius * 1.05, 0.08, 48);
  const embedActive = depthIndex === 0;
  const embedMat = new THREE.MeshStandardMaterial({
    color: embedActive ? p.focus : p.raised,
    emissive: embedActive ? p.accent : p.fp32,
    emissiveIntensity: embedActive ? 0.55 : 0.14,
    roughness: 0.45,
    metalness: 0.25,
    transparent: true,
    opacity: 0.85,
  });
  const embedMesh = new THREE.Mesh(embedGeo, embedMat);
  embedMesh.position.y = baseY;
  setPick(
    embedMesh,
    {
      title: `embed · "${curStep?.piece ?? live?.piece ?? ""}"`,
      subtitle: `Token #${curStep?.token ?? live?.token ?? 0} · Depth 0`,
      metrics: [
        { k: "‖x0‖₂", v: (norms[0] ?? 0).toFixed(3) },
        { k: "lens top-1", v: curStep?.depth_lens[0]?.[0]?.piece ?? "—" },
      ],
      selection: { kind: "layer", layer: -1, depthIndex: 0 },
      focusPoint: new THREE.Vector3(0, baseY, 0),
    },
    pickables,
  );
  root.add(embedMesh);

  if (showLabels) {
    const lbl = makeTextSprite(`EMBED "${curStep?.piece ?? live?.piece ?? ""}"`, p.text, p.raised, 0.42, true);
    lbl.position.set(0, baseY + 0.35, embedRadius + 0.65);
    root.add(lbl);
  }

  // 2. Transformer Layer Decks (L0 .. LN-1)
  const deckRadius = 2.85;
  const forcedByLayer = new Map<number, Set<number>>();
  const bannedByLayer = new Map<number, Set<number>>();
  const editedLayerSet = new Set<number>();
  for (const iv of interventions) {
    if (!iv.enabled) continue;
    editedLayerSet.add(iv.layer);
    if (iv.kind === "force_experts") forcedByLayer.set(iv.layer, new Set(iv.experts));
    if (iv.kind === "ban_experts") bannedByLayer.set(iv.layer, new Set(iv.experts));
  }

  for (let l = 0; l < nLayers; l++) {
    const y = baseY + (l + 1) * floorGap;
    const depthSlot = l + 1;
    const isDepthFocused = depthIndex === depthSlot;
    const dimmed = depthIndex >= 0 && depthIndex < depthSlot;
    const layerAct = curStep?.layers[l] ?? null;
    const normFrac = Math.min(1, (norms[depthSlot] ?? 0.5) / maxNorm);
    const deltaFrac = Math.min(1, (deltas[depthSlot] ?? 0) / maxDelta);
    const hasDelta = (deltas[depthSlot] ?? 0) > 1e-4;
    const layerEdited = editedLayerSet.has(l);

    // Translucent architectural glass deck
    const deckGeo = new THREE.CylinderGeometry(deckRadius, deckRadius, 0.045, 48);
    const deckColor = isDepthFocused ? p.focus : hasDelta ? p.warn : layerEdited ? p.error : p.raised;
    const deckMat = new THREE.MeshStandardMaterial({
      color: deckColor,
      emissive: isDepthFocused ? p.accent : hasDelta ? p.warn : p.rule,
      emissiveIntensity: isDepthFocused ? 0.55 : hasDelta ? 0.28 * deltaFrac : 0.08,
      roughness: 0.35,
      metalness: 0.35,
      transparent: true,
      opacity: dimmed ? 0.14 : isDepthFocused ? 0.58 : 0.34,
    });
    const deck = new THREE.Mesh(deckGeo, deckMat);
    deck.position.y = y;
    const lensTop = curStep?.depth_lens[depthSlot]?.[0];
    setPick(
      deck,
      {
        title: `Layer ${l} · resid_post.${l}`,
        subtitle: lensTop ? `Lens top-1: "${lensTop.piece}" (${(lensTop.prob * 100).toFixed(1)}%)` : `Depth ${depthSlot}`,
        metrics: [
          { k: "‖resid‖₂", v: (norms[depthSlot] ?? 0).toFixed(3) },
          { k: "‖attn‖₂ / ‖ffn‖₂", v: layerAct ? `${layerAct.attn_norm.toFixed(2)} / ${layerAct.ffn_norm.toFixed(2)}` : "—" },
          { k: "sparsity", v: layerAct ? `${(layerAct.sparsity * 100).toFixed(1)}%` : `${((live?.layer_sparsity[l] ?? 0) * 100).toFixed(1)}%` },
          ...(hasDelta ? [{ k: "Δ vs base", v: (deltas[depthSlot] ?? 0).toFixed(4) }] : []),
        ],
        selection: { kind: "layer", layer: l, depthIndex: depthSlot },
        focusPoint: new THREE.Vector3(0, y, 0),
      },
      pickables,
    );
    root.add(deck);

    // Crisp wireframe perimeter halo (sized subtly by residual norm)
    const rimRadius = deckRadius + 0.04 + normFrac * 0.18;
    const rimGeo = new THREE.TorusGeometry(rimRadius, isDepthFocused ? 0.032 : 0.016, 8, 64);
    rimGeo.rotateX(Math.PI / 2);
    const rimMat = new THREE.MeshBasicMaterial({
      color: isDepthFocused ? p.focus : layerEdited ? p.error : hasDelta ? p.warn : p.rule,
      transparent: true,
      opacity: dimmed ? 0.18 : isDepthFocused ? 0.95 : 0.65,
    });
    const rim = new THREE.Mesh(rimGeo, rimMat);
    rim.position.y = y;
    root.add(rim);

    // Diff Ghost ring showing baseline vs edited shift magnitude
    if (showGhost && hasDelta && report?.compare_base) {
      const ghostR = deckRadius + 0.25 + deltaFrac * 0.75;
      const ghostGeo = new THREE.TorusGeometry(ghostR, 0.022, 8, 48);
      ghostGeo.rotateX(Math.PI / 2);
      const ghostMat = new THREE.MeshBasicMaterial({
        color: p.heat3,
        transparent: true,
        opacity: 0.25 + 0.55 * deltaFrac,
        wireframe: true,
      });
      const ghost = new THREE.Mesh(ghostGeo, ghostMat);
      ghost.position.y = y;
      root.add(ghost);
    }

    // Attention Head Prisms (arranged on the front-left semicircle of the deck)
    const headEntropies = layerAct?.head_entropy ?? [];
    for (let h = 0; h < nHeads; h++) {
      const angle = Math.PI * 0.65 + (h / Math.max(1, nHeads - 1)) * Math.PI * 0.7;
      const hx = Math.cos(angle) * (deckRadius * 0.62);
      const hz = Math.sin(angle) * (deckRadius * 0.62);
      const ent = headEntropies[h] ?? 1.0;
      const sharp = Math.max(0.2, Math.min(1, 1 - ent / 3.5));
      const hColor = categoryColor(p, h);
      const prism = new THREE.Mesh(
        new THREE.OctahedronGeometry(0.14 + sharp * 0.1, 0),
        new THREE.MeshStandardMaterial({
          color: hColor,
          emissive: hColor,
          emissiveIntensity: dimmed ? 0.08 : 0.3 + sharp * 0.55,
          roughness: 0.25,
          metalness: 0.4,
          transparent: true,
          opacity: dimmed ? 0.25 : 0.92,
        }),
      );
      prism.position.set(hx, y + 0.22, hz);
      setPick(
        prism,
        {
          title: `L${l} · Attention Head H${h}`,
          subtitle: report?.arch.kv_sliding_window && report.arch.kv_global_period > 0 && (l + 1) % report.arch.kv_global_period === 0 ? "Global Attention Layer" : "Sliding-Window Attention",
          metrics: [
            { k: "entropy", v: `${ent.toFixed(3)} nats` },
            { k: "sharpness", v: `${(sharp * 100).toFixed(0)}%` },
          ],
          selection: { kind: "head", layer: l, head: h, entropy: ent },
          focusPoint: new THREE.Vector3(hx, y + 0.22, hz),
        },
        pickables,
      );
      root.add(prism);
    }

    // FFN / MoE Subsystem
    if (isMoe) {
      const selectedList = layerAct?.router?.selected ?? live?.router_selected[l] ?? [];
      const weightsList = layerAct?.router?.weights ?? [];
      const logitsList = layerAct?.router?.logits ?? [];
      const selectedMap = new Map<number, number>();
      selectedList.forEach((ex, idx) => selectedMap.set(ex, weightsList[idx] ?? 1 / Math.max(1, selectedList.length)));
      const forced = forcedByLayer.get(l);
      const banned = bannedByLayer.get(l);

      for (let e = 0; e < nExperts; e++) {
        const angle = -Math.PI * 0.42 + (e / Math.max(1, nExperts - 1)) * Math.PI * 0.84;
        const ex = Math.cos(angle) * (deckRadius * 0.82);
        const ez = Math.sin(angle) * (deckRadius * 0.82);
        const weight = selectedMap.get(e) ?? 0;
        const active = selectedMap.has(e);
        const isForced = forced?.has(e) ?? false;
        const isBanned = banned?.has(e) ?? false;

        const podScale = active ? 0.18 + Math.min(0.22, weight * 0.5) : 0.11;
        const podColor = isBanned ? p.error : isForced ? p.busy : active ? p.moe : p.faint;
        const pod = new THREE.Mesh(
          new THREE.CylinderGeometry(podScale, podScale * 1.15, active ? 0.42 + weight * 0.5 : 0.16, 6),
          new THREE.MeshStandardMaterial({
            color: podColor,
            emissive: podColor,
            emissiveIntensity: dimmed ? 0.05 : isForced ? 0.9 : active ? 0.55 : 0.08,
            roughness: 0.25,
            metalness: 0.45,
            transparent: true,
            opacity: dimmed ? 0.2 : active || isForced || isBanned ? 0.95 : 0.35,
          }),
        );
        pod.position.set(ex, y + 0.26, ez);
        setPick(
          pod,
          {
            title: `L${l} · MoE Expert E${e}`,
            subtitle: isForced ? "FORCED ROUTE" : isBanned ? "BANNED ROUTE" : active ? `Active gate ${(weight * 100).toFixed(1)}%` : "Inactive",
            metrics: [
              { k: "gate weight", v: weight.toFixed(4) },
              ...(logitsList[e] !== undefined ? [{ k: "router logit", v: logitsList[e]!.toFixed(3) }] : []),
            ],
            selection: { kind: "expert", layer: l, expert: e, weight, selected: active, logit: logitsList[e] },
            focusPoint: new THREE.Vector3(ex, y + 0.26, ez),
          },
          pickables,
        );
        root.add(pod);

        // Luminous fiber-optic conduit from central spine to active expert!
        if (active && !dimmed) {
          const mid = new THREE.Vector3(ex * 0.52, y + 0.45, ez * 0.52);
          const curve = new THREE.QuadraticBezierCurve3(new THREE.Vector3(0, y + 0.05, 0), mid, new THREE.Vector3(ex, y + 0.24, ez));
          const tubeMat = makeFlowTubeMaterial(isForced ? p.busy : p.moe, p.focus, 0.28 + Math.min(0.45, weight * 0.9), 1.8, e * 0.21, false);
          animatedMaterials.push(tubeMat);
          root.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 16, 0.02 + weight * 0.045, 8, false), tubeMat));
        }

        // Banned strike ring
        if (isBanned) {
          const strike = new THREE.Mesh(
            new THREE.TorusGeometry(0.24, 0.02, 6, 20),
            new THREE.MeshBasicMaterial({ color: p.error }),
          );
          strike.position.set(ex, y + 0.26, ez);
          strike.rotation.x = Math.PI / 4;
          root.add(strike);
        }
      }
    } else {
      // Dense FFN: crystalline activation bar arc along the right half of the deck!
      const bins = layerAct?.bins ?? [];
      const count = Math.min(24, bins.length || 16);
      const localMax = Math.max(0.05, layerAct?.max_act ?? live?.layer_max_act[l] ?? 1.0);
      const barGeo = new THREE.BoxGeometry(0.11, 1, 0.11);
      const barMat = new THREE.MeshStandardMaterial({ roughness: 0.3, metalness: 0.35, transparent: true, opacity: dimmed ? 0.22 : 0.92 });
      const inst = new THREE.InstancedMesh(barGeo, barMat, count);
      const dummy = new THREE.Object3D();
      const col = new THREE.Color();
      for (let i = 0; i < count; i++) {
        const binIdx = bins.length ? Math.floor((i / count) * bins.length) : i;
        const val = Math.abs(bins[binIdx] ?? (localMax * 0.35));
        const frac = Math.min(1, val / localMax);
        const h = 0.08 + frac * 0.85;
        const angle = -Math.PI * 0.42 + (i / Math.max(1, count - 1)) * Math.PI * 0.84;
        dummy.position.set(Math.cos(angle) * (deckRadius * 0.8), y + h * 0.5 + 0.03, Math.sin(angle) * (deckRadius * 0.8));
        dummy.scale.set(1, h, 1);
        dummy.rotation.set(0, -angle, 0);
        dummy.updateMatrix();
        inst.setMatrixAt(i, dummy.matrix);
        heatColor(p, frac, col);
        inst.setColorAt(i, col);
      }
      inst.instanceMatrix.needsUpdate = true;
      if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
      root.add(inst);

      // Q4 Anchor spine pillar if the dense model carries one
      if (hasAnchor) {
        const anchorMesh = new THREE.Mesh(
          new THREE.CylinderGeometry(0.16, 0.16, 0.55, 8),
          new THREE.MeshStandardMaterial({ color: p.dense, emissive: p.dense, emissiveIntensity: 0.45, roughness: 0.3, metalness: 0.4 }),
        );
        anchorMesh.position.set(1.05, y + 0.3, 0);
        root.add(anchorMesh);
      }
    }

    // Layer label + Logit Lens floating pill
    if (showLabels) {
      const predTxt = lensTop ? ` → "${lensTop.piece.replace(/\n/g, "↵")}"` : "";
      const tag = makeTextSprite(`L${l}${predTxt}`, isDepthFocused ? p.focus : p.text, p.raised, isDepthFocused ? 0.44 : 0.34, isDepthFocused);
      tag.position.set(-deckRadius - 1.35, y + 0.15, 0);
      root.add(tag);
    }
  }

  // 3. U-Net Skip Connection Bridges & x0 Residual Tap (unique signature of Lain64 architectures!)
  if (showSkips && hasUnet && nLayers >= 4) {
    const half = Math.floor(nLayers / 2);
    for (let i = 0; i < half; i++) {
      const partner = nLayers - 1 - i;
      if (partner <= i) continue;
      const yA = baseY + (i + 1) * floorGap;
      const yB = baseY + (partner + 1) * floorGap;
      const bow = deckRadius + 1.15 + (half - i) * 0.45;
      const angle = -Math.PI * 0.15 + i * 0.18;
      const p0 = new THREE.Vector3(Math.cos(angle) * deckRadius, yA, Math.sin(angle) * deckRadius);
      const pm = new THREE.Vector3(Math.cos(angle) * bow, (yA + yB) * 0.5, Math.sin(angle) * bow);
      const p1 = new THREE.Vector3(Math.cos(angle) * deckRadius, yB, Math.sin(angle) * deckRadius);
      const skipCurve = new THREE.QuadraticBezierCurve3(p0, pm, p1);
      const skipMat = makeFlowTubeMaterial(p.fp32, p.accent, 0.48, 0.9, i * 0.25, !p.light);
      animatedMaterials.push(skipMat);
      root.add(new THREE.Mesh(new THREE.TubeGeometry(skipCurve, 28, 0.028, 8, false), skipMat));
    }
  }
  if (showSkips && hasX0) {
    const x0Curve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-0.35, baseY, -deckRadius * 0.92),
      new THREE.Vector3(-0.35, topY - floorGap, -deckRadius * 0.92),
    ]);
    const x0Mat = makeFlowTubeMaterial(p.good, p.focus, 0.42, 1.1, 0.5, !p.light);
    animatedMaterials.push(x0Mat);
    root.add(new THREE.Mesh(new THREE.TubeGeometry(x0Curve, 24, 0.024, 8, false), x0Mat));
  }

  // 4. Crown: Final Norm + Top-5 Next-Token Logit Probability Pillars!
  const crownGeo = new THREE.CylinderGeometry(2.1, 2.3, 0.08, 48);
  const crownMat = new THREE.MeshStandardMaterial({
    color: p.raised,
    emissive: p.accent,
    emissiveIntensity: 0.22,
    roughness: 0.35,
    metalness: 0.4,
    transparent: true,
    opacity: 0.72,
  });
  const crown = new THREE.Mesh(crownGeo, crownMat);
  crown.position.y = topY;
  root.add(crown);

  const preds = curStep?.top_logits.slice(0, 5) ?? (live?.top_pred ? [live.top_pred] : []);
  preds.forEach((pr, idx) => {
    const h = 0.22 + pr.prob * 2.4;
    const angle = (idx / Math.max(1, preds.length)) * Math.PI * 2 - Math.PI * 0.5;
    const rad = idx === 0 ? 0 : 1.25;
    const px = Math.cos(angle) * rad;
    const pz = Math.sin(angle) * rad;
    const col = idx === 0 ? p.good : p.accent;
    const pillar = new THREE.Mesh(
      new THREE.CylinderGeometry(idx === 0 ? 0.24 : 0.16, idx === 0 ? 0.28 : 0.18, h, 20),
      new THREE.MeshStandardMaterial({
        color: col,
        emissive: col,
        emissiveIntensity: idx === 0 ? 0.65 : 0.35,
        roughness: 0.2,
        metalness: 0.35,
      }),
    );
    pillar.position.set(px, topY + h * 0.5 + 0.05, pz);
    setPick(
      pillar,
      {
        title: `Logit #${idx + 1}: "${pr.piece.replace(/\n/g, "↵")}"`,
        subtitle: `Token #${pr.id} · ${(pr.prob * 100).toFixed(2)}% probability`,
        metrics: [
          { k: "prob", v: `${(pr.prob * 100).toFixed(2)}%` },
          { k: "log-prob", v: pr.logprob.toFixed(3) },
        ],
        selection: { kind: "token", step: curStep?.step ?? 0, token: pr.id, piece: pr.piece },
        focusPoint: new THREE.Vector3(px, topY + h, pz),
      },
      pickables,
    );
    root.add(pillar);
    if (showLabels) {
      const sp = makeTextSprite(`"${pr.piece.replace(/\n/g, "↵")}" ${(pr.prob * 100).toFixed(0)}%`, col, p.raised, idx === 0 ? 0.44 : 0.32, idx === 0);
      sp.position.set(px, topY + h + 0.42, pz);
      root.add(sp);
    }
  });

  const midY = (baseY + topY) * 0.5;
  const camDist = Math.max(10.5, nLayers * 1.45);
  return {
    root,
    animatedMaterials,
    pickables,
    instanceMeta,
    defaultCamera: {
      pos: new THREE.Vector3(camDist * 0.85, midY + 2.4, camDist * 0.92),
      target: new THREE.Vector3(0, midY, 0),
    },
    dispose: () => disposeGroup(root),
  };
}

// =================================================================================================
// 2. STREAM — Residual Stream 3D PCA Trajectory (with Dual Base vs Steered Ghosting & Dose Arrows!)
// =================================================================================================

function buildStream(input: SceneBuildInput): BuiltScene {
  const { report, step, depthIndex, showGhost, showLabels, palette: p } = input;
  if (!report || !report.steps.length) return buildStandbyScene(p);

  const root = new THREE.Group();
  const animatedMaterials: THREE.ShaderMaterial[] = [];
  const pickables: THREE.Object3D[] = [];
  const instanceMeta = new Map<THREE.InstancedMesh, PickMeta[]>();

  // Gather all 3D trajectory points to compute clean outlier-resistant framing bounds
  const allPts: [number, number, number][] = [];
  for (const st of report.steps) {
    for (const pt of st.trajectory) allPts.push(pt);
    if (st.base_trajectory) for (const pt of st.base_trajectory) allPts.push(pt);
  }
  const bounds = normalizeBounds(allPts, 5.1, true);
  const yLift = 5.4;
  root.add(makeGridFloor(p, 28, -0.02));

  // Crisp PCA 3D bounding wireframe & axis ticks
  const boxGeo = new THREE.BoxGeometry(10.8, 10.8, 10.8);
  const edges = new THREE.LineSegments(
    new THREE.EdgesGeometry(boxGeo),
    new THREE.LineBasicMaterial({ color: p.rule, transparent: true, opacity: 0.38 }),
  );
  boxGeo.dispose();
  edges.position.y = yLift;
  root.add(edges);

  const ex = report.pca.explained;
  if (showLabels) {
    const axesInfo: [string, THREE.Vector3, THREE.Color][] = [
      [`PC1 ${(ex[0] * 100).toFixed(1)}%`, new THREE.Vector3(5.8, yLift - 5.2, -5.2), p.accent],
      [`PC2 ${(ex[1] * 100).toFixed(1)}%`, new THREE.Vector3(-5.5, yLift + 5.6, -5.2), p.moe],
      [`PC3 ${(ex[2] * 100).toFixed(1)}%`, new THREE.Vector3(-5.5, yLift - 5.2, 5.8), p.good],
    ];
    for (const [text, pos, col] of axesInfo) {
      const s = makeTextSprite(text, col, p.raised, 0.38, false);
      s.position.copy(pos);
      root.add(s);
    }
  }

  const activeIdx = Math.min(step, report.steps.length - 1);
  const maxDepth = depthIndex >= 0 ? Math.min(depthIndex, report.depths.length - 1) : report.depths.length - 1;

  // Draw historical token trajectories as translucent trails, and active step as luminous hero tube!
  report.steps.forEach((st, idx) => {
    const isActive = idx === activeIdx;
    const isPast = idx < activeIdx;
    if (!isActive && !isPast && idx > activeIdx + 2) return;
    const sliced = st.trajectory.slice(0, maxDepth + 1).map((pt) => mapCoord(pt, bounds, yLift, 5.3));
    if (sliced.length < 2) return;

    const curve = new THREE.CatmullRomCurve3(sliced);
    if (isActive) {
      const mat = makeGoldenWispMaterial(p.goldCore, st.diverged ? p.warn : p.goldWisp, 0.9, 0.65, 0, 1.32);
      animatedMaterials.push(mat);
      root.add(new THREE.Mesh(new THREE.TubeGeometry(curve, sliced.length * 10, 0.085, 14, false), mat));
    } else {
      const lineGeo = new THREE.BufferGeometry().setFromPoints(curve.getPoints(sliced.length * 5));
      const lineMat = new THREE.LineBasicMaterial({
        color: st.is_generated ? p.moe : p.fp32,
        transparent: true,
        opacity: isPast ? 0.24 : 0.1,
      });
      root.add(new THREE.Line(lineGeo, lineMat));
    }
  });

  // Active step: clickable depth nodes, baseline ghost trajectory, and displacement arrows!
  const cur = report.steps[activeIdx]!;
  const curPts = cur.trajectory.slice(0, maxDepth + 1).map((pt) => mapCoord(pt, bounds, yLift, 5.3));
  const basePts = showGhost && report.compare_base && cur.base_trajectory?.length
    ? cur.base_trajectory.slice(0, maxDepth + 1).map((pt) => mapCoord(pt, bounds, yLift, 5.3))
    : null;

  if (basePts && basePts.length >= 2) {
    const bCurve = new THREE.CatmullRomCurve3(basePts);
    const bGeo = new THREE.BufferGeometry().setFromPoints(bCurve.getPoints(basePts.length * 8));
    const bLine = new THREE.Line(
      bGeo,
      new THREE.LineDashedMaterial({ color: p.muted, dashSize: 0.28, gapSize: 0.16, transparent: true, opacity: 0.72 }),
    );
    bLine.computeLineDistances();
    root.add(bLine);
  }

  curPts.forEach((pos, d) => {
    const prevPos = d > 0 ? curPts[d - 1]! : pos;
    const velocity = pos.distanceTo(prevPos);
    const radius = 0.16 + Math.min(0.2, velocity * 0.06);
    const isFinal = d === curPts.length - 1;
    const col = d === 0 ? p.good : isFinal ? p.focus : heatColor(p, d / Math.max(1, report.depths.length - 1));
    const node = new THREE.Mesh(
      new THREE.SphereGeometry(radius, 20, 20),
      new THREE.MeshStandardMaterial({
        color: col,
        emissive: col,
        emissiveIntensity: isFinal || d === 0 ? 0.7 : 0.4,
        roughness: 0.22,
        metalness: 0.3,
      }),
    );
    node.position.copy(pos);
    const depthName = report.depths[d] ?? `d${d}`;
    const topPred = cur.depth_lens[d]?.[0];
    setPick(
      node,
      {
        title: `${depthName} · Step ${cur.step} ("${cur.piece.replace(/\n/g, "↵")}")`,
        subtitle: topPred ? `Logit Lens: "${topPred.piece.replace(/\n/g, "↵")}" (${(topPred.prob * 100).toFixed(1)}%)` : `Norm ${(cur.depth_norms[d] ?? 0).toFixed(3)}`,
        metrics: [
          { k: "‖h‖₂", v: (cur.depth_norms[d] ?? 0).toFixed(3) },
          { k: "cos(h, x0)", v: (cur.depth_cos_x0[d] ?? 0).toFixed(3) },
          { k: "entropy", v: `${(cur.depth_entropy[d] ?? 0).toFixed(2)} nats` },
          ...(report.compare_base ? [{ k: "Δ vs base", v: (cur.depth_deltas[d] ?? 0).toFixed(4) }] : []),
        ],
        selection: { kind: "layer", layer: d === 0 ? -1 : Math.min(report.arch.n_layers - 1, d - 1), depthIndex: d },
        focusPoint: pos.clone(),
      },
      pickables,
    );
    root.add(node);

    // Displacement connector vector from baseline -> steered!
    if (basePts && basePts[d]) {
      const bp = basePts[d]!;
      const deltaLen = bp.distanceTo(pos);
      if (deltaLen > 0.08) {
        const dir = pos.clone().sub(bp).normalize();
        const arrow = new THREE.ArrowHelper(dir, bp, deltaLen, p.heat3.getHex(), Math.min(0.32, deltaLen * 0.35), 0.14);
        root.add(arrow);
      }
    }

    if (showLabels && (d === 0 || isFinal || d % 2 === 0)) {
      const predTxt = topPred ? `:${topPred.piece.replace(/\n/g, "↵")}` : "";
      const sp = makeTextSprite(`${depthName.replace("resid_post.", "L")}${predTxt}`, col, p.raised, isFinal ? 0.36 : 0.28, isFinal);
      sp.position.set(pos.x, pos.y + radius + 0.32, pos.z);
      root.add(sp);
    }
  });

  // Render active steering dose vectors directly at their dosed depth!
  for (const dv of report.dose_vectors) {
    const matchDepth = report.depths.findIndex((dn) => dn === dv.site);
    const origin = (matchDepth >= 0 && curPts[matchDepth]) ? curPts[matchDepth]! : new THREE.Vector3(0, yLift, 0);
    const vec = new THREE.Vector3(dv.dir[0] * dv.scale * bounds.inv, dv.dir[1] * dv.scale * bounds.inv, dv.dir[2] * dv.scale * bounds.inv);
    const len = Math.max(0.6, Math.min(4.8, vec.length()));
    if (vec.lengthSq() > 1e-8) {
      const arrow = new THREE.ArrowHelper(vec.clone().normalize(), origin, len, p.busy.getHex(), 0.38, 0.2);
      root.add(arrow);
      if (showLabels) {
        const sp = makeTextSprite(`${dv.label} (${dv.scale >= 0 ? "+" : ""}${dv.scale.toFixed(2)})`, p.busy, p.raised, 0.34, true);
        sp.position.copy(origin).addScaledVector(vec.clone().normalize(), len + 0.4);
        root.add(sp);
      }
    }
  }

  return {
    root,
    animatedMaterials,
    pickables,
    instanceMeta,
    defaultCamera: { pos: new THREE.Vector3(12.2, yLift + 4.8, 13.5), target: new THREE.Vector3(0, yLift, 0) },
    dispose: () => disposeGroup(root),
  };
}

// =================================================================================================
// 3. NEURONS — 3D Topographic Neuron Activity Landscape & Direct Click-to-Edit Surgery
// =================================================================================================

function buildNeurons(input: SceneBuildInput): BuiltScene {
  const { report, step, depthIndex, interventions, showGhost, showLabels, palette: p } = input;
  if (!report || !report.steps.length) return buildStandbyScene(p);

  const root = new THREE.Group();
  const animatedMaterials: THREE.ShaderMaterial[] = [];
  const pickables: THREE.Object3D[] = [];
  const instanceMeta = new Map<THREE.InstancedMesh, PickMeta[]>();

  const cur = report.steps[Math.min(step, report.steps.length - 1)]!;
  const nLayers = cur.layers.length;
  const nBins = cur.layers[0]?.bins.length || 32;
  root.add(makeGridFloor(p, 32, -0.02));

  // Global peak across layers for honest cross-layer comparison
  let globalMax = 0.05;
  for (const l of cur.layers) {
    for (const v of l.bins) if (Math.abs(v) > globalMax) globalMax = Math.abs(v);
    if (l.base_bins) for (const v of l.base_bins) if (Math.abs(v) > globalMax) globalMax = Math.abs(v);
  }

  const xSpan = 14.0;
  const zSpan = Math.max(7.0, nLayers * 1.15);
  const colW = (xSpan / nBins) * 0.78;
  const colD = (zSpan / Math.max(1, nLayers)) * 0.68;
  const maxHeight = 4.6;

  // Build instanced 3D terrain pillars (`nLayers × nBins`)
  const total = nLayers * nBins;
  const geo = new THREE.BoxGeometry(colW, 1, colD);
  const mat = new THREE.MeshStandardMaterial({ roughness: 0.28, metalness: 0.35 });
  const inst = new THREE.InstancedMesh(geo, mat, total);
  const metaList: PickMeta[] = [];
  const dummy = new THREE.Object3D();
  const col = new THREE.Color();

  // Map active interventions by layer for quick lookup
  const ivByLayer = new Map<number, InterventionDraft[]>();
  for (const iv of interventions) {
    if (!iv.enabled) continue;
    const arr = ivByLayer.get(iv.layer) ?? [];
    arr.push(iv);
    ivByLayer.set(iv.layer, arr);
  }

  const widthEst = report.arch.is_moe ? report.arch.moe_hidden_dim * report.arch.n_experts_active + report.arch.shared_hidden_dim : Math.max(1, report.arch.hidden_dim);

  let k = 0;
  for (let l = 0; l < nLayers; l++) {
    const la = cur.layers[l]!;
    const z = (l / Math.max(1, nLayers - 1) - 0.5) * zSpan;
    const isFocusedLayer = depthIndex === l + 1;
    for (let b = 0; b < nBins; b++) {
      const val = la.bins[b] ?? 0;
      const bval = la.base_bins?.[b];
      const delta = bval !== undefined ? val - bval : 0;
      const mag = Math.abs(val);
      const frac = Math.min(1, mag / globalMax);
      const h = 0.06 + Math.pow(frac, 0.78) * maxHeight;
      const x = (b / Math.max(1, nBins - 1) - 0.5) * xSpan;

      dummy.position.set(x, h * 0.5, z);
      dummy.scale.set(1, h, 1);
      dummy.updateMatrix();
      inst.setMatrixAt(k, dummy.matrix);

      if (Math.abs(delta) > globalMax * 0.08 && report.compare_base) {
        col.copy(delta > 0 ? p.busy : p.error);
      } else {
        heatColor(p, frac, col);
        if (isFocusedLayer) col.lerp(p.focus, 0.25);
      }
      inst.setColorAt(k, col);

      // Map bin to nearest peak neuron or estimated unit index for direct surgery!
      const unitStart = Math.floor((b / nBins) * widthEst);
      const nearestHit = la.top_neurons.find((nh) => Math.abs(nh.index - unitStart) <= Math.ceil(widthEst / nBins));
      const unitIndex = nearestHit ? nearestHit.index : unitStart;
      metaList.push({
        title: `L${l} · ${nearestHit ? `${nearestHit.target}${nearestHit.expert !== undefined ? `.e${nearestHit.expert}` : ""}[${nearestHit.index}]` : `Bin ${b} (~u${unitStart})`}`,
        subtitle: "Click to select & Ablate / Boost / Clamp",
        metrics: [
          { k: "act", v: (nearestHit ? nearestHit.value : val).toFixed(4) },
          ...(bval !== undefined ? [{ k: "base", v: bval.toFixed(4) }, { k: "Δ", v: (delta >= 0 ? "+" : "") + delta.toFixed(4) }] : []),
          { k: "layer sparsity", v: `${(la.sparsity * 100).toFixed(1)}%` },
        ],
        selection: {
          kind: "neuron",
          layer: l,
          target: nearestHit?.target ?? "ffn",
          expert: nearestHit?.expert,
          index: unitIndex,
          value: nearestHit?.value ?? val,
          baseValue: nearestHit?.base_value ?? bval,
        },
        focusPoint: new THREE.Vector3(x, h, z),
      });
      k += 1;
    }

    // Top Peak Neuron Beacon Spires (exact clickable indices!)
    const topHits = la.top_neurons.slice(0, 6);
    for (const hit of topHits) {
      const approxFrac = Math.min(0.99, hit.index / Math.max(1, report.arch.is_moe ? report.arch.moe_hidden_dim : report.arch.hidden_dim));
      const hx = (approxFrac - 0.5) * xSpan;
      const frac = Math.min(1, Math.abs(hit.value) / globalMax);
      const hh = 0.25 + Math.pow(frac, 0.78) * maxHeight;
      const layerIvs = ivByLayer.get(l) ?? [];
      const editedIv = layerIvs.find(
        (iv) => (iv.kind === "ablate" || iv.kind === "boost" || iv.kind === "clamp") && iv.target === hit.target && iv.expert === hit.expert && iv.indices.includes(hit.index),
      );
      const spireColor = editedIv?.kind === "ablate" ? p.error : editedIv?.kind === "boost" ? p.busy : editedIv?.kind === "clamp" ? p.focus : p.heat3;
      const spire = new THREE.Mesh(
        new THREE.OctahedronGeometry(0.14, 0),
        new THREE.MeshStandardMaterial({ color: spireColor, emissive: spireColor, emissiveIntensity: 0.85, roughness: 0.2 }),
      );
      spire.position.set(hx, hh + 0.38, z);
      setPick(
        spire,
        {
          title: `Peak Neuron L${l} · ${hit.target}${hit.expert !== undefined ? `.e${hit.expert}` : ""}[${hit.index}]`,
          subtitle: editedIv ? `EDITED: ${editedIv.kind.toUpperCase()}` : "Click for direct neuron surgery",
          metrics: [
            { k: "value", v: hit.value.toFixed(4) },
            ...(hit.base_value !== undefined ? [{ k: "base", v: hit.base_value.toFixed(4) }] : []),
          ],
          selection: {
            kind: "neuron",
            layer: l,
            target: hit.target,
            expert: hit.expert,
            index: hit.index,
            value: hit.value,
            baseValue: hit.base_value,
          },
          focusPoint: new THREE.Vector3(hx, hh + 0.38, z),
        },
        pickables,
      );
      root.add(spire);
    }

    // Surgical Markers in 3D for every active neuron intervention on this layer!
    for (const iv of ivByLayer.get(l) ?? []) {
      if (iv.kind !== "ablate" && iv.kind !== "boost" && iv.kind !== "clamp") continue;
      for (const u of iv.indices.slice(0, 8)) {
        const uFrac = Math.min(0.99, u / Math.max(1, report.arch.is_moe ? report.arch.moe_hidden_dim : report.arch.hidden_dim));
        const ux = (uFrac - 0.5) * xSpan;
        const ringColor = iv.kind === "ablate" ? p.error : iv.kind === "boost" ? p.busy : p.focus;
        const cage = new THREE.Mesh(
          new THREE.TorusGeometry(0.26, 0.03, 6, 18),
          new THREE.MeshBasicMaterial({ color: ringColor }),
        );
        cage.rotation.x = Math.PI / 2;
        cage.position.set(ux, 0.4, z);
        root.add(cage);
      }
    }

    // Baseline ghost ridge line when comparing edits
    if (showGhost && report.compare_base && la.base_bins?.length) {
      const gPts = la.base_bins.map((bv, b) => {
        const x = (b / Math.max(1, nBins - 1) - 0.5) * xSpan;
        const h = 0.08 + Math.pow(Math.min(1, Math.abs(bv) / globalMax), 0.78) * maxHeight;
        return new THREE.Vector3(x, h, z);
      });
      root.add(
        new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(gPts),
          new THREE.LineBasicMaterial({ color: p.muted, transparent: true, opacity: 0.6 }),
        ),
      );
    }

    if (showLabels) {
      const sp = makeTextSprite(`L${l} (${(la.sparsity * 100).toFixed(0)}%0)`, isFocusedLayer ? p.focus : p.text, p.raised, 0.34, isFocusedLayer);
      sp.position.set(-xSpan * 0.5 - 1.35, 0.45, z);
      root.add(sp);
    }
  }

  inst.instanceMatrix.needsUpdate = true;
  if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
  instanceMeta.set(inst, metaList);
  pickables.push(inst);
  root.add(inst);

  return {
    root,
    animatedMaterials,
    pickables,
    instanceMeta,
    defaultCamera: { pos: new THREE.Vector3(0.4, 8.8, zSpan * 1.12 + 5.5), target: new THREE.Vector3(0, 1.3, 0) },
    dispose: () => disposeGroup(root),
  };
}

// =================================================================================================
// 4. CASCADE — Space-Time Attention Cathedral (Tokens × Layers × Query Heads)
// =================================================================================================

function buildCascade(input: SceneBuildInput): BuiltScene {
  const { report, step, depthIndex, attnThreshold, showLabels, palette: p } = input;
  if (!report || !report.steps.length) return buildStandbyScene(p);

  const root = new THREE.Group();
  const animatedMaterials: THREE.ShaderMaterial[] = [];
  const pickables: THREE.Object3D[] = [];
  const instanceMeta = new Map<THREE.InstancedMesh, PickMeta[]>();
  root.add(makeGridFloor(p, 36, -0.02));

  const nSteps = report.steps.length;
  const nLayers = report.arch.n_layers;
  const nHeads = Math.max(1, report.arch.n_heads);
  const activeIdx = Math.min(step, nSteps - 1);

  const xStep = Math.min(1.15, 16.0 / Math.max(1, nSteps));
  const yStep = 1.05;
  const zStep = 1.25;
  const xOf = (s: number) => (s - (nSteps - 1) * 0.5) * xStep;
  const yOf = (l: number) => 0.8 + l * yStep;
  const zOf = (h: number) => (h - (nHeads - 1) * 0.5) * zStep;

  // Token Runway along X-axis
  report.steps.forEach((st, i) => {
    const x = xOf(i);
    const isAct = i === activeIdx;
    const pad = new THREE.Mesh(
      new THREE.BoxGeometry(xStep * 0.72, isAct ? 0.28 : 0.1, nHeads * zStep + 0.6),
      new THREE.MeshStandardMaterial({
        color: isAct ? p.focus : st.diverged ? p.warn : st.is_generated ? p.moe : p.raised,
        emissive: isAct ? p.accent : st.diverged ? p.warn : p.rule,
        emissiveIntensity: isAct ? 0.65 : 0.12,
        roughness: 0.4,
        metalness: 0.25,
        transparent: true,
        opacity: isAct ? 0.92 : 0.48,
      }),
    );
    pad.position.set(x, 0.06, 0);
    setPick(
      pad,
      {
        title: `Step ${i}: "${st.piece.replace(/\n/g, "↵")}"`,
        subtitle: st.is_generated ? "Generated token" : "Prompt token",
        metrics: [
          { k: "token id", v: String(st.token) },
          { k: "entropy", v: `${st.entropy.toFixed(2)} nats` },
          ...(st.kl_from_base !== undefined ? [{ k: "KL vs base", v: st.kl_from_base.toFixed(4) }] : []),
        ],
        selection: { kind: "token", step: i, token: st.token, piece: st.piece },
        focusPoint: new THREE.Vector3(x, 0.5, 0),
      },
      pickables,
    );
    root.add(pad);

    if (showLabels && (isAct || nSteps <= 22 || i % 2 === 0)) {
      const sp = makeTextSprite(st.piece.replace(/\n/g, "↵") || "·", isAct ? p.focus : p.text, p.raised, isAct ? 0.34 : 0.26, isAct);
      sp.position.set(x, 0.35, (nHeads * zStep) * 0.5 + 0.75);
      root.add(sp);
    }
  });

  // Layer planes (distinguishing Global vs Sliding Window layers!)
  for (let l = 0; l < nLayers; l++) {
    const isGlobal = report.arch.kv_sliding_window === 0 || (report.arch.kv_global_period > 0 && (l + 1) % report.arch.kv_global_period === 0);
    const isolated = depthIndex >= 1 && depthIndex - 1 !== l;
    const planeW = nSteps * xStep + 0.8;
    const planeD = nHeads * zStep + 0.6;
    const plane = new THREE.Mesh(
      new THREE.PlaneGeometry(planeW, planeD),
      new THREE.MeshBasicMaterial({
        color: isGlobal ? p.accent : p.rule,
        transparent: true,
        opacity: isolated ? 0.02 : isGlobal ? 0.1 : 0.04,
        side: THREE.DoubleSide,
        depthWrite: false,
      }),
    );
    plane.rotation.x = -Math.PI / 2;
    plane.position.set(0, yOf(l), 0);
    root.add(plane);

    if (showLabels && !isolated) {
      const sp = makeTextSprite(`L${l}${isGlobal ? " GLOB" : ""}`, isGlobal ? p.accent : p.muted, p.raised, 0.28, isGlobal);
      sp.position.set(-planeW * 0.5 - 0.9, yOf(l), 0);
      root.add(sp);
    }
  }

  // Animated 3D Attention Arcs feeding the active token step across all layers & heads!
  const cur = report.steps[activeIdx]!;
  const qx = xOf(activeIdx);
  for (let l = 0; l < nLayers; l++) {
    if (depthIndex >= 1 && depthIndex - 1 !== l) continue;
    const la = cur.layers[l]!;
    const y = yOf(l);
    const edges = la.attn_edges ?? [];
    for (const edge of edges) {
      if (edge.weight < attnThreshold || edge.from > activeIdx) continue;
      const kx = xOf(edge.from);
      const z = zOf(edge.head);
      const span = Math.abs(qx - kx);
      const arcH = 0.25 + Math.min(1.6, span * 0.22 + edge.weight * 0.85);
      const curve = new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(kx, y, z),
        new THREE.Vector3((kx + qx) * 0.5, y + arcH, z),
        new THREE.Vector3(qx, y, z),
      );
      const hCol = categoryColor(p, edge.head);
      const tubeMat = makeFlowTubeMaterial(hCol, p.focus, 0.24 + edge.weight * 0.46, 1.4, edge.head * 0.19 + l * 0.11, false);
      animatedMaterials.push(tubeMat);
      const radius = 0.013 + edge.weight * 0.042;
      const arcMesh = new THREE.Mesh(new THREE.TubeGeometry(curve, 18, radius, 6, false), tubeMat);
      const fromTok = report.steps[edge.from];
      setPick(
        arcMesh,
        {
          title: `L${l} · H${edge.head} Attention Arc`,
          subtitle: `"${fromTok?.piece.replace(/\n/g, "↵") ?? edge.from}" → "${cur.piece.replace(/\n/g, "↵")}"`,
          metrics: [
            { k: "weight", v: `${(edge.weight * 100).toFixed(1)}%` },
            { k: "span", v: `${activeIdx - edge.from} tokens` },
          ],
          selection: { kind: "head", layer: l, head: edge.head, entropy: la.head_entropy?.[edge.head] ?? 0 },
          focusPoint: new THREE.Vector3((kx + qx) * 0.5, y + arcH * 0.6, z),
        },
        pickables,
      );
      root.add(arcMesh);
    }

    // Active query head node beads along Z
    for (let h = 0; h < nHeads; h++) {
      const z = zOf(h);
      const ent = la.head_entropy?.[h] ?? 1;
      const bead = new THREE.Mesh(
        new THREE.SphereGeometry(0.11, 12, 12),
        new THREE.MeshStandardMaterial({ color: categoryColor(p, h), emissive: categoryColor(p, h), emissiveIntensity: 0.6 }),
      );
      bead.position.set(qx, y, z);
      setPick(
        bead,
        {
          title: `L${l} · Query Head H${h}`,
          subtitle: `Step ${activeIdx} ("${cur.piece.replace(/\n/g, "↵")}")`,
          metrics: [{ k: "entropy", v: `${ent.toFixed(3)} nats` }],
          selection: { kind: "head", layer: l, head: h, entropy: ent },
          focusPoint: new THREE.Vector3(qx, y, z),
        },
        pickables,
      );
      root.add(bead);
    }
  }

  const midY = yOf(nLayers * 0.48);
  return {
    root,
    animatedMaterials,
    pickables,
    instanceMeta,
    defaultCamera: { pos: new THREE.Vector3(8.5, midY + 5.2, 13.8), target: new THREE.Vector3(0, midY, 0) },
    dispose: () => disposeGroup(root),
  };
}

// =================================================================================================
// 5. GALAXY — 3D Latent Space Starfield (Embeddings OR External `latent_project` 3D Store)
// =================================================================================================

function buildGalaxy(input: SceneBuildInput): BuiltScene {
  const { report, externalCloud, step, classFilter, neighbors, neighborOrigin, showLabels, palette: p, pixelRatio } = input;
  if (!report && !externalCloud) return buildStandbyScene(p);

  const root = new THREE.Group();
  const animatedMaterials: THREE.ShaderMaterial[] = [];
  const pickables: THREE.Object3D[] = [];
  const instanceMeta = new Map<THREE.InstancedMesh, PickMeta[]>();
  const yLift = 5.4;
  root.add(makeGridFloor(p, 30, -0.02));

  // Unify either external `latent_project` cloud or live model `report.cloud`
  const rawPoints = externalCloud
    ? externalCloud.points.map((pt) => ({
        token: pt.token,
        piece: `#${pt.token}`,
        class: pt.class,
        pos: pt.coords,
        norm: Math.hypot(pt.coords[0], pt.coords[1], pt.coords[2]),
      }))
    : (report?.cloud ?? []);

  // Normalize the starfield cloud by its own robust bounds so embedding stars fill the 3D galaxy
  // instead of collapsing into a tiny cluster next to high-norm final_norm residual vectors!
  const cloudBounds = normalizeBounds(rawPoints.map((pt) => pt.pos), 5.6, true);
  const trajTips: [number, number, number][] = [];
  if (!externalCloud && report) {
    for (const st of report.steps) {
      const last = st.trajectory[st.trajectory.length - 1];
      if (last) trajTips.push(last);
    }
  }
  const trajBounds = trajTips.length >= 2 ? normalizeBounds(trajTips, 4.2, true) : cloudBounds;

  // Build glowing shader starfield
  const classes = [...new Set(rawPoints.map((pt) => pt.class))].sort();
  const classIndex = new Map(classes.map((c, i) => [c, i]));
  const visible = classFilter ? rawPoints.filter((pt) => pt.class === classFilter) : rawPoints;

  const positions = new Float32Array(visible.length * 3);
  const colors = new Float32Array(visible.length * 3);
  const sizes = new Float32Array(visible.length);
  const alphas = new Float32Array(visible.length);
  const col = new THREE.Color();

  // Invisible small instanced spheres for crisp raycasting of cloud stars (capped at 512)
  const pickCount = Math.min(visible.length, 512);
  const pickGeo = new THREE.SphereGeometry(0.16, 8, 8);
  const pickMat = new THREE.MeshBasicMaterial({ visible: false });
  const pickInst = new THREE.InstancedMesh(pickGeo, pickMat, Math.max(1, pickCount));
  const pickMeta: PickMeta[] = [];
  const dummy = new THREE.Object3D();
  const posByToken = new Map<number, THREE.Vector3>();

  visible.forEach((pt, i) => {
    const v = mapCoord(pt.pos, cloudBounds, yLift, 6.0);
    posByToken.set(pt.token, v);
    positions[i * 3] = v.x;
    positions[i * 3 + 1] = v.y;
    positions[i * 3 + 2] = v.z;

    const isOrigin = neighborOrigin === pt.token;
    const isNeighbor = neighbors.some((n) => n.token === pt.token);
    if (isOrigin) col.copy(p.focus);
    else if (isNeighbor) col.copy(p.busy);
    else categoryColor(p, classIndex.get(pt.class) ?? 0, col);

    colors[i * 3] = col.r;
    colors[i * 3 + 1] = col.g;
    colors[i * 3 + 2] = col.b;
    sizes[i] = isOrigin ? 2.1 : isNeighbor ? 1.65 : 0.95 + Math.min(0.45, pt.norm * 0.04);
    alphas[i] = isOrigin || isNeighbor ? 0.96 : 0.72;

    if (i < pickCount) {
      dummy.position.copy(v);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      pickInst.setMatrixAt(i, dummy.matrix);
      pickMeta.push({
        title: `Token "${pt.piece.replace(/\n/g, "↵")}" (#${pt.token})`,
        subtitle: `Class: ${pt.class} · Click to query nearest neighbors`,
        metrics: [
          { k: "coords", v: `${pt.pos[0].toFixed(2)}, ${pt.pos[1].toFixed(2)}, ${pt.pos[2].toFixed(2)}` },
          { k: "‖v‖₂", v: pt.norm.toFixed(3) },
        ],
        selection: { kind: "cloud", token: pt.token, piece: pt.piece, class: pt.class, pos: pt.pos, norm: pt.norm },
        focusPoint: v.clone(),
      });
    }
  });

  const starGeo = new THREE.BufferGeometry();
  starGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  starGeo.setAttribute("aColor", new THREE.BufferAttribute(colors, 3));
  starGeo.setAttribute("aSize", new THREE.BufferAttribute(sizes, 1));
  starGeo.setAttribute("aAlpha", new THREE.BufferAttribute(alphas, 1));
  const starMat = makeGalaxyMaterial(p, pixelRatio);
  animatedMaterials.push(starMat);
  root.add(new THREE.Points(starGeo, starMat));

  if (pickCount > 0) {
    pickInst.instanceMatrix.needsUpdate = true;
    instanceMeta.set(pickInst, pickMeta);
    pickables.push(pickInst);
    root.add(pickInst);
  }

  // Nearest-neighbor glowing constellation tether lines!
  if (neighborOrigin !== null && neighbors.length > 0) {
    const originPos = posByToken.get(neighborOrigin);
    if (originPos) {
      for (const nb of neighbors) {
        const targetPos = posByToken.get(nb.token) ?? (nb.pos ? mapCoord(nb.pos, cloudBounds, yLift, 6.0) : undefined);
        if (!targetPos) continue;
        const lineGeo = new THREE.BufferGeometry().setFromPoints([originPos, targetPos]);
        root.add(
          new THREE.Line(
            lineGeo,
            new THREE.LineBasicMaterial({ color: p.busy, transparent: true, opacity: 0.4 + Math.max(0, nb.score) * 0.5 }),
          ),
        );
        if (showLabels) {
          const sp = makeTextSprite(`${nb.piece.replace(/\n/g, "↵")} (${nb.score.toFixed(2)})`, p.busy, p.raised, 0.28, false);
          sp.position.copy(targetPos).add(new THREE.Vector3(0, 0.34, 0));
          root.add(sp);
        }
      }
    }
  }

  // Sequence comet ribbon through the active prompt + generated trajectory in the galaxy!
  if (!externalCloud && report && report.steps.length >= 2) {
    const activeIdx = Math.min(step, report.steps.length - 1);
    const cometPts = report.steps.slice(0, activeIdx + 1).map((st) => {
      const tip = st.trajectory[st.trajectory.length - 1] ?? st.trajectory[0] ?? [0, 0, 0];
      return mapCoord(tip, trajBounds, yLift, 4.8);
    });
    if (cometPts.length >= 2) {
      const cCurve = new THREE.CatmullRomCurve3(cometPts);
      const cMat = makeFlowTubeMaterial(p.goldWisp, p.goldCore, 0.62, 1.1, 0, false);
      animatedMaterials.push(cMat);
      root.add(new THREE.Mesh(new THREE.TubeGeometry(cCurve, cometPts.length * 8, 0.042, 10, false), cMat));
    }
    const headPos = cometPts[cometPts.length - 1];
    if (headPos) {
      const head = new THREE.Mesh(
        new THREE.SphereGeometry(0.18, 18, 18),
        new THREE.MeshStandardMaterial({ color: p.goldCore, emissive: p.goldWisp, emissiveIntensity: 0.72 }),
      );
      head.position.copy(headPos);
      root.add(head);
      if (showLabels) {
        const cur = report.steps[activeIdx]!;
        const sp = makeTextSprite(`"${cur.piece.replace(/\n/g, "↵")}"`, p.focus, p.raised, 0.38, true);
        sp.position.copy(headPos).add(new THREE.Vector3(0, 0.48, 0));
        root.add(sp);
      }
    }

    // Active Steering Vector Dose arrows floating inside the Latent Galaxy!
    for (const dv of report.dose_vectors) {
      const vec = new THREE.Vector3(dv.dir[0] * dv.scale * trajBounds.inv, dv.dir[1] * dv.scale * trajBounds.inv, dv.dir[2] * dv.scale * trajBounds.inv);
      const len = Math.max(0.9, Math.min(5.2, vec.length()));
      if (vec.lengthSq() > 1e-8) {
        const origin = new THREE.Vector3(0, yLift, 0);
        const dir = vec.clone().normalize();
        root.add(new THREE.ArrowHelper(dir, origin, len, p.busy.getHex(), 0.42, 0.22));
        if (showLabels) {
          const sp = makeTextSprite(`${dv.label} (${dv.scale >= 0 ? "+" : ""}${dv.scale.toFixed(2)})`, p.busy, p.raised, 0.36, true);
          sp.position.copy(origin).addScaledVector(dir, len + 0.45);
          root.add(sp);
        }
      }
    }
  }

  return {
    root,
    animatedMaterials,
    pickables,
    instanceMeta,
    defaultCamera: { pos: new THREE.Vector3(11.8, yLift + 4.2, 12.6), target: new THREE.Vector3(0, yLift, 0) },
    dispose: () => disposeGroup(root),
  };
}

/** Main entry point: build whichever of the Observatory scenes is active. */
export function buildObservatoryScene(input: SceneBuildInput): BuiltScene {
  switch (input.mode) {
    case "lattice":
      return buildHoloLattice(input);
    case "cathedral":
      return buildCathedral(input);
    case "stream":
      return buildStream(input);
    case "neurons":
      return buildNeurons(input);
    case "cascade":
      return buildCascade(input);
    case "galaxy":
      return buildGalaxy(input);
  }
}
