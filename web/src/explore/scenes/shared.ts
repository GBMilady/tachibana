// Shared types, picking/disposal utilities, coordinate normalization, camera presets,
// and standby scene builder for the 3D Observatory scenes.

import * as THREE from "three";
import type { ScenePalette } from "../palette";
import {
  makeGoldenWispMaterial,
  makeGridFloor,
  makeHoloGridMaterial,
} from "../shaders";
import type {
  CameraPreset,
  ExploreMode,
  ExternalLatentCloud,
  FlowLiveFrame,
  FlowReport,
  InterventionDraft,
  NeighborLink,
  SelectionTarget,
} from "../types";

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

export interface SceneFrameState {
  elapsedSec: number;
  step?: number;
  depthIndex?: number;
  activeLayer?: number;
  activeStream?: number | null;
  streamEnergy?: number[];
}

export interface BuiltScene {
  root: THREE.Group;
  /** Optional scene-local 3D labels group whose `.visible` toggles live without geometry rebuild. */
  labelsGroup?: THREE.Group;
  animatedMaterials: THREE.ShaderMaterial[];
  /** Raycastable objects; InstancedMesh entries provide per-instance `PickMeta[]`. */
  pickables: THREE.Object3D[];
  instanceMeta: Map<THREE.InstancedMesh, PickMeta[]>;
  defaultCamera: { pos: THREE.Vector3; target: THREE.Vector3 };
  /** Smooth 3rd-person cinematic traversal spline & comet head (updated at 60fps in RAF). */
  chaseTrack?: ChaseTrack;
  /** Optional per-frame / per-step imperative update hook (avoids full geometry teardown on step ticks). */
  update?: (frame: SceneFrameState) => void;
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

export function setPick(obj: THREE.Object3D, meta: PickMeta, pickables: THREE.Object3D[]): void {
  obj.userData.pick = meta;
  pickables.push(obj);
}

export function disposeGroup(group: THREE.Object3D): void {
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
    if (obj instanceof THREE.InstancedMesh) {
      obj.dispose();
    }
  });
}

export function disposeMaterial(m: THREE.Material): void {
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
export function normalizeBounds(points: [number, number, number][], scale = 5.4, robust = false): { center: [number, number, number]; inv: number } {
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

export function mapCoord(pt: [number, number, number], bounds: { center: [number, number, number]; inv: number }, yOffset = 0, clampRadius?: number): THREE.Vector3 {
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

/** Shared geometry constants for Holo Lattice horizontal slabs so 3D labels lock cleanly onto planes. */
export const LATTICE_LAYOUT = {
  paneSize: 6.8,
  halfPane: 3.4,
  zGap: 2.85,
} as const;

/** Shared geometry constants for Cathedral layer decks so 3D labels align cleanly along the tower. */
export const CATHEDRAL_LAYOUT = {
  floorGap: 1.45,
  baseY: 0.65,
  embedRadius: 2.1,
  deckRadius: 2.85,
} as const;

export function latticeDepthZ(depthIndex: number, nDepths: number): number {
  const zTotal = Math.max(1, nDepths - 1) * LATTICE_LAYOUT.zGap;
  return zTotal * 0.5 - depthIndex * LATTICE_LAYOUT.zGap;
}

export function cathedralDepthY(depthIndex: number): number {
  return CATHEDRAL_LAYOUT.baseY + depthIndex * CATHEDRAL_LAYOUT.floorGap;
}

export function computeLatticeBounds(
  report: FlowReport | null,
  compareReport?: FlowReport | null,
): { center: [number, number, number]; inv: number } {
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
  return normalizeBounds(allCoords, 2.55, true);
}

export function mapLatticePoint(
  pt: [number, number, number],
  depthIndex: number,
  nDepths: number,
  bounds: { center: [number, number, number]; inv: number },
): THREE.Vector3 {
  const halfPane = LATTICE_LAYOUT.halfPane;
  const x = Math.max(-halfPane + 0.45, Math.min(halfPane - 0.45, (pt[0] - bounds.center[0]) * bounds.inv));
  const y = Math.max(-halfPane + 0.45, Math.min(halfPane - 0.45, (pt[1] - bounds.center[1]) * bounds.inv));
  const zSub = Math.max(-0.35, Math.min(0.35, (pt[2] - bounds.center[2]) * bounds.inv * 0.14));
  return new THREE.Vector3(x, y, latticeDepthZ(depthIndex, nDepths) + zSub);
}

export function cleanTokenPiece(piece: string): string {
  return piece.replace(/\r?\n/g, "↵").replace(/\t/g, "⇥");
}

export function shortDepthTag(depthName: string, depthIndex: number, nDepths: number): string {
  if (depthName === "embed" || depthIndex === 0) return "embed";
  if (depthName === "final_norm" || depthName === "final" || depthIndex === nDepths - 1) return "final";
  if (depthName.startsWith("resid_post.")) return `L${depthName.slice("resid_post.".length)}`;
  return depthName;
}

export interface ObservatoryLayerAnchor {
  depthIndex: number;
  tag: string;
  subtext: string;
  pos: THREE.Vector3;
  focused: boolean;
}

export interface ObservatoryCometCallout {
  text: string;
  subtext: string;
  pos: THREE.Vector3;
  offsetY: number;
}

export interface ObservatoryAnchorSet {
  layers: ObservatoryLayerAnchor[];
  cometCallout: ObservatoryCometCallout | null;
}

/**
 * Compute exact 3D label anchors for `lattice` and `cathedral` modes using the shared
 * slab and comet geometry formulas so 3D callout sprites lock directly onto the slabs
 * and the active residual comet head.
 */
export function computeObservatoryAnchors(
  report: FlowReport | null,
  stepIdx: number,
  mode: ExploreMode,
  depthIndex = -1,
  compareReport?: FlowReport | null,
): ObservatoryAnchorSet {
  if (!report || (mode !== "lattice" && mode !== "cathedral")) {
    return { layers: [], cometCallout: null };
  }
  const nLayers = report.arch.n_layers;
  const nDepths = mode === "lattice" ? report.depths.length : Math.max(report.depths.length, nLayers + 2);
  const clampedStep = Math.max(0, Math.min(stepIdx, Math.max(0, report.steps.length - 1)));
  const curStep = report.steps[clampedStep] ?? null;

  const layers: ObservatoryLayerAnchor[] = [];

  if (mode === "lattice") {
    for (let d = 0; d < nDepths; d++) {
      const depthName = report.depths[d] ?? (d === 0 ? "embed" : d === nDepths - 1 ? "final_norm" : `resid_post.${d - 1}`);
      const tag = shortDepthTag(depthName, d, nDepths);
      const lensTop = curStep?.depth_lens[d]?.[0];
      const norm = curStep?.depth_norms[d];
      const subtext = lensTop
        ? `"${cleanTokenPiece(lensTop.piece)}" ${(lensTop.prob * 100).toFixed(0)}%`
        : norm !== undefined
          ? `‖h‖ ${norm.toFixed(2)}`
          : "";
      layers.push({
        depthIndex: d,
        tag,
        subtext,
        pos: new THREE.Vector3(0, LATTICE_LAYOUT.halfPane + 0.56, latticeDepthZ(d, nDepths)),
        focused: depthIndex === d,
      });
    }

    let cometCallout: ObservatoryCometCallout | null = null;
    if (curStep && nDepths > 0) {
      const bounds = computeLatticeBounds(report, compareReport);
      const lastD = Math.max(0, nDepths - 1);
      const lastPt: [number, number, number] = curStep.trajectory[lastD] ?? [0, 0, 0];
      const head = mapLatticePoint(lastPt, lastD, nDepths, bounds);
      const offsetY = 0.62;
      const top1 = curStep.top_logits[0];
      cometCallout = {
        text: `t${curStep.step} "${cleanTokenPiece(curStep.piece)}"`,
        subtext: top1 ? `→ "${cleanTokenPiece(top1.piece)}" ${(top1.prob * 100).toFixed(0)}%` : `H ${curStep.entropy.toFixed(2)}`,
        pos: new THREE.Vector3(head.x, head.y + offsetY, head.z),
        offsetY,
      };
    }
    return { layers, cometCallout };
  }

  // Cathedral vertical tower layout
  for (let d = 0; d < nDepths; d++) {
    const depthName = report.depths[d] ?? (d === 0 ? "embed" : d === nDepths - 1 ? "final_norm" : `resid_post.${d - 1}`);
    const tag = shortDepthTag(depthName, d, nDepths);
    const lensTop = curStep?.depth_lens[d]?.[0];
    const norm = curStep?.depth_norms[d];
    const subtext = lensTop
      ? `"${cleanTokenPiece(lensTop.piece)}" ${(lensTop.prob * 100).toFixed(0)}%`
      : norm !== undefined
        ? `‖h‖ ${norm.toFixed(2)}`
        : "";
    layers.push({
      depthIndex: d,
      tag,
      subtext,
      pos: new THREE.Vector3(-CATHEDRAL_LAYOUT.deckRadius - 1.48, cathedralDepthY(d) + 0.14, 0),
      focused: depthIndex === d,
    });
  }

  let cometCallout: ObservatoryCometCallout | null = null;
  if (curStep) {
    const topY = cathedralDepthY(nLayers + 1);
    const top1 = curStep.top_logits[0];
    const pillarH = top1 ? 0.22 + top1.prob * 2.4 : 0.4;
    const offsetY = 1.08;
    cometCallout = {
      text: `t${curStep.step} "${cleanTokenPiece(curStep.piece)}"`,
      subtext: top1 ? `→ "${cleanTokenPiece(top1.piece)}" ${(top1.prob * 100).toFixed(0)}%` : `H ${curStep.entropy.toFixed(2)}`,
      pos: new THREE.Vector3(0, topY + pillarH + offsetY, 0),
      offsetY,
    };
  }
  return { layers, cometCallout };
}

/** Build a glowing holographic horizontal preview lattice before the first trace has run. */
export function buildStandbyScene(p: ScenePalette): BuiltScene {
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
