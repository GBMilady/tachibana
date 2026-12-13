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
