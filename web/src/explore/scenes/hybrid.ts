// Hybrid Architecture Anatomy 3D Observatory Scene:
// Renders GDN/SSM vs SparseAttn/QSA vs DenseAttn layer bands, glowing Per-Layer Embedding (PLE)
// markers, multi-stream Hyper-Connection (hc = 1..4) pulsing rails, a shared-expert backbone
// spine, and routed MoE expert clusters on a deep obsidian-black 3D void.

import * as THREE from "three";
import type { ScenePalette } from "../palette";
import {
  makeFlowTubeMaterial,
  makeGoldenWispMaterial,
  makeGridFloor,
} from "../shaders";
import type { ArchInfo } from "../types";
import { disposeGroup, setPick } from "./shared";
import type { BuiltScene, PickMeta, SceneBuildInput } from "./shared";

/** Obsidian-black void background mandated for all 3D Observatory scenes. */
export const HYBRID_SCENE_BG = 0x020408;

export type HybridMixerKind =
  | { kind: "dense_attn" }
  | { kind: "sparse_attn"; top_k_blocks: number }
  | { kind: "recurrent_ssm"; state_size: number; conv_kernel: number }
  | { kind: "hybrid" };

export interface HybridLayerAnatomy {
  layer: number;
  mixer: HybridMixerKind;
  has_ple: boolean;
  hc_streams: number;
  moe_routed_experts: number;
  moe_top_k: number;
  has_shared_expert: boolean;
  compress_ratio: number;
}

export interface HybridArchitectureMap {
  schema: string;
  model_name: string;
  layers: HybridLayerAnatomy[];
  n_recurrent: number;
  n_sparse_attn: number;
  n_dense_attn: number;
  n_ple: number;
  hc_streams: number;
  period_pattern: string;
  total_routed_experts: number;
  shared_expert_layers: number;
}

export interface HybridFrameState {
  /** Elapsed wall-clock or playback time in seconds. */
  elapsedSec: number;
  /** Optional active trace step index. */
  step?: number;
  /** Optional active depth index (`0` = embed, `layer + 1` = layer). */
  depthIndex?: number;
  /** Optional per-stream normalized energy values `[0..1]` for Hyper-Connection rails. */
  streamEnergy?: number[];
  /** Optional focused layer index for highlight emphasis. */
  activeLayer?: number;
  /** Optional stream filter (`null` = all streams, `0..3` = isolate single stream). */
  activeStream?: number | null;
}

export interface HybridSceneInput extends Partial<SceneBuildInput> {
  anatomy?: HybridArchitectureMap;
  selectedLayer?: number;
  activeStream?: number | null;
  palette?: ScenePalette;
}

export interface HybridSceneHandle extends BuiltScene {
  /** Dark obsidian background color hex (`0x020408`). */
  backgroundHex: number;
  /** Advance animated shader uniforms and per-stream Hyper-Connection energy modulation. */
  update: (frame: HybridFrameState) => void;
}

/** Reference 40-layer hybrid blueprint (30 GDN/SSM + 10 QSA + 1 PLE + 4 HC streams + Shared/Routed MoE). */
export function buildDemoHybrid40L(): HybridArchitectureMap {
  const layers: HybridLayerAnatomy[] = Array.from({ length: 40 }, (_, layer) => ({
    layer,
    mixer:
      (layer + 1) % 4 === 0
        ? { kind: "sparse_attn", top_k_blocks: 16 }
        : { kind: "recurrent_ssm", state_size: 128, conv_kernel: 4 },
    has_ple: layer === 0,
    hc_streams: 4,
    moe_routed_experts: 64,
    moe_top_k: 8,
    has_shared_expert: true,
    compress_ratio: 4,
  }));
  return {
    schema: "tachibana/hybrid-anatomy/v1",
    model_name: "hybrid-40l-gdn-qsa-hc4-moe",
    layers,
    n_recurrent: 30,
    n_sparse_attn: 10,
    n_dense_attn: 0,
    n_ple: 1,
    hc_streams: 4,
    period_pattern: "RRRS",
    total_routed_experts: 40 * 64,
    shared_expert_layers: 40,
  };
}

function defaultDarkPalette(): ScenePalette {
  return {
    light: false,
    surface: new THREE.Color(HYBRID_SCENE_BG),
    raised: new THREE.Color(0x0a101b),
    sel: new THREE.Color(0x162942),
    rule: new THREE.Color(0x1f3550),
    text: new THREE.Color(0xeaf4ff),
    muted: new THREE.Color(0x88a4c2),
    faint: new THREE.Color(0x314a66),
    accent: new THREE.Color(0x45d8ff),
    focus: new THREE.Color(0x7ae8ff),
    busy: new THREE.Color(0xffc84d),
    good: new THREE.Color(0x5ad496),
    warn: new THREE.Color(0xffa940),
    error: new THREE.Color(0xff5e78),
    fp32: new THREE.Color(0x5cc4ff),
    n64: new THREE.Color(0xf28d59),
    dense: new THREE.Color(0x5de0cc),
    moe: new THREE.Color(0xc48cff),
    heat1: new THREE.Color(0x62dcff),
    heat2: new THREE.Color(0xffc44d),
    heat3: new THREE.Color(0xff5e78),
    bar: new THREE.Color(0x45d8ff),
    holoSky: new THREE.Color(0x45dbff),
    holoDeep: new THREE.Color(0x0b4c7a),
    goldCore: new THREE.Color(0xfff1b8),
    goldWisp: new THREE.Color(0xffb433),
  };
}

function anatomyFromArchInfo(arch: ArchInfo, modelId: string): HybridArchitectureMap {
  const nLayers = Math.max(1, arch.n_layers);
  const layers: HybridLayerAnatomy[] = Array.from({ length: nLayers }, (_, layer) => ({
    layer,
    mixer: { kind: "dense_attn" },
    has_ple: false,
    hc_streams: 1,
    moe_routed_experts: arch.is_moe ? arch.n_experts : 0,
    moe_top_k: arch.is_moe ? arch.n_experts_active : 0,
    has_shared_expert: arch.shared_hidden_dim > 0,
    compress_ratio: 1,
  }));
  return {
    schema: "tachibana/hybrid-anatomy/v1",
    model_name: modelId,
    layers,
    n_recurrent: 0,
    n_sparse_attn: 0,
    n_dense_attn: nLayers,
    n_ple: 0,
    hc_streams: 1,
    period_pattern: "D",
    total_routed_experts: layers.reduce((acc, l) => acc + l.moe_routed_experts, 0),
    shared_expert_layers: layers.filter((l) => l.has_shared_expert).length,
  };
}

function mixerColor(mixer: HybridMixerKind, p: ScenePalette): THREE.Color {
  switch (mixer.kind) {
    case "recurrent_ssm":
      return p.holoSky.clone();
    case "sparse_attn":
      return p.goldWisp.clone();
    case "dense_attn":
      return p.good.clone();
    case "hybrid":
      return p.moe.clone();
  }
}

function mixerLabel(mixer: HybridMixerKind): string {
  switch (mixer.kind) {
    case "recurrent_ssm":
      return `GDN/SSM (state=${mixer.state_size}, k=${mixer.conv_kernel})`;
    case "sparse_attn":
      return `SparseAttn/QSA (top_k=${mixer.top_k_blocks})`;
    case "dense_attn":
      return "DenseAttn";
    case "hybrid":
      return "Hybrid";
  }
}

function streamOffset(streamIndex: number, streamCount: number): [number, number] {
  if (streamCount <= 1) return [0, 0];
  const radius = 0.88;
  const angle = (streamIndex / streamCount) * Math.PI * 2 + Math.PI * 0.25;
  return [Math.cos(angle) * radius, Math.sin(angle) * radius];
}

/**
 * Build the 3D Hybrid Architecture Anatomy scene on an obsidian-black void.
 *
 * Visualizes:
 *  - Color-coded layer-type bands (`RecurrentSsm` cyan, `SparseAttn` amber-gold, `DenseAttn` emerald, `Hybrid` violet)
 *  - Glowing Per-Layer Embedding (`PLE`) torus markers
 *  - Multi-stream Hyper-Connection (`hc = 1..4`) parallel pulsing energy rails + inter-stream bridges
 *  - Shared-expert golden backbone spine alongside radial routed MoE expert clusters
 */
export function buildHybridAnatomyScene(input: HybridSceneInput = {}): HybridSceneHandle {
  const p = input.palette ?? defaultDarkPalette();
  const anatomy =
    input.anatomy ??
    (input.report ? anatomyFromArchInfo(input.report.arch, input.report.model_id) : buildDemoHybrid40L());
  const selectedLayer = input.selectedLayer ?? (input.depthIndex !== undefined && input.depthIndex >= 1 ? input.depthIndex - 1 : -1);
  const initialStreamFilter = input.activeStream ?? null;

  const root = new THREE.Group();
  root.name = "hybrid-anatomy-root";
  const animatedMaterials: THREE.ShaderMaterial[] = [];
  const pickables: THREE.Object3D[] = [];
  const instanceMeta = new Map<THREE.InstancedMesh, PickMeta[]>();

  const nLayers = Math.max(1, anatomy.layers.length);
  const zStep = nLayers > 24 ? 0.92 : 1.35;
  const zTotal = Math.max(1, nLayers - 1) * zStep;
  const zStart = zTotal * 0.5;
  const zOfLayer = (l: number) => zStart - l * zStep;

  // Dark obsidian architectural grid floor well below the floating anatomy chassis.
  root.add(makeGridFloor(p, Math.max(36, zTotal + 16), -3.6));

  const bandWidth = 4.6;
  const bandHeight = 3.2;
  const bandDepth = 0.14;

  // Shared geometries reused across layer bands to keep GPU footprint compact.
  const slabGeo = new THREE.BoxGeometry(bandWidth, bandHeight, bandDepth);
  const slabEdgesGeo = new THREE.EdgesGeometry(slabGeo);
  const pleTorusGeo = new THREE.TorusGeometry(2.38, 0.055, 14, 48);
  const pleHaloMaterials: THREE.MeshStandardMaterial[] = [];
  const pleMeshes: THREE.Mesh[] = [];
  const bandMaterials: THREE.MeshStandardMaterial[] = [];

  // 1. Color-coded layer-type bands + glowing PLE markers
  for (const la of anatomy.layers) {
    const z = zOfLayer(la.layer);
    const col = mixerColor(la.mixer, p);
    const isSelected = selectedLayer === la.layer;
    const dimmed = selectedLayer >= 0 && !isSelected;

    const slabMat = new THREE.MeshStandardMaterial({
      color: col,
      emissive: col,
      emissiveIntensity: isSelected ? 0.52 : dimmed ? 0.08 : 0.22,
      transparent: true,
      opacity: isSelected ? 0.34 : dimmed ? 0.07 : 0.16,
      roughness: 0.35,
      metalness: 0.15,
      depthWrite: false,
    });
    bandMaterials.push(slabMat);

    const slab = new THREE.Mesh(slabGeo, slabMat);
    slab.position.set(0, 0, z);
    slab.name = `layer-band-${la.layer}`;

    setPick(
      slab,
      {
        title: `Layer L${la.layer} · ${mixerLabel(la.mixer)}`,
        subtitle: `HC×${la.hc_streams}${la.has_ple ? " · PLE" : ""}${la.has_shared_expert ? " · Shared FFN" : ""}`,
        metrics: [
          { k: "Mixer", v: mixerLabel(la.mixer) },
          { k: "HC streams", v: String(la.hc_streams) },
          { k: "PLE", v: la.has_ple ? "active" : "none" },
          { k: "MoE routed", v: la.moe_routed_experts > 0 ? `${la.moe_routed_experts} (top-${la.moe_top_k})` : "dense" },
          { k: "Compress", v: `${la.compress_ratio}x` },
        ],
        selection: { kind: "layer", layer: la.layer, depthIndex: la.layer + 1 },
        focusPoint: new THREE.Vector3(0, 0, z),
      },
      pickables,
    );
    root.add(slab);

    const borderMat = new THREE.LineBasicMaterial({
      color: isSelected ? p.focus : col,
      transparent: true,
      opacity: isSelected ? 0.95 : dimmed ? 0.2 : 0.62,
    });
    const border = new THREE.LineSegments(slabEdgesGeo, borderMat);
    border.position.set(0, 0, z);
    root.add(border);

    if (la.has_ple) {
      const pleMat = new THREE.MeshStandardMaterial({
        color: p.error,
        emissive: p.error,
        emissiveIntensity: 0.9,
        roughness: 0.2,
        metalness: 0.25,
      });
      pleHaloMaterials.push(pleMat);
      const pleRing = new THREE.Mesh(pleTorusGeo, pleMat);
      pleRing.position.set(0, 0, z);
      pleRing.name = `ple-marker-${la.layer}`;
      pleMeshes.push(pleRing);
      root.add(pleRing);
    }
  }

  // 2. Multi-stream Hyper-Connection (`hc = 1..4`) parallel pulsing rails
  const streamCount = Math.max(1, Math.min(4, anatomy.hc_streams));
  const streamPalette = [p.holoSky, p.goldWisp, p.moe, p.good];
  const railMaterials: THREE.ShaderMaterial[] = [];

  for (let s = 0; s < streamCount; s++) {
    const [ox, oy] = streamOffset(s, streamCount);
    const pts: THREE.Vector3[] = [];
    for (let l = 0; l < nLayers; l++) {
      const z = zOfLayer(l);
      const wave = Math.sin(l * 0.45 + s * 1.4) * 0.08;
      pts.push(new THREE.Vector3(ox + wave, oy - wave * 0.6, z));
    }
    if (pts.length === 1) {
      pts.push(new THREE.Vector3(ox, oy, zStart - 1.2));
    }
    const curve = new THREE.CatmullRomCurve3(pts);
    const railCol = streamPalette[s % streamPalette.length]!;
    const active = initialStreamFilter === null || initialStreamFilter === s;
    const mat = makeFlowTubeMaterial(railCol, p.goldCore, active ? 0.88 : 0.16, 0.95 + s * 0.14, s * 0.25, true);
    animatedMaterials.push(mat);
    railMaterials.push(mat);

    const railGeo = new THREE.TubeGeometry(curve, Math.max(24, nLayers * 4), 0.058, 10, false);
    const railMesh = new THREE.Mesh(railGeo, mat);
    railMesh.name = `hc-stream-rail-${s}`;
    root.add(railMesh);
  }

  // Inter-stream Hyper-Connection cross-bridges connecting rails at each layer when hc > 1
  if (streamCount > 1) {
    const bridgePositions: number[] = [];
    for (let l = 0; l < nLayers; l++) {
      const z = zOfLayer(l);
      for (let s = 0; s < streamCount; s++) {
        const [x1, y1] = streamOffset(s, streamCount);
        const [x2, y2] = streamOffset((s + 1) % streamCount, streamCount);
        bridgePositions.push(x1, y1, z, x2, y2, z);
      }
    }
    const bridgeGeo = new THREE.BufferGeometry();
    bridgeGeo.setAttribute("position", new THREE.Float32BufferAttribute(bridgePositions, 3));
    const bridgeMat = new THREE.LineBasicMaterial({
      color: p.accent,
      transparent: true,
      opacity: 0.28,
    });
    const bridges = new THREE.LineSegments(bridgeGeo, bridgeMat);
    bridges.name = "hc-stream-bridges";
    root.add(bridges);
  }

  // 3. Shared-expert backbone spine along the lower channel (`y = -2.15`)
  const sharedLayers = anatomy.layers.filter((l) => l.has_shared_expert);
  if (sharedLayers.length > 0) {
    const spineY = -2.15;
    const spinePts = sharedLayers.map((l) => new THREE.Vector3(0, spineY, zOfLayer(l.layer)));
    if (spinePts.length === 1) {
      spinePts.push(new THREE.Vector3(0, spineY, spinePts[0]!.z - 1.0));
    }
    const spineCurve = new THREE.CatmullRomCurve3(spinePts);
    const spineMat = makeGoldenWispMaterial(p.goldCore, p.goldWisp, 0.92, 0.6, 0.1, 1.35);
    animatedMaterials.push(spineMat);
    const spineMesh = new THREE.Mesh(
      new THREE.TubeGeometry(spineCurve, Math.max(20, sharedLayers.length * 4), 0.082, 12, false),
      spineMat,
    );
    spineMesh.name = "shared-expert-spine";
    root.add(spineMesh);

    const nodeGeo = new THREE.OctahedronGeometry(0.14, 0);
    const nodeMat = new THREE.MeshStandardMaterial({
      color: p.goldCore,
      emissive: p.goldWisp,
      emissiveIntensity: 0.65,
      roughness: 0.25,
      metalness: 0.3,
    });
    const spineNodes = new THREE.InstancedMesh(nodeGeo, nodeMat, sharedLayers.length);
    spineNodes.name = "shared-expert-nodes";
    const dummy = new THREE.Object3D();
    sharedLayers.forEach((l, idx) => {
      dummy.position.set(0, spineY, zOfLayer(l.layer));
      dummy.scale.setScalar(1);
      dummy.updateMatrix();
      spineNodes.setMatrixAt(idx, dummy.matrix);
    });
    spineNodes.instanceMatrix.needsUpdate = true;
    root.add(spineNodes);
  }

  // 4. Routed MoE expert clusters arranged in a luminous upper crown arc per MoE layer
  const moeLayers = anatomy.layers.filter((l) => l.moe_routed_experts > 0);
  const maxPodsPerLayer = 12;
  const totalPods = moeLayers.reduce((acc, l) => acc + Math.min(maxPodsPerLayer, l.moe_routed_experts), 0);
  if (totalPods > 0) {
    const podGeo = new THREE.OctahedronGeometry(0.11, 0);
    const podMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      emissive: p.moe,
      emissiveIntensity: 0.45,
      roughness: 0.25,
      metalness: 0.35,
    });
    const podsMesh = new THREE.InstancedMesh(podGeo, podMat, totalPods);
    podsMesh.name = "routed-moe-clusters";
    const podMetas: PickMeta[] = [];
    const dummy = new THREE.Object3D();
    const tmpCol = new THREE.Color();

    let instanceIdx = 0;
    for (const la of moeLayers) {
      const podCount = Math.min(maxPodsPerLayer, la.moe_routed_experts);
      const activeCount = Math.min(podCount, Math.max(1, Math.round((la.moe_top_k / Math.max(1, la.moe_routed_experts)) * podCount)));
      const z = zOfLayer(la.layer);
      for (let e = 0; e < podCount; e++) {
        const frac = podCount === 1 ? 0.5 : e / (podCount - 1);
        const angle = Math.PI * (0.18 + frac * 0.64);
        const radius = 2.65;
        const x = Math.cos(angle) * radius;
        const y = Math.sin(angle) * radius * 0.72 + 0.65;
        const isActive = e < activeCount;

        dummy.position.set(x, y, z);
        dummy.scale.setScalar(isActive ? 1.25 : 0.78);
        dummy.updateMatrix();
        podsMesh.setMatrixAt(instanceIdx, dummy.matrix);

        tmpCol.copy(isActive ? p.moe : p.holoDeep).lerp(p.goldCore, isActive ? 0.18 : 0.0);
        podsMesh.setColorAt(instanceIdx, tmpCol);

        podMetas.push({
          title: `Routed Expert L${la.layer}.E${e}`,
          subtitle: isActive ? `Active cluster (top-${la.moe_top_k}/${la.moe_routed_experts})` : `Standby pool (${la.moe_routed_experts} experts)`,
          metrics: [
            { k: "Site", v: `routed_expert.${la.layer}.${e}` },
            { k: "Layer", v: `L${la.layer}` },
            { k: "Pool", v: `${la.moe_routed_experts} routed` },
          ],
          selection: { kind: "expert", layer: la.layer, expert: e, weight: isActive ? 1 / activeCount : 0, selected: isActive },
          focusPoint: new THREE.Vector3(x, y, z),
        });
        instanceIdx++;
      }
    }
    podsMesh.instanceMatrix.needsUpdate = true;
    if (podsMesh.instanceColor) podsMesh.instanceColor.needsUpdate = true;
    instanceMeta.set(podsMesh, podMetas);
    pickables.push(podsMesh);
    root.add(podsMesh);
  }

  let disposed = false;

  const update = (frame: HybridFrameState): void => {
    if (disposed) return;
    const t = frame.elapsedSec;
    for (const mat of animatedMaterials) {
      if (mat.uniforms.uTime) {
        mat.uniforms.uTime.value = t;
      }
    }

    const filterStream = frame.activeStream !== undefined ? frame.activeStream : initialStreamFilter;
    railMaterials.forEach((mat, s) => {
      const energy = frame.streamEnergy?.[s] ?? 0.65 + 0.25 * Math.sin(t * 1.7 + s * 1.2);
      const isSelectedStream = filterStream === null || filterStream === s;
      if (mat.uniforms.uOpacity) {
        mat.uniforms.uOpacity.value = isSelectedStream ? Math.min(0.95, 0.55 + energy * 0.4) : 0.12;
      }
      if (mat.uniforms.uSpeed) {
        mat.uniforms.uSpeed.value = (isSelectedStream ? 0.85 : 0.35) + energy * 0.7;
      }
    });

    const pulse = 1 + 0.045 * Math.sin(t * 2.4);
    for (const pleMesh of pleMeshes) {
      pleMesh.scale.set(pulse, pulse, 1);
    }
    for (const pleMat of pleHaloMaterials) {
      pleMat.emissiveIntensity = 0.72 + 0.32 * (0.5 + 0.5 * Math.sin(t * 2.4));
    }

    const resolvedActiveLayer =
      frame.activeLayer !== undefined
        ? frame.activeLayer
        : frame.depthIndex !== undefined
          ? frame.depthIndex >= 1
            ? frame.depthIndex - 1
            : -1
          : undefined;
    if (resolvedActiveLayer !== undefined) {
      bandMaterials.forEach((mat, idx) => {
        const isFocus = idx === resolvedActiveLayer;
        mat.emissiveIntensity = isFocus ? 0.56 : resolvedActiveLayer >= 0 ? 0.09 : 0.22;
        mat.opacity = isFocus ? 0.36 : resolvedActiveLayer >= 0 ? 0.08 : 0.16;
      });
    }
  };

  const dispose = (): void => {
    if (disposed) return;
    disposed = true;
    disposeGroup(root);
    slabGeo.dispose();
    slabEdgesGeo.dispose();
    pleTorusGeo.dispose();
    animatedMaterials.length = 0;
    railMaterials.length = 0;
    pleHaloMaterials.length = 0;
    pleMeshes.length = 0;
    bandMaterials.length = 0;
    pickables.length = 0;
    instanceMeta.clear();
  };

  return {
    root,
    animatedMaterials,
    pickables,
    instanceMeta,
    defaultCamera: {
      pos: new THREE.Vector3(11.5, 5.2, zStart + 8.8),
      target: new THREE.Vector3(0, 0, 0),
    },
    backgroundHex: HYBRID_SCENE_BG,
    update,
    dispose,
  };
}
