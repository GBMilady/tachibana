// 3. NEURONS — 3D Topographic Neuron Activity Landscape & Direct Click-to-Edit Surgery

import * as THREE from "three";
import { heatColor } from "../palette";
import { makeGridFloor, makeTextSprite } from "../shaders";
import type { InterventionDraft } from "../types";
import { buildStandbyScene, disposeGroup, setPick } from "./shared";
import type { BuiltScene, PickMeta, SceneBuildInput } from "./shared";

export function buildNeurons(input: SceneBuildInput): BuiltScene {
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
