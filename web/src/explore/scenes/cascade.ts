// 4. CASCADE — Space-Time Attention Cathedral (Tokens × Layers × Query Heads)

import * as THREE from "three";
import { categoryColor } from "../palette";
import {
  makeFlowTubeMaterial,
  makeGridFloor,
  makeTextSprite,
} from "../shaders";
import { buildStandbyScene, disposeGroup, setPick } from "./shared";
import type { BuiltScene, PickMeta, SceneBuildInput } from "./shared";

export function buildCascade(input: SceneBuildInput): BuiltScene {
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
