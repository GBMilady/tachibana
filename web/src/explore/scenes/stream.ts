// 2. STREAM — Residual Stream 3D PCA Trajectory (with Dual Base vs Steered Ghosting & Dose Arrows!)

import * as THREE from "three";
import { heatColor } from "../palette";
import {
  makeGoldenWispMaterial,
  makeGridFloor,
  makeTextSprite,
} from "../shaders";
import {
  buildStandbyScene,
  disposeGroup,
  mapCoord,
  normalizeBounds,
  setPick,
} from "./shared";
import type { BuiltScene, PickMeta, SceneBuildInput } from "./shared";

export function buildStream(input: SceneBuildInput): BuiltScene {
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
