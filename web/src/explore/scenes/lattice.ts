// 0. HOLO LATTICE (DEFAULT HERO MODE) — Horizontal Futuristic Holographic Sky-Blue Glass Grids
//    with HDR Bloom, Golden Wispy Residual Stream Trail, Neighboring Neurons, Alternate Stream
//    Paths, Accurate Front-to-Back Vector Coordinates, & 3rd-Person Chase Camera Track!

import * as THREE from "three";
import {
  makeEmberStreamMaterial,
  makeFlowTubeMaterial,
  makeGoldenWispMaterial,
  makeGridFloor,
  makeHoloGridMaterial,
  makeTextSprite,
} from "../shaders";
import type { FlowStep, InterventionDraft } from "../types";
import {
  buildStandbyScene,
  disposeGroup,
  normalizeBounds,
  setPick,
} from "./shared";
import type {
  BuiltScene,
  ChaseWaypoint,
  PickMeta,
  SceneBuildInput,
} from "./shared";

export function buildHoloLattice(input: SceneBuildInput): BuiltScene {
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
