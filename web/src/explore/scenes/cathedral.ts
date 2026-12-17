// 1. CATHEDRAL — Layer Traversal & Architecture Tower (supports both full report AND live frames!)

import * as THREE from "three";
import { createLabelSprite } from "../labels3d";
import { categoryColor, heatColor } from "../palette";
import {
  makeFlowTubeMaterial,
  makeGridFloor,
} from "../shaders";
import type { FlowStep } from "../types";
import { buildStandbyScene, CATHEDRAL_LAYOUT, cathedralDepthY, disposeGroup, setPick } from "./shared";
import type { BuiltScene, PickMeta, SceneBuildInput } from "./shared";

export function buildCathedral(input: SceneBuildInput): BuiltScene {
  const { report, liveFrames, step, depthIndex, interventions, showGhost, showSkips, showLabels, palette: p } = input;
  const root = new THREE.Group();
  const labelsGroup = new THREE.Group();
  labelsGroup.name = "cathedral-labels";
  labelsGroup.visible = showLabels;
  root.add(labelsGroup);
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

  const { floorGap, baseY, embedRadius, deckRadius } = CATHEDRAL_LAYOUT;
  const topY = cathedralDepthY(nLayers + 1);
  root.add(makeGridFloor(p, 32, -0.02));

  // Normalize norms across depths for visual scale
  const norms = curStep ? curStep.depth_norms : (live?.depth_norms ?? []);
  const deltas = curStep ? curStep.depth_deltas : (live?.depth_deltas ?? []);
  const maxNorm = Math.max(1e-3, ...norms);
  const maxDelta = Math.max(1e-3, ...deltas);

  // 1. Central Residual Stream Spine Conduit (embed -> L0..LN-1 -> final_norm)
  const spinePts: THREE.Vector3[] = [];
  for (let d = 0; d <= nLayers + 1; d++) {
    spinePts.push(new THREE.Vector3(0, cathedralDepthY(d), 0));
  }
  const spineCurve = new THREE.CatmullRomCurve3(spinePts);
  const spineMat = makeFlowTubeMaterial(p.accent, p.focus, 0.62, 1.35, 0, false);
  animatedMaterials.push(spineMat);
  const spineMesh = new THREE.Mesh(new THREE.TubeGeometry(spineCurve, nLayers * 8, 0.12, 16, false), spineMat);
  root.add(spineMesh);

  // Embed floor disc (depth 0)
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

  if (!report && live) {
    const lbl = createLabelSprite("embed", `"${live.piece.replace(/\n/g, "↵")}"`, p, { accent: true, scale: 0.46 });
    if (lbl) {
      lbl.position.set(-deckRadius - 1.48, baseY + 0.14, 0);
      labelsGroup.add(lbl);
    }
  }

  // 2. Transformer Layer Decks (L0 .. LN-1)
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

    // Layer plane tags for completed reports come from hi-DPI `buildObservatoryLabels`;
    // during live streaming (before report arrives), show a lightweight tag in `labelsGroup`.
    if (!report) {
      const tag = createLabelSprite(`L${l}`, "", p, { accent: isDepthFocused, scale: isDepthFocused ? 0.46 : 0.38 });
      if (tag) {
        tag.position.set(-deckRadius - 1.48, y + 0.14, 0);
        labelsGroup.add(tag);
      }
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
    const sp = createLabelSprite(
      `"${pr.piece.replace(/\n/g, "↵")}"`,
      `${(pr.prob * 100).toFixed(0)}%`,
      p,
      {
        accent: idx === 0,
        tint: col,
        scale: idx === 0 ? 0.46 : 0.38,
      },
    );
    if (sp) {
      sp.position.set(px, topY + h + 0.44, pz);
      labelsGroup.add(sp);
    }
  });

  const midY = (baseY + topY) * 0.5;
  const camDist = Math.max(10.5, nLayers * 1.45);
  return {
    root,
    labelsGroup,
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
