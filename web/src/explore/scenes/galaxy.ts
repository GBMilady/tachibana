// 5. GALAXY — 3D Latent Space Starfield (Embeddings OR External `latent_project` 3D Store)

import * as THREE from "three";
import { categoryColor } from "../palette";
import {
  makeFlowTubeMaterial,
  makeGalaxyMaterial,
  makeGridFloor,
  makeTextSprite,
} from "../shaders";
import {
  buildStandbyScene,
  disposeGroup,
  mapCoord,
  normalizeBounds,
} from "./shared";
import type { BuiltScene, PickMeta, SceneBuildInput } from "./shared";

export function buildGalaxy(input: SceneBuildInput): BuiltScene {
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
