// Interactive Three.js WebGL2 viewport for the 3D Observatory:
// - HDR Post-Processing Pipeline (`EffectComposer` -> `RenderPass` -> `UnrealBloomPass` -> `OutputPass` -> `ShaderPass(FXAAShader)`)
// - Hi-DPI 2D-canvas 3D callout labels (`buildObservatoryLabels`) with live `.visible` toggle
// - Smooth 360ms `easeOutCubic` camera flight interpolation (cancels cleanly on OrbitControls drag)
// - Interactive bottom-right 3D Axis Orientation Gizmo synced to `camera.quaternion`
// - Cinematic 3rd-Person Follow Camera (`followCam`) gliding behind the golden residual comet head
// - Clean WebGL fallback & `webglcontextlost` / `webglcontextrestored` recovery

import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { ShaderPass } from "three/examples/jsm/postprocessing/ShaderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { FXAAShader } from "three/examples/jsm/shaders/FXAAShader.js";
import { TextButton } from "../controls/TextButton";
import { vars } from "../controls/vars";
import { useStore } from "../store/store";
import { buildObservatoryLabels, disposeLabelsGroup } from "./labels3d";
import { readPalette, watchTheme } from "./palette";
import type { ScenePalette } from "./palette";
import { getHybridAnatomyData, getHybridStreamFilter, useHybridAnatomyVersion } from "./registerBuiltinScenes";
import { useCustomObservatoryScenes } from "./sceneRegistry";
import { buildObservatoryScene, cameraForPreset } from "./scenes";
import type { BuiltScene, PickMeta } from "./scenes";
import { explore, patchExplore, queryTokenNeighbors, resolveCompareRef, triggerCameraPreset } from "./store";
import type { CameraPreset, ExploreMode } from "./types";

const MODES: { id: ExploreMode; key: string; label: string }[] = [
  { id: "lattice", key: "1", label: "Holo Lattice" },
  { id: "cathedral", key: "2", label: "Cathedral" },
  { id: "stream", key: "3", label: "Stream" },
  { id: "neurons", key: "4", label: "Neurons" },
  { id: "cascade", key: "5", label: "Cascade" },
  { id: "galaxy", key: "6", label: "Galaxy" },
];

const PRESETS: { id: CameraPreset; label: string }[] = [
  { id: "iso", label: "Iso" },
  { id: "top", label: "Top" },
  { id: "front", label: "Front" },
  { id: "side", label: "Side" },
];

export const BLOOM_LEVELS = [
  { id: "off", label: "Off", strength: 0 },
  { id: "low", label: "Low", strength: 0.55 },
  { id: "high", label: "High", strength: 1.05 },
] as const;

type BloomTier = (typeof BLOOM_LEVELS)[number]["id"];

function bloomTierOf(strength: number): BloomTier {
  if (strength <= 0.01) return "off";
  if (strength <= 0.78) return "low";
  return "high";
}

const CAMERA_FLIGHT_MS = 360;
const GIZMO_RADIUS = 24;

interface CameraFlight {
  startPos: THREE.Vector3;
  startTarget: THREE.Vector3;
  endPos: THREE.Vector3;
  endTarget: THREE.Vector3;
  startTimeMs: number;
  durationMs: number;
}

interface GizmoAxisRefs {
  lineX: SVGLineElement | null;
  lineY: SVGLineElement | null;
  lineZ: SVGLineElement | null;
  negX: SVGCircleElement | null;
  negY: SVGCircleElement | null;
  negZ: SVGCircleElement | null;
  btnX: HTMLButtonElement | null;
  btnY: HTMLButtonElement | null;
  btnZ: HTMLButtonElement | null;
}

export interface ViewportPipeline {
  renderer: THREE.WebGLRenderer;
  composer: EffectComposer;
  bloomPass: UnrealBloomPass;
  fxaaPass: ShaderPass;
  controls: OrbitControls;
  dispose: () => void;
}

export interface ViewportPipelineArgs {
  canvas: HTMLCanvasElement;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  width: number;
  height: number;
  dpr: number;
  initialBloom: number;
}

export interface Viewport3DProps {
  /** True when 3D Hybrid mode is rendering the fallback 40L synthetic demo instead of live model anatomy. */
  hybridIsDemo?: boolean;
  /** @internal Optional headless WebGL pipeline factory for deterministic unit testing in jsdom. */
  createPipeline?: (args: ViewportPipelineArgs) => ViewportPipeline | null;
}

function createWebGL(canvas: HTMLCanvasElement): THREE.WebGLRenderer | null {
  try {
    return new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false, powerPreference: "high-performance" });
  } catch {
    return null;
  }
}

function createDefaultPipeline({
  canvas,
  scene,
  camera,
  width,
  height,
  dpr,
  initialBloom,
}: ViewportPipelineArgs): ViewportPipeline | null {
  const renderer = createWebGL(canvas);
  if (!renderer) return null;
  renderer.setPixelRatio(dpr);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.setSize(width, height, false);

  const composer = new EffectComposer(renderer);
  composer.setPixelRatio(dpr);
  composer.setSize(width, height);
  const renderPass = new RenderPass(scene, camera);
  const bloomPass = new UnrealBloomPass(
    new THREE.Vector2(width, height),
    initialBloom,
    0.42,
    0.78,
  );
  bloomPass.enabled = initialBloom > 0.001;
  const outputPass = new OutputPass();
  const fxaaPass = new ShaderPass(FXAAShader);
  const fxaaResUniform = fxaaPass.uniforms["resolution"] as { value: THREE.Vector2 } | undefined;
  fxaaResUniform?.value.set(1 / (width * dpr), 1 / (height * dpr));

  composer.addPass(renderPass);
  composer.addPass(bloomPass);
  composer.addPass(outputPass);
  composer.addPass(fxaaPass);

  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.075;
  controls.rotateSpeed = 0.72;
  controls.zoomSpeed = 0.9;
  controls.minDistance = 1.6;
  controls.maxDistance = 64;
  controls.autoRotateSpeed = 0.55;

  return {
    renderer,
    composer,
    bloomPass,
    fxaaPass,
    controls,
    dispose: () => {
      controls.dispose();
      fxaaPass.dispose();
      bloomPass.dispose();
      composer.dispose();
      renderer.dispose();
    },
  };
}

function startCameraFlight(
  st: { camera: THREE.PerspectiveCamera; controls: OrbitControls; flyTo: CameraFlight | null },
  endPos: THREE.Vector3,
  endTarget: THREE.Vector3,
  durationMs = CAMERA_FLIGHT_MS,
): void {
  st.flyTo = {
    startPos: st.camera.position.clone(),
    startTarget: st.controls.target.clone(),
    endPos: endPos.clone(),
    endTarget: endTarget.clone(),
    startTimeMs: performance.now(),
    durationMs,
  };
}

function findCometCallout(group: THREE.Group): THREE.Sprite | null {
  for (const child of group.children) {
    if (child instanceof THREE.Sprite && child.userData.role === "comet-callout") {
      return child;
    }
  }
  return null;
}

export function Viewport3D({ hybridIsDemo, createPipeline }: Viewport3DProps = {}) {
  const s = useStore(explore);
  const customScenes = useCustomObservatoryScenes();
  const hybridAnatomyVersion = useHybridAnatomyVersion();
  const allModes = [...MODES, ...customScenes.map((cs) => ({ id: cs.id as ExploreMode, key: cs.key, label: cs.label }))];
  const createPipelineRef = useRef(createPipeline);
  createPipelineRef.current = createPipeline;
  const hostRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const gizmoRefs = useRef<GizmoAxisRefs>({
    lineX: null,
    lineY: null,
    lineZ: null,
    negX: null,
    negY: null,
    negZ: null,
    btnX: null,
    btnY: null,
    btnZ: null,
  });
  const [noWebGL, setNoWebGL] = useState(false);
  const [contextLost, setContextLost] = useState(false);
  const [webglEpoch, setWebglEpoch] = useState(0);

  // Imperative Three.js handles kept in refs so React renders never recreate the WebGL context
  const threeRef = useRef<{
    renderer: THREE.WebGLRenderer;
    composer: EffectComposer;
    bloomPass: UnrealBloomPass;
    fxaaPass: ShaderPass;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    keyLight: THREE.DirectionalLight;
    rimLight: THREE.DirectionalLight;
    hemi: THREE.HemisphereLight;
    built: BuiltScene | null;
    labelsGroup: THREE.Group | null;
    cometCalloutSprite: THREE.Sprite | null;
    palette: ScenePalette;
    flyTo: CameraFlight | null;
    lastFocus: THREE.Vector3 | undefined;
    lastMode: ExploreMode | null;
    lastBuiltStep: number;
    rebuildScene: () => void;
    /** Smooth 60fps front-to-back traversal cursor (synced with store.traverseT). */
    liveT: number;
    lastSyncAt: number;
    lastElapsed: number;
  } | null>(null);

  // Keep liveT aligned whenever user scrubs the traversal slider or changes step
  useEffect(() => {
    if (threeRef.current) {
      threeRef.current.liveT = s.traverseT;
    }
  }, [s.traverseT, s.step]);

  // Update bloom strength & enable flag live without recreating composer
  useEffect(() => {
    const st = threeRef.current;
    if (!st) return;
    st.bloomPass.strength = s.bloomStrength;
    st.bloomPass.enabled = s.bloomStrength > 0.001;
  }, [s.bloomStrength]);

  // Toggle 3D labels visibility live with zero geometry rebuild
  useEffect(() => {
    const st = threeRef.current;
    if (!st) return;
    if (st.labelsGroup) st.labelsGroup.visible = s.showLabels;
    if (st.built?.labelsGroup) st.built.labelsGroup.visible = s.showLabels;
  }, [s.showLabels]);

  // 1. Mount renderer, HDR Bloom + OutputPass + FXAA composer, camera, lights, OrbitControls, ResizeObserver, RAF loop
  useEffect(() => {
    const host = hostRef.current;
    const canvas = canvasRef.current;
    if (!host || !canvas) return;

    const palette = readPalette();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const scene = new THREE.Scene();
    scene.background = palette.surface.clone();
    scene.fog = new THREE.FogExp2(palette.surface.getHex(), 0.012);

    const rect = host.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width));
    const h = Math.max(1, Math.floor(rect.height));

    const camera = new THREE.PerspectiveCamera(46, w / h, 0.08, 220);
    camera.position.set(11.6, 4.8, 16.5);

    const initialBloom = explore.get().bloomStrength;
    const pipeline = (createPipelineRef.current ?? createDefaultPipeline)({
      canvas,
      scene,
      camera,
      width: w,
      height: h,
      dpr,
      initialBloom,
    });
    if (!pipeline) {
      setNoWebGL(true);
      return;
    }
    const { renderer, composer, bloomPass, fxaaPass, controls } = pipeline;
    const fxaaResUniform = fxaaPass.uniforms["resolution"] as { value: THREE.Vector2 } | undefined;

    const hemi = new THREE.HemisphereLight(palette.holoSky, palette.surface, 0.78);
    const keyLight = new THREE.DirectionalLight(palette.text, 0.95);
    keyLight.position.set(10, 18, 14);
    const rimLight = new THREE.DirectionalLight(palette.holoSky, 1.05);
    rimLight.position.set(-12, 8, -12);
    scene.add(hemi, keyLight, rimLight);

    const state = {
      renderer,
      composer,
      bloomPass,
      fxaaPass,
      scene,
      camera,
      controls,
      keyLight,
      rimLight,
      hemi,
      built: null as BuiltScene | null,
      labelsGroup: null as THREE.Group | null,
      cometCalloutSprite: null as THREE.Sprite | null,
      palette,
      flyTo: null as CameraFlight | null,
      lastFocus: undefined as THREE.Vector3 | undefined,
      lastMode: null as ExploreMode | null,
      lastBuiltStep: -1,
      rebuildScene: () => {},
      liveT: explore.get().traverseT,
      lastSyncAt: 0,
      lastElapsed: 0,
    };
    threeRef.current = state;

    const onControlStart = () => {
      state.flyTo = null;
    };
    controls.addEventListener("start", onControlStart);

    const onContextLost = (e: Event) => {
      e.preventDefault();
      setContextLost(true);
    };
    const onContextRestored = () => {
      setContextLost(false);
      setWebglEpoch((n) => n + 1);
    };
    canvas.addEventListener("webglcontextlost", onContextLost);
    canvas.addEventListener("webglcontextrestored", onContextRestored);

    const onResize = () => {
      const r = host.getBoundingClientRect();
      const rw = Math.max(1, Math.floor(r.width));
      const rh = Math.max(1, Math.floor(r.height));
      const curDpr = Math.min(window.devicePixelRatio || 1, 2);
      camera.aspect = rw / rh;
      camera.updateProjectionMatrix();
      renderer.setPixelRatio(curDpr);
      renderer.setSize(rw, rh, false);
      composer.setPixelRatio(curDpr);
      composer.setSize(rw, rh);
      bloomPass.resolution.set(rw, rh);
      fxaaResUniform?.value.set(1 / (rw * curDpr), 1 / (rh * curDpr));
    };
    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(onResize) : null;
    ro?.observe(host);

    const applyTheme = (p: ScenePalette) => {
      state.palette = p;
      scene.background = p.surface.clone();
      scene.fog = new THREE.FogExp2(p.surface.getHex(), 0.015);
      hemi.color.copy(p.holoSky);
      hemi.groundColor.copy(p.surface);
      keyLight.color.copy(p.text);
      rimLight.color.copy(p.holoSky);
      rebuildScene();
    };
    const stopTheme = watchTheme(applyTheme);

    // Raycasting for hover telemetry and click-to-select/focus
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downX = 0;
    let downY = 0;

    const pickAt = (clientX: number, clientY: number): PickMeta | null => {
      const built = state.built;
      if (!built || !built.pickables.length) return null;
      const r = canvas.getBoundingClientRect();
      if (r.width <= 0 || r.height <= 0) return null;
      pointer.x = ((clientX - r.left) / r.width) * 2 - 1;
      pointer.y = -((clientY - r.top) / r.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(built.pickables, false);
      if (!hits.length) return null;

      const metaOf = (h: THREE.Intersection): PickMeta | null => {
        if (h.object instanceof THREE.InstancedMesh && h.instanceId !== undefined) {
          return built.instanceMeta.get(h.object)?.[h.instanceId] ?? null;
        }
        return (h.object.userData.pick as PickMeta | undefined) ?? null;
      };

      // Prefer fine-grained interactive targets (neurons, experts, heads, tokens, cloud stars)
      // over broad holographic glass layer panes when they lie near the same depth!
      const firstDist = hits[0]!.distance;
      let fallbackLayer: PickMeta | null = null;
      for (const h of hits) {
        const m = metaOf(h);
        if (!m) continue;
        if (m.selection.kind !== "layer") {
          if (h.distance <= firstDist + 0.65) return m;
        } else if (!fallbackLayer) {
          fallbackLayer = m;
        }
      }
      return fallbackLayer ?? metaOf(hits[0]!);
    };

    const onPointerDown = (e: PointerEvent) => {
      downX = e.clientX;
      downY = e.clientY;
      state.flyTo = null;
      // Gently release 3rd-person lock if user grabs canvas to manually inspect
      if (explore.get().followCam) {
        patchExplore({ followCam: false });
      }
    };

    const onPointerMove = (e: PointerEvent) => {
      const r = host.getBoundingClientRect();
      const meta = pickAt(e.clientX, e.clientY);
      if (meta) {
        patchExplore({
          hovered: {
            title: meta.title,
            subtitle: meta.subtitle,
            metrics: meta.metrics,
            x: Math.max(12, Math.min(r.width - 248, e.clientX - r.left + 14)),
            y: Math.max(54, Math.min(r.height - 130, e.clientY - r.top + 14)),
          },
        });
      } else if (explore.get().hovered) {
        patchExplore({ hovered: null });
      }
    };

    const onPointerUp = (e: PointerEvent) => {
      if (Math.hypot(e.clientX - downX, e.clientY - downY) > 6) return;
      const meta = pickAt(e.clientX, e.clientY);
      if (!meta) return;
      state.lastFocus = meta.focusPoint.clone();
      patchExplore({ selected: meta.selection });
      if (meta.selection.kind === "token") {
        patchExplore({ step: meta.selection.step, playing: false });
      } else if (meta.selection.kind === "cloud" && explore.get().report) {
        void queryTokenNeighbors(meta.selection.token);
      }
    };

    const onPointerLeave = () => {
      if (explore.get().hovered) patchExplore({ hovered: null });
    };

    canvas.addEventListener("pointerdown", onPointerDown);
    canvas.addEventListener("pointermove", onPointerMove);
    canvas.addEventListener("pointerup", onPointerUp);
    canvas.addEventListener("pointerleave", onPointerLeave);

    function rebuildScene(): void {
      const cur = explore.get();
      if (state.built) {
        scene.remove(state.built.root);
        state.built.dispose();
        state.built = null;
      }
      if (state.labelsGroup) {
        scene.remove(state.labelsGroup);
        disposeLabelsGroup(state.labelsGroup);
        state.labelsGroup = null;
        state.cometCalloutSprite = null;
      }
      const cmpA = resolveCompareRef(cur, cur.compareA);
      const cmpB = resolveCompareRef(cur, cur.compareB);
      const primary = cmpA?.report ?? cur.report;
      const compareRep = cmpB?.report ?? null;
      const next = buildObservatoryScene({
        mode: cur.mode,
        report: primary,
        compareReport: compareRep,
        liveFrames: cur.liveFrames,
        step: cur.step,
        depthIndex: cur.depthIndex,
        interventions: cur.interventions,
        showGhost: cur.showGhost,
        showAlternates: cur.showAlternates,
        showSkips: cur.showSkips,
        showLabels: cur.showLabels,
        attnThreshold: cur.attnThreshold,
        classFilter: cur.classFilter,
        externalCloud: cur.externalCloud,
        neighbors: cur.neighbors,
        neighborOrigin: cur.neighborOrigin,
        palette: state.palette,
        pixelRatio: state.renderer.getPixelRatio(),
      });
      state.built = next;
      state.lastBuiltStep = cur.step;
      if (next.labelsGroup) next.labelsGroup.visible = cur.showLabels;
      scene.add(next.root);

      const obsLabels = buildObservatoryLabels(primary, cur.step, cur.mode, state.palette, {
        depthIndex: cur.depthIndex,
        anisotropy: state.renderer.capabilities.getMaxAnisotropy(),
        compareReport: compareRep,
      });
      obsLabels.visible = cur.showLabels;
      state.labelsGroup = obsLabels;
      state.cometCalloutSprite = findCometCallout(obsLabels);
      scene.add(obsLabels);

      if (state.lastMode !== cur.mode) {
        state.lastMode = cur.mode;
        if (!cur.followCam) {
          startCameraFlight(state, next.defaultCamera.pos, next.defaultCamera.target);
        }
      }
    }
    state.rebuildScene = rebuildScene;

    // Reusable temp vectors & quaternion for zero-allocation 60fps loop + axis gizmo sync
    const headPos = new THREE.Vector3();
    const tangent = new THREE.Vector3();
    const upVec = new THREE.Vector3(0, 1, 0);
    const rightVec = new THREE.Vector3();
    const desiredCam = new THREE.Vector3();
    const desiredLook = new THREE.Vector3();
    const invQuat = new THREE.Quaternion();
    const axisTmp = new THREE.Vector3();

    const syncAxis = (
      ux: number,
      uy: number,
      uz: number,
      lineEl: SVGLineElement | null,
      negEl: SVGCircleElement | null,
      btnEl: HTMLButtonElement | null,
    ) => {
      axisTmp.set(ux, uy, uz).applyQuaternion(invQuat);
      const sx = axisTmp.x * GIZMO_RADIUS;
      const sy = -axisTmp.y * GIZMO_RADIUS;
      const sz = axisTmp.z;
      if (lineEl) {
        lineEl.setAttribute("x2", sx.toFixed(1));
        lineEl.setAttribute("y2", sy.toFixed(1));
      }
      if (negEl) {
        negEl.setAttribute("cx", (-sx * 0.7).toFixed(1));
        negEl.setAttribute("cy", (-sy * 0.7).toFixed(1));
      }
      if (btnEl) {
        const scale = 0.86 + (sz + 1) * 0.11;
        const opacity = 0.54 + (sz + 1) * 0.23;
        const zOrder = Math.round((sz + 1) * 10) + 1;
        btnEl.style.setProperty("--ax-x", `${sx.toFixed(1)}px`);
        btnEl.style.setProperty("--ax-y", `${sy.toFixed(1)}px`);
        btnEl.style.setProperty("--ax-s", scale.toFixed(3));
        btnEl.style.setProperty("--ax-o", opacity.toFixed(3));
        btnEl.style.setProperty("--ax-z", String(zOrder));
      }
    };

    const timer = new THREE.Timer();
    let raf = 0;
    const tick = () => {
      raf = requestAnimationFrame(tick);
      timer.update();
      const dt = Math.min(0.05, timer.getDelta());
      const elapsed = timer.getElapsed();
      state.lastElapsed = elapsed;
      const cur = explore.get();
      const built = state.built;

      if (built) {
        for (const m of built.animatedMaterials) {
          if (m.uniforms.uTime) m.uniforms.uTime.value = elapsed;
        }
        if (built.update) {
          built.update({
            elapsedSec: elapsed,
            step: cur.step,
            depthIndex: cur.depthIndex,
            activeLayer: cur.depthIndex >= 1 ? cur.depthIndex - 1 : -1,
            activeStream: getHybridStreamFilter(),
          });
        }

        // Advance smooth front-to-back neuron/layer glide when playing in "glide" style
        if (cur.playing && cur.playStyle === "glide" && built.chaseTrack) {
          // Ultra-slow calibrated base rate: 0.14 full-traversals/sec at 1x -> ~35s at 0.2x, ~140s at 0.05x!
          state.liveT += dt * cur.speed * 0.14;
          if (state.liveT >= 1.0) {
            const totalSteps = cur.report?.steps.length ?? cur.liveFrames.length;
            if (totalSteps > 1 && cur.step < totalSteps - 1) {
              state.liveT = 0;
              patchExplore({ step: cur.step + 1, traverseT: 0 });
            } else if (cur.loop) {
              state.liveT = 0;
              patchExplore({ step: totalSteps > 1 ? 0 : cur.step, traverseT: 0 });
            } else {
              state.liveT = 1;
              patchExplore({ playing: false, traverseT: 1 });
            }
          } else if (elapsed - state.lastSyncAt > 0.08) {
            state.lastSyncAt = elapsed;
            patchExplore({ traverseT: state.liveT });
          }
        }

        // Update golden comet head, floating token callout, wisp reveal progress, and 3rd-person follow cam
        if (built.chaseTrack) {
          const t = Math.max(0.001, Math.min(0.999, state.liveT));
          built.chaseTrack.curve.getPointAt(t, headPos);
          built.chaseTrack.curve.getTangentAt(t, tangent).normalize();
          built.chaseTrack.comet.position.copy(headPos);
          built.chaseTrack.comet.rotation.z = elapsed * 1.4;
          built.chaseTrack.comet.rotation.y = elapsed * 0.9;
          if (state.cometCalloutSprite) {
            const oy = (state.cometCalloutSprite.userData.offsetY as number | undefined) ?? 0.62;
            state.cometCalloutSprite.position.set(headPos.x, headPos.y + oy, headPos.z);
          }
          for (const pm of built.chaseTrack.progressMaterials) {
            if (pm.uniforms.uProgress) pm.uniforms.uProgress.value = t;
          }

          if (cur.followCam) {
            rightVec.crossVectors(tangent, upVec);
            if (rightVec.lengthSq() < 1e-4) rightVec.set(1, 0, 0);
            else rightVec.normalize();
            // Cinematic 3rd-person shoulder cam behind & slightly above-right of the golden residual stream
            desiredCam
              .copy(headPos)
              .addScaledVector(tangent, -4.25)
              .addScaledVector(upVec, 1.32)
              .addScaledVector(rightVec, 0.92);
            desiredLook.copy(headPos).addScaledVector(tangent, 5.0);
            const alpha = 1 - Math.exp(-4.5 * dt);
            camera.position.lerp(desiredCam, alpha);
            controls.target.lerp(desiredLook, alpha);
          }
        }
      }

      controls.autoRotate = !cur.followCam && cur.autoOrbit;
      if (!cur.followCam && state.flyTo) {
        const f = state.flyTo;
        const rawT = Math.min(1, Math.max(0, (performance.now() - f.startTimeMs) / f.durationMs));
        const ease = 1 - Math.pow(1 - rawT, 3);
        camera.position.lerpVectors(f.startPos, f.endPos, ease);
        controls.target.lerpVectors(f.startTarget, f.endTarget, ease);
        if (rawT >= 1) {
          camera.position.copy(f.endPos);
          controls.target.copy(f.endTarget);
          state.flyTo = null;
        }
      }
      controls.update();

      // Sync bottom-right 3D Axis Orientation Gizmo to camera's inverse quaternion
      invQuat.copy(camera.quaternion).invert();
      const g = gizmoRefs.current;
      syncAxis(1, 0, 0, g.lineX, g.negX, g.btnX);
      syncAxis(0, 1, 0, g.lineY, g.negY, g.btnY);
      syncAxis(0, 0, 1, g.lineZ, g.negZ, g.btnZ);

      composer.render();
    };
    rebuildScene();
    raf = requestAnimationFrame(tick);

    return () => {
      cancelAnimationFrame(raf);
      stopTheme();
      ro?.disconnect();
      controls.removeEventListener("start", onControlStart);
      canvas.removeEventListener("webglcontextlost", onContextLost);
      canvas.removeEventListener("webglcontextrestored", onContextRestored);
      canvas.removeEventListener("pointerdown", onPointerDown);
      canvas.removeEventListener("pointermove", onPointerMove);
      canvas.removeEventListener("pointerup", onPointerUp);
      canvas.removeEventListener("pointerleave", onPointerLeave);
      if (state.labelsGroup) {
        scene.remove(state.labelsGroup);
        disposeLabelsGroup(state.labelsGroup);
      }
      if (state.built) {
        scene.remove(state.built.root);
        state.built.dispose();
      }
      pipeline.dispose();
      threeRef.current = null;
    };
  }, [webglEpoch]);

  // 2. Rebuild 3D geometry & Observatory labels cleanly whenever relevant scene state changes
  const cmpAResolved = resolveCompareRef(s, s.compareA);
  const cmpBResolved = resolveCompareRef(s, s.compareB);
  const primaryReport = cmpAResolved?.report ?? s.report;
  const cmpBReport = cmpBResolved?.report ?? null;
  // In lattice/cathedral, toggling Labels flips `labelsGroup.visible` live without geometry rebuild;
  // other modes still read `showLabels` during their scene build.
  const sceneBuildShowLabels = s.mode === "lattice" || s.mode === "cathedral" ? true : s.showLabels;
  const hybridAnatomyRev = s.mode === "hybrid" ? hybridAnatomyVersion : 0;
  // Only `hybrid` implements live `.update()` for step ticks; all 6 classic step-baked scenes
  // MUST rebuild geometry on `s.step` so scrubbing updates tubes, logit bars, ghost & alternate paths.
  const stepRebuildKey = s.mode === "hybrid" ? 0 : s.step;

  useEffect(() => {
    const st = threeRef.current;
    if (!st) return;
    if (st.built) {
      st.scene.remove(st.built.root);
      st.built.dispose();
      st.built = null;
    }
    if (st.labelsGroup) {
      st.scene.remove(st.labelsGroup);
      disposeLabelsGroup(st.labelsGroup);
      st.labelsGroup = null;
      st.cometCalloutSprite = null;
    }
    const curState = explore.get();
    const liveShowLabels = curState.showLabels;
    const stepNow = curState.step;
    const next = buildObservatoryScene({
      mode: s.mode,
      report: primaryReport,
      compareReport: cmpBReport,
      liveFrames: s.liveFrames,
      step: stepNow,
      depthIndex: s.depthIndex,
      interventions: s.interventions,
      showGhost: s.showGhost,
      showAlternates: s.showAlternates,
      showSkips: s.showSkips,
      showLabels: sceneBuildShowLabels,
      attnThreshold: s.attnThreshold,
      classFilter: s.classFilter,
      externalCloud: s.externalCloud,
      neighbors: s.neighbors,
      neighborOrigin: s.neighborOrigin,
      palette: st.palette,
      pixelRatio: st.renderer.getPixelRatio(),
    });
    st.built = next;
    st.lastBuiltStep = stepNow;
    if (next.labelsGroup) next.labelsGroup.visible = liveShowLabels;
    st.scene.add(next.root);

    const obsLabels = buildObservatoryLabels(primaryReport, stepNow, s.mode, st.palette, {
      depthIndex: s.depthIndex,
      anisotropy: st.renderer.capabilities.getMaxAnisotropy(),
      compareReport: cmpBReport,
    });
    obsLabels.visible = liveShowLabels;
    st.labelsGroup = obsLabels;
    st.cometCalloutSprite = findCometCallout(obsLabels);
    st.scene.add(obsLabels);

    if (st.lastMode !== s.mode) {
      st.lastMode = s.mode;
      if (!curState.followCam) {
        startCameraFlight(st, next.defaultCamera.pos, next.defaultCamera.target);
      }
    }
  }, [
    s.mode,
    primaryReport,
    cmpBReport,
    s.liveFrames,
    stepRebuildKey,
    s.depthIndex,
    s.interventions,
    s.showGhost,
    s.showAlternates,
    s.showSkips,
    sceneBuildShowLabels,
    s.attnThreshold,
    s.classFilter,
    s.externalCloud,
    s.neighbors,
    s.neighborOrigin,
    hybridAnatomyRev,
  ]);

  // 2b. Per-step live update for scenes implementing `BuiltScene.update` (e.g. `hybrid`);
  // safety-net rebuild if any scene lacks `.update` and its baked step is stale.
  useEffect(() => {
    const st = threeRef.current;
    if (!st || !st.built) return;
    if (typeof st.built.update === "function") {
      st.built.update({
        elapsedSec: st.lastElapsed,
        step: s.step,
        depthIndex: s.depthIndex,
        activeLayer: s.depthIndex >= 1 ? s.depthIndex - 1 : -1,
        activeStream: getHybridStreamFilter(),
      });
    } else if (st.lastBuiltStep !== s.step) {
      st.rebuildScene();
    }
  }, [s.step, s.depthIndex, s.mode, primaryReport, cmpBReport]);

  // 3. Respond to explicit camera preset triggers & Axis Gizmo clicks with smooth 360ms flight
  useEffect(() => {
    const st = threeRef.current;
    if (!st || !st.built || s.cameraSignal === 0) return;
    if (s.cameraPreset === "follow") return;
    const target = cameraForPreset(s.cameraPreset, st.built.defaultCamera, st.lastFocus);
    startCameraFlight(st, target.pos, target.target);
  }, [s.cameraPreset, s.cameraSignal]);

  const activeStep = s.report?.steps[Math.min(s.step, (s.report?.steps.length ?? 1) - 1)];
  const pca = s.report?.pca;
  const classes = s.externalCloud
    ? [...new Set(s.externalCloud.points.map((pt) => pt.class))].sort()
    : [...new Set((s.report?.cloud ?? []).map((pt) => pt.class))].sort();
  const activeBloomTier = bloomTierOf(s.bloomStrength);
  const showHybridDemoBadge = s.mode === "hybrid" && (hybridIsDemo ?? getHybridAnatomyData() === null);

  // Compute live depth waypoint label for the 3rd-person HUD readout
  const curDepthIdx = s.report
    ? Math.min(s.report.depths.length - 1, Math.round(s.traverseT * Math.max(0, s.report.depths.length - 1)))
    : 0;
  const curDepthName = s.report?.depths[curDepthIdx] ?? "";
  const curDepthVec = activeStep?.trajectory[curDepthIdx];

  return (
    <div ref={hostRef} className="x3d-stage" aria-label="3D Observatory viewport">
      {noWebGL ? (
        <div className="x3d-fallback">
          <p className="muted">WebGL2 context unavailable in this browser environment.</p>
          <p className="faint">The Observatory still records full 3D traces, replay steps, save slots, comparisons, and neuron interventions in the side docks.</p>
        </div>
      ) : (
        <>
          <canvas key={webglEpoch} ref={canvasRef} className="x3d-canvas" />
          {contextLost ? (
            <div className="x3d-fallback x3d-lost-overlay" role="alert">
              <p className="muted">WebGL2 GPU context was lost.</p>
              <p className="faint">Your trace, saved slots, and staged interventions are preserved.</p>
              <button
                type="button"
                className="plat-btn primary"
                onClick={() => {
                  setContextLost(false);
                  setWebglEpoch((n) => n + 1);
                }}
              >
                Reload WebGL2 Viewport
              </button>
            </div>
          ) : null}
        </>
      )}

      {/* Top HUD Bar: 6 Visualization Modes + 3rd-Person Chase + Camera Presets + Labels + Bloom */}
      <div className="x3d-hud-top">
        <div className="x3d-modes" role="tablist" aria-label="3D visualization mode">
          {allModes.map((m) => (
            <TextButton
              key={m.id}
              className="x3d-mode-btn"
              pressed={s.mode === m.id}
              onPress={() => patchExplore({ mode: m.id })}
            >
              <kbd>{m.key}</kbd>
              <span>{m.label}</span>
            </TextButton>
          ))}
        </div>

        <div className="x3d-cam-bar">
          {s.mode === "lattice" ? (
            <TextButton
              className="small x3d-chase-btn"
              pressed={s.followCam}
              onPress={() => {
                const next = !s.followCam;
                patchExplore({
                  followCam: next,
                  cameraPreset: next ? "follow" : "iso",
                  ...(next && s.traverseT >= 0.98 ? { traverseT: 0.02 } : {}),
                });
              }}
            >
              3rd-Person (C)
            </TextButton>
          ) : null}
          {PRESETS.map((pr) => (
            <TextButton key={pr.id} className="small" pressed={!s.followCam && s.cameraPreset === pr.id} onPress={() => triggerCameraPreset(pr.id)}>
              {pr.label}
            </TextButton>
          ))}
          <TextButton className="small" pressed={s.autoOrbit} onPress={() => patchExplore({ autoOrbit: !s.autoOrbit, followCam: false })}>
            Orbit
          </TextButton>
          <TextButton
            className="small x3d-labels-btn"
            pressed={s.showLabels}
            tip="Toggle 3D callout labels (L)"
            onPress={() => patchExplore({ showLabels: !s.showLabels })}
          >
            Labels
          </TextButton>
          {s.mode === "lattice" ? (
            <TextButton className="small" pressed={s.showAlternates} onPress={() => patchExplore({ showAlternates: !s.showAlternates })}>
              Alt Paths
            </TextButton>
          ) : null}
          {s.report?.compare_base ? (
            <TextButton className="small" pressed={s.showGhost} onPress={() => patchExplore({ showGhost: !s.showGhost })}>
              Diff Ghost
            </TextButton>
          ) : null}
          {s.mode === "lattice" || s.mode === "cathedral" ? (
            <TextButton className="small" pressed={s.showSkips} onPress={() => patchExplore({ showSkips: !s.showSkips })}>
              Skips
            </TextButton>
          ) : null}
          <div className="x3d-bloom-pill" role="group" aria-label="Bloom intensity">
            <span className="muted x3d-bloom-lbl">Bloom</span>
            {BLOOM_LEVELS.map((lvl) => (
              <TextButton
                key={lvl.id}
                className="small x3d-bloom-opt"
                pressed={activeBloomTier === lvl.id}
                tip={`Bloom intensity: ${lvl.label}`}
                onPress={() => patchExplore({ bloomStrength: lvl.strength })}
              >
                {lvl.label}
              </TextButton>
            ))}
          </div>
        </div>

        {/* Mode-specific secondary HUD controls flow cleanly inside HUD stack (never overlapping camera bar!) */}
        {s.mode === "cascade" ? (
          <div className="x3d-subhud">
            <label className="x3d-range-label">
              <span className="muted">arc threshold</span>
              <input
                type="range"
                min="0.04"
                max="0.50"
                step="0.02"
                value={s.attnThreshold}
                onChange={(e) => patchExplore({ attnThreshold: Number(e.target.value) })}
              />
              <span className="mono">{(s.attnThreshold * 100).toFixed(0)}%</span>
            </label>
          </div>
        ) : null}

        {s.mode === "galaxy" && classes.length > 0 ? (
          <div className="x3d-subhud">
            <span className="muted">{s.externalCloud ? s.externalCloud.title : "embed cloud"}</span>
            <TextButton className="small" pressed={s.classFilter === null} onPress={() => patchExplore({ classFilter: null })}>
              all
            </TextButton>
            {classes.map((c) => (
              <TextButton key={c} className="small" pressed={s.classFilter === c} onPress={() => patchExplore({ classFilter: s.classFilter === c ? null : c })}>
                {c}
              </TextButton>
            ))}
            {s.externalCloud ? (
              <TextButton className="small" onPress={() => patchExplore({ externalCloud: null })}>
                back to live model
              </TextButton>
            ) : null}
          </div>
        ) : null}
      </div>

      {/* Bottom-left live telemetry & 3rd-person vector coordinates HUD badge */}
      <div className="x3d-hud-meta">
        {showHybridDemoBadge ? (
          <span
            className="x3d-pill busy mono"
            data-testid="x3d-hybrid-demo-badge"
            title="3D Hybrid mode is displaying the built-in 40-layer synthetic reference demo, not live model weights"
          >
            DEMO 40L
          </span>
        ) : null}
        {s.running ? (
          <span className="x3d-pill busy">
            LIVE · {s.liveFrames.length} steps{s.progress ? ` (${s.progress.done}/${s.progress.total})` : ""}
          </span>
        ) : s.report ? (
          <>
            <span className="x3d-pill mono">
              {s.report.model_id} · {s.report.quant_label} · {s.report.arch.n_layers}L d={s.report.arch.dim}
              {s.report.arch.is_moe ? ` · MoE ${s.report.arch.n_experts}e/${s.report.arch.n_experts_active}k` : ""}
            </span>
            {s.mode === "lattice" && curDepthVec ? (
              <span className="x3d-pill mono x3d-gold-pill">
                {s.followCam ? "3P CHASE · " : ""}
                {curDepthName} ({curDepthVec[0].toFixed(2)}, {curDepthVec[1].toFixed(2)}, {curDepthVec[2].toFixed(2)})
              </span>
            ) : null}
            {cmpBResolved ? (
              <span className="x3d-pill mono moe">
                3D Overlay B: {cmpBResolved.label}
              </span>
            ) : null}
            {pca ? (
              <span className="x3d-pill mono muted">
                PCA3 {(pca.explained.reduce((a, b) => a + b, 0) * 100).toFixed(1)}%
              </span>
            ) : null}
            {activeStep && activeStep.kl_from_base !== undefined ? (
              <span className={activeStep.diverged ? "x3d-pill mono warn" : "x3d-pill mono good"}>
                KL {activeStep.kl_from_base.toFixed(4)}{activeStep.diverged ? " · DIVERGED" : ""}
              </span>
            ) : null}
          </>
        ) : (
          <span className="x3d-pill muted">Press Run Trace to illuminate the holographic lattice · Key C toggles 3rd-person chase</span>
        )}
      </div>

      {/* Bottom-right interactive 3D Axis Orientation Gizmo (synced to camera.quaternion every frame) */}
      <div className="x3d-gizmo" role="group" aria-label="3D axis orientation gizmo">
        <svg className="x3d-gizmo-svg" viewBox="-38 -38 76 76" aria-hidden="true">
          <circle className="x3d-gizmo-ring" cx="0" cy="0" r="34" />
          <circle
            ref={(el) => {
              gizmoRefs.current.negX = el;
            }}
            className="x3d-gizmo-neg x3d-axis-x"
            cx="-16"
            cy="0"
            r="2.6"
          />
          <circle
            ref={(el) => {
              gizmoRefs.current.negY = el;
            }}
            className="x3d-gizmo-neg x3d-axis-y"
            cx="0"
            cy="16"
            r="2.6"
          />
          <circle
            ref={(el) => {
              gizmoRefs.current.negZ = el;
            }}
            className="x3d-gizmo-neg x3d-axis-z"
            cx="10"
            cy="-10"
            r="2.6"
          />
          <line
            ref={(el) => {
              gizmoRefs.current.lineX = el;
            }}
            className="x3d-gizmo-stem x3d-axis-x"
            x1="0"
            y1="0"
            x2="24"
            y2="0"
          />
          <line
            ref={(el) => {
              gizmoRefs.current.lineY = el;
            }}
            className="x3d-gizmo-stem x3d-axis-y"
            x1="0"
            y1="0"
            x2="0"
            y2="-24"
          />
          <line
            ref={(el) => {
              gizmoRefs.current.lineZ = el;
            }}
            className="x3d-gizmo-stem x3d-axis-z"
            x1="0"
            y1="0"
            x2="-14"
            y2="14"
          />
        </svg>
        <button
          type="button"
          className="x3d-gizmo-origin"
          aria-label="Reset camera to Isometric view"
          title="Isometric view (0)"
          onClick={() => triggerCameraPreset("iso")}
        />
        <button
          ref={(el) => {
            gizmoRefs.current.btnX = el;
          }}
          type="button"
          className="x3d-gizmo-axis x3d-axis-x"
          aria-label="Align camera to Side view (X axis)"
          title="Side view (+X)"
          style={vars({ "--ax-x": "24px", "--ax-y": "0px", "--ax-s": 1, "--ax-o": 1, "--ax-z": 12 })}
          onClick={() => triggerCameraPreset("side")}
        >
          X
        </button>
        <button
          ref={(el) => {
            gizmoRefs.current.btnY = el;
          }}
          type="button"
          className="x3d-gizmo-axis x3d-axis-y"
          aria-label="Align camera to Top view (Y axis)"
          title="Top view (+Y)"
          style={vars({ "--ax-x": "0px", "--ax-y": "-24px", "--ax-s": 1, "--ax-o": 1, "--ax-z": 12 })}
          onClick={() => triggerCameraPreset("top")}
        >
          Y
        </button>
        <button
          ref={(el) => {
            gizmoRefs.current.btnZ = el;
          }}
          type="button"
          className="x3d-gizmo-axis x3d-axis-z"
          aria-label="Align camera to Front view (Z axis)"
          title="Front view (+Z)"
          style={vars({ "--ax-x": "-14px", "--ax-y": "14px", "--ax-s": 1, "--ax-o": 1, "--ax-z": 12 })}
          onClick={() => triggerCameraPreset("front")}
        >
          Z
        </button>
      </div>

      {/* Floating 3D Raycast Hover Card (positioned strictly via CSS custom properties --x / --y) */}
      {s.hovered ? (
        <div className="x3d-hover float" style={vars({ "--x": `${s.hovered.x}px`, "--y": `${s.hovered.y}px` })}>
          <div className="x3d-hover-title">{s.hovered.title}</div>
          <div className="x3d-hover-sub muted">{s.hovered.subtitle}</div>
          <dl className="x3d-hover-grid">
            {s.hovered.metrics.map((m) => (
              <div key={m.k} className="x3d-hover-row">
                <dt className="muted">{m.k}</dt>
                <dd className="mono">{m.v}</dd>
              </div>
            ))}
          </dl>
        </div>
      ) : null}
    </div>
  );
}
