// Crisp hi-DPI 2D-canvas 3D callout sprites for the Observatory (main-thread only,
// zero Blob Web Workers, 100% CSP-compliant under `default-src 'none'; script-src 'self'`).

import * as THREE from "three";
import type { ScenePalette } from "./palette";
import { computeObservatoryAnchors } from "./scenes/shared";
import type { ExploreMode, FlowReport } from "./types";

export interface LabelSpriteOpts {
  /** World-space height of the pill sprite (defaults to 0.52 with subtext, 0.36 single-line). */
  scale?: number;
  /** Highlight with accent gold border & luminous sheen. */
  accent?: boolean;
  /** Explicit foreground / border tint (defaults to goldCore when accent, else holoSky). */
  tint?: THREE.Color;
  /** Max texture anisotropy reported by the active WebGLRenderer (clamped to 1..8). */
  anisotropy?: number;
  /** Offscreen canvas pixel density multiplier (default 2 for crisp hi-DPI rendering). */
  dpr?: number;
  /** Maximum characters for the headline before truncation. */
  maxChars?: number;
  /** Sprite material opacity (default 0.96 when accent, else 0.88). */
  opacity?: number;
}

export interface ObservatoryLabelsOpts {
  /** Highlighted depth slice index (-1 = none). */
  depthIndex?: number;
  /** Max texture anisotropy from WebGLRenderer.capabilities.getMaxAnisotropy(). */
  anisotropy?: number;
  /** Optional comparison report so lattice coordinate bounds match buildHoloLattice exactly. */
  compareReport?: FlowReport | null;
}

function colorRgba(c: THREE.Color, alpha: number): string {
  const r = Math.round(Math.max(0, Math.min(1, c.r)) * 255);
  const g = Math.round(Math.max(0, Math.min(1, c.g)) * 255);
  const b = Math.round(Math.max(0, Math.min(1, c.b)) * 255);
  return `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(3)})`;
}

function clipText(raw: string, maxChars: number): string {
  const trimmed = raw.trim();
  if (trimmed.length <= maxChars) return trimmed;
  return `${trimmed.slice(0, Math.max(1, maxChars - 1))}…`;
}

function traceRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const rad = Math.min(r, w * 0.5, h * 0.5);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.lineTo(x + w - rad, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
  ctx.lineTo(x + w, y + h - rad);
  ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
  ctx.lineTo(x + rad, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
  ctx.lineTo(x, y + rad);
  ctx.quadraticCurveTo(x, y, x + rad, y);
  ctx.closePath();
}

function acquire2dContext(): { canvas: HTMLCanvasElement; ctx: CanvasRenderingContext2D } | null {
  if (typeof document === "undefined") return null;
  const canvas = document.createElement("canvas");
  let ctx: CanvasRenderingContext2D | null = null;
  try {
    ctx = canvas.getContext("2d");
  } catch {
    ctx = null;
  }
  if (!ctx) return null;
  return { canvas, ctx };
}

/**
 * Draw a crisp 2× DPR rounded glass badge pill onto an offscreen canvas and return
 * a scaled `THREE.Sprite` (`depthTest: false`, `renderOrder: 10`) with proper
 * `SRGBColorSpace`, anisotropy, and disposal hook.
 *
 * Returns `null` safely when 2D canvas rendering is unavailable (e.g. jsdom tests).
 */
export function createLabelSprite(
  text: string,
  subtext: string,
  palette: ScenePalette,
  opts?: LabelSpriteOpts,
): THREE.Sprite | null {
  const surface = acquire2dContext();
  if (!surface) return null;

  const { canvas, ctx } = surface;
  const dpr = Math.max(1, opts?.dpr ?? 2);
  const accent = opts?.accent ?? false;
  const maxChars = opts?.maxChars ?? 24;
  const headline = clipText(text, maxChars);
  const caption = subtext ? clipText(subtext, maxChars + 4) : "";
  const hasSub = caption.length > 0;
  const tint = opts?.tint ?? (accent ? palette.goldCore : palette.holoSky);

  const fontStack = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace";
  const headSize = accent ? 14 : 13;
  const subSize = 11;
  const headFont = `${accent ? 700 : 600} ${headSize}px ${fontStack}`;
  const subFont = `500 ${subSize}px ${fontStack}`;

  ctx.font = headFont;
  const headWidth = Math.ceil(ctx.measureText(headline).width);
  let subWidth = 0;
  if (hasSub) {
    ctx.font = subFont;
    subWidth = Math.ceil(ctx.measureText(caption).width);
  }

  const padX = 12;
  const logicalW = Math.max(68, Math.max(headWidth, subWidth) + padX * 2);
  const logicalH = hasSub ? 46 : 28;
  const radius = hasSub ? 9 : 8;

  canvas.width = Math.ceil(logicalW * dpr);
  canvas.height = Math.ceil(logicalH * dpr);

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, logicalW, logicalH);

  // Translucent obsidian glass pill body with vertical sheen
  const inset = 1.5;
  const boxW = logicalW - inset * 2;
  const boxH = logicalH - inset * 2;
  const grad = ctx.createLinearGradient(0, inset, 0, inset + boxH);
  grad.addColorStop(0, colorRgba(palette.raised, accent ? 0.94 : 0.88));
  grad.addColorStop(1, colorRgba(palette.surface, accent ? 0.92 : 0.84));

  traceRoundedRect(ctx, inset, inset, boxW, boxH, radius);
  ctx.fillStyle = grad;
  ctx.fill();

  // Subtle top glass specular highlight
  ctx.save();
  ctx.clip();
  const sheen = ctx.createLinearGradient(0, inset, 0, inset + boxH * 0.48);
  sheen.addColorStop(0, colorRgba(tint, accent ? 0.22 : 0.14));
  sheen.addColorStop(1, colorRgba(tint, 0));
  ctx.fillStyle = sheen;
  ctx.fillRect(inset, inset, boxW, boxH * 0.48);
  ctx.restore();

  // Crisp luminous border
  traceRoundedRect(ctx, inset, inset, boxW, boxH, radius);
  ctx.strokeStyle = colorRgba(tint, accent ? 0.88 : 0.56);
  ctx.lineWidth = accent ? 1.6 : 1.15;
  ctx.stroke();

  // Typography
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = headFont;
  ctx.fillStyle = colorRgba(accent ? palette.goldCore : palette.text, 0.98);
  if (hasSub) {
    ctx.fillText(headline, logicalW * 0.5, logicalH * 0.34);
    ctx.font = subFont;
    ctx.fillStyle = colorRgba(accent ? palette.goldWisp : palette.holoSky, 0.92);
    ctx.fillText(caption, logicalW * 0.5, logicalH * 0.70);
  } else {
    ctx.fillText(headline, logicalW * 0.5, logicalH * 0.52);
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.generateMipmaps = true;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.anisotropy = Math.max(1, Math.min(opts?.anisotropy ?? 4, 8));
  texture.needsUpdate = true;

  const material = new THREE.SpriteMaterial({
    map: texture,
    transparent: true,
    depthTest: false,
    depthWrite: false,
    opacity: opts?.opacity ?? (accent ? 0.96 : 0.88),
  });

  const sprite = new THREE.Sprite(material);
  const worldHeight = opts?.scale ?? (hasSub ? 0.54 : 0.36);
  sprite.scale.set(worldHeight * (logicalW / logicalH), worldHeight, 1);
  sprite.renderOrder = 10;
  sprite.userData.disposeLabel = () => {
    texture.dispose();
    material.dispose();
  };
  return sprite;
}

/** Dispose every `CanvasTexture` and `SpriteMaterial` owned by a labels group. */
export function disposeLabelsGroup(group: THREE.Object3D | null | undefined): void {
  if (!group) return;
  group.traverse((obj) => {
    const fn = obj.userData.disposeLabel as (() => void) | undefined;
    if (fn) {
      fn();
      delete obj.userData.disposeLabel;
      return;
    }
    if (obj instanceof THREE.Sprite) {
      const mat = obj.material;
      if (mat.map) mat.map.dispose();
      mat.dispose();
    }
  });
  group.clear();
}

/**
 * Build the Observatory 3D labels group for `lattice` and `cathedral` modes:
 * - Layer plane tags (`embed`, `L0..Ln`, `final`) aligned along the holographic slabs
 * - Active token + top-1 logit prediction floating callout above the residual comet head
 *
 * Returns an empty `THREE.Group` with zero errors if `report` is null, `mode` has no
 * slab callouts, or 2D canvas context is unavailable (e.g. jsdom).
 */
export function buildObservatoryLabels(
  report: FlowReport | null,
  stepIdx: number,
  mode: ExploreMode,
  palette: ScenePalette,
  opts?: ObservatoryLabelsOpts,
): THREE.Group {
  const group = new THREE.Group();
  group.name = "observatory-labels";

  if (!report || (mode !== "lattice" && mode !== "cathedral")) {
    return group;
  }

  // Guard cleanly when 2D canvas is unavailable (e.g. jsdom test environment)
  if (!acquire2dContext()) {
    return group;
  }

  const anchors = computeObservatoryAnchors(
    report,
    stepIdx,
    mode,
    opts?.depthIndex ?? -1,
    opts?.compareReport ?? null,
  );
  const anisotropy = opts?.anisotropy ?? 4;

  for (const layer of anchors.layers) {
    const sp = createLabelSprite(layer.tag, layer.subtext, palette, {
      accent: layer.focused,
      tint: layer.focused ? palette.goldCore : palette.holoSky,
      scale: layer.focused ? 0.56 : 0.46,
      anisotropy,
    });
    if (!sp) continue;
    sp.position.copy(layer.pos);
    sp.userData.role = "layer-tag";
    sp.userData.depthIndex = layer.depthIndex;
    group.add(sp);
  }

  if (anchors.cometCallout) {
    const cc = anchors.cometCallout;
    const sp = createLabelSprite(cc.text, cc.subtext, palette, {
      accent: true,
      tint: palette.goldCore,
      scale: 0.62,
      anisotropy,
      opacity: 0.98,
    });
    if (sp) {
      sp.position.copy(cc.pos);
      sp.renderOrder = 12;
      sp.userData.role = "comet-callout";
      sp.userData.offsetY = cc.offsetY;
      group.add(sp);
    }
  }

  return group;
}
