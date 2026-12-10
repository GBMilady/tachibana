// Theme-reactive palette bridge for Three.js: reads Tachibana's active theme CSS role
// variables from `document.documentElement` so every 3D material, shader uniform, fog,
// and particle automatically harmonizes with all 18 built-in themes (dark & light).

import * as THREE from "three";

export interface ScenePalette {
  light: boolean;
  surface: THREE.Color;
  raised: THREE.Color;
  sel: THREE.Color;
  rule: THREE.Color;
  text: THREE.Color;
  muted: THREE.Color;
  faint: THREE.Color;
  accent: THREE.Color;
  focus: THREE.Color;
  busy: THREE.Color;
  good: THREE.Color;
  warn: THREE.Color;
  error: THREE.Color;
  fp32: THREE.Color;
  n64: THREE.Color;
  dense: THREE.Color;
  moe: THREE.Color;
  heat1: THREE.Color;
  heat2: THREE.Color;
  heat3: THREE.Color;
  bar: THREE.Color;
  /** Signature holographic bright sky-blue grid & glass tint. */
  holoSky: THREE.Color;
  holoDeep: THREE.Color;
  /** Signature molten golden residual stream core & warm amber wisp. */
  goldCore: THREE.Color;
  goldWisp: THREE.Color;
}

function readColor(styles: CSSStyleDeclaration, prop: string, fallback: number): THREE.Color {
  const raw = styles.getPropertyValue(prop).trim();
  if (!raw) return new THREE.Color(fallback);
  try {
    return new THREE.Color(raw);
  } catch {
    return new THREE.Color(fallback);
  }
}

/** Ensure a theme color has crisp luminous visibility on the obsidian 3D void background. */
function liftForVoid(c: THREE.Color, minLightness = 0.56): THREE.Color {
  const hsl = { h: 0, s: 0, l: 0 };
  c.getHSL(hsl);
  if (hsl.l < minLightness) {
    c.setHSL(hsl.h, Math.max(hsl.s, 0.45), minLightness);
  }
  return c;
}

export function readPalette(): ScenePalette {
  const root = document.documentElement;
  const s = getComputedStyle(root);
  // The 3D WebGL chamber always uses a deep obsidian-black void background so volumetric
  // holographic glass grids, golden wispy trails, starfields, and bloom pop with cinema-grade
  // contrast regardless of whether the surrounding UI uses a dark or light theme.
  const voidBg = new THREE.Color(0x020408);
  const voidRaised = new THREE.Color(0x0a101b);
  const voidRule = new THREE.Color(0x1f3550);
  const voidText = new THREE.Color(0xeaf4ff);
  const voidMuted = new THREE.Color(0x88a4c2);
  const voidFaint = new THREE.Color(0x314a66);
  return {
    light: false,
    surface: voidBg,
    raised: voidRaised,
    sel: new THREE.Color(0x162942),
    rule: voidRule,
    text: voidText,
    muted: voidMuted,
    faint: voidFaint,
    accent: liftForVoid(readColor(s, "--accent", 0x45d8ff), 0.60),
    focus: liftForVoid(readColor(s, "--focus", 0x7ae8ff), 0.68),
    busy: liftForVoid(readColor(s, "--busy", 0xffc84d), 0.62),
    good: liftForVoid(readColor(s, "--good", 0x5ad496), 0.58),
    warn: liftForVoid(readColor(s, "--warn", 0xffa940), 0.62),
    error: liftForVoid(readColor(s, "--error", 0xff5e78), 0.62),
    fp32: liftForVoid(readColor(s, "--fp32", 0x5cc4ff), 0.62),
    n64: liftForVoid(readColor(s, "--n64", 0xf28d59), 0.62),
    dense: liftForVoid(readColor(s, "--dense", 0x5de0cc), 0.60),
    moe: liftForVoid(readColor(s, "--moe", 0xc48cff), 0.66),
    heat1: liftForVoid(readColor(s, "--heat1", 0x62dcff), 0.62),
    heat2: liftForVoid(readColor(s, "--heat2", 0xffc44d), 0.62),
    heat3: liftForVoid(readColor(s, "--heat3", 0xff5e78), 0.64),
    bar: liftForVoid(readColor(s, "--bar", 0x45d8ff), 0.60),
    holoSky: new THREE.Color(0x45dbff),
    holoDeep: new THREE.Color(0x0b4c7a),
    goldCore: new THREE.Color(0xfff1b8),
    goldWisp: new THREE.Color(0xffb433),
  };
}

/** Smooth 4-stop activation/heat color ramp derived strictly from the active theme. */
export function heatColor(p: ScenePalette, t: number, out = new THREE.Color()): THREE.Color {
  const c = Math.max(0, Math.min(1, t));
  if (c < 0.35) {
    return out.copy(p.faint).lerp(p.heat1, c / 0.35);
  }
  if (c < 0.72) {
    return out.copy(p.heat1).lerp(p.heat2, (c - 0.35) / 0.37);
  }
  return out.copy(p.heat2).lerp(p.heat3, (c - 0.72) / 0.28);
}

/** Distinct categorical color per head/class/layer from theme roles. */
export function categoryColor(p: ScenePalette, index: number, out = new THREE.Color()): THREE.Color {
  const ring = [p.accent, p.moe, p.good, p.warn, p.fp32, p.n64, p.dense, p.heat3];
  return out.copy(ring[Math.abs(index) % ring.length]!);
}

/** Subscribe to theme attribute changes on `<html>`. */
export function watchTheme(onChange: (p: ScenePalette) => void): () => void {
  const observer = new MutationObserver(() => {
    onChange(readPalette());
  });
  observer.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  return () => observer.disconnect();
}
