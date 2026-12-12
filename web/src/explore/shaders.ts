// Custom GLSL shaders for the 3D Observatory:
// 1. Soft radial glow starfield points (Latent Galaxy & active energy particles)
// 2. Traveling luminous pulse ribbons (residual stream, U-Net skips, MoE router conduits, attention arcs)
// 3. Architectural perspective telemetry grid floor with radial falloff
// 4. Procedural crisp canvas sprite labels (token pieces, layer indices, PCA axes)

import * as THREE from "three";
import type { ScenePalette } from "./palette";

/** Soft glowing circular particles with crisp core, smooth radial halo, and per-point color/size. */
export function makeGalaxyMaterial(palette: ScenePalette, pixelRatio: number): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uPixelRatio: { value: pixelRatio },
      uLight: { value: palette.light ? 1.0 : 0.0 },
    },
    vertexShader: `
      attribute float aSize;
      attribute float aAlpha;
      attribute vec3 aColor;
      varying vec3 vColor;
      varying float vAlpha;
      uniform float uTime;
      uniform float uPixelRatio;

      void main() {
        vColor = aColor;
        vAlpha = aAlpha;
        vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
        float dist = max(1.5, -mvPosition.z);
        float pulse = 1.0 + 0.06 * sin(uTime * 2.2 + position.x * 1.7 + position.y * 1.3);
        gl_PointSize = clamp((aSize * pulse * uPixelRatio * 180.0) / dist, 3.0, 42.0);
        gl_Position = projectionMatrix * mvPosition;
      }
    `,
    fragmentShader: `
      varying vec3 vColor;
      varying float vAlpha;
      uniform float uLight;

      void main() {
        vec2 uv = gl_PointCoord - vec2(0.5);
        float r = length(uv) * 2.0;
        if (r > 1.0) discard;
        float core = smoothstep(0.50, 0.0, r);
        float halo = exp(-r * r * 3.8) * (1.0 - r);
        float alpha = clamp((core * 0.90 + halo * 0.36) * vAlpha, 0.0, 1.0);
        vec3 col = mix(vColor * 0.95, vec3(0.95, 0.98, 1.0), core * (uLight > 0.5 ? 0.12 : 0.28));
        gl_FragColor = vec4(col, alpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: palette.light ? THREE.NormalBlending : THREE.AdditiveBlending,
  });
}

/** Animated luminous pulse material for 3D tubes (residual flow, U-Net skip arcs, MoE conduits, attention arcs). */
export function makeFlowTubeMaterial(
  color: THREE.Color,
  pulseColor: THREE.Color,
  opacity: number,
  speed = 1.4,
  phase = 0.0,
  additive = false,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uBaseColor: { value: color.clone() },
      uPulseColor: { value: pulseColor.clone() },
      uOpacity: { value: opacity },
      uSpeed: { value: speed },
      uPhase: { value: phase },
    },
    vertexShader: `
      varying vec2 vUv;
      varying vec3 vNormal;
      varying vec3 vViewDir;

      void main() {
        vUv = uv;
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        vNormal = normalize(normalMatrix * normal);
        vViewDir = normalize(-mvPos.xyz);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: `
      varying vec2 vUv;
      varying vec3 vNormal;
      varying vec3 vViewDir;
      uniform float uTime;
      uniform vec3 uBaseColor;
      uniform vec3 uPulseColor;
      uniform float uOpacity;
      uniform float uSpeed;
      uniform float uPhase;

      void main() {
        float wave = fract(vUv.x * 2.0 - uTime * uSpeed + uPhase);
        float packet = smoothstep(0.0, 0.14, wave) * smoothstep(0.42, 0.14, wave);
        float fresnel = pow(1.0 - abs(dot(normalize(vNormal), normalize(vViewDir))), 1.8);
        vec3 col = mix(uBaseColor * 0.82, uPulseColor * 1.12, clamp(packet * 0.72 + fresnel * 0.2, 0.0, 1.0));
        float alpha = clamp(uOpacity * (0.48 + 0.44 * packet + 0.18 * fresnel), 0.0, 0.92);
        gl_FragColor = vec4(col, alpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: additive ? THREE.AdditiveBlending : THREE.NormalBlending,
  });
}

/** Architectural telemetry floor plane with crisp coordinate grid and soft radial fade. */
export function makeGridFloor(palette: ScenePalette, size = 34, y = -0.02): THREE.Mesh {
  const geo = new THREE.PlaneGeometry(size, size, 1, 1);
  geo.rotateX(-Math.PI / 2);
  const mat = new THREE.ShaderMaterial({
    uniforms: {
      uGridColor: { value: palette.rule.clone() },
      uAxisColor: { value: palette.accent.clone() },
      uRadius: { value: size * 0.48 },
      uAlpha: { value: palette.light ? 0.34 : 0.42 },
    },
    vertexShader: `
      varying vec3 vWorld;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorld = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: `
      varying vec3 vWorld;
      uniform vec3 uGridColor;
      uniform vec3 uAxisColor;
      uniform float uRadius;
      uniform float uAlpha;

      float lineMask(vec2 coord, float stepSize, float width) {
        vec2 g = abs(fract(coord / stepSize - 0.5) - 0.5) / fwidth(coord / stepSize);
        float m = min(g.x, g.y);
        return 1.0 - smoothstep(0.0, width, m);
      }

      void main() {
        float dist = length(vWorld.xz);
        float fade = smoothstep(uRadius, uRadius * 0.16, dist);
        if (fade <= 0.001) discard;
        float minor = lineMask(vWorld.xz, 1.0, 1.25) * 0.32;
        float major = lineMask(vWorld.xz, 4.0, 1.45) * 0.78;
        float axisX = 1.0 - smoothstep(0.0, 0.045, abs(vWorld.z));
        float axisZ = 1.0 - smoothstep(0.0, 0.045, abs(vWorld.x));
        float axis = max(axisX, axisZ) * 0.55;
        float strength = max(max(minor, major), axis);
        if (strength <= 0.01) discard;
        vec3 col = mix(uGridColor, uAxisColor, clamp(axis, 0.0, 1.0));
        gl_FragColor = vec4(col, strength * fade * uAlpha);
      }
    `,
    transparent: true,
    depthWrite: false,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.y = y;
  mesh.renderOrder = -2;
  return mesh;
}

/** Crisp monospace sprite label rendered on an offscreen 2D canvas (zero external assets). */
export function makeTextSprite(
  text: string,
  color: THREE.Color,
  bgColor: THREE.Color,
  scale = 0.55,
  accent = false,
): THREE.Sprite {
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  const padX = 14;
  const fontSize = accent ? 28 : 24;
  canvas.height = 46;
  const clipped = text.length > 22 ? `${text.slice(0, 21)}…` : text;
  if (ctx) {
    ctx.font = `${accent ? 700 : 500} ${fontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    const measured = Math.ceil(ctx.measureText(clipped).width);
    canvas.width = Math.max(64, measured + padX * 2);
    ctx.font = `${accent ? 700 : 500} ${fontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const bgHex = `#${bgColor.getHexString()}`;
    const fgHex = `#${color.getHexString()}`;
    ctx.globalAlpha = 0.88;
    ctx.fillStyle = bgHex;
    ctx.beginPath();
    ctx.roundRect(2, 4, canvas.width - 4, canvas.height - 8, 6);
    ctx.fill();
    ctx.globalAlpha = accent ? 0.65 : 0.35;
    ctx.strokeStyle = fgHex;
    ctx.lineWidth = accent ? 1.8 : 1;
    ctx.stroke();
    ctx.globalAlpha = 0.92;
    ctx.fillStyle = fgHex;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(clipped, canvas.width / 2, canvas.height / 2 + 1);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false, depthWrite: false, opacity: accent ? 0.92 : 0.78 });
  const sprite = new THREE.Sprite(mat);
  const aspect = canvas.width / canvas.height;
  sprite.scale.set(scale * aspect, scale, 1);
  sprite.renderOrder = 10;
  return sprite;
}

/**
 * Futuristic holographic glass grid pane: nearly transparent optical glass interior with
 * HDR bright sky-blue major/minor gridlines, corner frame glow, subtle scanline shimmer,
 * and a live golden-cyan piercing ripple ring right where the residual stream crosses the plane!
 */
export function makeHoloGridMaterial(
  skyColor: THREE.Color,
  deepColor: THREE.Color,
  goldColor: THREE.Color,
  pierceUv: THREE.Vector2,
  gridDivs = 12,
  activeBoost = 1.0,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uSky: { value: skyColor.clone() },
      uDeep: { value: deepColor.clone() },
      uGold: { value: goldColor.clone() },
      uPierce: { value: pierceUv.clone() },
      uDivs: { value: gridDivs },
      uBoost: { value: activeBoost },
    },
    vertexShader: `
      varying vec2 vUv;
      varying vec3 vNormal;
      varying vec3 vViewDir;

      void main() {
        vUv = uv;
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        vNormal = normalize(normalMatrix * normal);
        vViewDir = normalize(-mvPos.xyz);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: `
      varying vec2 vUv;
      varying vec3 vNormal;
      varying vec3 vViewDir;
      uniform float uTime;
      uniform vec3 uSky;
      uniform vec3 uDeep;
      uniform vec3 uGold;
      uniform vec2 uPierce;
      uniform float uDivs;
      uniform float uBoost;

      float gridLine(vec2 uv, float divs, float thickness) {
        vec2 g = abs(fract(uv * divs - 0.5) - 0.5) / max(fwidth(uv * divs), vec2(0.0005));
        float m = min(g.x, g.y);
        return 1.0 - smoothstep(0.0, thickness, m);
      }

      void main() {
        // Nearly transparent optical glass tint with subtle fresnel rim
        float fresnel = pow(1.0 - abs(dot(normalize(vNormal), normalize(vViewDir))), 2.6);
        vec2 edgeDist = min(vUv, 1.0 - vUv);
        float border = 1.0 - smoothstep(0.0, 0.013, min(edgeDist.x, edgeDist.y));
        float innerBevel = (1.0 - smoothstep(0.013, 0.036, min(edgeDist.x, edgeDist.y))) * 0.22;

        // Crisp bright sky-blue minor & major holographic lattice lines (calibrated for 12-layer depth)
        float minor = gridLine(vUv, uDivs, 0.95);
        float major = gridLine(vUv, max(2.0, uDivs * 0.25), 1.35);

        // Glowing lattice intersection dots
        vec2 cell = fract(vUv * uDivs) - 0.5;
        float node = smoothstep(0.11, 0.02, length(cell));

        // Subtle holographic scanline shimmer
        float scan = 0.012 * sin(vUv.y * 110.0 - uTime * 2.1) + 0.012;

        // Radiant golden-sky ripple right where the residual stream vector pierces this glass layer
        float dPierce = length(vUv - uPierce);
        float pierceGlow = exp(-dPierce * dPierce * 38.0) * 0.82;
        float rippleWave = fract(dPierce * 4.5 - uTime * 0.65);
        float rippleRing = smoothstep(0.06, 0.0, abs(rippleWave - 0.5)) * exp(-dPierce * 6.0);

        // Selective HDR composition: keep glass interior dark/crystal-clear so void stays obsidian
        // while sky-blue gridlines & golden pierce ripple cross the bloom threshold cleanly!
        vec3 glassCol = uDeep * (0.16 + fresnel * 0.34 + scan);
        vec3 lineCol = uSky * (minor * 0.42 + major * 0.82 + node * 0.34 + border * 1.15 + innerBevel * 0.42) * uBoost;
        vec3 pierceCol = mix(uSky * 1.05, uGold * 1.45, clamp(1.0 - dPierce * 3.0, 0.0, 1.0)) * (pierceGlow + rippleRing * 0.85);

        vec3 total = glassCol + lineCol + pierceCol;
        float alpha = clamp(
          0.022 + fresnel * 0.07 + border * 0.62 + major * 0.32 + minor * 0.14 + node * 0.10 + pierceGlow * 0.32 + rippleRing * 0.24,
          0.0,
          0.84
        );
        gl_FragColor = vec4(total, alpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    toneMapped: false,
  });
}

/**
 * Molten golden wispy residual stream shader: organic flowing plasma tendrils + HDR bloom core
 * + smooth front-to-back traversal reveal (`uProgress` in 0..1).
 */
export function makeGoldenWispMaterial(
  coreColor: THREE.Color,
  wispColor: THREE.Color,
  opacity = 0.88,
  speed = 0.65,
  phase = 0.0,
  hdrGain = 1.38,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uCore: { value: coreColor.clone() },
      uWisp: { value: wispColor.clone() },
      uOpacity: { value: opacity },
      uSpeed: { value: speed },
      uPhase: { value: phase },
      uHdr: { value: hdrGain },
      uProgress: { value: 1.0 },
    },
    vertexShader: `
      varying vec2 vUv;
      varying vec3 vNormal;
      varying vec3 vViewDir;

      void main() {
        vUv = uv;
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        vNormal = normalize(normalMatrix * normal);
        vViewDir = normalize(-mvPos.xyz);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: `
      varying vec2 vUv;
      varying vec3 vNormal;
      varying vec3 vViewDir;
      uniform float uTime;
      uniform vec3 uCore;
      uniform vec3 uWisp;
      uniform float uOpacity;
      uniform float uSpeed;
      uniform float uPhase;
      uniform float uHdr;
      uniform float uProgress;

      void main() {
        // Soft reveal up to uProgress, with dim preview ahead so user sees upcoming trajectory!
        float aheadMask = smoothstep(uProgress + 0.03, uProgress - 0.02, vUv.x);
        float headPulse = exp(-pow((vUv.x - uProgress) * 18.0, 2.0));

        // Layered wispy plasma turbulence along tube length & circumference
        float w1 = 0.5 + 0.5 * sin(vUv.x * 26.0 - uTime * uSpeed * 5.0 + vUv.y * 6.2831 + uPhase);
        float w2 = 0.5 + 0.5 * sin(vUv.x * 48.0 - uTime * uSpeed * 8.5 - vUv.y * 12.566 + uPhase * 1.7);
        float wisp = pow(w1 * 0.65 + w2 * 0.35, 1.5);

        float ndv = abs(dot(normalize(vNormal), normalize(vViewDir)));
        float coreMask = pow(ndv, 1.4);
        float rimWisp = pow(1.0 - ndv, 1.8);

        vec3 col = mix(uWisp, uCore, clamp(coreMask * 0.68 + wisp * 0.32 + headPulse * 0.75, 0.0, 1.0));
        col *= uHdr * (0.58 + 0.44 * wisp + headPulse * 0.72);

        float alpha = uOpacity * (0.14 + 0.86 * aheadMask) * (0.42 + 0.46 * wisp + 0.26 * rimWisp + headPulse * 0.38);
        gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.96));
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    toneMapped: false,
  });
}

/** Glowing drifting golden stardust embers flowing along the residual stream trajectory. */
export function makeEmberStreamMaterial(
  coreColor: THREE.Color,
  wispColor: THREE.Color,
  pixelRatio: number,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uPixelRatio: { value: pixelRatio },
      uCore: { value: coreColor.clone() },
      uWisp: { value: wispColor.clone() },
      uProgress: { value: 1.0 },
    },
    vertexShader: `
      attribute float aParam;
      attribute float aSeed;
      attribute float aSize;
      varying float vHeat;
      varying float vAlpha;
      uniform float uTime;
      uniform float uPixelRatio;
      uniform float uProgress;

      void main() {
        float drift = sin(uTime * 1.6 + aSeed * 19.0) * 0.14;
        float drift2 = cos(uTime * 1.3 + aSeed * 13.0) * 0.14;
        vec3 pos = position + vec3(drift, drift2, sin(uTime + aSeed * 7.0) * 0.08);

        float nearHead = exp(-pow((aParam - uProgress) * 10.0, 2.0));
        float behind = smoothstep(uProgress + 0.06, uProgress - 0.04, aParam);
        vHeat = clamp(0.35 + nearHead * 0.9 + 0.25 * sin(uTime * 3.0 + aSeed * 31.0), 0.0, 1.0);
        vAlpha = (0.16 + 0.84 * behind) * (0.42 + 0.58 * nearHead);

        vec4 mvPosition = modelViewMatrix * vec4(pos, 1.0);
        float dist = max(1.2, -mvPosition.z);
        gl_PointSize = clamp((aSize * (1.0 + nearHead * 0.9) * uPixelRatio * 150.0) / dist, 2.5, 36.0);
        gl_Position = projectionMatrix * mvPosition;
      }
    `,
    fragmentShader: `
      varying float vHeat;
      varying float vAlpha;
      uniform vec3 uCore;
      uniform vec3 uWisp;

      void main() {
        vec2 uv = gl_PointCoord - vec2(0.5);
        float r = length(uv) * 2.0;
        if (r > 1.0) discard;
        float core = smoothstep(0.45, 0.0, r);
        float halo = exp(-r * r * 3.6);
        vec3 col = mix(uWisp * 1.15, uCore * 1.55, clamp(core * 0.65 + vHeat * 0.35, 0.0, 1.0));
        gl_FragColor = vec4(col, clamp((core * 0.82 + halo * 0.42) * vAlpha, 0.0, 0.95));
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    toneMapped: false,
  });
}

