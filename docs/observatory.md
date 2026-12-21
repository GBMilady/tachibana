# 3D Interpretability Observatory & `trace_flow`

The Web **3D Observatory** (`7 3D`, `#/explore`) is a lazy-loaded Three.js WebGL2
interactive 3D workspace backed by `trace_flow` (`lain-eval/trace-flow/v1`) and integrated
with `hybrid_anatomy`, `flight_recorder`, and `tuned_lens`. It is built for mechanistic
interpretability work: inspecting residual trajectories, neuron activation landscapes,
attention and MoE routing cascades, hybrid state-space architectures, offline flight
recordings, and live surgical interventions.

The 3D stage is wrapped in its own resettable `ErrorBoundary` with explicit
`webglcontextlost` / `webglcontextrestored` recovery, and sits between resizable,
collapsible left (**Surgery Dock**) and right (**Telemetry Inspector**) docks.

For the underlying mechanistic interpretability operations, probe sites, and steering
math, see [mechinterp.md](mechinterp.md), [trace.md](trace.md), and [steer.md](steer.md).

## Rendering & Camera Controls

- **Obsidian Void Canvas**: Every scene renders over a pure obsidian-black void
  (`0x020408`) with ACES Filmic tone mapping.
- **Post-Processing Pipeline**: `EffectComposer` -> `RenderPass` -> optional HDR
  `UnrealBloomPass` (`Off`, `Low`, `High` tiers in the viewport HUD) -> `OutputPass` ->
  `ShaderPass(FXAAShader)` anti-aliasing.
- **2× DPR 3D Callout Labels**: Crisp hi-DPI 2D-canvas `CanvasTexture` sprites
  (`web/src/explore/labels3d.ts`, toggled via `L` or the HUD Labels button). Generated on
  the main thread with zero Blob workers to stay within `script-src 'self'` CSP.
- **Smooth Camera Flight Presets**: Presets animate with 360 ms `easeOutCubic` camera
  flight (cancelled immediately on pointer drag):
  - `3rd-Person (C)`: glides behind the golden residual comet head during front-to-back
    layer traversal (`0.05×`–`2.0×`, default `0.2×`).
  - `Iso` (`0`), `Top`, `Front`, `Side`: snap to canonical orthographic-style vantage points.
  - `Orbit` (`O`): toggles damped continuous turntable orbit.
- **Interactive 3D Axis Orientation Gizmo**: Bottom-right SVG axis gizmo synced every
  frame to `camera.quaternion`; clicking an axis snaps the camera along that axis.

## Seven 3D Exploration Modes (`1`–`7`)

| Key | Mode | Focus |
|---|---|---|
| `1` | **Holo Lattice** (default) | Horizontal front-to-back holographic sky-blue glass layer planes (`embed` → `L0..Ln` → `final`), molten-golden residual stream ribbon with braided wisps and embers, neighboring firing neurons, alternate paths, and 3rd-person chase camera. |
| `2` | **Cathedral** | Volumetric layer-by-layer residual architecture with vertical logit confidence spires. |
| `3` | **Stream** | Focused 3D residual trajectory ribbon with vector delta arrows and layer-wise KL/entropy glow. |
| `4` | **Neurons** | High-density neuron activation landscape across layers with interactive click-to-ablate, boost, or clamp targeting. |
| `5` | **Cascade** | 3D attention arc cathedral and MoE router expert flow streams across tokens and layers. |
| `6` | **Galaxy** | 3D PCA embedding and activation point cloud (`x`, `y`, `z` from `latent_project` / `trace_flow`). |
| `7` | **Hybrid** | Hybrid Architecture Anatomy (`web/src/explore/scenes/hybrid.ts`): GDN/SSM (`recurrent_ssm`), SparseAttn/QSA (`sparse_attn`), DenseAttn (`dense_attn`), Per-Layer Embedding (PLE) markers, multi-stream Hyper-Connection (`hc = 1..4`) pulsing rails, shared-expert backbone spine, and routed MoE expert clusters on the obsidian-black canvas, driven by zero-rebuild per-frame `update()` shader and stream-energy modulation. |

Additional scenes can be registered at runtime through `registerObservatoryScene(...)`
([superlab-roadmap.md](superlab-roadmap.md)).

## Bottom Observatory Deck

Below the 3D viewport, a four-tab deck synchronizes token steps, layer focus, and offline
replays with the 3D scene:

### 1. Trace Timeline
Token-by-token step scrubber (`←`/`→`), glide playback (`Space`), playback speed
controls, and layer depth isolation (`↑`/`↓`).

### 2. Flight Recorder (DAW Bar)
Multi-track replay bar (`web/src/explore/FlightRecorderBar.tsx`) over recorded
`flight_recorder` (`tachibana/flight-recorder/v1`) session archives. Enter an archive
directory and press **Fetch from Server** to load a recorded session, or use **Load Demo**
to inspect the built-in synthetic session (explicitly badged `DEMO`).

- **Synchronized 4-lane SVG overview**:
  1. Neural valence/arousal and turbulence sparklines with `<think>` span shading.
  2. Click-to-seek event pin markers.
  3. Tool and action cadence lane.
  4. Optional offline logit-lens enrichment markers.
- **Transport & Event Jumps**: `Space` play/pause, `←`/`→` step (`Shift+←`/`→` ±10),
  speed pills (`0.25×`, `0.5×`, `1×`, `2×`, `4×`), range playhead scrubber, and category
  jump buttons (**Steering**, **Relief**, **Tool**, **Suppression**).

### 3. Hybrid Anatomy
Interactive layer-band ribbon (`GDN`, `QSA`, `ATTN`, `HYB`) paired with the `7 Hybrid`
3D scene (`web/src/explore/HybridAnatomyPanel.tsx`). Fetches live architecture metadata
from `hybrid_anatomy` for the active model, filters Hyper-Connection streams (`All` or
`C0..C3`), lists valid canonical hybrid probe site chips for the selected layer, and can
toggle to the 40-layer synthetic blueprint (badged `DEMO 40L` in both the panel and 3D HUD).

### 4. Telemetry Stream & Live Honesty Rules
Side-by-side **Heat Token Stream** (`Confidence`, `Turbulence`, `Valence` coloring modes,
click-to-seek synchronized with the active trace step) and **Non-Output Layer Diff Strip**
(`L_early` → `L_mid` → `L_surface`), with a **Run Tuned Lens Diagnose** action that runs
`tuned_lens` (`mode: "diagnose"`) against the active model and traced prompt.

The Observatory enforces strict telemetry honesty (`web/src/explore/telemetryAdapters.ts`):
- **Measured fields only**: From a live `trace_flow` pass, only measured quantities are
  populated (top-1 probability / `exp(logprob)`, normalized token entropy, depth site
  names, mean depth entropy, and logit-lens top-1 predictions).
- **Unmeasured fields stay `"—"`**: Unmeasured probe quantities (`valence`, `arousal`,
  `suppression_gap`, `top_concepts`, `brake_units`) remain `undefined` and display `"—"`
  rather than fabricated proxies.
- **`basis_state`-driven badges**: Basis rotation badges (`basis_rotated_noise`,
  `emergent_precursor`, `aligned_surface`) and `kl_divergence` appear only after an actual
  `tuned_lens` diagnostic completes.
- **Explicit demo labeling**: Idle preview data is badged `No trace yet — Preview Sample`,
  and synthetic flight or 40L hybrid sessions carry explicit `DEMO` / `DEMO 40L` badges.

## Interactive Surgery, Steering, 12-Slot Bank & A/B Compare

- **Neuron Surgery & MoE Routing**: Click any firing neuron, expert pod, or glass layer
  plane in 3D (or stage edits in the **Surgery Dock**) to queue `ablate`, `boost`, or
  `clamp` interventions and MoE `force_experts` / `ban_experts` overrides, then re-run
  `trace_flow` with live baseline diffing. Precision controls automatically match each
  model's `PrecisionCapabilities` (disabling `FP32` on QAT-only checkpoints).
- **Steering Vector Dosing**: Fit contrastive directions (`steer_fit`), dose along
  `+PC1..3` or fitted vectors at a chosen site with continuous scale sliders
  (`prompt+gen` vs `gen only`), and run multi-scale dose sweeps with interactive ECharts
  Scale vs KL curves.
- **12-Slot Persistent Experiment Bank (`S01`–`S12`)**: IndexedDB-backed slots in the
  right Inspector (**Slots** tab) to save, rename, reload, re-run, and export/import full
  12-slot JSON bundles.
- **A/B Interpretability Comparison Suite**: Pin any two runs (Live or Slot) in the
  **Compare A/B** tab to overlay both trajectories in 3D space with synchronized KL
  divergence ribbons, layer-wise residual drift, sparsity delta, MoE router Jaccard
  overlap, and ranked top neuron shift tables with one-click `Ablate` / `Boost`.
- **Recipe JSON**: Export, edit in the embedded CodeMirror 6 JSON editor, copy, and
  reload complete neuron surgery and steering-dose recipes from the Surgery Dock.

## Data Contracts: Live Capture vs Recorded Replay

| Operation | Schema | Mode | What the Observatory Reads |
|---|---|---|---|
| `trace_flow` (`src/trace/flow.rs`) | `lain-eval/trace-flow/v1` | Live instrumented pass | Per-layer residual norms, 3D PCA coordinates `(x, y, z)`, KL-to-final, entropy, top-k logit lens predictions, top-k firing MLP neurons, binned activation terrain, attention arcs, MoE expert routing weights, and baseline vs intervened diff metrics. |
| `hybrid_anatomy` | `tachibana/hybrid-anatomy/v1` | Live model inspection (falls back to `DEMO 40L` if unrequested or unavailable) | Per-layer mixer type (`recurrent_ssm`, `sparse_attn`, `dense_attn`, `hybrid`), PLE flags, Hyper-Connection stream count, shared/routed MoE counts, and period pattern. |
| `tuned_lens` (`mode: "diagnose"`) | `tachibana/tuned-lens/v1` | Live diagnostic on demand | Per-layer `mean_kl_to_final`, `top1_match_rate`, `top5_match_rate`, and `basis_state` classification driving the Layer Diff Strip badges. |
| `flight_recorder` | `tachibana/flight-recorder/v1` | Recorded archive replay (or explicit `DEMO` sample) | Session manifest, per-token `NeuralFrame` telemetry, timestamped `EventPin` markers, and optional offline logit-lens frames for the DAW bar. |

Both the Web Lab (`Result.tsx` → **Open in 3D Observatory**) and the TUI Lab
(`src/ops/view.rs` `lain-eval/trace-flow/v1` bar + layer table adapter) render
`trace_flow` outputs natively. See [web.md](web.md) for the browser shell and asset
pipeline, and [mechinterp.md](mechinterp.md) for the broader interpretability suite.
