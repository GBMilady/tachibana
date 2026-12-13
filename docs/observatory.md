# 3D Interpretability Observatory & `trace_flow`

The Web **3D Observatory** (`7 3D`, `#/explore`) is a lazy-loaded Three.js WebGL2 interactive 3D workspace backed by the dedicated `trace_flow` operation (`lain-eval/trace-flow/v1`), built for mechanistic interpretability researchers exploring latent trajectories, residual streams, neuron firing landscapes, attention cascades, and live surgical interventions.

## Visual Aesthetic & Default Mode

- **Obsidian Void**: Every 3D scene renders over a pure dark obsidian-black void (`0x020408`) with HDR `UnrealBloomPass` post-processing.
- **Holo Lattice (Default Mode)**:
  - Horizontal front-to-back architecture of luminous sky-blue holographic grids resting on nearly transparent glass slabs—one grid plane per transformer layer (`embed` → `L0..Ln` → `final`).
  - **Molten-Golden Residual Stream**: A glowing golden core ribbon plus three braided golden wisps and 240 drifting embers traversing front-to-back through exact 3D PCA vector coordinates at every layer, flanked by neighboring firing neurons and translucent alternate stream paths.
  - **Cinematic 3rd-Person Chase Camera (`C`)**: Smoothly follows the residual stream neuron-by-neuron during front-to-back layer traversal with ultra-slow playback speeds (`0.05×`–`2.0×`, default `0.2×`).

## Six 3D Exploration Modes

| Mode | Focus |
|---|---|
| **Holo Lattice** (default) | Horizontal holographic sky-blue glass layer grids, golden wispy residual stream, neighboring firing neurons, alternate paths, 3rd-person chase camera. |
| **Cathedral** | Volumetric layer-by-layer residual architecture with vertical logit confidence spires. |
| **Stream** | Focused 3D residual trajectory ribbon with vector delta arrows and layer-wise KL/entropy glow. |
| **Neurons** | High-density neuron activation landscape across layers with interactive click-to-ablate/boost targeting. |
| **Cascade** | 3D attention arc cathedral and MoE router expert flow streams across tokens and layers. |
| **Galaxy** | 3D PCA embedding & activation point cloud (`x`, `y`, `z` from `latent_project` / `trace_flow`). |

## Live Surgery, Steering, 12-Slot Bank & A/B Compare

- **Neuron Surgery & MoE Routing**: Click any firing neuron or use the Surgery Dock to queue `ablate`, `boost`, or `clamp` interventions, plus MoE `force_experts` / `ban_experts`, and re-run `trace_flow` with live baseline comparison.
- **Steering Vector Dosing**: Fit contrastive directions (`steer_fit`), dose along `+PC1..3` or saved vectors, and run multi-scale dose sweeps.
- **12-Slot Persistent Experiment Bank (`S01`–`S12`)**: Save, rename, reload, and export/import JSON bundles of complete 3D captures + interventions.
- **A/B Interpretability Comparison Suite**: Overlay any two slots (or Base vs Steered / Node A vs Node B in a cluster) directly in 3D space with synchronized KL divergence, entropy delta, layer-wise residual drift, MoE router Jaccard overlap, and top neuron shift tables.

## `trace_flow` Operation (`src/trace/flow.rs`)

`trace_flow` (job op) captures in a single instrumented forward pass:
- Per-layer residual norms, 3D PCA trajectory coordinates `(x, y, z)`, KL-to-final, entropy, and top-k logit lens predictions.
- Top-k firing MLP neurons per layer + binned activation terrain.
- Top attention arcs and (for MoE models) expert routing weights.
- Optional live neuron edits, steering vector doses, and MoE expert overrides with exact baseline vs intervened diff metrics.

Both the Web Lab (`Result.tsx` → **Open in 3D Observatory**) and the TUI Lab (`src/ops/view.rs` `lain-eval/trace-flow/v1` bar + layer table adapter) render `trace_flow` outputs natively.
