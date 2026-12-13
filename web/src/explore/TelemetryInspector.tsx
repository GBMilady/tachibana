// Right Inspector of the 3D Observatory with three dedicated research tabs:
//   - Telemetry : Selected 3D element surgery, Base vs Steered diff, Logit Lens Ladder, Top Neurons, Snapshots
//   - Slots     : 12-Slot persistent Save/Load experiment bank (S01..S12) + JSON bundle export/import
//   - Compare   : Quantitative A vs B interpretability diff + live 3D dual-stream overlay

import { useState } from "react";
import { Meter } from "../controls/Meter";
import { Ruled } from "../controls/Ruled";
import { TextButton } from "../controls/TextButton";
import { Title } from "../controls/Title";
import { useStore } from "../store/store";
import { ComparePanel, SlotsPanel } from "./SlotsComparePanel";
import {
  addNeuronEdit,
  explore,
  loadSnapshot,
  patchExplore,
  queryTokenNeighbors,
  runFlow,
  toggleExpertIntervention,
} from "./store";

type RightTab = "telemetry" | "slots" | "compare";

export function TelemetryInspector() {
  const s = useStore(explore);
  const [tab, setTab] = useState<RightTab>("telemetry");
  const rep = s.report;
  const activeStep = rep?.steps[Math.min(s.step, (rep?.steps.length ?? 1) - 1)];
  const sel = s.selected;

  const activeLayerIdx =
    sel?.kind === "neuron"
      ? sel.layer
      : sel?.kind === "layer" && sel.layer >= 0
        ? sel.layer
        : sel?.kind === "expert"
          ? sel.layer
          : sel?.kind === "head"
            ? sel.layer
            : s.depthIndex >= 1 && rep
              ? Math.min(rep.arch.n_layers - 1, s.depthIndex - 1)
              : Math.max(0, (rep?.arch.n_layers ?? 1) - 1);
  const activeLayer = activeStep?.layers[activeLayerIdx];
  const savedCount = s.slots.filter(Boolean).length;

  return (
    <aside className="col x3d-inspector" aria-label="Telemetry, save slots, and A/B comparison">
      <Title
        name={tab === "telemetry" ? "Telemetry" : tab === "slots" ? "Save Slots" : "Compare A/B"}
        meta={activeStep ? `step ${activeStep.step + 1} · "${activeStep.piece.replace(/\n/g, "↵")}"` : "idle"}
      />
      <div className="x3d-rtabs" role="tablist" aria-label="Inspector sections">
        <TextButton className="small" pressed={tab === "telemetry"} onPress={() => setTab("telemetry")}>
          Telemetry
        </TextButton>
        <TextButton className="small" pressed={tab === "slots"} onPress={() => setTab("slots")}>
          Slots ({savedCount}/12)
        </TextButton>
        <TextButton className="small" pressed={tab === "compare"} onPress={() => setTab("compare")}>
          Compare A/B{s.compareB !== null ? " ●" : ""}
        </TextButton>
      </div>

      <div className="scroll x3d-dock-scroll">
        {tab === "slots" ? <SlotsPanel /> : null}
        {tab === "compare" ? <ComparePanel /> : null}

        {tab === "telemetry" ? (
          <>
            {!rep && !sel ? (
              <section className="x3d-group">
                <Ruled name="Observatory Guide" />
                <div className="x3d-pad x3d-idle-guide">
                  <p className="muted">Run a trace to inspect residual streams, logit-lens convergence, top neurons, and steering diffs.</p>
                  <dl className="x3d-key-list mono">
                    <div><dt>R</dt><dd>Run / stop trace</dd></div>
                    <div><dt>1–6</dt><dd>Switch 3D mode</dd></div>
                    <div><dt>C</dt><dd>3rd-person chase cam</dd></div>
                    <div><dt>Space</dt><dd>Play / pause glide</dd></div>
                    <div><dt>← / →</dt><dd>Step tokens</dd></div>
                    <div><dt>↑ / ↓</dt><dd>Isolate layer depth</dd></div>
                    <div><dt>G / O / 0</dt><dd>Ghost · Orbit · Reset</dd></div>
                  </dl>
                  <p className="faint">Click any neuron, expert pod, or glass layer in 3D to stage Ablate / Boost / Clamp edits, then save runs to Slots S01–S12 for A/B comparison.</p>
                </div>
              </section>
            ) : null}

            {/* 1. Selected 3D Element & One-Click Surgical Actions */}
            {sel ? (
              <section className="x3d-group">
                <Ruled
                  name="Selected in 3D"
                  tail={
                    <TextButton className="small" onPress={() => patchExplore({ selected: null })}>
                      ×
                    </TextButton>
                  }
                />
                <div className="x3d-pad">
                  {sel.kind === "neuron" ? (
                    <>
                      <div className="mono x3d-sel-head">
                        L{sel.layer} · {sel.target}
                        {sel.expert !== undefined ? `.e${sel.expert}` : ""}[{sel.index}]
                      </div>
                      <div className="x3d-kv mono">
                        <span className="muted">act</span>
                        <span>{sel.value.toFixed(4)}</span>
                        {sel.baseValue !== undefined ? (
                          <>
                            <span className="muted">base</span>
                            <span>{sel.baseValue.toFixed(4)}</span>
                          </>
                        ) : null}
                      </div>
                      <div className="x3d-action-row">
                        <TextButton className="small" onPress={() => addNeuronEdit("ablate", sel.layer, sel.target, sel.index, sel.expert)}>
                          Ablate (=0)
                        </TextButton>
                        <TextButton className="small" onPress={() => addNeuronEdit("boost", sel.layer, sel.target, sel.index, sel.expert, 2.5)}>
                          Boost ×2.5
                        </TextButton>
                        <TextButton className="small" onPress={() => addNeuronEdit("clamp", sel.layer, sel.target, sel.index, sel.expert, 4.0)}>
                          Clamp 4.0
                        </TextButton>
                        <TextButton className="small" onPress={() => void runFlow()}>
                          Apply &amp; Run
                        </TextButton>
                      </div>
                    </>
                  ) : sel.kind === "expert" ? (
                    <>
                      <div className="mono x3d-sel-head">
                        L{sel.layer} · MoE Expert E{sel.expert}
                      </div>
                      <div className="x3d-kv mono">
                        <span className="muted">gate</span>
                        <span>{(sel.weight * 100).toFixed(2)}%</span>
                        {sel.logit !== undefined ? (
                          <>
                            <span className="muted">logit</span>
                            <span>{sel.logit.toFixed(3)}</span>
                          </>
                        ) : null}
                      </div>
                      <div className="x3d-action-row">
                        <TextButton className="small" onPress={() => toggleExpertIntervention("force_experts", sel.layer, sel.expert)}>
                          Force E{sel.expert}
                        </TextButton>
                        <TextButton className="small" onPress={() => toggleExpertIntervention("ban_experts", sel.layer, sel.expert)}>
                          Ban E{sel.expert}
                        </TextButton>
                        <TextButton className="small" onPress={() => void runFlow()}>
                          Apply &amp; Run
                        </TextButton>
                      </div>
                    </>
                  ) : sel.kind === "layer" ? (
                    <>
                      <div className="mono x3d-sel-head">
                        {sel.layer < 0 ? "embed (x0)" : `Layer ${sel.layer} · resid_post.${sel.layer}`}
                      </div>
                      <div className="x3d-action-row">
                        <TextButton
                          className="small"
                          pressed={s.depthIndex === sel.depthIndex}
                          onPress={() => patchExplore({ depthIndex: s.depthIndex === sel.depthIndex ? -1 : sel.depthIndex })}
                        >
                          {s.depthIndex === sel.depthIndex ? "Show all depths" : "Isolate depth"}
                        </TextButton>
                      </div>
                    </>
                  ) : sel.kind === "cloud" ? (
                    <>
                      <div className="mono x3d-sel-head">
                        Token &ldquo;{sel.piece.replace(/\n/g, "↵")}&rdquo; (#{sel.token})
                      </div>
                      <div className="x3d-kv mono">
                        <span className="muted">class</span>
                        <span>{sel.class}</span>
                        <span className="muted">‖v‖₂</span>
                        <span>{sel.norm.toFixed(3)}</span>
                      </div>
                      <div className="x3d-action-row">
                        <TextButton className="small" onPress={() => void queryTokenNeighbors(sel.token)}>
                          Find Neighbors
                        </TextButton>
                      </div>
                      {s.neighbors.length > 0 ? (
                        <div className="x3d-nb-list">
                          {s.neighbors.slice(0, 8).map((nb) => (
                            <div key={nb.token} className="x3d-nb-row mono">
                              <span className="cut">{nb.piece.replace(/\n/g, "↵")}</span>
                              <span className="muted">{nb.score.toFixed(3)}</span>
                            </div>
                          ))}
                        </div>
                      ) : null}
                    </>
                  ) : (
                    <div className="mono x3d-sel-head">
                      {sel.kind === "head" ? `L${sel.layer} · Head H${sel.head} (H=${sel.entropy.toFixed(2)})` : `Step ${sel.step}: "${sel.piece}"`}
                    </div>
                  )}
                </div>
              </section>
            ) : null}

            {/* 2. Base vs Steered Generation Output */}
            {rep && (rep.edited_text || rep.base_text) ? (
              <section className="x3d-group">
                <Ruled
                  name={rep.compare_base ? "Steered vs Base" : "Continuation"}
                  meta={rep.first_difference != null ? `diff @ tok ${rep.first_difference + 1}` : rep.compare_base ? "identical" : undefined}
                />
                <div className="x3d-pad">
                  <div className="x3d-out-block">
                    <span className="muted x3d-out-lbl">{rep.compare_base ? "edited" : "output"}</span>
                    <p className="mono x3d-out-text">{rep.edited_text || "—"}</p>
                  </div>
                  {rep.compare_base ? (
                    <div className="x3d-out-block">
                      <span className="muted x3d-out-lbl">baseline</span>
                      <p className="mono x3d-out-text muted">{rep.base_text || "—"}</p>
                    </div>
                  ) : null}
                </div>
              </section>
            ) : null}

            {/* 3. Logit Lens Depth Ladder */}
            {rep && activeStep ? (
              <section className="x3d-group">
                <Ruled name="Logit Lens Ladder" meta={`H=${activeStep.entropy.toFixed(2)}`} />
                <div className="x3d-pad x3d-lens-list">
                  {rep.depths.map((dn, d) => {
                    const top = activeStep.depth_lens[d]?.[0];
                    const isIso = s.depthIndex === d;
                    const delta = activeStep.depth_deltas[d] ?? 0;
                    return (
                      <button
                        key={dn}
                        type="button"
                        className={`x3d-lens-row ${isIso ? "active" : ""}`}
                        onClick={() =>
                          patchExplore({
                            depthIndex: isIso ? -1 : d,
                            traverseT: d / Math.max(1, rep.depths.length - 1),
                          })
                        }
                      >
                        <span className="mono muted x3d-lens-d">{dn.replace("resid_post.", "L")}</span>
                        <Meter
                          label={<span className="mono cut">{top ? top.piece.replace(/\n/g, "↵") : "—"}</span>}
                          fraction={top ? top.prob : 0}
                          value={top ? `${(top.prob * 100).toFixed(0)}%` : ""}
                          tone={delta > 0.01 ? "n64" : undefined}
                        />
                      </button>
                    );
                  })}
                </div>
              </section>
            ) : null}

            {/* 4. Top Firing Neurons for Active Layer (One-Click Surgery!) */}
            {activeLayer && activeLayer.top_neurons.length > 0 ? (
              <section className="x3d-group">
                <Ruled name={`Top Neurons · L${activeLayer.layer}`} meta={`${(activeLayer.sparsity * 100).toFixed(0)}% zero`} />
                <div className="x3d-pad x3d-neuron-list">
                  {activeLayer.top_neurons.slice(0, 10).map((nh) => (
                    <div key={`${nh.target}-${nh.expert ?? "d"}-${nh.index}`} className="x3d-nh-row">
                      <span className="mono cut">
                        {nh.target}
                        {nh.expert !== undefined ? `.e${nh.expert}` : ""}[{nh.index}]
                      </span>
                      <span className="mono muted">{nh.value.toFixed(2)}</span>
                      <TextButton className="small" onPress={() => addNeuronEdit("ablate", activeLayer.layer, nh.target, nh.index, nh.expert)}>
                        0
                      </TextButton>
                      <TextButton className="small" onPress={() => addNeuronEdit("boost", activeLayer.layer, nh.target, nh.index, nh.expert, 2.5)}>
                        ×2.5
                      </TextButton>
                    </div>
                  ))}
                </div>
              </section>
            ) : null}

            {/* 5. Recent Session Snapshots */}
            {s.snapshots.length > 0 ? (
              <section className="x3d-group">
                <Ruled name="Recent Snapshots" meta={String(s.snapshots.length)} />
                <div className="x3d-pad x3d-snaps">
                  {s.snapshots.map((sn) => (
                    <button
                      key={sn.id}
                      type="button"
                      className={`x3d-snap-row ${sn.id === s.activeSnapshotId ? "active" : ""}`}
                      onClick={() => loadSnapshot(sn.id)}
                    >
                      <span className="mono cut">{sn.label}</span>
                      <span className="faint mono">{sn.at}</span>
                    </button>
                  ))}
                </div>
              </section>
            ) : null}
          </>
        ) : null}
      </div>
    </aside>
  );
}
