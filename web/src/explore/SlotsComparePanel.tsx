// 12-Slot Persistent Experiment Bank & Interpretability A/B Comparison Suite:
// - Save / Load / Rename / Re-Run / Clear across 12 numbered slots (S01..S12)
// - Export / Import full 12-slot experiment bundle JSON
// - Pin any two runs (Live or Slot) as A vs B for:
//     * 3D Dual-Stream Overlay inside the horizontal Holo Lattice
//     * Token-by-token divergence & KL(A || B) ribbon
//     * Layer-by-layer residual drift, sparsity delta, & MoE Router Jaccard agreement
//     * Ranked top neuron activation shifts with one-click Ablate / Boost

import { useCallback, useEffect, useState } from "react";
import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { LineChart } from "../components/ui/MetricChart";
import { Meter } from "../controls/Meter";
import { Ruled } from "../controls/Ruled";
import { TextButton } from "../controls/TextButton";
import { OP } from "../gen/ids";
import { status, useStore } from "../store/store";
import { computeCompare } from "./compare";
import {
  addNeuronEdit,
  clearSlot,
  explore,
  EXPLORE_SCOPE,
  exportSlotsBundleJson,
  importSlotsBundleJson,
  loadFromSlot,
  patchExplore,
  pinCompare,
  renameSlot,
  resolveCompareRef,
  saveToSlot,
  SLOT_COUNT,
} from "./store";
import "./xray.css";

export interface TraceDivergeRowWire {
  site: string;
  position_a: number;
  position_b: number;
  different_context: boolean;
  norm_a: number;
  norm_b: number;
  l2: number;
  rel_l2: number;
  d: number;
  x: number | null;
  x_percentile: number | null;
}

export interface TraceDivergeReportWire {
  align: "position" | "last";
  n_reference_pairs: number;
  token_paths_diverged_at: number | null;
  full_vocab_kl: number;
  rows: TraceDivergeRowWire[];
}

export function SlotsPanel() {
  const s = useStore(explore);
  const [editingSlot, setEditingSlot] = useState<number | null>(null);
  const [nameDraft, setNameDraft] = useState("");
  const [bundleOpen, setBundleOpen] = useState(false);
  const [bundleText, setBundleText] = useState("");

  const filledCount = s.slots.filter(Boolean).length;

  return (
    <div className="x3d-slots-wrap">
      <section className="x3d-group">
        <Ruled
          name="Experiment Bank"
          meta={`${filledCount}/${SLOT_COUNT}`}
          tail={
            <TextButton
              className="small"
              pressed={bundleOpen}
              onPress={() => {
                if (!bundleOpen) setBundleText(exportSlotsBundleJson());
                setBundleOpen(!bundleOpen);
              }}
            >
              {bundleOpen ? "close JSON" : "bundle JSON"}
            </TextButton>
          }
        />
        {bundleOpen ? (
          <div className="x3d-pad">
            <textarea
              className="field x3d-recipe"
              rows={5}
              spellCheck={false}
              aria-label="Slots bundle JSON"
              value={bundleText}
              onChange={(e) => setBundleText(e.target.value)}
            />
            <div className="x3d-row">
              <TextButton className="small" onPress={() => setBundleText(exportSlotsBundleJson())}>
                refresh
              </TextButton>
              <TextButton
                className="small"
                onPress={() => {
                  if (importSlotsBundleJson(bundleText)) setBundleOpen(false);
                }}
              >
                import all
              </TextButton>
              <TextButton
                className="small"
                onPress={() => {
                  void navigator.clipboard?.writeText(bundleText);
                  status("12-slot bundle JSON copied.");
                }}
              >
                copy
              </TextButton>
            </div>
          </div>
        ) : null}

        <div className="x3d-pad x3d-slot-list">
          {Array.from({ length: SLOT_COUNT }, (_, idx) => {
            const sl = s.slots[idx];
            const tag = `S${String(idx + 1).padStart(2, "0")}`;
            const isA = s.compareA === idx;
            const isB = s.compareB === idx;
            const hydrated = !!sl?.report;
            return (
              <div key={idx} className={`x3d-slot-card ${sl ? "filled" : "empty-slot"} ${isA || isB ? "pinned" : ""}`}>
                <div className="x3d-slot-head">
                  <span className="mono x3d-slot-tag">{tag}</span>
                  {editingSlot === idx && sl ? (
                    <input
                      type="text"
                      className="field ui x3d-slot-rename"
                      value={nameDraft}
                      onChange={(e) => setNameDraft(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") {
                          renameSlot(idx, nameDraft);
                          setEditingSlot(null);
                        } else if (e.key === "Escape") {
                          setEditingSlot(null);
                        }
                      }}
                      onBlur={() => {
                        renameSlot(idx, nameDraft);
                        setEditingSlot(null);
                      }}
                    />
                  ) : (
                    <span className={`cut ${sl ? "" : "faint"}`}>{sl ? sl.name : "empty slot"}</span>
                  )}
                  <span className="spacer" />
                  <TextButton className="small" onPress={() => saveToSlot(idx)}>
                    Save
                  </TextButton>
                </div>

                {sl ? (
                  <>
                    <div className="x3d-slot-meta mono muted">
                      <span>{sl.model}</span>
                      <span>{sl.quant.toUpperCase()}</span>
                      <span>{sl.interventions.length}iv/{sl.doses.length}d</span>
                      <span>{hydrated ? "3D ready" : "recipe"}</span>
                    </div>
                    {sl.summary.editedPreview ? (
                      <div className="x3d-slot-preview mono faint cut">&ldquo;{sl.summary.editedPreview}&rdquo;</div>
                    ) : null}
                    <div className="x3d-slot-actions">
                      <TextButton className="small" onPress={() => loadFromSlot(idx, false)}>
                        Load
                      </TextButton>
                      {!hydrated ? (
                        <TextButton className="small" onPress={() => loadFromSlot(idx, true)}>
                          Load+Run
                        </TextButton>
                      ) : null}
                      <TextButton
                        className="small"
                        pressed={isA}
                        disabled={!hydrated}
                        onPress={() => pinCompare("A", isA ? null : idx)}
                      >
                        Pin A
                      </TextButton>
                      <TextButton
                        className="small"
                        pressed={isB}
                        disabled={!hydrated}
                        onPress={() => pinCompare("B", isB ? null : idx)}
                      >
                        Pin B
                      </TextButton>
                      <TextButton
                        className="small"
                        onPress={() => {
                          setEditingSlot(idx);
                          setNameDraft(sl.name);
                        }}
                      >
                        Ren
                      </TextButton>
                      <TextButton className="small" onPress={() => clearSlot(idx)}>
                        ×
                      </TextButton>
                    </div>
                  </>
                ) : null}
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}

export function ComparePanel() {
  const s = useStore(explore);
  const hydratedSlots = s.slots.filter((sl): sl is NonNullable<typeof sl> => !!sl?.report);

  const refOptions: { key: string; ref: number | "live"; label: string }[] = [
    ...(s.report ? [{ key: "live", ref: "live" as const, label: `Live (${s.report.model_id} ${s.report.quant_label})` }] : []),
    ...hydratedSlots.map((sl) => ({
      key: String(sl.slot),
      ref: sl.slot,
      label: `S${String(sl.slot + 1).padStart(2, "0")} ${sl.name}`,
    })),
  ];

  const parseRef = (v: string): number | "live" | null => {
    if (!v) return null;
    if (v === "live") return "live";
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  };

  const resA = resolveCompareRef(s, s.compareA ?? (s.report ? "live" : null));
  const resB = resolveCompareRef(s, s.compareB);
  const cmp = resA && resB ? computeCompare(resA.report, resA.label, resB.report, resB.label, s.step) : null;
  const maxLayerDrift = cmp ? Math.max(0.05, ...cmp.perLayer.map((l) => l.relNormDelta)) : 1;

  // Exact full-dimension residual divergence (`OP.trace_diverge`)
  const defaultPromptA = resA?.report.base_text?.trim() || s.prompt.trim();
  const defaultPromptB = resB?.report.base_text?.trim() || s.prompt.trim();
  const [promptA, setPromptA] = useState(defaultPromptA);
  const [promptB, setPromptB] = useState(defaultPromptB);
  const [divAlign, setDivAlign] = useState<"position" | "last">("last");
  const [divLoading, setDivLoading] = useState(false);
  const [divReport, setDivReport] = useState<TraceDivergeReportWire | null>(null);

  useEffect(() => {
    if (!promptA && defaultPromptA) setPromptA(defaultPromptA);
  }, [defaultPromptA, promptA]);

  useEffect(() => {
    if (!promptB && defaultPromptB) setPromptB(defaultPromptB);
  }, [defaultPromptB, promptB]);

  const handleRunTraceDiverge = useCallback(async () => {
    const model = resA?.report.model_id || s.report?.model_id || s.model;
    const aText = promptA.trim();
    const bText = promptB.trim();
    if (!model) {
      status("Full-Dim Divergence: pick a model first.", "warn");
      return;
    }
    if (!aText || !bText) {
      status("Full-Dim Divergence: enter both Prompt A and Prompt B.", "warn");
      return;
    }
    setDivLoading(true);
    try {
      const res = (await call(
        OP.trace_diverge,
        { model, a_text: aText, b_text: bText, align: divAlign, quant: s.quant } as never,
        { scope: EXPLORE_SCOPE },
      )) as unknown as TraceDivergeReportWire;
      if (res && Array.isArray(res.rows)) {
        setDivReport(res);
        status(`Full-Dim Divergence: ${res.rows.length} site rows, KL=${res.full_vocab_kl.toFixed(3)}.`);
      }
    } catch (e) {
      status(`Full-Dim Divergence: ${errorText(e)}`, "error");
    } finally {
      setDivLoading(false);
    }
  }, [divAlign, promptA, promptB, resA?.report.model_id, s.model, s.quant, s.report?.model_id]);

  // Collapse rows to one per site at the final aligned position for the depth curve & table
  const divFinalRows = divReport
    ? (() => {
        const lastBySite = new Map<string, TraceDivergeRowWire>();
        for (const r of divReport.rows) {
          lastBySite.set(r.site, r);
        }
        return Array.from(lastBySite.values());
      })()
    : [];

  return (
    <div className="x3d-cmp-wrap">
      <section className="x3d-group">
        <Ruled name="Compare Runs (3D Overlay)" />
        <div className="x3d-pad">
          <div className="x3d-row">
            <span className="x3d-lbl mono x3d-tag-a">Run A</span>
            <select
              aria-label="Compare Run A"
              className="x3d-select mono"
              value={s.compareA === null ? (s.report ? "live" : "") : String(s.compareA)}
              onChange={(e) => pinCompare("A", parseRef(e.target.value))}
            >
              <option value="">— pick Run A —</option>
              {refOptions.map((o) => (
                <option key={o.key} value={o.key}>
                  {o.label}
                </option>
              ))}
            </select>
          </div>
          <div className="x3d-row">
            <span className="x3d-lbl mono x3d-tag-b">Run B</span>
            <select
              aria-label="Compare Run B"
              className="x3d-select mono"
              value={s.compareB === null ? "" : String(s.compareB)}
              onChange={(e) => pinCompare("B", parseRef(e.target.value))}
            >
              <option value="">— pick Run B —</option>
              {refOptions.map((o) => (
                <option key={o.key} value={o.key}>
                  {o.label}
                </option>
              ))}
            </select>
          </div>
          {!cmp ? (
            <p className="faint x3d-hint">
              Save two runs into slots, then pick Run A and Run B to overlay them and diff layers, routers and neurons.
            </p>
          ) : null}
        </div>
      </section>

      {cmp ? (
        <>
          <section className="x3d-group">
            <Ruled name="Divergence Summary" />
            <div className="x3d-pad">
              <div className="x3d-kv mono">
                <span className="muted">1st diff</span>
                <span className={cmp.firstTokenDiff !== null ? "warn" : "good"}>
                  {cmp.firstTokenDiff !== null ? `step ${cmp.firstTokenDiff + 1}` : "identical"}
                </span>
                <span className="muted">lens conv</span>
                <span>
                  L{Math.max(0, cmp.lensConvergenceA - 1)} → L{Math.max(0, cmp.lensConvergenceB - 1)}
                </span>
              </div>

              {cmp.perStep.length >= 2 ? (
                <LineChart
                  title="KL(A ‖ B) across steps"
                  height={112}
                  xLabel="step"
                  yLabel="KL"
                  series={[
                    {
                      id: "kl-ab",
                      label: "KL(A‖B)",
                      tone: "warn",
                      points: cmp.perStep.map((row) => ({
                        x: row.step + 1,
                        y: row.klAB,
                        label: `${row.pieceA.trim() || "·"} → ${row.pieceB.trim() || "·"}`,
                      })),
                    },
                  ]}
                />
              ) : null}

              {/* Per-step clickable divergence table */}
              <div className="x3d-cmp-steps">
                {cmp.perStep.map((row) => (
                  <button
                    key={row.step}
                    type="button"
                    className={`x3d-cmp-step-row mono ${row.step === s.step ? "active" : ""} ${row.diverged ? "div" : ""}`}
                    onClick={() => patchExplore({ step: row.step, playing: false })}
                  >
                    <span className="muted">#{row.step + 1}</span>
                    <span className="cut">{row.pieceA.replace(/\n/g, "↵")}</span>
                    <span className="cut">{row.pieceB.replace(/\n/g, "↵")}</span>
                    <span className={row.klAB > 0.3 ? "warn" : "muted"}>KL {row.klAB.toFixed(2)}</span>
                  </button>
                ))}
              </div>
            </div>
          </section>

          <section className="x3d-group">
            <Ruled name="Layer Norm Drift & Router" meta={`step ${s.step + 1}`} />
            <div className="x3d-pad x3d-lens-list">
              <p className="faint x3d-hint">
                Basis-independent scalar residual-norm delta across runs (3D trajectories use independent per-run PCA bases).
              </p>
              {cmp.perLayer.length >= 2 ? (
                <LineChart
                  title="Relative Residual-Norm Drift"
                  height={112}
                  xLabel="depth"
                  yLabel="|Δ‖h‖|/max"
                  series={[
                    {
                      id: "drift",
                      label: "|‖h_B‖ − ‖h_A‖| / max",
                      tone: "accent",
                      points: cmp.perLayer.map((row, idx) => ({
                        x: idx,
                        y: row.relNormDelta,
                        label: row.depth.replace("resid_post.", "L"),
                      })),
                    },
                  ]}
                />
              ) : null}
              {cmp.perLayer.map((row, i) => (
                <div key={i} className="x3d-cmp-layer-row">
                  <span className="mono muted x3d-lens-d">{row.depth.replace("resid_post.", "L")}</span>
                  <Meter
                    label={
                      <span className="mono faint">
                        {row.routerJaccard !== null ? `J=${(row.routerJaccard * 100).toFixed(0)}%` : `Δsp ${((row.sparsityB - row.sparsityA) * 100).toFixed(0)}%`}
                      </span>
                    }
                    fraction={Math.min(1, row.relNormDelta / maxLayerDrift)}
                    value={`${(row.relNormDelta * 100).toFixed(1)}%`}
                    tone={row.relNormDelta > maxLayerDrift * 0.6 ? "n64" : undefined}
                  />
                </div>
              ))}
            </div>
          </section>

          {cmp.topNeuronShifts.length > 0 ? (
            <section className="x3d-group">
              <Ruled name="Top Neuron Shifts (B − A)" meta={String(cmp.topNeuronShifts.length)} />
              <div className="x3d-pad x3d-neuron-list">
                {cmp.topNeuronShifts.slice(0, 10).map((ns) => (
                  <div key={`${ns.layer}-${ns.target}-${ns.expert ?? "d"}-${ns.index}`} className="x3d-nh-row">
                    <span className="mono cut">
                      L{ns.layer} {ns.target}
                      {ns.expert !== undefined ? `.e${ns.expert}` : ""}[{ns.index}]
                    </span>
                    <span className={`mono ${ns.delta >= 0 ? "good" : "error"}`}>
                      {ns.delta >= 0 ? `+${ns.delta.toFixed(2)}` : ns.delta.toFixed(2)}
                    </span>
                    <TextButton className="small" onPress={() => addNeuronEdit("ablate", ns.layer, ns.target, ns.index, ns.expert)}>
                      0
                    </TextButton>
                    <TextButton className="small" onPress={() => addNeuronEdit("boost", ns.layer, ns.target, ns.index, ns.expert, 2.5)}>
                      ×2.5
                    </TextButton>
                  </div>
                ))}
              </div>
            </section>
          ) : null}
        </>
      ) : null}

      <section className="x3d-group">
        <Ruled
          name="Full-Dim Divergence"
          meta={
            divReport
              ? divReport.token_paths_diverged_at !== null
                ? `diverge pos ${divReport.token_paths_diverged_at}`
                : "aligned"
              : s.quant.toUpperCase()
          }
          tail={
            <TextButton className="small" disabled={divLoading} onPress={() => void handleRunTraceDiverge()}>
              {divLoading ? "Running…" : "Run"}
            </TextButton>
          }
        />
        <div className="x3d-pad x3d-div-controls">
          <div className="x3d-div-prompt-row">
            <span className="mono x3d-tag-a">A</span>
            <input
              type="text"
              className="field mono"
              aria-label="Divergence Prompt A"
              placeholder="Prompt A"
              value={promptA}
              onChange={(e) => setPromptA(e.target.value)}
            />
          </div>
          <div className="x3d-div-prompt-row">
            <span className="mono x3d-tag-b">B</span>
            <input
              type="text"
              className="field mono"
              aria-label="Divergence Prompt B"
              placeholder="Prompt B"
              value={promptB}
              onChange={(e) => setPromptB(e.target.value)}
            />
          </div>
          <div className="x3d-row">
            <TextButton
              className="small"
              pressed={divAlign === "last"}
              onPress={() => setDivAlign("last")}
            >
              last pos
            </TextButton>
            <TextButton
              className="small"
              pressed={divAlign === "position"}
              onPress={() => setDivAlign("position")}
            >
              per position
            </TextButton>
          </div>

          {divReport ? (
            <>
              <div className="x3d-kv mono">
                <span className="muted">KL(A‖B)</span>
                <span className={divReport.full_vocab_kl > 0.3 ? "warn" : ""}>
                  {divReport.full_vocab_kl.toFixed(4)}
                </span>
                <span className="muted">ref pairs</span>
                <span>{divReport.n_reference_pairs}</span>
              </div>

              {divFinalRows.length >= 2 ? (
                <LineChart
                  title="Full-Width rel_l2 & Angular D (1−cos)"
                  height={118}
                  xLabel="depth"
                  yLabel="distance"
                  series={[
                    {
                      id: "rel-l2",
                      label: "rel_l2",
                      tone: "accent",
                      points: divFinalRows.map((r, i) => ({
                        x: i,
                        y: r.rel_l2,
                        label: r.site.replace("resid_post.", "L"),
                      })),
                    },
                    {
                      id: "ang-d",
                      label: "D (1−cos)",
                      tone: "warn",
                      points: divFinalRows.map((r, i) => ({
                        x: i,
                        y: r.d,
                        label: r.site.replace("resid_post.", "L"),
                      })),
                    },
                  ]}
                  onPointClick={(pt) => patchExplore({ depthIndex: Math.round(pt.x) })}
                />
              ) : null}

              <div className="x3d-div-table mono">
                <div className="x3d-div-head">
                  <span>site</span>
                  <span>‖Δ‖₂</span>
                  <span>rel</span>
                  <span>D</span>
                  <span>X</span>
                </div>
                {divFinalRows.map((row, idx) => (
                  <button
                    key={`${row.site}-${row.position_a}-${row.position_b}`}
                    type="button"
                    className={`x3d-div-row ${row.different_context ? "diff-ctx" : ""}`}
                    onClick={() => patchExplore({ depthIndex: idx })}
                  >
                    <span className="cut">{row.site.replace("resid_post.", "L")}</span>
                    <span>{row.l2.toFixed(2)}</span>
                    <span>{(row.rel_l2 * 100).toFixed(1)}%</span>
                    <span>{row.d.toFixed(3)}</span>
                    <span>{row.x !== null && Number.isFinite(row.x) ? row.x.toFixed(3) : "—"}</span>
                  </button>
                ))}
              </div>
            </>
          ) : null}
        </div>
      </section>
    </div>
  );
}
