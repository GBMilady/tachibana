// Left Studio Dock of the 3D Observatory:
// - Model, Precision (FP32 / N64-QAT), Prompt + Presets, Sampling & Compare Base
// - Neuron Intervention Rack (Ablate / Boost / Clamp + MoE Force/Ban Experts)
// - Steering Vector Dosing Lab (Contrastive `steer_fit`, PC1/2/3 direction doses, scale slider, Dose Sweep)
// - Recipe JSON import/export

import { useEffect, useState } from "react";
import { CodeEditor } from "../components/ui/CodeEditor";
import { LineChart } from "../components/ui/MetricChart";
import { Ruled } from "../controls/Ruled";
import { TextButton } from "../controls/TextButton";
import { Title } from "../controls/Title";
import { modelNativeQuant, models, modelSupportsFp32 } from "../store/models";
import { presets } from "../store/runs";
import { status, useStore } from "../store/store";
import {
  addNeuronEdit,
  addNeuronEdits,
  addPcaDose,
  clearInterventions,
  discoverSelectiveNeurons,
  explore,
  exportRecipeJson,
  fitContrastDose,
  importRecipeJson,
  parseUnitIndices,
  patchExplore,
  removeDose,
  removeIntervention,
  runDoseSweep,
  runFlow,
  stopFlow,
  toggleExpertIntervention,
  updateDose,
  updateIntervention,
} from "./store";

export function SurgeryDock() {
  const s = useStore(explore);
  const modList = useStore(models);
  const presetList = useStore(presets);

  // Manual neuron add state
  const [addKind, setAddKind] = useState<"ablate" | "boost" | "clamp">("ablate");
  const [addLayer, setAddLayer] = useState(0);
  const [addTarget, setAddTarget] = useState<"ffn" | "anchor" | "shared">("ffn");
  const [addExpert, setAddExpert] = useState(0);
  const [addUnit, setAddUnit] = useState("0");
  const [addParam, setAddParam] = useState(2.5);

  // Contrastive steering vector fitter state
  const [doseSite, setDoseSite] = useState("resid_post.4");
  const [doseLabel, setDoseLabel] = useState("Signal vs Quiet");
  const [posText, setPosText] = useState("The network carries every signal with high precision.");
  const [negText, setNegText] = useState("The room remained completely silent.");
  const [showFitForm, setShowFitForm] = useState(false);

  // Selective neuron discovery (`neuron_find`) state
  const [showFindForm, setShowFindForm] = useState(false);
  const [findPos, setFindPos] = useState("Explain how residual streams work step by step.");
  const [findNeg, setFindNeg] = useState("Once upon a time in a quiet forest.");

  // Recipe JSON box
  const [recipeOpen, setRecipeOpen] = useState(false);
  const [recipeText, setRecipeText] = useState("");

  const runnableModels = modList.list.filter((m) => m.support.status !== "unsupported");
  const activeModel = runnableModels.find((m) => m.id === s.model) ?? runnableModels[0];
  const fp32Allowed = modelSupportsFp32(activeModel);
  const precisionScheme = activeModel?.precision?.quant_scheme ?? (fp32Allowed ? "FP32" : "N64-QAT");
  const precisionNote = activeModel?.precision?.note ?? undefined;
  const isMoe = s.report?.arch.is_moe ?? activeModel?.is_moe ?? false;
  const nLayers = s.report?.arch.n_layers ?? 10;
  const nExperts = s.report?.arch.n_experts ?? activeModel?.n_experts ?? 10;

  // Enforce valid precision when switching to a QAT-only checkpoint
  useEffect(() => {
    if (activeModel && s.quant === "fp32" && !fp32Allowed) {
      patchExplore({ quant: "n64" });
    }
  }, [activeModel, s.quant, fp32Allowed]);

  const sites = [
    "embed",
    ...Array.from({ length: nLayers }, (_, i) => `resid_post.${i}`),
    ...Array.from({ length: nLayers }, (_, i) => `attn_out.${i}`),
    ...Array.from({ length: nLayers }, (_, i) => `ffn_out.${i}`),
  ];

  // Auto-sync layer, expert, target, and dose site whenever the active model geometry changes
  useEffect(() => {
    if (addLayer >= nLayers) setAddLayer(Math.max(0, nLayers - 1));
    if (addExpert >= nExperts) setAddExpert(0);
    if (isMoe && addTarget === "anchor") setAddTarget("ffn");
    if (!isMoe && addTarget === "shared") setAddTarget("ffn");
    const validSite =
      doseSite === "embed" ||
      (/^(resid_post|attn_out|ffn_out)\.(\d+)$/.test(doseSite) && Number(doseSite.split(".")[1]) < nLayers);
    if (!validSite) {
      setDoseSite(`resid_post.${Math.floor(nLayers / 2)}`);
    }
  }, [nLayers, nExperts, isMoe, addLayer, addExpert, addTarget, doseSite]);

  const onAddUnit = () => {
    const indices = parseUnitIndices(addUnit);
    if (!indices.length) {
      status("Enter unit index or range (e.g. 12 or 12, 45, 60..64).", "warn");
      return;
    }
    addNeuronEdits(
      addKind,
      Math.max(0, Math.min(nLayers - 1, addLayer)),
      addTarget,
      indices,
      isMoe && addTarget === "ffn" ? addExpert : undefined,
      addKind === "ablate" ? undefined : addParam,
    );
  };

  return (
    <aside className="col x3d-dock" aria-label="Observatory controls and surgery rack">
      <Title
        name="Observatory"
        meta={s.running ? "live" : `${s.interventions.filter((i) => i.enabled).length + s.doses.filter((d) => d.enabled).length} edits${s.editsDirty && s.report ? " · unapplied" : ""}`}
        actions={
          <button
            type="button"
            className="primary x3d-run-btn"
            onClick={() => (s.running ? stopFlow() : void runFlow())}
          >
            <span className="glyph">{s.running ? "■" : "▸"}</span>
            {s.running ? "Stop" : s.editsDirty && s.report ? "Re-trace" : "Run Trace"}
          </button>
        }
      />

      <div className="scroll x3d-dock-scroll">
        {/* 1. Model, Precision & Prompt */}
        <section className="x3d-group">
          <Ruled name="Target & Prompt" />
          <div className="x3d-pad">
            <div className="x3d-row">
              <label className="x3d-lbl muted" htmlFor="x3d-model">model</label>
              <select
                id="x3d-model"
                className="x3d-select mono"
                value={s.model || activeModel?.id || ""}
                onChange={(e) => {
                  const nextModel = runnableModels.find((m) => m.id === e.target.value);
                  patchExplore({
                    model: e.target.value,
                    topK: null,
                    ...(nextModel ? { quant: modelNativeQuant(nextModel) } : {}),
                  });
                }}
              >
                {runnableModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.id} ({m.arch}{m.precision ? ` · ${m.precision.quant_scheme}` : ""})
                  </option>
                ))}
              </select>
            </div>

            <div className="x3d-row x3d-row-wrap">
              <span className="x3d-lbl muted">quant</span>
              <TextButton
                className="small"
                pressed={s.quant === "fp32"}
                disabled={!fp32Allowed}
                tip={fp32Allowed ? "Run in native full-precision FP32" : (precisionNote ?? "Quantized QAT checkpoint — native inference runs in N64-QAT only.")}
                onPress={() => patchExplore({ quant: "fp32" })}
              >
                FP32
              </TextButton>
              <TextButton className="small" pressed={s.quant === "n64"} onPress={() => patchExplore({ quant: "n64" })}>
                {fp32Allowed ? "N64-QAT" : precisionScheme}
              </TextButton>
              <TextButton className="small" pressed={s.compareBase} onPress={() => patchExplore({ compareBase: !s.compareBase })}>
                Compare Base
              </TextButton>
              <TextButton className="small" pressed={s.autoRerunOnDose} onPress={() => patchExplore({ autoRerunOnDose: !s.autoRerunOnDose })}>
                Auto-run
              </TextButton>
            </div>
            {!fp32Allowed ? (
              <p className="faint x3d-hint">
                QAT-only checkpoint ({precisionScheme}): runs natively in N64-QAT. Pair with an FP32 model in Slots/Compare A/B for quant diffs.
              </p>
            ) : null}

            <div className="x3d-row x3d-nums">
              <label className="x3d-num-field">
                <span className="muted">gen</span>
                <input
                  type="number"
                  min={0}
                  max={64}
                  value={s.maxTokens}
                  className="x3d-num-input mono"
                  onChange={(e) => patchExplore({ maxTokens: Math.max(0, Math.min(64, Number(e.target.value) || 0)) })}
                />
              </label>
              <label className="x3d-num-field">
                <span className="muted">temp</span>
                <input
                  type="number"
                  min={0}
                  max={2}
                  step={0.1}
                  value={s.temperature}
                  className="x3d-num-input mono"
                  onChange={(e) => patchExplore({ temperature: Math.max(0, Math.min(2, Number(e.target.value) || 0)) })}
                />
              </label>
              <label className="x3d-num-field">
                <span className="muted">seed</span>
                <input
                  type="number"
                  min={0}
                  value={s.seed}
                  className="x3d-num-input mono"
                  onChange={(e) => patchExplore({ seed: Math.max(0, Number(e.target.value) || 0) })}
                />
              </label>
            </div>

            <textarea
              className="field x3d-prompt"
              rows={3}
              spellCheck={false}
              aria-label="Trace prompt"
              value={s.prompt}
              onChange={(e) => patchExplore({ prompt: e.target.value })}
            />
            {presetList.length > 0 ? (
              <div className="x3d-preset-row">
                <span className="muted">presets</span>
                {presetList.slice(0, 4).map((pr, i) => (
                  <TextButton key={i} className="small" onPress={() => patchExplore({ prompt: pr.text })}>
                    {pr.id.slice(0, 14)}
                  </TextButton>
                ))}
              </div>
            ) : null}
          </div>
        </section>

        {/* 2. Neuron Surgery Rack (Ablate / Boost / Clamp + MoE Router Overrides) */}
        <section className="x3d-group">
          <Ruled
            name="Neuron Surgery"
            meta={String(s.interventions.length)}
            tail={
              <span className="x3d-tail-btns">
                <TextButton className="small" pressed={showFindForm} onPress={() => setShowFindForm(!showFindForm)}>
                  {showFindForm ? "hide find" : "find"}
                </TextButton>
                {s.interventions.length + s.doses.length > 0 ? (
                  <TextButton className="small" onPress={clearInterventions}>
                    clear
                  </TextButton>
                ) : null}
              </span>
            }
          />
          <div className="x3d-pad">
            {showFindForm ? (
              <div className="x3d-fit-box">
                <label className="x3d-fit-lbl muted">target text (in-group)</label>
                <textarea className="field" rows={2} value={findPos} onChange={(e) => setFindPos(e.target.value)} />
                <label className="x3d-fit-lbl muted">contrast text (out-group, optional)</label>
                <textarea className="field" rows={2} value={findNeg} onChange={(e) => setFindNeg(e.target.value)} />
                <div className="x3d-row">
                  <TextButton
                    className="small"
                    disabled={s.discovering}
                    onPress={() => void discoverSelectiveNeurons(findPos, findNeg)}
                  >
                    {s.discovering ? "Scanning..." : "Scan all layers"}
                  </TextButton>
                  <TextButton
                    className="small"
                    disabled={s.discovering}
                    onPress={() => void discoverSelectiveNeurons(findPos, findNeg, addLayer)}
                  >
                    Scan L{addLayer}
                  </TextButton>
                </div>
                {s.discoveredNeurons.length > 0 ? (
                  <div className="x3d-neuron-list">
                    {s.discoveredNeurons.slice(0, 8).map((u) => (
                      <div key={`${u.layer}-${u.target}-${u.expert ?? "d"}-${u.index}`} className="x3d-nh-row">
                        <span className="mono cut">
                          L{u.layer} {u.target}
                          {u.expert !== undefined ? `.e${u.expert}` : ""}[{u.index}]
                        </span>
                        <span className="mono muted">
                          {u.selectivity !== undefined ? `s=${u.selectivity.toFixed(1)}` : u.max.toFixed(1)}
                        </span>
                        <TextButton className="small" onPress={() => addNeuronEdit("ablate", u.layer, u.target, u.index, u.expert)}>
                          0
                        </TextButton>
                        <TextButton className="small" onPress={() => addNeuronEdit("boost", u.layer, u.target, u.index, u.expert, 2.5)}>
                          ×2.5
                        </TextButton>
                      </div>
                    ))}
                  </div>
                ) : null}
              </div>
            ) : null}
            <div className="x3d-add-grid">
              <select
                aria-label="Intervention kind"
                className="x3d-select small mono"
                value={addKind}
                onChange={(e) => setAddKind(e.target.value as "ablate" | "boost" | "clamp")}
              >
                <option value="ablate">ablate</option>
                <option value="boost">boost ×</option>
                <option value="clamp">clamp =</option>
              </select>
              <label className="x3d-mini">
                <span className="muted">L</span>
                <input
                  type="number"
                  min={0}
                  max={Math.max(0, nLayers - 1)}
                  value={addLayer}
                  className="x3d-num-input compact mono"
                  onChange={(e) => setAddLayer(Math.max(0, Math.min(nLayers - 1, Number(e.target.value) || 0)))}
                />
              </label>
              <select
                aria-label="Hidden target"
                className="x3d-select small mono"
                value={addTarget}
                onChange={(e) => setAddTarget(e.target.value as "ffn" | "anchor" | "shared")}
              >
                <option value="ffn">ffn</option>
                {isMoe ? <option value="shared">shared</option> : <option value="anchor">anchor</option>}
              </select>
              {isMoe && addTarget === "ffn" ? (
                <label className="x3d-mini">
                  <span className="muted">e</span>
                  <input
                    type="number"
                    min={0}
                    max={Math.max(0, nExperts - 1)}
                    value={addExpert}
                    className="x3d-num-input compact mono"
                    onChange={(e) => setAddExpert(Math.max(0, Math.min(nExperts - 1, Number(e.target.value) || 0)))}
                  />
                </label>
              ) : null}
            </div>
            <div className="x3d-add-row">
              <label className="x3d-mini grow">
                <span className="muted">unit</span>
                <input
                  type="text"
                  placeholder="0 or 12, 45, 60..64"
                  value={addUnit}
                  className="x3d-num-input x3d-unit-input mono"
                  onChange={(e) => setAddUnit(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") onAddUnit();
                  }}
                />
              </label>
              {addKind !== "ablate" ? (
                <label className="x3d-mini">
                  <span className="muted">{addKind === "boost" ? "×" : "="}</span>
                  <input
                    type="number"
                    step={0.25}
                    value={addParam}
                    className="x3d-num-input compact mono"
                    onChange={(e) => setAddParam(Number(e.target.value) || 0)}
                  />
                </label>
              ) : null}
              <TextButton className="small" onPress={onAddUnit}>
                + Add
              </TextButton>
            </div>

            {/* Quick MoE Router Force/Ban matrix for active layer */}
            {isMoe ? (
              <div className="x3d-moe-rack">
                <div className="x3d-row">
                  <span className="muted">MoE L{addLayer} experts</span>
                  <span className="faint">click=force · shift=ban</span>
                </div>
                <div className="x3d-expert-pills">
                  {Array.from({ length: nExperts }, (_, e) => {
                    const forced = s.interventions.some((iv) => iv.enabled && iv.kind === "force_experts" && iv.layer === addLayer && iv.experts.includes(e));
                    const banned = s.interventions.some((iv) => iv.enabled && iv.kind === "ban_experts" && iv.layer === addLayer && iv.experts.includes(e));
                    return (
                      <button
                        key={e}
                        type="button"
                        className={`x3d-epill mono ${forced ? "forced" : banned ? "banned" : ""}`}
                        onClick={(ev) => toggleExpertIntervention(ev.shiftKey ? "ban_experts" : "force_experts", addLayer, e)}
                      >
                        E{e}
                      </button>
                    );
                  })}
                </div>
              </div>
            ) : null}

            {/* Active Interventions List */}
            {s.interventions.length === 0 ? (
              <p className="faint x3d-hint">Click a neuron or expert in 3D to stage an edit.</p>
            ) : (
              <ul className="x3d-edit-list">
                {s.interventions.map((iv) => (
                  <li key={iv.id} className={`x3d-edit-item ${iv.enabled ? "" : "off"}`}>
                    <div className="x3d-edit-head">
                      <TextButton className="small" pressed={iv.enabled} onPress={() => updateIntervention(iv.id, { enabled: !iv.enabled })}>
                        {iv.enabled ? "●" : "○"}
                      </TextButton>
                      <span className={`badge ${iv.kind === "ablate" || iv.kind === "ban_experts" ? "error" : iv.kind === "boost" || iv.kind === "force_experts" ? "warn" : "fp32"}`}>
                        {iv.kind}
                      </span>
                      <span className="mono cut">
                        L{iv.layer}
                        {"target" in iv ? ` ${iv.target}${iv.expert !== undefined ? `.e${iv.expert}` : ""}[${iv.indices.join(",")}]` : ` [${iv.experts.map((x) => `E${x}`).join(",")}]`}
                      </span>
                      <span className="spacer" />
                      <TextButton className="small" onPress={() => removeIntervention(iv.id)}>
                        ×
                      </TextButton>
                    </div>
                    {iv.kind === "boost" ? (
                      <label className="x3d-slider-row">
                        <span className="muted">factor</span>
                        <input
                          type="range"
                          min={0}
                          max={6}
                          step={0.1}
                          value={iv.factor}
                          onChange={(e) => updateIntervention(iv.id, { factor: Number(e.target.value) })}
                        />
                        <span className="mono">{iv.factor.toFixed(1)}×</span>
                      </label>
                    ) : null}
                    {iv.kind === "clamp" ? (
                      <label className="x3d-slider-row">
                        <span className="muted">value</span>
                        <input
                          type="range"
                          min={-4}
                          max={12}
                          step={0.25}
                          value={iv.value}
                          onChange={(e) => updateIntervention(iv.id, { value: Number(e.target.value) })}
                        />
                        <span className="mono">{iv.value.toFixed(2)}</span>
                      </label>
                    ) : null}
                  </li>
                ))}
              </ul>
            )}
          </div>
        </section>

        {/* 3. Steering Vector Dosing Lab */}
        <section className="x3d-group">
          <Ruled
            name="Steering & Dosing"
            meta={String(s.doses.length)}
            tail={
              <TextButton className="small" pressed={showFitForm} onPress={() => setShowFitForm(!showFitForm)}>
                {showFitForm ? "hide fit" : "+ fit vector"}
              </TextButton>
            }
          />
          <div className="x3d-pad">
            {/* Quick Principal Component Doses */}
            <div className="x3d-quick-pc">
              <select
                aria-label="Dose site"
                className="x3d-select small mono"
                value={doseSite}
                onChange={(e) => setDoseSite(e.target.value)}
              >
                {sites.map((st) => (
                  <option key={st} value={st}>
                    {st}
                  </option>
                ))}
              </select>
              {([0, 1, 2] as const).map((pc) => (
                <TextButton key={pc} className="small mono" disabled={!s.report} onPress={() => addPcaDose(pc, doseSite)}>
                  +PC{pc + 1}
                </TextButton>
              ))}
            </div>

            {showFitForm ? (
              <div className="x3d-fit-box">
                <input
                  type="text"
                  className="field ui"
                  placeholder="Direction label"
                  value={doseLabel}
                  onChange={(e) => setDoseLabel(e.target.value)}
                />
                <label className="x3d-fit-lbl muted">positive contrast (+)</label>
                <textarea className="field" rows={2} value={posText} onChange={(e) => setPosText(e.target.value)} />
                <label className="x3d-fit-lbl muted">negative contrast (−)</label>
                <textarea className="field" rows={2} value={negText} onChange={(e) => setNegText(e.target.value)} />
                <TextButton
                  className="small"
                  disabled={s.fittingDose}
                  onPress={() => void fitContrastDose(doseSite, posText, negText, doseLabel)}
                >
                  {s.fittingDose ? "Fitting..." : `Fit vector @ ${doseSite}`}
                </TextButton>
              </div>
            ) : null}

            {/* Active Doses with continuous dose sliders & sweep */}
            {s.doses.length > 0 ? (
              <ul className="x3d-edit-list">
                {s.doses.map((d) => (
                  <li key={d.id} className={`x3d-edit-item ${d.enabled ? "" : "off"}`}>
                    <div className="x3d-edit-head">
                      <TextButton className="small" pressed={d.enabled} onPress={() => updateDose(d.id, { enabled: !d.enabled })}>
                        {d.enabled ? "●" : "○"}
                      </TextButton>
                      <span className="badge moe">dose</span>
                      <span className="mono cut">{d.label}</span>
                      <span className="faint mono">@{d.site}</span>
                      <span className="spacer" />
                      <TextButton className="small" disabled={s.sweeping} onPress={() => void runDoseSweep(d.id)}>
                        sweep
                      </TextButton>
                      <TextButton className="small" onPress={() => removeDose(d.id)}>
                        ×
                      </TextButton>
                    </div>
                    <label className="x3d-slider-row">
                      <span className="muted">scale</span>
                      <input
                        type="range"
                        min={-Math.max(6, Math.ceil(Math.abs(d.scale) * 1.5))}
                        max={Math.max(6, Math.ceil(Math.abs(d.scale) * 1.5))}
                        step={0.1}
                        value={d.scale}
                        onChange={(e) => updateDose(d.id, { scale: Number(e.target.value) })}
                      />
                      <span className="mono">{d.scale >= 0 ? `+${d.scale.toFixed(1)}` : d.scale.toFixed(1)}</span>
                    </label>
                    <div className="x3d-dose-foot">
                      <span className="faint mono">‖v‖ {d.norm.toFixed(2)}</span>
                      <TextButton
                        className="small"
                        pressed={d.include_prompt}
                        onPress={() => updateDose(d.id, { include_prompt: !d.include_prompt })}
                      >
                        {d.include_prompt ? "prompt+gen" : "gen only"}
                      </TextButton>
                    </div>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="faint x3d-hint">Fit a contrastive vector, or add a PC direction.</p>
            )}

            {/* Dose Sweep Telemetry Chart + Table */}
            {s.doseSweep.length > 0 ? (
              <div className="x3d-sweep">
                <LineChart
                  title="Dose Sweep (Scale → KL)"
                  height={118}
                  xLabel="scale"
                  yLabel="KL"
                  series={[
                    {
                      id: "kl",
                      label: "KL(steered‖base)",
                      tone: "warn",
                      points: s.doseSweep.map((row) => ({
                        x: row.scale,
                        y: row.kl,
                        label: row.top1 || row.sample,
                      })),
                    },
                  ]}
                />
                {s.doseSweep.map((row, idx) => (
                  <div key={idx} className="x3d-sweep-row mono">
                    <span>{row.scale >= 0 ? `+${row.scale.toFixed(2)}` : row.scale.toFixed(2)}</span>
                    <span className={row.kl > 0.5 ? "warn" : "good"}>KL {row.kl.toFixed(3)}</span>
                    <span className="cut muted">{row.sample || row.top1}</span>
                  </div>
                ))}
              </div>
            ) : null}
          </div>
        </section>

        {/* 4. Recipe Import / Export */}
        <section className="x3d-group">
          <Ruled
            name="Recipe JSON"
            tail={
              <TextButton
                className="small"
                pressed={recipeOpen}
                onPress={() => {
                  if (!recipeOpen) setRecipeText(exportRecipeJson());
                  setRecipeOpen(!recipeOpen);
                }}
              >
                {recipeOpen ? "close" : "open"}
              </TextButton>
            }
          />
          {recipeOpen ? (
            <div className="x3d-pad">
              <CodeEditor
                language="json"
                ariaLabel="Recipe JSON"
                minRows={6}
                value={recipeText}
                onChange={(next) => setRecipeText(next)}
              />
              <div className="x3d-row">
                <TextButton className="small" onPress={() => setRecipeText(exportRecipeJson())}>
                  refresh
                </TextButton>
                <TextButton
                  className="small"
                  onPress={() => {
                    if (importRecipeJson(recipeText)) setRecipeOpen(false);
                  }}
                >
                  load recipe
                </TextButton>
                <TextButton
                  className="small"
                  onPress={() => {
                    void navigator.clipboard?.writeText(recipeText);
                    status("Recipe JSON copied.");
                  }}
                >
                  copy
                </TextButton>
              </div>
            </div>
          ) : null}
        </section>
      </div>
    </aside>
  );
}
