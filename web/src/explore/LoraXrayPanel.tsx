// Observatory Adapter Spectral Forensics Panel (`OP.xray_lora`):
// Exact matrix-free QR-SVD singular spectra, N64 SCRATCH_MAX (262 KiB) cartridge budgets,
// pairwise bank overlap collision matrix, and FP32-vs-packed quantization damage.

import { useCallback, useMemo, useState } from "react";
import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { LineChart } from "../components/ui/MetricChart";
import { Meter } from "../controls/Meter";
import { Ruled } from "../controls/Ruled";
import { TextButton } from "../controls/TextButton";
import { OP } from "../gen/ids";
import { status } from "../store/store";
import { EXPLORE_SCOPE } from "./store";
import "./xray.css";

export interface FactoredSpectrumWire {
  rank: number;
  frob: number;
  sigma: number[];
  stable_rank: number;
  shannon_rank: number;
  top1_share: number;
  rank_at_energy: number;
  energy_target: number;
}

export interface XrayLoraPairWire {
  layer: number;
  target: string;
  in_dim: number;
  out_dim: number;
  gain: number;
  gain_rule: string;
  spectrum: FactoredSpectrumWire;
}

export interface XrayLoraBudgetWire {
  weight_fmt: string;
  current_rank: number;
  current_payload_bytes: number;
  fits_n64_scratch: boolean;
  scratch_max_bytes: number;
  max_rank_at_energy: number;
  projected_bytes_at_energy_fp32: number;
  projected_bytes_at_energy_int8: number;
  projected_bytes_at_energy_q4_0: number;
}

export interface XrayLoraAdapterWire {
  name: string;
  format: string;
  weight_fmt?: string | null;
  pair_count: number;
  total_frob: number;
  mean_stable_rank: number;
  mean_shannon_rank: number;
  mean_top1_share: number;
  max_rank_at_energy: number;
  cartridge_budget?: XrayLoraBudgetWire | null;
  pairs: XrayLoraPairWire[];
}

export interface XrayLoraQuantDamageWire {
  adapter: string;
  compared_pairs: number;
  aggregate_rel_frob_error: number | null;
  max_pair_rel_frob_error: number | null;
  mean_cosine_to_ref: number | null;
}

export interface XrayLoraReportWire {
  energy_target: number;
  adapter_names: string[];
  adapters: XrayLoraAdapterWire[];
  overlap: (number | null)[][];
  quant_damage: XrayLoraQuantDamageWire[];
  warnings: string[];
}

interface LoadedAdaptersWire {
  adapters?: { path?: string; name?: string }[];
}

function formatKiB(bytes: number): string {
  return `${(bytes / 1024).toFixed(1)} KiB`;
}

function overlapClass(val: number | null, same: boolean): string {
  if (same || val === null || !Number.isFinite(val)) return "xray-ov-0";
  const a = Math.abs(val);
  if (a >= 0.75) return "xray-ov-4";
  if (a >= 0.45) return "xray-ov-3";
  if (a >= 0.2) return "xray-ov-2";
  if (a >= 0.05) return "xray-ov-1";
  return "xray-ov-0";
}

export function LoraXrayPanel({ modelId }: { modelId?: string }) {
  const [pathsText, setPathsText] = useState("");
  const [refPath, setRefPath] = useState("");
  const [loading, setLoading] = useState(false);
  const [pulling, setPulling] = useState(false);
  const [report, setReport] = useState<XrayLoraReportWire | null>(null);
  const [selectedAdapterIdx, setSelectedAdapterIdx] = useState(0);
  const [selectedPairIdx, setSelectedPairIdx] = useState(0);

  const handlePullLoaded = useCallback(async () => {
    setPulling(true);
    try {
      const res = (await call(
        OP.adapters,
        (modelId ? { model: modelId } : {}) as never,
        { scope: EXPLORE_SCOPE },
      )) as unknown as LoadedAdaptersWire;
      const paths = (res?.adapters ?? [])
        .map((a) => a.path?.trim() ?? "")
        .filter((p) => p.length > 0);
      if (paths.length === 0) {
        status("LoRA X-Ray: no loaded adapters in memory.", "warn");
      } else {
        setPathsText(paths.join(", "));
        if (!refPath && paths.length > 1) {
          const fp32 = paths.find((p) => p.toLowerCase().includes("fp32"));
          if (fp32) setRefPath(fp32);
        }
        status(`LoRA X-Ray: pulled ${paths.length} loaded adapter${paths.length === 1 ? "" : "s"}.`);
      }
    } catch (e) {
      status(`LoRA X-Ray: ${errorText(e)}`, "error");
    } finally {
      setPulling(false);
    }
  }, [modelId, refPath]);

  const handleRun = useCallback(async () => {
    const adapters = pathsText
      .split(/[\n,]+/)
      .map((s) => s.trim())
      .filter((s) => s.length > 0);
    if (adapters.length === 0) {
      status("LoRA X-Ray: enter at least one LNLR or PEFT adapter path.", "warn");
      return;
    }
    setLoading(true);
    try {
      const args: Record<string, unknown> = { adapters, energy: 0.99 };
      const refTrim = refPath.trim();
      if (refTrim) args.reference = refTrim;
      const res = (await call(
        OP.xray_lora,
        args as never,
        { scope: EXPLORE_SCOPE },
      )) as unknown as XrayLoraReportWire;
      if (res && Array.isArray(res.adapters)) {
        setReport(res);
        setSelectedAdapterIdx(0);
        setSelectedPairIdx(0);
        status(`LoRA X-Ray: inspected ${res.adapters.length} adapter${res.adapters.length === 1 ? "" : "s"}.`);
      }
    } catch (e) {
      status(`LoRA X-Ray: ${errorText(e)}`, "error");
    } finally {
      setLoading(false);
    }
  }, [pathsText, refPath]);

  const activeAdapter = report?.adapters[selectedAdapterIdx] ?? report?.adapters[0] ?? null;
  const activePair = activeAdapter?.pairs[selectedPairIdx] ?? activeAdapter?.pairs[0] ?? null;

  const screePoints = useMemo(() => {
    if (!activePair) return [];
    return activePair.spectrum.sigma.map((sv, idx) => ({
      x: idx + 1,
      y: sv,
      label: `σ${idx + 1}`,
    }));
  }, [activePair]);

  const cumEnergyPoints = useMemo(() => {
    if (!activePair) return [];
    const totalE = activePair.spectrum.sigma.reduce((acc, s) => acc + s * s, 0);
    if (totalE <= 0) return [];
    let running = 0;
    return activePair.spectrum.sigma.map((sv, idx) => {
      running += sv * sv;
      return {
        x: idx + 1,
        y: running / totalE,
        label: `k=${idx + 1}`,
      };
    });
  }, [activePair]);

  return (
    <div className="xray-panel">
      <div className="xray-toolbar">
        <input
          type="text"
          className="field mono xray-path-input"
          aria-label="Adapter paths"
          placeholder="adapter path(s): .lnlr, PEFT dir, or .safetensors (comma-separated)"
          value={pathsText}
          onChange={(e) => setPathsText(e.target.value)}
        />
        <input
          type="text"
          className="field mono xray-ref-input"
          aria-label="FP32 reference adapter path"
          placeholder="reference (optional, quant damage)"
          value={refPath}
          onChange={(e) => setRefPath(e.target.value)}
        />
        <TextButton className="small" disabled={pulling} onPress={() => void handlePullLoaded()}>
          {pulling ? "Loading…" : "From Loaded"}
        </TextButton>
        <TextButton className="small" disabled={loading} onPress={() => void handleRun()}>
          {loading ? "Scanning…" : "Run X-Ray"}
        </TextButton>
      </div>

      {!report ? (
        <div className="xray-empty mono">
          No spectral scan yet — pull loaded adapters or enter LNLR / PEFT paths and run.
        </div>
      ) : (
        <>
          {report.warnings.length > 0 ? (
            <div className="xray-warn-list mono" role="status">
              {report.warnings.map((w, i) => (
                <div key={i}>{w}</div>
              ))}
            </div>
          ) : null}

          <div className="xray-grid">
            {/* 1. Adapters & N64 SCRATCH_MAX Cartridge Budgets */}
            <section className="xray-card">
              <Ruled
                name="Spectral Summary & N64 Budget"
                meta={`${report.adapters.length} adapter${report.adapters.length === 1 ? "" : "s"}`}
              />
              <div className="xray-card-body">
                {report.adapters.map((ad, idx) => {
                  const budget = ad.cartridge_budget ?? null;
                  const frac = budget
                    ? Math.min(1, budget.current_payload_bytes / Math.max(1, budget.scratch_max_bytes))
                    : 0;
                  return (
                    <div key={`${ad.name}-${idx}`} className="xray-adapter-block">
                      <div className="xray-adapter-head mono">
                        <TextButton
                          className="small"
                          pressed={selectedAdapterIdx === idx}
                          onPress={() => {
                            setSelectedAdapterIdx(idx);
                            setSelectedPairIdx(0);
                          }}
                        >
                          {ad.name}
                        </TextButton>
                        <span className="xray-fmt-tag">{ad.format}</span>
                        {ad.weight_fmt ? <span className="xray-fmt-tag">{ad.weight_fmt}</span> : null}
                        <span className="spacer" />
                        <span className="muted">{ad.pair_count} pairs</span>
                      </div>

                      <div className="xray-kpi-row mono">
                        <div className="xray-kpi">
                          <span className="muted">‖ΔW‖F</span>
                          <span>{ad.total_frob.toFixed(3)}</span>
                        </div>
                        <div className="xray-kpi">
                          <span className="muted">r_stab</span>
                          <span>{ad.mean_stable_rank.toFixed(2)}</span>
                        </div>
                        <div className="xray-kpi">
                          <span className="muted">r_shan</span>
                          <span>{ad.mean_shannon_rank.toFixed(2)}</span>
                        </div>
                        <div className="xray-kpi">
                          <span className="muted">top1</span>
                          <span>{(ad.mean_top1_share * 100).toFixed(1)}%</span>
                        </div>
                      </div>

                      {budget ? (
                        <>
                          <Meter
                            label={
                              <span className="mono">
                                SCRATCH_MAX ({budget.fits_n64_scratch ? "FIT" : "OVER"})
                              </span>
                            }
                            fraction={frac}
                            value={`${formatKiB(budget.current_payload_bytes)} / ${formatKiB(budget.scratch_max_bytes)}`}
                            tone={budget.fits_n64_scratch ? undefined : "n64"}
                          />
                          <div className="xray-budget-row mono muted">
                            <span>r@{Math.round(report.energy_target * 100)}%={budget.max_rank_at_energy}</span>
                            <span>FP32 {formatKiB(budget.projected_bytes_at_energy_fp32)}</span>
                            <span>INT8 {formatKiB(budget.projected_bytes_at_energy_int8)}</span>
                            <span>Q4 {formatKiB(budget.projected_bytes_at_energy_q4_0)}</span>
                          </div>
                        </>
                      ) : null}
                    </div>
                  );
                })}
              </div>
            </section>

            {/* 2. Singular Value Scree & Per-Layer Pairs */}
            {activeAdapter ? (
              <section className="xray-card">
                <Ruled
                  name="Singular Spectrum"
                  meta={activePair ? `L${activePair.layer}.${activePair.target}` : activeAdapter.name}
                />
                <div className="xray-card-body">
                  {screePoints.length >= 2 ? (
                    <LineChart
                      title={
                        activePair
                          ? `${activeAdapter.name} · L${activePair.layer}.${activePair.target} (${activePair.gain_rule})`
                          : activeAdapter.name
                      }
                      height={128}
                      xLabel="k"
                      yLabel="σ_k"
                      series={[
                        { id: "sigma", label: "σ_k", tone: "accent", points: screePoints },
                        ...(cumEnergyPoints.length >= 2
                          ? [{ id: "cum", label: "cum E", tone: "good" as const, points: cumEnergyPoints }]
                          : []),
                      ]}
                    />
                  ) : activePair ? (
                    <div className="xray-kpi-row mono">
                      <div className="xray-kpi">
                        <span className="muted">σ1</span>
                        <span>{(activePair.spectrum.sigma[0] ?? 0).toFixed(4)}</span>
                      </div>
                      <div className="xray-kpi">
                        <span className="muted">gain</span>
                        <span>{activePair.gain.toFixed(3)}</span>
                      </div>
                      <div className="xray-kpi">
                        <span className="muted">shape</span>
                        <span>{activePair.out_dim}×{activePair.in_dim}</span>
                      </div>
                      <div className="xray-kpi">
                        <span className="muted">rule</span>
                        <span>{activePair.gain_rule}</span>
                      </div>
                    </div>
                  ) : null}

                  <div className="xray-pair-table mono">
                    <div className="xray-pair-head">
                      <span>pair</span>
                      <span>r</span>
                      <span>r_stab</span>
                      <span>r_shan</span>
                      <span>top1</span>
                      <span>r@E</span>
                    </div>
                    {activeAdapter.pairs.map((p, idx) => (
                      <button
                        key={`${p.layer}-${p.target}-${idx}`}
                        type="button"
                        className={`xray-pair-row ${selectedPairIdx === idx ? "selected" : ""}`}
                        onClick={() => setSelectedPairIdx(idx)}
                      >
                        <span className="cut">L{p.layer}.{p.target}</span>
                        <span>{p.spectrum.rank}</span>
                        <span>{p.spectrum.stable_rank.toFixed(2)}</span>
                        <span>{p.spectrum.shannon_rank.toFixed(2)}</span>
                        <span>{(p.spectrum.top1_share * 100).toFixed(0)}%</span>
                        <span>{p.spectrum.rank_at_energy}</span>
                      </button>
                    ))}
                  </div>
                </div>
              </section>
            ) : null}

            {/* 3. Bank Overlap Collision Matrix & Quantization Damage */}
            {report.adapters.length >= 2 || report.quant_damage.length > 0 ? (
              <section className="xray-card">
                <Ruled
                  name={report.quant_damage.length > 0 ? "Overlap & Quant Damage" : "Bank Overlap Cosine"}
                  meta={`${report.adapter_names.length}×${report.adapter_names.length}`}
                />
                <div className="xray-card-body">
                  {report.adapters.length >= 2 ? (
                    <div className="xray-overlap-wrap">
                      <table className="xray-overlap-table mono" aria-label="Adapter overlap cosine matrix">
                        <thead>
                          <tr>
                            <th />
                            {report.adapter_names.map((n, j) => (
                              <th key={`h-${j}`}>{n}</th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {report.adapter_names.map((rowName, i) => (
                            <tr key={`r-${i}`}>
                              <th>{rowName}</th>
                              {report.adapter_names.map((_, j) => {
                                const val = report.overlap[i]?.[j] ?? null;
                                return (
                                  <td key={`c-${i}-${j}`} className={overlapClass(val, i === j)}>
                                    {val === null || !Number.isFinite(val) ? "—" : val.toFixed(3)}
                                  </td>
                                );
                              })}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  ) : null}

                  {report.quant_damage.length > 0 ? (
                    <div className="xray-overlap-wrap">
                      <table className="xray-overlap-table mono" aria-label="Quantization spectral damage">
                        <thead>
                          <tr>
                            <th>adapter</th>
                            <th>rel err</th>
                            <th>max pair</th>
                            <th>cos ref</th>
                          </tr>
                        </thead>
                        <tbody>
                          {report.quant_damage.map((qd) => (
                            <tr key={qd.adapter}>
                              <th>{qd.adapter}</th>
                              <td>
                                {qd.aggregate_rel_frob_error !== null
                                  ? `${(qd.aggregate_rel_frob_error * 100).toFixed(2)}%`
                                  : "—"}
                              </td>
                              <td>
                                {qd.max_pair_rel_frob_error !== null
                                  ? `${(qd.max_pair_rel_frob_error * 100).toFixed(2)}%`
                                  : "—"}
                              </td>
                              <td>
                                {qd.mean_cosine_to_ref !== null
                                  ? qd.mean_cosine_to_ref.toFixed(4)
                                  : "—"}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  ) : null}
                </div>
              </section>
            ) : null}
          </div>
        </>
      )}
    </div>
  );
}
