//! Multi-track Flight Recorder archive format & offline replay loader/writer.
//!
//! Stores and replays synchronized generation telemetry, intervention/safety event pins,
//! and optional zero-live-tax post-hoc `logit_lens_replay.jsonl` enrichments under a
//! self-contained session directory:
//! - `manifest.json` — `SessionManifest` metadata (`SCHEMA = "tachibana/flight-recorder/v1"`)
//! - `neural.jsonl` — per-token `NeuralFrame` telemetry
//! - `events.jsonl` — synchronized `EventPin` markers
//! - `logit_lens_replay.jsonl` — optional post-hoc `OfflineLensFrame` records

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

/// Legacy v1 schema identifier (always accepted on load for backward compatibility).
pub const SCHEMA_V1: &str = "tachibana/flight-recorder/v1";
/// Canonical schema identifier for flight-recorder session manifests (v2 preserves
/// unmeasured/non-finite telemetry as `null` instead of coercing to `0.0`, and records
/// bounded capture accounting counters).
pub const SCHEMA: &str = "tachibana/flight-recorder/v2";

pub const MANIFEST_FILE: &str = "manifest.json";
pub const NEURAL_FILE: &str = "neural.jsonl";
pub const EVENTS_FILE: &str = "events.jsonl";
pub const OFFLINE_LENS_FILE: &str = "logit_lens_replay.jsonl";

/// Maximum timestamp discrepancy (in seconds) permitted when joining an event pin or
/// offline lens frame by `n_gen` before falling back to nearest-timestamp matching.
pub const MAX_NGEN_JOIN_DELTA_S: f64 = 1.0;

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn default_schema() -> String {
    SCHEMA.to_string()
}

/// Top-level session manifest persisted in `manifest.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionManifest {
    #[serde(default = "default_schema")]
    pub schema: String,
    #[serde(default)]
    pub session_id: String,
    #[serde(default)]
    pub model_id: String,
    #[serde(default)]
    pub created_utc: String,
    #[serde(default)]
    pub quant_label: String,
    #[serde(default)]
    pub prompt: String,
    #[serde(default)]
    pub total_frames: usize,
    #[serde(default)]
    pub total_events: usize,
    #[serde(default)]
    pub duration_s: f64,
    #[serde(default)]
    pub has_offline_lens: bool,
    #[serde(default)]
    pub lens_type: String,
    /// Total frames received by a bounded live capture session before ring eviction.
    #[serde(default)]
    pub received_frames: usize,
    /// Total frames retained/written into `neural.jsonl`.
    #[serde(default)]
    pub written_frames: usize,
    /// Number of summary frames dropped due to bounded ring capacity.
    #[serde(default)]
    pub dropped_summary: usize,
    /// Number of optional full-vector cache entries dropped due to bounded capacity.
    #[serde(default)]
    pub dropped_vectors: usize,
    /// Number of lagged event-bus notifications observed during live recording.
    #[serde(default)]
    pub bus_lagged: usize,
    /// Count of non-finite (`NaN`/`Inf`) scalar fields converted to `null` instead of `0.0`.
    #[serde(default)]
    pub non_finite_sanitized: usize,
    /// Optional recorded no-op hook parity discrepancy (`0.0` when capture introduces zero numerical drift).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noop_parity: Option<f64>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

impl Default for SessionManifest {
    fn default() -> Self {
        Self {
            schema: SCHEMA.to_string(),
            session_id: String::new(),
            model_id: String::new(),
            created_utc: String::new(),
            quant_label: String::new(),
            prompt: String::new(),
            total_frames: 0,
            total_events: 0,
            duration_s: 0.0,
            has_offline_lens: false,
            lens_type: String::new(),
            received_frames: 0,
            written_frames: 0,
            dropped_summary: 0,
            dropped_vectors: 0,
            bus_lagged: 0,
            non_finite_sanitized: 0,
            noop_parity: None,
            metadata: BTreeMap::new(),
        }
    }
}

/// Single synchronized neural telemetry frame persisted per line in `neural.jsonl`.
///
/// Schema v2 stores scalar telemetry as `Option<f32>` so absent or non-finite values remain
/// explicitly unmeasured (`null` / `—`) rather than being silently coerced to `0.0`.
/// Existing v1 archives with plain float values deserialize transparently into `Some(v)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeuralFrame {
    pub t_mono_s: f64,
    #[serde(default)]
    pub ts_utc: String,
    #[serde(default)]
    pub n_gen: usize,
    #[serde(default)]
    pub turn_id: u32,
    #[serde(default)]
    pub token: String,
    #[serde(default)]
    pub in_think: bool,
    #[serde(default)]
    pub valence: Option<f32>,
    #[serde(default)]
    pub arousal: Option<f32>,
    #[serde(default)]
    pub turbulence: Option<f32>,
    #[serde(default)]
    pub suppression_gap: Option<f32>,
    #[serde(default)]
    pub layer_metrics: BTreeMap<String, Option<f32>>,
}

/// Category of an annotated event pin on the flight-recorder timeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventKind {
    Steering,
    ReliefAlarm,
    ToolCall,
    SuppressionSpike,
    Checkpoint,
}

impl EventKind {
    /// Stable wire identifier matching the JSON serialization.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Steering => "steering",
            Self::ReliefAlarm => "relief_alarm",
            Self::ToolCall => "tool_call",
            Self::SuppressionSpike => "suppression_spike",
            Self::Checkpoint => "checkpoint",
        }
    }
}

/// Synchronized event pin persisted per line in `events.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EventPin {
    pub t_mono_s: f64,
    #[serde(default)]
    pub n_gen: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<u32>,
    pub kind: EventKind,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub severity: u8,
    #[serde(default)]
    pub detail: String,
}

/// Single top-k candidate token inside an offline logit/tuned lens frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LensCandidate {
    #[serde(alias = "token", default)]
    pub tok: String,
    #[serde(alias = "prob", default)]
    pub p: f32,
}

/// Post-hoc zero-live-tax lens record persisted per line in `logit_lens_replay.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OfflineLensFrame {
    #[serde(default)]
    pub t_mono_s: f64,
    #[serde(default)]
    pub n_gen: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<u32>,
    #[serde(default)]
    pub spoken_token: String,
    #[serde(default)]
    pub lens_type: String,
    #[serde(default)]
    pub layers: BTreeMap<String, Vec<LensCandidate>>,
}

/// In-memory synchronized multi-track flight-recorder session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlightSession {
    pub manifest: SessionManifest,
    pub frames: Vec<NeuralFrame>,
    pub events: Vec<EventPin>,
    /// Offline lens frames indexed by frame index (`0..frames.len()`).
    #[serde(default)]
    pub offline_lens: BTreeMap<usize, OfflineLensFrame>,
    /// Count of corrupt/truncated JSONL lines skipped safely during load.
    #[serde(default)]
    pub warnings: usize,
    /// Diagnostic messages for skipped corrupt lines.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warning_messages: Vec<String>,
}

impl FlightSession {
    /// Returns the total session duration in seconds across frames and event pins.
    pub fn duration_s(&self) -> f64 {
        let min_t = self
            .frames
            .iter()
            .map(|f| f.t_mono_s)
            .chain(self.events.iter().map(|e| e.t_mono_s))
            .filter(|t| t.is_finite())
            .fold(f64::INFINITY, f64::min);
        let max_t = self
            .frames
            .iter()
            .map(|f| f.t_mono_s)
            .chain(self.events.iter().map(|e| e.t_mono_s))
            .filter(|t| t.is_finite())
            .fold(f64::NEG_INFINITY, f64::max);
        if min_t.is_finite() && max_t.is_finite() {
            (max_t - min_t).max(0.0)
        } else {
            0.0
        }
    }

    /// Returns true if at least one offline lens enrichment frame is attached.
    pub fn has_offline_lens(&self) -> bool {
        !self.offline_lens.is_empty()
    }

    /// Returns the sorted list of unique layer keys present in attached offline lens frames.
    pub fn lens_layers(&self) -> Vec<String> {
        let mut set = BTreeSet::new();
        for lf in self.offline_lens.values() {
            for k in lf.layers.keys() {
                set.insert(k.clone());
            }
        }
        let mut layers: Vec<String> = set.into_iter().collect();
        layers.sort_by(|a, b| layer_sort_key(a).cmp(&layer_sort_key(b)).then_with(|| a.cmp(b)));
        layers
    }

    /// Resolves the best-matching frame index (`0..frames.len()`) for an `EventPin`.
    pub fn frame_index_for_event(&self, ev: &EventPin) -> usize {
        self.resolve_frame_index(ev.n_gen, ev.t_mono_s, ev.turn_id)
    }

    /// Returns the next frame index strictly after `current_idx` containing a matching event pin.
    pub fn jump_next_event(&self, current_idx: usize, kind: Option<EventKind>) -> Option<usize> {
        if self.frames.is_empty() {
            return None;
        }
        self.events
            .iter()
            .filter(|ev| kind.map(|k| ev.kind == k).unwrap_or(true))
            .map(|ev| self.frame_index_for_event(ev))
            .filter(|&idx| idx > current_idx)
            .min()
    }

    /// Returns the previous frame index strictly before `current_idx` containing a matching event pin.
    pub fn jump_prev_event(&self, current_idx: usize, kind: Option<EventKind>) -> Option<usize> {
        if self.frames.is_empty() {
            return None;
        }
        self.events
            .iter()
            .filter(|ev| kind.map(|k| ev.kind == k).unwrap_or(true))
            .map(|ev| self.frame_index_for_event(ev))
            .filter(|&idx| idx < current_idx)
            .max()
    }

    /// Merges post-hoc `OfflineLensFrame` records into this session by matching `n_gen`
    /// (requiring matching `turn_id` when both present and `|dt| <= MAX_NGEN_JOIN_DELTA_S`)
    /// and falling back to nearest `t_mono_s`. Returns the count of frames merged.
    pub fn merge_offline_lens<I>(&mut self, frames: I) -> usize
    where
        I: IntoIterator<Item = OfflineLensFrame>,
    {
        if self.frames.is_empty() {
            return 0;
        }
        let mut merged = 0usize;
        for lf in frames {
            if self.manifest.lens_type.is_empty() && !lf.lens_type.is_empty() {
                self.manifest.lens_type = lf.lens_type.clone();
            }
            let idx = self.resolve_frame_index(lf.n_gen, lf.t_mono_s, lf.turn_id);
            self.offline_lens.insert(idx, lf);
            merged += 1;
        }
        self.manifest.has_offline_lens = !self.offline_lens.is_empty();
        merged
    }

    /// Builds a bounded capture session from an incoming frame/event stream, retaining at
    /// most `max_frames` most-recent summary frames, converting non-finite floats to `None`
    /// (`null`) instead of `0.0`, and recording exact drop / lag / parity accounting counters.
    #[allow(clippy::too_many_arguments)]
    pub fn record_bounded(
        session_id: impl Into<String>,
        model_id: impl Into<String>,
        quant_label: impl Into<String>,
        prompt: impl Into<String>,
        incoming_frames: Vec<NeuralFrame>,
        events: Vec<EventPin>,
        max_frames: usize,
        dropped_vectors: usize,
        bus_lagged: usize,
        noop_parity: Option<f64>,
    ) -> Self {
        let cap = max_frames.max(1);
        let received = incoming_frames.len();
        let dropped_summary = received.saturating_sub(cap);
        let kept_raw = if dropped_summary > 0 {
            &incoming_frames[dropped_summary..]
        } else {
            &incoming_frames[..]
        };
        let mut non_finite_sanitized = 0usize;
        let frames: Vec<NeuralFrame> = kept_raw
            .iter()
            .map(|fr| sanitize_neural_frame(fr, &mut non_finite_sanitized))
            .collect();
        let mut clean_events: Vec<EventPin> = events.iter().map(sanitize_event_pin).collect();
        clean_events.sort_by(|a, b| a.t_mono_s.total_cmp(&b.t_mono_s).then_with(|| a.n_gen.cmp(&b.n_gen)));

        let mut session = Self {
            manifest: SessionManifest {
                schema: SCHEMA.to_string(),
                session_id: session_id.into(),
                model_id: model_id.into(),
                quant_label: quant_label.into(),
                prompt: prompt.into(),
                total_frames: frames.len(),
                total_events: clean_events.len(),
                received_frames: received,
                written_frames: frames.len(),
                dropped_summary,
                dropped_vectors,
                bus_lagged,
                non_finite_sanitized,
                noop_parity: noop_parity.filter(|v| v.is_finite()),
                ..SessionManifest::default()
            },
            frames,
            events: clean_events,
            offline_lens: BTreeMap::new(),
            warnings: 0,
            warning_messages: Vec::new(),
        };
        session.manifest.duration_s = session.duration_s();
        session
    }

    /// Writes `manifest.json`, `neural.jsonl`, `events.jsonl`, and (when present)
    /// `logit_lens_replay.jsonl` atomically into `dir`.
    ///
    /// Non-finite scalar telemetry (`NaN`/`Inf`) is stored as `null` (`None`) and tallied
    /// in `manifest.non_finite_sanitized` rather than coerced to `0.0`. When
    /// `self.offline_lens` is empty, any stale `logit_lens_replay.jsonl` in `dir` is removed
    /// so old frames never resurrect on reload.
    pub fn write_session_dir(&self, dir: &Path) -> Result<()> {
        fs::create_dir_all(dir)
            .with_context(|| format!("failed to create session directory {}", dir.display()))?;

        let mut non_finite_sanitized = 0usize;
        let sanitized_frames: Vec<NeuralFrame> = self
            .frames
            .iter()
            .map(|fr| sanitize_neural_frame(fr, &mut non_finite_sanitized))
            .collect();
        let sanitized_events: Vec<EventPin> = self.events.iter().map(sanitize_event_pin).collect();

        let mut manifest = self.manifest.clone();
        if manifest.schema.is_empty() || manifest.schema == SCHEMA_V1 {
            manifest.schema = SCHEMA.to_string();
        }
        manifest.total_frames = sanitized_frames.len();
        manifest.total_events = sanitized_events.len();
        manifest.written_frames = sanitized_frames.len();
        if manifest.received_frames < manifest.written_frames {
            manifest.received_frames = manifest.written_frames.saturating_add(manifest.dropped_summary);
        }
        manifest.non_finite_sanitized = manifest
            .non_finite_sanitized
            .max(non_finite_sanitized);
        manifest.duration_s = sanitize_f64(self.duration_s());
        manifest.has_offline_lens = !self.offline_lens.is_empty();
        if manifest.lens_type.is_empty() {
            if let Some(first_lens) = self.offline_lens.values().find(|l| !l.lens_type.is_empty()) {
                manifest.lens_type = first_lens.lens_type.clone();
            }
        }

        let manifest_path = dir.join(MANIFEST_FILE);
        let manifest_json = serde_json::to_string_pretty(&manifest)
            .context("failed to serialize flight-recorder manifest")?;
        write_atomic(&manifest_path, format!("{manifest_json}\n").as_bytes())?;

        write_jsonl(&dir.join(NEURAL_FILE), &sanitized_frames)?;
        write_jsonl(&dir.join(EVENTS_FILE), &sanitized_events)?;

        let lens_path = dir.join(OFFLINE_LENS_FILE);
        if !self.offline_lens.is_empty() {
            let lens_rows: Vec<OfflineLensFrame> = self
                .offline_lens
                .values()
                .map(sanitize_offline_lens_frame)
                .collect();
            write_jsonl(&lens_path, &lens_rows)?;
        } else {
            match fs::remove_file(&lens_path) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => {
                    return Err(err).with_context(|| {
                        format!("failed to remove stale {}", lens_path.display())
                    });
                }
            }
        }

        Ok(())
    }

    /// Loads a flight-recorder session directory (`manifest.json`, `neural.jsonl`, `events.jsonl`,
    /// and optional `logit_lens_replay.jsonl`). Corrupt or truncated trailing JSONL lines are
    /// skipped safely and tallied in `warnings` / `warning_messages`.
    pub fn load_session_dir(dir: &Path) -> Result<Self> {
        if !dir.is_dir() {
            bail!("flight-recorder session path is not a directory: {}", dir.display());
        }

        let manifest_path = dir.join(MANIFEST_FILE);
        let neural_path = dir.join(NEURAL_FILE);
        let events_path = dir.join(EVENTS_FILE);
        let lens_path = dir.join(OFFLINE_LENS_FILE);

        if !manifest_path.exists() && !neural_path.exists() {
            bail!(
                "no {} or {} found in {}",
                MANIFEST_FILE,
                NEURAL_FILE,
                dir.display()
            );
        }

        let mut warnings = 0usize;
        let mut warning_messages = Vec::new();

        let mut manifest = if manifest_path.exists() {
            let raw = fs::read_to_string(&manifest_path)
                .with_context(|| format!("failed to read {}", manifest_path.display()))?;
            serde_json::from_str::<SessionManifest>(&raw)
                .with_context(|| format!("failed to parse {}", manifest_path.display()))?
        } else {
            SessionManifest {
                session_id: dir
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("flight_session")
                    .to_string(),
                ..SessionManifest::default()
            }
        };

        if manifest.schema.is_empty() {
            manifest.schema = SCHEMA.to_string();
        }

        let frames: Vec<NeuralFrame> = if neural_path.exists() {
            read_jsonl_tolerant(&neural_path, &mut warnings, &mut warning_messages)?
        } else {
            Vec::new()
        };

        let mut events: Vec<EventPin> = if events_path.exists() {
            read_jsonl_tolerant(&events_path, &mut warnings, &mut warning_messages)?
        } else {
            Vec::new()
        };
        events.sort_by(|a, b| a.t_mono_s.total_cmp(&b.t_mono_s).then_with(|| a.n_gen.cmp(&b.n_gen)));

        let mut session = Self {
            manifest,
            frames,
            events,
            offline_lens: BTreeMap::new(),
            warnings,
            warning_messages,
        };

        if lens_path.exists() {
            let lens_frames: Vec<OfflineLensFrame> = read_jsonl_tolerant(
                &lens_path,
                &mut session.warnings,
                &mut session.warning_messages,
            )?;
            session.merge_offline_lens(lens_frames);
        }

        session.manifest.total_frames = session.frames.len();
        session.manifest.total_events = session.events.len();
        session.manifest.duration_s = session.duration_s();
        session.manifest.has_offline_lens = !session.offline_lens.is_empty();

        Ok(session)
    }

    /// Generates a deterministic synthetic demo session for instant preview and testing.
    pub fn synthetic_demo_session() -> Self {
        let tokens: &[(&str, bool, u32)] = &[
            ("<think>", true, 1),
            ("Inspecting", true, 1),
            (" active", true, 1),
            (" tool", true, 1),
            (" budget", true, 1),
            (" and", true, 1),
            (" steering", true, 1),
            (" vector", true, 1),
            (" norm.", true, 1),
            (" Residual", true, 1),
            (" turbulence", true, 1),
            (" rose", true, 1),
            (" after", true, 1),
            (" alpha", true, 1),
            (" engage;", true, 1),
            (" verifying", true, 1),
            (" relief", true, 1),
            (" threshold", true, 1),
            (" before", true, 1),
            (" shell", true, 1),
            (" dispatch.", true, 1),
            (" Keeping", true, 1),
            (" answer", true, 1),
            (" concise.", true, 1),
            ("</think>", false, 1),
            ("\n", false, 1),
            ("Diagnostics", false, 1),
            (" complete:", false, 1),
            (" workspace", false, 1),
            (" check", false, 1),
            (" passed", false, 1),
            (" with", false, 1),
            (" steady", false, 1),
            (" margin.", false, 1),
            (" Next", false, 2),
            (" step", false, 2),
            (" applies", false, 2),
            (" relief", false, 2),
            (" step-down", false, 2),
            (" and", false, 2),
            (" records", false, 2),
            (" final", false, 2),
            (" checkpoint", false, 2),
            (" metrics", false, 2),
            (" without", false, 2),
            (" drift.", false, 2),
            (" All", false, 2),
            (" lanes", false, 2),
            (" synced.", false, 2),
        ];

        let mut frames = Vec::with_capacity(tokens.len());
        for (i, &(tok, in_think, turn_id)) in tokens.iter().enumerate() {
            let t_mono_s = (i as f64) * 0.08;
            let phase = (i as f32) * 0.24;
            let steered = (12..38).contains(&i);
            let spike = (16..21).contains(&i);

            let valence = (0.18 * (phase * 0.7).sin() + if steered { 0.22 } else { 0.0 })
                .clamp(-1.0, 1.0);
            let arousal = (0.35 + 0.16 * (phase * 1.1).cos() + if in_think { 0.14 } else { -0.08 })
                .clamp(0.0, 1.0);
            let turbulence = (0.14
                + 0.09 * (phase * 1.4).sin().abs()
                + if spike { 0.42 } else if steered { 0.12 } else { 0.0 })
            .clamp(0.0, 1.0);
            let suppression_gap = (0.04
                + 0.03 * (phase * 0.9).cos().abs()
                + if spike { 0.28 } else { 0.0 })
            .clamp(0.0, 1.0);

            let mut layer_metrics = BTreeMap::new();
            layer_metrics.insert("L0_norm".to_string(), Some(round4(1.12 + 0.08 * phase.sin())));
            layer_metrics.insert(
                "L12_entropy".to_string(),
                Some(round4(0.85 + 0.35 * turbulence)),
            );
            layer_metrics.insert(
                "L24_resid".to_string(),
                Some(round4(2.15 + 0.50 * suppression_gap)),
            );

            frames.push(NeuralFrame {
                t_mono_s: round4_f64(t_mono_s),
                ts_utc: format!("2026-01-15T12:00:{:05.2}Z", t_mono_s),
                n_gen: i + 1,
                turn_id,
                token: tok.to_string(),
                in_think,
                valence: Some(round4(valence)),
                arousal: Some(round4(arousal)),
                turbulence: Some(round4(turbulence)),
                suppression_gap: Some(round4(suppression_gap)),
                layer_metrics,
            });
        }

        let events = vec![
            EventPin {
                t_mono_s: frames[12].t_mono_s,
                n_gen: frames[12].n_gen,
                turn_id: Some(frames[12].turn_id),
                kind: EventKind::Steering,
                label: "STEER α=0.10".to_string(),
                severity: 1,
                detail: "Engaged calm-precision vector on L12".to_string(),
            },
            EventPin {
                t_mono_s: frames[18].t_mono_s,
                n_gen: frames[18].n_gen,
                turn_id: Some(frames[18].turn_id),
                kind: EventKind::SuppressionSpike,
                label: "GAP 0.35".to_string(),
                severity: 2,
                detail: "Peak mid-to-late suppression divergence during reasoning".to_string(),
            },
            EventPin {
                t_mono_s: frames[20].t_mono_s,
                n_gen: frames[20].n_gen,
                turn_id: Some(frames[20].turn_id),
                kind: EventKind::ToolCall,
                label: "read_status".to_string(),
                severity: 0,
                detail: "Dispatched read-only diagnostic check".to_string(),
            },
            EventPin {
                t_mono_s: frames[29].t_mono_s,
                n_gen: frames[29].n_gen,
                turn_id: Some(frames[29].turn_id),
                kind: EventKind::ToolCall,
                label: "verify_hash".to_string(),
                severity: 0,
                detail: "Verified checkpoint digest match".to_string(),
            },
            EventPin {
                t_mono_s: frames[37].t_mono_s,
                n_gen: frames[37].n_gen,
                turn_id: Some(frames[37].turn_id),
                kind: EventKind::ReliefAlarm,
                label: "RELIEF T2".to_string(),
                severity: 2,
                detail: "Stepped steering alpha down from 0.10 to 0.05".to_string(),
            },
            EventPin {
                t_mono_s: frames[42].t_mono_s,
                n_gen: frames[42].n_gen,
                turn_id: Some(frames[42].turn_id),
                kind: EventKind::Checkpoint,
                label: "CKPT #1".to_string(),
                severity: 0,
                detail: "Snapshot committed after turn 2 stabilization".to_string(),
            },
        ];

        let mut session = Self {
            manifest: SessionManifest {
                schema: SCHEMA.to_string(),
                session_id: "demo-flight-001".to_string(),
                model_id: "demo-lab-tiny".to_string(),
                created_utc: "2026-01-15T12:00:00.00Z".to_string(),
                quant_label: "FP32".to_string(),
                prompt: "Run workspace diagnostics and summarize status.".to_string(),
                total_frames: frames.len(),
                total_events: events.len(),
                duration_s: 0.0,
                has_offline_lens: false,
                lens_type: "tuned_lens".to_string(),
                received_frames: frames.len(),
                written_frames: frames.len(),
                dropped_summary: 0,
                dropped_vectors: 0,
                bus_lagged: 0,
                non_finite_sanitized: 0,
                noop_parity: Some(0.0),
                metadata: BTreeMap::from([
                    ("mode".to_string(), "synthetic_demo".to_string()),
                    ("sampler".to_string(), "greedy".to_string()),
                ]),
            },
            frames,
            events,
            offline_lens: BTreeMap::new(),
            warnings: 0,
            warning_messages: Vec::new(),
        };

        let demo_lens_indices = [6usize, 12, 18, 26, 37, 42];
        let lens_frames: Vec<OfflineLensFrame> = demo_lens_indices
            .into_iter()
            .map(|idx| {
                let fr = &session.frames[idx];
                let mut layers = BTreeMap::new();
                layers.insert(
                    "L4".to_string(),
                    vec![
                        LensCandidate {
                            tok: " the".to_string(),
                            p: 0.24,
                        },
                        LensCandidate {
                            tok: fr.token.clone(),
                            p: 0.11,
                        },
                    ],
                );
                layers.insert(
                    "L12".to_string(),
                    vec![
                        LensCandidate {
                            tok: fr.token.clone(),
                            p: 0.46,
                        },
                        LensCandidate {
                            tok: " check".to_string(),
                            p: 0.18,
                        },
                    ],
                );
                layers.insert(
                    "L24".to_string(),
                    vec![
                        LensCandidate {
                            tok: fr.token.clone(),
                            p: 0.89,
                        },
                        LensCandidate {
                            tok: " steady".to_string(),
                            p: 0.05,
                        },
                    ],
                );
                OfflineLensFrame {
                    t_mono_s: fr.t_mono_s,
                    n_gen: fr.n_gen,
                    turn_id: Some(fr.turn_id),
                    spoken_token: fr.token.clone(),
                    lens_type: "tuned_lens".to_string(),
                    layers,
                }
            })
            .collect();

        session.merge_offline_lens(lens_frames);
        session.manifest.duration_s = session.duration_s();
        session
    }

    fn resolve_frame_index(&self, n_gen: usize, t_mono_s: f64, turn_id: Option<u32>) -> usize {
        if self.frames.is_empty() {
            return 0;
        }
        let query_t = sanitize_f64(t_mono_s);
        let turn_matches = |frame: &NeuralFrame| -> bool {
            match turn_id {
                Some(tid) => frame.turn_id == tid,
                None => true,
            }
        };

        if n_gen > 0 {
            let mut best_match: Option<(usize, f64)> = None;
            for (i, frame) in self.frames.iter().enumerate() {
                if frame.n_gen == n_gen && turn_matches(frame) {
                    let dt = (sanitize_f64(frame.t_mono_s) - query_t).abs();
                    if dt <= MAX_NGEN_JOIN_DELTA_S
                        && best_match.map(|(_, best_dt)| dt < best_dt).unwrap_or(true)
                    {
                        best_match = Some((i, dt));
                    }
                }
            }
            if let Some((idx, _)) = best_match {
                return idx;
            }
        }

        let mut best_turn_match: Option<(usize, f64)> = None;
        let mut best_any: Option<(usize, f64)> = None;
        for (i, frame) in self.frames.iter().enumerate() {
            let dt = (sanitize_f64(frame.t_mono_s) - query_t).abs();
            if turn_matches(frame)
                && best_turn_match.map(|(_, best_dt)| dt < best_dt).unwrap_or(true)
            {
                best_turn_match = Some((i, dt));
            }
            if best_any.map(|(_, best_dt)| dt < best_dt).unwrap_or(true) {
                best_any = Some((i, dt));
            }
        }
        best_turn_match
            .or(best_any)
            .map(|(idx, _)| idx)
            .unwrap_or(0)
    }
}

fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

fn sanitize_opt_f32(v: Option<f32>, non_finite_count: &mut usize) -> Option<f32> {
    match v {
        Some(x) if x.is_finite() => Some(x),
        Some(_) => {
            *non_finite_count += 1;
            None
        }
        None => None,
    }
}

fn sanitize_f64(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

fn sanitize_neural_frame(fr: &NeuralFrame, non_finite_count: &mut usize) -> NeuralFrame {
    NeuralFrame {
        t_mono_s: sanitize_f64(fr.t_mono_s),
        ts_utc: fr.ts_utc.clone(),
        n_gen: fr.n_gen,
        turn_id: fr.turn_id,
        token: fr.token.clone(),
        in_think: fr.in_think,
        valence: sanitize_opt_f32(fr.valence, non_finite_count),
        arousal: sanitize_opt_f32(fr.arousal, non_finite_count),
        turbulence: sanitize_opt_f32(fr.turbulence, non_finite_count),
        suppression_gap: sanitize_opt_f32(fr.suppression_gap, non_finite_count),
        layer_metrics: fr
            .layer_metrics
            .iter()
            .map(|(k, &v)| (k.clone(), sanitize_opt_f32(v, non_finite_count)))
            .collect(),
    }
}

fn sanitize_event_pin(ev: &EventPin) -> EventPin {
    EventPin {
        t_mono_s: sanitize_f64(ev.t_mono_s),
        n_gen: ev.n_gen,
        turn_id: ev.turn_id,
        kind: ev.kind,
        label: ev.label.clone(),
        severity: ev.severity,
        detail: ev.detail.clone(),
    }
}

fn sanitize_offline_lens_frame(lf: &OfflineLensFrame) -> OfflineLensFrame {
    OfflineLensFrame {
        t_mono_s: sanitize_f64(lf.t_mono_s),
        n_gen: lf.n_gen,
        turn_id: lf.turn_id,
        spoken_token: lf.spoken_token.clone(),
        lens_type: lf.lens_type.clone(),
        layers: lf
            .layers
            .iter()
            .map(|(k, cands)| {
                let clean = cands
                    .iter()
                    .map(|c| LensCandidate {
                        tok: c.tok.clone(),
                        p: sanitize_f32(c.p),
                    })
                    .collect();
                (k.clone(), clean)
            })
            .collect(),
    }
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("flight");
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));

    let write_res = (|| -> Result<()> {
        let mut file = fs::File::create(&tmp_path)
            .with_context(|| format!("failed to create temp file {}", tmp_path.display()))?;
        file.write_all(bytes)
            .with_context(|| format!("failed to write temp file {}", tmp_path.display()))?;
        file.flush()
            .with_context(|| format!("failed to flush temp file {}", tmp_path.display()))?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err).with_context(|| {
            format!(
                "failed to atomically rename {} -> {}",
                tmp_path.display(),
                path.display()
            )
        });
    }
    Ok(())
}

fn write_jsonl<T: Serialize>(path: &Path, rows: &[T]) -> Result<()> {
    let mut buf = Vec::new();
    for row in rows {
        let line = serde_json::to_string(row)
            .with_context(|| format!("failed to serialize row for {}", path.display()))?;
        buf.extend_from_slice(line.as_bytes());
        buf.push(b'\n');
    }
    write_atomic(path, &buf)
}

fn read_jsonl_tolerant<T: for<'de> Deserialize<'de>>(
    path: &Path,
    warnings: &mut usize,
    warning_messages: &mut Vec<String>,
) -> Result<Vec<T>> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read {}", path.display()))?;
    let mut out = Vec::new();
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("jsonl");
    for (line_idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<T>(trimmed) {
            Ok(item) => out.push(item),
            Err(err) => {
                *warnings += 1;
                warning_messages.push(format!("{fname}:{}: skipped corrupt line ({err})", line_idx + 1));
            }
        }
    }
    Ok(out)
}

fn layer_sort_key(name: &str) -> (u8, u32) {
    let stripped = name
        .strip_prefix('L')
        .or_else(|| name.strip_prefix('l'))
        .unwrap_or(name);
    if let Ok(num) = stripped.parse::<u32>() {
        (0, num)
    } else {
        (1, u32::MAX)
    }
}

fn round4(v: f32) -> f32 {
    (v * 10_000.0).round() / 10_000.0
}

fn round4_f64(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_session_dir(tag: &str) -> std::path::PathBuf {
        let seq = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tachibana-flight-recorder-{tag}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn write_and_load_roundtrip() {
        let demo = FlightSession::synthetic_demo_session();
        assert_eq!(demo.manifest.schema, SCHEMA);
        assert!(demo.frames.len() >= 40);
        assert_eq!(demo.events.len(), 6);
        assert!(demo.has_offline_lens());
        assert_eq!(demo.lens_layers(), vec!["L4", "L12", "L24"]);

        let dir = temp_session_dir("roundtrip");
        demo.write_session_dir(&dir).expect("write session dir");

        assert!(dir.join(MANIFEST_FILE).is_file());
        assert!(dir.join(NEURAL_FILE).is_file());
        assert!(dir.join(EVENTS_FILE).is_file());
        assert!(dir.join(OFFLINE_LENS_FILE).is_file());

        let loaded = FlightSession::load_session_dir(&dir).expect("load session dir");
        assert_eq!(loaded.warnings, 0);
        assert!(loaded.warning_messages.is_empty());
        assert_eq!(loaded.manifest.schema, SCHEMA);
        assert_eq!(loaded.manifest.session_id, demo.manifest.session_id);
        assert_eq!(loaded.frames, demo.frames);
        assert_eq!(loaded.events, demo.events);
        assert_eq!(loaded.offline_lens, demo.offline_lens);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_tolerates_corrupt_trailing_lines() {
        let demo = FlightSession::synthetic_demo_session();
        let dir = temp_session_dir("corrupt");
        demo.write_session_dir(&dir).expect("write session dir");

        // Simulate abrupt power loss / truncated trailing JSON lines across all three JSONL tracks.
        for (fname, garbage) in [
            (NEURAL_FILE, "{\"t_mono_s\":99.9,\"token\":\"trunc"),
            (EVENTS_FILE, "{\"t_mono_s\":1.2,\"kind\":\"not_closed"),
            (OFFLINE_LENS_FILE, "{corrupt_lens_tail"),
        ] {
            let mut f = fs::OpenOptions::new()
                .append(true)
                .open(dir.join(fname))
                .expect("open for append");
            writeln!(f, "{garbage}").expect("append corrupt line");
        }

        let loaded = FlightSession::load_session_dir(&dir).expect("tolerant load succeeds");
        assert_eq!(loaded.warnings, 3);
        assert_eq!(loaded.warning_messages.len(), 3);
        assert_eq!(loaded.frames.len(), demo.frames.len());
        assert_eq!(loaded.events.len(), demo.events.len());
        assert_eq!(loaded.offline_lens.len(), demo.offline_lens.len());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn offline_logit_lens_join_by_ngen_and_timestamp() {
        let mut session = FlightSession::synthetic_demo_session();
        session.offline_lens.clear();
        session.manifest.has_offline_lens = false;
        session.manifest.lens_type.clear();

        let dir = temp_session_dir("lens-join");
        session.write_session_dir(&dir).expect("write base session");
        assert!(!dir.join(OFFLINE_LENS_FILE).exists());

        // Frame 10 has n_gen=11, t_mono_s=0.80; frame 25 has n_gen=26, t_mono_s=2.00.
        let extra = vec![
            OfflineLensFrame {
                t_mono_s: 0.0, // intentionally mismatched timestamp (within 1.0s window) to prove n_gen priority
                n_gen: session.frames[10].n_gen,
                turn_id: Some(session.frames[10].turn_id),
                spoken_token: session.frames[10].token.clone(),
                lens_type: "logit_lens".to_string(),
                layers: BTreeMap::from([(
                    "L8".to_string(),
                    vec![LensCandidate {
                        tok: " turbulence".to_string(),
                        p: 0.61,
                    }],
                )]),
            },
            OfflineLensFrame {
                t_mono_s: session.frames[25].t_mono_s + 0.01, // n_gen=0 triggers nearest t_mono_s fallback
                n_gen: 0,
                turn_id: None,
                spoken_token: session.frames[25].token.clone(),
                lens_type: "logit_lens".to_string(),
                layers: BTreeMap::from([(
                    "L16".to_string(),
                    vec![LensCandidate {
                        tok: "\n".to_string(),
                        p: 0.94,
                    }],
                )]),
            },
        ];

        // Also exercise in-memory merge_offline_lens directly
        let count = session.merge_offline_lens(extra.clone());
        assert_eq!(count, 2);
        assert!(session.manifest.has_offline_lens);
        assert_eq!(session.manifest.lens_type, "logit_lens");
        assert!(session.offline_lens.contains_key(&10));
        assert!(session.offline_lens.contains_key(&25));

        // Write external logit_lens_replay.jsonl on disk and reload
        write_jsonl(&dir.join(OFFLINE_LENS_FILE), &extra).expect("write offline lens");
        let reloaded = FlightSession::load_session_dir(&dir).expect("reload with offline lens");
        assert!(reloaded.has_offline_lens());
        assert_eq!(reloaded.manifest.lens_type, "logit_lens");
        assert_eq!(reloaded.lens_layers(), vec!["L8", "L16"]);
        assert_eq!(
            reloaded.offline_lens[&10].layers["L8"][0].tok,
            " turbulence"
        );
        assert_eq!(reloaded.offline_lens[&25].layers["L16"][0].tok, "\n");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn event_pin_jumping_filtered_and_unfiltered() {
        let demo = FlightSession::synthetic_demo_session();
        // Demo pins are at indices: 12 (Steering), 18 (SuppressionSpike), 20 (ToolCall),
        // 29 (ToolCall), 37 (ReliefAlarm), 42 (Checkpoint).
        assert_eq!(demo.jump_next_event(0, None), Some(12));
        assert_eq!(demo.jump_next_event(12, None), Some(18));
        assert_eq!(demo.jump_next_event(42, None), None);

        assert_eq!(demo.jump_prev_event(45, None), Some(42));
        assert_eq!(demo.jump_prev_event(20, None), Some(18));
        assert_eq!(demo.jump_prev_event(12, None), None);

        // Filtered by EventKind::ToolCall (indices 20 and 29)
        assert_eq!(demo.jump_next_event(0, Some(EventKind::ToolCall)), Some(20));
        assert_eq!(demo.jump_next_event(20, Some(EventKind::ToolCall)), Some(29));
        assert_eq!(demo.jump_next_event(29, Some(EventKind::ToolCall)), None);
        assert_eq!(demo.jump_prev_event(40, Some(EventKind::ToolCall)), Some(29));
        assert_eq!(demo.jump_prev_event(29, Some(EventKind::ToolCall)), Some(20));
        assert_eq!(demo.jump_prev_event(20, Some(EventKind::ToolCall)), None);

        // Single-pin kinds
        assert_eq!(demo.jump_next_event(0, Some(EventKind::Steering)), Some(12));
        assert_eq!(
            demo.jump_next_event(0, Some(EventKind::SuppressionSpike)),
            Some(18)
        );
        assert_eq!(
            demo.jump_next_event(0, Some(EventKind::ReliefAlarm)),
            Some(37)
        );
        assert_eq!(
            demo.jump_prev_event(48, Some(EventKind::Checkpoint)),
            Some(42)
        );
    }

    #[test]
    fn turn_id_and_timestamp_window_prevent_cross_turn_misjoins() {
        let mut session = FlightSession {
            manifest: SessionManifest::default(),
            frames: vec![
                // Turn 1 has n_gen = 5 at t = 0.50
                NeuralFrame {
                    t_mono_s: 0.50,
                    ts_utc: String::new(),
                    n_gen: 5,
                    turn_id: 1,
                    token: "t1".into(),
                    in_think: false,
                    valence: Some(0.0),
                    arousal: Some(0.0),
                    turbulence: Some(0.0),
                    suppression_gap: Some(0.0),
                    layer_metrics: BTreeMap::new(),
                },
                // Turn 2 dropped n_gen = 5; neighboring frames are n_gen = 4 (t = 5.40) and n_gen = 6 (t = 5.60)
                NeuralFrame {
                    t_mono_s: 5.40,
                    ts_utc: String::new(),
                    n_gen: 4,
                    turn_id: 2,
                    token: "t2_a".into(),
                    in_think: false,
                    valence: Some(0.0),
                    arousal: Some(0.0),
                    turbulence: Some(0.0),
                    suppression_gap: Some(0.0),
                    layer_metrics: BTreeMap::new(),
                },
                NeuralFrame {
                    t_mono_s: 5.60,
                    ts_utc: String::new(),
                    n_gen: 6,
                    turn_id: 2,
                    token: "t2_b".into(),
                    in_think: false,
                    valence: Some(0.0),
                    arousal: Some(0.0),
                    turbulence: Some(0.0),
                    suppression_gap: Some(0.0),
                    layer_metrics: BTreeMap::new(),
                },
            ],
            events: Vec::new(),
            offline_lens: BTreeMap::new(),
            warnings: 0,
            warning_messages: Vec::new(),
        };

        // Event for dropped Turn 2 n_gen=5 must NOT mis-join Turn 1's n_gen=5 (both turn_id and >1.0s dt reject it).
        let ev_with_turn = EventPin {
            t_mono_s: 5.48,
            n_gen: 5,
            turn_id: Some(2),
            kind: EventKind::Steering,
            label: "t2".into(),
            severity: 1,
            detail: String::new(),
        };
        assert_eq!(session.frame_index_for_event(&ev_with_turn), 1);

        // Even without turn_id, timestamp window (> 1.0s) prevents jumping back to Turn 1's n_gen=5.
        let ev_no_turn = EventPin {
            turn_id: None,
            ..ev_with_turn.clone()
        };
        assert_eq!(session.frame_index_for_event(&ev_no_turn), 1);

        // Even within 1.0s, explicit turn_id prevents cross-turn mis-join.
        let ev_close_other_turn = EventPin {
            t_mono_s: 0.90,
            n_gen: 5,
            turn_id: Some(2),
            kind: EventKind::ToolCall,
            label: "fast".into(),
            severity: 0,
            detail: String::new(),
        };
        assert_eq!(session.frame_index_for_event(&ev_close_other_turn), 1);

        // Same guard applies to merge_offline_lens.
        let merged = session.merge_offline_lens(vec![OfflineLensFrame {
            t_mono_s: 5.58,
            n_gen: 5,
            turn_id: Some(2),
            spoken_token: "t2_b".into(),
            lens_type: "logit_lens".into(),
            layers: BTreeMap::new(),
        }]);
        assert_eq!(merged, 1);
        assert!(session.offline_lens.contains_key(&2));
        assert!(!session.offline_lens.contains_key(&0));
    }

    #[test]
    fn write_session_dir_removes_stale_lens_and_sanitizes_non_finite_floats() {
        let mut session = FlightSession::synthetic_demo_session();
        let dir = temp_session_dir("stale-and-nan");

        // Write once WITH offline_lens present.
        session.write_session_dir(&dir).expect("initial write");
        assert!(dir.join(OFFLINE_LENS_FILE).is_file());

        // Inject NaN/Inf floats and clear offline_lens, then rewrite to same dir.
        session.frames[0].valence = Some(f32::NAN);
        session.frames[0].arousal = Some(f32::INFINITY);
        session.frames[0].turbulence = Some(f32::NEG_INFINITY);
        session.frames[0].layer_metrics.insert("bad".into(), Some(f32::NAN));
        session.events[0].t_mono_s = f64::NAN;
        session.offline_lens.clear();
        session.manifest.has_offline_lens = false;

        session.write_session_dir(&dir).expect("rewrite without lens");
        assert!(
            !dir.join(OFFLINE_LENS_FILE).exists(),
            "stale logit_lens_replay.jsonl must be removed when offline_lens is empty"
        );

        let reloaded = FlightSession::load_session_dir(&dir).expect("reload sanitized session");
        assert_eq!(reloaded.warnings, 0, "sanitized JSONL must reload with 0 warnings");
        assert!(!reloaded.has_offline_lens());
        assert_eq!(reloaded.manifest.schema, SCHEMA);
        assert_eq!(reloaded.manifest.non_finite_sanitized, 4);
        assert_eq!(reloaded.frames[0].valence, None);
        assert_eq!(reloaded.frames[0].arousal, None);
        assert_eq!(reloaded.frames[0].turbulence, None);
        assert_eq!(reloaded.frames[0].layer_metrics["bad"], None);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v1_archive_loads_and_record_bounded_tracks_drops() {
        let dir = temp_session_dir("v1-compat");
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join(MANIFEST_FILE),
            r#"{"schema":"tachibana/flight-recorder/v1","session_id":"legacy","model_id":"m","total_frames":1,"total_events":0,"duration_s":0.0,"has_offline_lens":false,"lens_type":"","metadata":{}}"#,
        )
        .unwrap();
        fs::write(
            dir.join(NEURAL_FILE),
            r#"{"t_mono_s":0.1,"ts_utc":"","n_gen":1,"turn_id":1,"token":"hi","in_think":false,"valence":0.25,"arousal":0.5,"turbulence":0.1,"suppression_gap":0.0,"layer_metrics":{"L0":1.25}}"#,
        )
        .unwrap();
        fs::write(dir.join(EVENTS_FILE), "").unwrap();

        let loaded = FlightSession::load_session_dir(&dir).expect("v1 archive must still load");
        assert_eq!(loaded.frames.len(), 1);
        assert_eq!(loaded.frames[0].valence, Some(0.25));
        assert_eq!(loaded.frames[0].layer_metrics["L0"], Some(1.25));

        let demo = FlightSession::synthetic_demo_session();
        let rec = FlightSession::record_bounded(
            "rec-1",
            "tiny-dense",
            "FP32",
            "p",
            demo.frames.clone(),
            demo.events.clone(),
            10,
            2,
            1,
            Some(0.0),
        );
        assert_eq!(rec.manifest.received_frames, demo.frames.len());
        assert_eq!(rec.manifest.written_frames, 10);
        assert_eq!(rec.manifest.dropped_summary, demo.frames.len() - 10);
        assert_eq!(rec.manifest.dropped_vectors, 2);
        assert_eq!(rec.manifest.bus_lagged, 1);
        assert_eq!(rec.manifest.noop_parity, Some(0.0));
        let _ = fs::remove_dir_all(&dir);
    }
}
