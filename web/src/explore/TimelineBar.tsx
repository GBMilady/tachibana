// Bottom Replay, Slow Speed, & Front-to-Back Glide Bar:
// - Ultra-slow precision speeds (0.05x, 0.1x, 0.2x, 0.35x, 0.5x, 1x, 2x)
// - Play Style toggle: `Glide` (continuous 60fps neuron-by-neuron front-to-back flight)
//   vs `Token` (step-by-step sequence replay)
// - Smooth Front-to-Back Traversal scrubber (`embed` -> `L0..LN` -> `final_norm`) + discrete depth isolate
// - Interactive Token Ribbon colored by prompt / generated / base-vs-steered divergence

import { useEffect } from "react";
import { ScrollCue } from "../components/ui/ScrollCue";
import { TextButton } from "../controls/TextButton";
import { useStore } from "../store/store";
import { explore, patchExplore } from "./store";

const SPEEDS = [
  { v: 0.05, label: "0.05×" },
  { v: 0.1, label: "0.1×" },
  { v: 0.2, label: "0.2×" },
  { v: 0.35, label: "0.35×" },
  { v: 0.5, label: "0.5×" },
  { v: 1, label: "1×" },
  { v: 2, label: "2×" },
];

export function TimelineBar() {
  const s = useStore(explore);
  const steps = s.report?.steps ?? [];
  const totalSteps = steps.length || s.liveFrames.length;
  const depths = s.report?.depths ?? [];
  const clampedStep = Math.min(s.step, Math.max(0, totalSteps - 1));

  // Token-step timer loop (when playStyle === "token"; "glide" is driven at 60fps in Viewport3D!)
  useEffect(() => {
    if (!s.playing || s.playStyle !== "token" || totalSteps <= 1) return;
    // Calibrated slower base: 1x = 900ms/token, 0.2x = 4.5s/token, 0.05x = 18s/token
    const ms = Math.max(120, Math.round(900 / Math.max(0.05, s.speed)));
    const timer = setInterval(() => {
      explore.set((cur) => {
        const maxIdx = Math.max(0, (cur.report?.steps.length ?? cur.liveFrames.length) - 1);
        if (cur.step >= maxIdx) {
          if (cur.loop) return { ...cur, step: 0, traverseT: 1 };
          return { ...cur, playing: false };
        }
        return { ...cur, step: cur.step + 1, traverseT: 1 };
      });
    }, ms);
    return () => clearInterval(timer);
  }, [s.playing, s.playStyle, s.speed, totalSteps]);

  const curDepthIdx = depths.length
    ? Math.min(depths.length - 1, Math.round(s.traverseT * Math.max(0, depths.length - 1)))
    : 0;
  const glideLabel = depths.length ? (depths[curDepthIdx] ?? "").replace("resid_post.", "L") : "—";

  const onPlayToggle = () => {
    if (!s.playing && s.playStyle === "glide" && s.traverseT >= 0.98) {
      patchExplore({ playing: true, traverseT: 0.0 });
    } else {
      patchExplore({ playing: !s.playing });
    }
  };

  return (
    <div className="x3d-timeline" aria-label="Replay and layer traversal controls">
      <div className="x3d-transport">
        <TextButton
          className="small"
          label="Previous token"
          disabled={totalSteps <= 1}
          onPress={() => patchExplore({ step: Math.max(0, clampedStep - 1), playing: false })}
        >
          ◂
        </TextButton>
        <TextButton
          className="small"
          pressed={s.playing}
          disabled={totalSteps < 1}
          onPress={onPlayToggle}
        >
          {s.playing ? "Pause" : "Play"}
        </TextButton>
        <TextButton
          className="small"
          label="Next token"
          disabled={totalSteps <= 1}
          onPress={() => patchExplore({ step: Math.min(totalSteps - 1, clampedStep + 1), playing: false })}
        >
          ▸
        </TextButton>
        {totalSteps > 0 ? (
          <span className="mono muted x3d-step-count">
            {clampedStep + 1}/{totalSteps}
          </span>
        ) : null}
        <TextButton className="small" pressed={s.loop} onPress={() => patchExplore({ loop: !s.loop })}>
          Loop
        </TextButton>
        <span className="x3d-sep" />
        <TextButton
          className="small"
          pressed={s.playStyle === "glide"}
          onPress={() => patchExplore({ playStyle: "glide" })}
        >
          Glide
        </TextButton>
        <TextButton
          className="small"
          pressed={s.playStyle === "token"}
          onPress={() => patchExplore({ playStyle: "token", traverseT: 1 })}
        >
          Token
        </TextButton>
        <div className="x3d-traverse">
          <select
            className="x3d-select small mono x3d-speed"
            aria-label="Replay speed"
            value={s.speed}
            onChange={(e) => patchExplore({ speed: Number(e.target.value) })}
          >
            {SPEEDS.map((sp) => (
              <option key={sp.v} value={sp.v}>
                {sp.label}
              </option>
            ))}
          </select>
          <label className="x3d-depth-scrub">
            <span className="muted">Depth</span>
            <input
              type="range"
              min={0}
              max={1}
              step={0.005}
              disabled={!depths.length}
              value={s.traverseT}
              onChange={(e) => patchExplore({ traverseT: Number(e.target.value), playing: false })}
            />
            <span className="mono x3d-depth-val">
              {glideLabel}
            </span>
          </label>
        </div>
      </div>

      {/* Interactive Token Ribbon (follows the step as it replays) */}
      {totalSteps > 0 ? (
      <ScrollCue trackClassName="x3d-ribbon" surface="surface" role="listbox" ariaLabel="Token timeline" follow={clampedStep}>
        {steps.length > 0 ? (
          steps.map((st, idx) => {
            const active = idx === clampedStep;
            const cls = [
              "x3d-tok",
              st.is_generated ? "gen" : "prm",
              st.diverged ? "div" : "",
              active ? "active" : "",
            ]
              .filter(Boolean)
              .join(" ");
            return (
              <button
                key={idx}
                type="button"
                role="option"
                aria-selected={active}
                className={cls}
                title={`Step ${idx} (#${st.token})${st.kl_from_base !== undefined ? ` · KL ${st.kl_from_base.toFixed(4)}` : ""}`}
                onClick={() => patchExplore({ step: idx, playing: false })}
              >
                {st.piece.replace(/\n/g, "↵") || "·"}
              </button>
            );
          })
        ) : (
          s.liveFrames.map((fr, idx) => (
            <button
              key={idx}
              type="button"
              role="option"
              aria-selected={idx === clampedStep}
              className={`x3d-tok ${fr.is_generated ? "gen" : "prm"} ${idx === clampedStep ? "active" : ""}`}
              onClick={() => patchExplore({ step: idx })}
            >
              {fr.piece.replace(/\n/g, "↵") || "·"}
            </button>
          ))
        )}
      </ScrollCue>
      ) : null}
    </div>
  );
}
