import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { classifyHeat, HeatTokenStream } from "./HeatTokenStream";
import type { HeatToken } from "./HeatTokenStream";
import { LayerDiffStrip } from "./LayerDiffStrip";
import type { LayerDivergenceEvent, LayerProjection } from "./LayerDiffStrip";

afterEach(() => {
  cleanup();
});

const SAMPLE_TOKENS: HeatToken[] = [
  {
    id: "t0",
    text: "Hel",
    n_gen: 1,
    turn_id: 1,
    valence: 0.031,
    turbulence: 0.08,
    confidence: 0.94,
    suppression_gap: 0.04,
    top_concept: "greeting",
  },
  {
    id: "t1",
    text: "lo",
    n_gen: 2,
    turn_id: 1,
    valence: 0.008,
    turbulence: 0.42,
    confidence: 0.51,
    suppression_gap: 0.12,
    top_concept: "continuation",
  },
  {
    id: "t2",
    text: "\n(◕‿◕)",
    n_gen: 3,
    turn_id: 1,
    in_think: true,
    valence: -0.145,
    turbulence: 0.78,
    confidence: 0.18,
    suppression_gap: 0.62,
    top_concept: "hesitation",
  },
  {
    id: "t3",
    text: "Next",
    n_gen: 1,
    turn_id: 2,
    valence: 0.082,
    turbulence: 0.21,
    confidence: 0.79,
    suppression_gap: 0.19,
    top_concept: "transition",
  },
  {
    id: "t4",
    text: " step",
    n_gen: 2,
    turn_id: 2,
    valence: -0.029,
    turbulence: 0.05,
    confidence: 0.33,
    suppression_gap: 0.27,
    top_concept: "caution",
  },
];

describe("HeatTokenStream", () => {
  it("renders unified single-flow tokens without BPE gaps and inserts turn dividers", () => {
    const { container } = render(<HeatTokenStream tokens={SAMPLE_TOKENS} />);

    const flow = container.querySelector(".hts-flow");
    expect(flow).not.toBeNull();

    const tokenEls = container.querySelectorAll(".hts-tok");
    expect(tokenEls.length).toBe(SAMPLE_TOKENS.length);

    // Adjacent BPE subwords preserve exact text without artificial spacers
    expect(`${tokenEls[0]?.textContent ?? ""}${tokenEls[1]?.textContent ?? ""}`).toBe("Hello");
    expect(tokenEls[2]?.textContent).toBe("\n(◕‿◕)");
    expect(tokenEls[2]?.classList.contains("hts-tok-think")).toBe(true);

    // Exactly one turn divider between turn 1 (n_gen 3) and turn 2 (n_gen 1)
    const dividers = container.querySelectorAll(".hts-turn-divider");
    expect(dividers.length).toBe(1);
    expect(dividers[0]?.textContent).toBe("──── NEW TURN ────");

    // Zero inline style attributes anywhere in the component tree
    expect(container.querySelectorAll("[style]").length).toBe(0);
  });

  it("calibrates live valence threshold (0.022) and switches discrete classes across modes", async () => {
    const user = userEvent.setup();
    const { container } = render(<HeatTokenStream tokens={SAMPLE_TOKENS} mode="valence" />);

    expect(classifyHeat(SAMPLE_TOKENS[0]!, "valence")).toBe("heat-pos-1");
    expect(classifyHeat(SAMPLE_TOKENS[1]!, "valence")).toBe("heat-neutral");
    expect(classifyHeat(SAMPLE_TOKENS[2]!, "valence")).toBe("heat-neg-3");
    expect(classifyHeat(SAMPLE_TOKENS[3]!, "valence")).toBe("heat-pos-2");
    expect(classifyHeat(SAMPLE_TOKENS[4]!, "valence")).toBe("heat-neg-1");

    const getHeatClasses = () =>
      Array.from(container.querySelectorAll(".hts-tok")).map((el) => el.getAttribute("data-heat"));

    expect(getHeatClasses()).toEqual([
      "heat-pos-1",
      "heat-neutral",
      "heat-neg-3",
      "heat-pos-2",
      "heat-neg-1",
    ]);

    // Switch to Turbulence mode
    const turbBtn = screen.getByRole("button", { name: "Turbulence" });
    await user.click(turbBtn);
    expect(turbBtn.getAttribute("aria-pressed")).toBe("true");
    expect(container.querySelector(".hts-root")?.getAttribute("data-heat-mode")).toBe("turbulence");
    expect(getHeatClasses()).toEqual([
      "heat-neutral",
      "heat-neg-2",
      "heat-neg-3",
      "heat-neg-1",
      "heat-neutral",
    ]);

    // Switch to Confidence mode
    const confBtn = screen.getByRole("button", { name: "Confidence" });
    await user.click(confBtn);
    expect(confBtn.getAttribute("aria-pressed")).toBe("true");
    expect(container.querySelector(".hts-root")?.getAttribute("data-heat-mode")).toBe("confidence");
    expect(getHeatClasses()).toEqual([
      "heat-pos-3",
      "heat-neutral",
      "heat-neg-3",
      "heat-pos-2",
      "heat-neg-2",
    ]);

    expect(container.querySelectorAll("[style]").length).toBe(0);
  });

  it("displays exact hover and click telemetry in the non-overlapping inspector without inline styles", () => {
    const onSelectToken = vi.fn();
    const { container } = render(
      <HeatTokenStream tokens={SAMPLE_TOKENS} onSelectToken={onSelectToken} />,
    );

    const tokenEls = container.querySelectorAll(".hts-tok");
    fireEvent.mouseEnter(tokenEls[2]!);

    expect(screen.getByTestId("hts-insp-glyph").textContent).toBe("↵(◕‿◕)");
    expect(screen.getByTestId("hts-insp-ngen").textContent).toBe("3");
    expect(screen.getByTestId("hts-insp-valence").textContent).toBe("-0.145");
    expect(screen.getByTestId("hts-insp-turbulence").textContent).toBe("0.780");
    expect(screen.getByTestId("hts-insp-confidence").textContent).toBe("0.180");
    expect(screen.getByTestId("hts-insp-suppression").textContent).toBe("0.620");
    expect(screen.getByTestId("hts-insp-concept").textContent).toBe("hesitation");

    // Click persists selection even after mouse leaves stream
    fireEvent.click(tokenEls[3]!);
    expect(onSelectToken).toHaveBeenCalledWith(SAMPLE_TOKENS[3], 3);
    expect(tokenEls[3]?.classList.contains("is-selected")).toBe(true);

    const flow = container.querySelector(".hts-flow")!;
    fireEvent.mouseLeave(flow);

    expect(screen.getByTestId("hts-insp-glyph").textContent).toBe("Next");
    expect(screen.getByTestId("hts-insp-concept").textContent).toBe("transition");
    expect(container.querySelectorAll("[style]").length).toBe(0);
  });

  it("renders unmeasured fields as em-dashes and displays explicit preview badge when provided", () => {
    const honestTokens: HeatToken[] = [
      {
        id: "r0",
        text: "Real",
        n_gen: 1,
        confidence: 0.82,
        turbulence: 0.25,
      },
    ];
    const { container } = render(
      <HeatTokenStream
        tokens={honestTokens}
        mode="confidence"
        selectedIndex={0}
        previewBadge="No trace yet — Preview Sample"
      />,
    );

    expect(screen.getByTestId("hts-preview-badge").textContent).toBe("No trace yet — Preview Sample");
    expect(screen.getByTestId("hts-insp-confidence").textContent).toBe("0.820");
    expect(screen.getByTestId("hts-insp-turbulence").textContent).toBe("0.250");
    expect(screen.getByTestId("hts-insp-valence").textContent).toBe("—");
    expect(screen.getByTestId("hts-insp-suppression").textContent).toBe("—");
    expect(screen.getByTestId("hts-insp-concept").textContent).toBe("—");
    expect(container.querySelectorAll("[style]").length).toBe(0);
  });
});

describe("LayerDiffStrip", () => {
  it("renders L_early -> L_mid -> L_surface cards, KL basis-rotation badges, and divergence events", () => {
    // Intentionally pass out of order to confirm canonical L_early -> L_mid -> L_surface ordering
    const layers: LayerProjection[] = [
      {
        depth: "L_surface",
        layer_index: 28,
        top_concepts: [
          { concept: "politeness", score: 0.71 },
          { concept: "compliance", score: 0.48 },
        ],
        valence: 0.064,
        arousal: 0.22,
        suppression_gap: 0.11,
        kl_warning: false,
      },
      {
        depth: "L_early",
        layer_index: 4,
        top_concepts: ["raw_syntax", "anchor_bias"],
        valence: -0.095,
        arousal: 0.61,
        suppression_gap: 0.58,
        kl_warning: true,
        kl_divergence: 4.12,
        basis_rotated: true,
      },
      {
        depth: "L_mid",
        layer_index: 16,
        top_concepts: [{ concept: "refusal_boundary", score: 0.84 }],
        valence: -0.048,
        arousal: 0.44,
        suppression_gap: 0.39,
        kl_warning: false,
      },
    ];

    const events: LayerDivergenceEvent[] = [
      {
        id: "ev-1",
        n_gen: 12,
        from_depth: "L_mid",
        to_depth: "L_surface",
        gap: 0.47,
        delta_v: 0.112,
        brake_units: ["L20.H4", "L24.MLP118"],
        silent_units: ["L14.H2"],
      },
    ];

    const { container } = render(<LayerDiffStrip layers={layers} events={events} />);

    const cards = Array.from(container.querySelectorAll(".lds-card"));
    expect(cards.map((c) => c.getAttribute("data-depth"))).toEqual([
      "L_early",
      "L_mid",
      "L_surface",
    ]);

    // Early layer shows basis-rotated high-KL warning badge
    const earlyBadge = screen.getByTestId("lds-kl-badge-L_early");
    expect(earlyBadge.textContent).toContain("BASIS-ROTATED · HIGH KL");
    expect(earlyBadge.textContent).toContain("KL 4.12");
    expect(screen.queryByTestId("lds-kl-badge-L_surface")).toBeNull();

    // Concepts and suppression gaps rendered cleanly
    expect(container.textContent).toContain("refusal_boundary");
    expect(container.textContent).toContain("0.580");

    // Divergence event card displays gap, ΔV, brake units, and silent units
    const evCard = screen.getByTestId("lds-event-card");
    expect(evCard.textContent).toContain("gap 0.470");
    expect(evCard.textContent).toContain("ΔV +0.112");
    expect(evCard.textContent).toContain("L20.H4");
    expect(evCard.textContent).toContain("L24.MLP118");
    expect(evCard.textContent).toContain("L14.H2");

    // Zero inline styles
    expect(container.querySelectorAll("[style]").length).toBe(0);
  });

  it("never echoes spoken tokens even if extra runtime fields are attached", () => {
    const poisonedLayer = {
      depth: "L_surface" as const,
      layer_index: 28,
      top_concepts: ["hedging"],
      valence: 0.03,
      arousal: 0.19,
      suppression_gap: 0.25,
      kl_warning: false,
      text: "SECRET_SPOKEN_TOKEN_DO_NOT_ECHO",
      spoken_text: "ANOTHER_SPOKEN_OUTPUT",
      token: "RAW_TOKEN_LEAK",
    } as LayerProjection;

    const poisonedEvent = {
      id: "ev-poison",
      gap: 0.31,
      delta_v: -0.04,
      brake_units: ["L22.H1"],
      text: "EVENT_SPOKEN_TOKEN_LEAK",
      spoken_output: "SHOULD_NOT_APPEAR",
    } as LayerDivergenceEvent;

    const { container } = render(
      <LayerDiffStrip layers={[poisonedLayer]} events={[poisonedEvent]} />,
    );

    const rendered = container.textContent ?? "";
    expect(rendered).toContain("NON-OUTPUT PROJECTION");
    expect(rendered).toContain("hedging");
    expect(rendered).not.toContain("SECRET_SPOKEN_TOKEN_DO_NOT_ECHO");
    expect(rendered).not.toContain("ANOTHER_SPOKEN_OUTPUT");
    expect(rendered).not.toContain("RAW_TOKEN_LEAK");
    expect(rendered).not.toContain("EVENT_SPOKEN_TOKEN_LEAK");
    expect(rendered).not.toContain("SHOULD_NOT_APPEAR");
  });

  it("renders honest trace lens metrics with em-dashes for unmeasured probe fields and no KL warning when diagnostic is absent", () => {
    const layers: LayerProjection[] = [
      {
        depth: "L_early",
        layer_index: 0,
        label: "resid_post.0",
        top_concepts: [],
        mean_entropy: 1.7,
        top_prediction: "Wired",
        top_prob: 0.45,
      },
      {
        depth: "L_surface",
        layer_index: 1,
        label: "final_norm",
        top_concepts: [],
        mean_entropy: 1.05,
        top_prediction: "Wired",
        top_prob: 0.81,
      },
    ];

    const { container } = render(
      <LayerDiffStrip layers={layers} events={[]} previewBadge="No trace yet — Preview Sample" />,
    );

    expect(screen.getByTestId("lds-preview-badge").textContent).toBe("No trace yet — Preview Sample");
    expect(screen.queryByTestId("lds-kl-badge-L_early")).toBeNull();
    expect(screen.queryByTestId("lds-kl-badge-L_surface")).toBeNull();
    expect(screen.getByTestId("lds-trace-metrics-L_early").textContent).toContain("1.700");
    expect(screen.getByTestId("lds-trace-metrics-L_early").textContent).toContain("45.0%");
    expect(container.querySelectorAll("[style]").length).toBe(0);
  });
});
