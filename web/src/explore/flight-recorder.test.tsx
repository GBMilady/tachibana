import { useState } from "react";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  buildSyntheticDemoSession,
  FlightRecorderBar,
  type FlightSession,
} from "./FlightRecorderBar";

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

function renderDemo(overrides?: Partial<FlightSession>) {
  const base = buildSyntheticDemoSession();
  const session: FlightSession = overrides ? { ...base, ...overrides } : base;
  const onSeek = vi.fn();
  const utils = render(<FlightRecorderBar session={session} onSeek={onSeek} />);
  return { session, onSeek, ...utils };
}

describe("FlightRecorderBar", () => {
  it("toggles playback via Play/Pause button and Space key while advancing frames", () => {
    vi.useFakeTimers();
    renderDemo();

    const playBtn = screen.getByRole("button", { name: "Play replay" });
    expect(playBtn.getAttribute("aria-pressed")).toBe("false");
    expect(screen.getByText(/frame 1\/24/)).toBeTruthy();

    // Start playback via button click
    fireEvent.click(playBtn);
    const pauseBtn = screen.getByRole("button", { name: "Pause replay" });
    expect(pauseBtn.getAttribute("aria-pressed")).toBe("true");

    // 1× speed advances every 320ms
    act(() => {
      vi.advanceTimersByTime(650);
    });
    expect(screen.getByText(/frame 3\/24/)).toBeTruthy();

    // Pause via Space keyboard shortcut
    fireEvent.keyDown(window, { key: " ", code: "Space" });
    expect(screen.getByRole("button", { name: "Play replay" }).getAttribute("aria-pressed")).toBe("false");

    // Ensure playback stays paused after advancing timers
    act(() => {
      vi.advanceTimersByTime(1000);
    });
    expect(screen.getByText(/frame 3\/24/)).toBeTruthy();
  });

  it("steps tokens by ±1 and ±10 via buttons, keyboard arrows, and range scrubber, while ignoring focused inputs", () => {
    const { onSeek } = renderDemo();

    // Button ±1 and ±10
    fireEvent.click(screen.getByRole("button", { name: "Step forward 1 token" }));
    expect(screen.getByText(/frame 2\/24/)).toBeTruthy();
    expect(onSeek).toHaveBeenLastCalledWith(1, expect.objectContaining({ n_gen: 2 }));

    fireEvent.click(screen.getByRole("button", { name: "Step forward 10 tokens" }));
    expect(screen.getByText(/frame 12\/24/)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Step back 1 token" }));
    expect(screen.getByText(/frame 11\/24/)).toBeTruthy();

    // Keyboard Shift+ArrowLeft (-10) and ArrowRight (+1)
    fireEvent.keyDown(window, { key: "ArrowLeft", shiftKey: true });
    expect(screen.getByText(/frame 1\/24/)).toBeTruthy();

    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(screen.getByText(/frame 2\/24/)).toBeTruthy();

    // Scrubber range input direct seek
    const scrubber = screen.getByRole("slider", { name: "Flight recorder playhead" });
    fireEvent.change(scrubber, { target: { value: "9" } });
    expect(screen.getByText(/frame 10\/24/)).toBeTruthy();

    // Focused external input must NOT trigger keyboard shortcuts
    const extInput = document.createElement("input");
    document.body.appendChild(extInput);
    extInput.focus();
    fireEvent.keyDown(extInput, { key: "ArrowRight" });
    fireEvent.keyDown(extInput, { key: " ", code: "Space" });
    expect(screen.getByText(/frame 10\/24/)).toBeTruthy();
    expect(screen.getByRole("button", { name: "Play replay" }).getAttribute("aria-pressed")).toBe("false");
    extInput.remove();
  });

  it("switches replay speed pills and adjusts playback cadence", () => {
    vi.useFakeTimers();
    renderDemo();

    const pill1x = screen.getByRole("button", { name: "1×" });
    const pill4x = screen.getByRole("button", { name: "4×" });
    const pill025x = screen.getByRole("button", { name: "0.25×" });

    expect(pill1x.getAttribute("aria-pressed")).toBe("true");
    expect(pill4x.getAttribute("aria-pressed")).toBe("false");

    fireEvent.click(pill4x);
    expect(pill4x.getAttribute("aria-pressed")).toBe("true");
    expect(pill1x.getAttribute("aria-pressed")).toBe("false");

    // Start playing at 4× (80ms per frame -> 320ms advances 4 frames: 1 -> 5)
    fireEvent.click(screen.getByRole("button", { name: "Play replay" }));
    act(() => {
      vi.advanceTimersByTime(325);
    });
    expect(screen.getByText(/frame 5\/24/)).toBeTruthy();

    // Switch to 0.25× (1280ms per frame -> 400ms should not advance yet)
    fireEvent.click(pill025x);
    expect(pill025x.getAttribute("aria-pressed")).toBe("true");
    act(() => {
      vi.advanceTimersByTime(400);
    });
    expect(screen.getByText(/frame 5\/24/)).toBeTruthy();
  });

  it("navigates across Steering, Relief, Tool, Suppression, and Prev/Next event pins", () => {
    renderDemo();

    // Jump to Steering (frame index 5 -> frame 6/24)
    fireEvent.click(screen.getByRole("button", { name: /Jump to Steering event/ }));
    expect(screen.getByText(/frame 6\/24/)).toBeTruthy();
    expect(screen.getByText("STEER α=0.10")).toBeTruthy();

    // Jump to Suppression (frame index 8 -> frame 9/24)
    fireEvent.click(screen.getByRole("button", { name: /Jump to Suppression event/ }));
    expect(screen.getByText(/frame 9\/24/)).toBeTruthy();
    expect(screen.getByText("GAP 0.36")).toBeTruthy();

    // Jump to Tool (frame index 14 -> frame 15/24)
    fireEvent.click(screen.getByRole("button", { name: /Jump to Tool event/ }));
    expect(screen.getByText(/frame 15\/24/)).toBeTruthy();
    expect(screen.getByText("read_status")).toBeTruthy();

    // Jump to Relief (frame index 19 -> frame 20/24)
    fireEvent.click(screen.getByRole("button", { name: /Jump to Relief event/ }));
    expect(screen.getByText(/frame 20\/24/)).toBeTruthy();
    expect(screen.getByText("RELIEF T2")).toBeTruthy();

    // Next Pin -> Checkpoint (frame index 22 -> frame 23/24)
    fireEvent.click(screen.getByRole("button", { name: "Next event pin" }));
    expect(screen.getByText(/frame 23\/24/)).toBeTruthy();
    expect(screen.getByText("CKPT #1")).toBeTruthy();

    // Prev Pin -> back to Relief (frame 20/24)
    fireEvent.click(screen.getByRole("button", { name: "Previous event pin" }));
    expect(screen.getByText(/frame 20\/24/)).toBeTruthy();
  });

  it("displays offline lens emergence badge and per-layer predictions on enriched frames", () => {
    renderDemo();

    // Frame 0 has no offline lens entry
    expect(screen.queryByLabelText("Offline lens emergence")).toBeNull();

    // Jump to Steering (frame index 5) which carries a tuned_lens enrichment record
    fireEvent.click(screen.getByRole("button", { name: /Jump to Steering event/ }));
    const lensStrip = screen.getByLabelText("Offline lens emergence");
    expect(lensStrip.textContent).toContain("tuned_lens_v1");
    expect(lensStrip.textContent).toContain("emerges @ L12 (54%)");
    expect(lensStrip.textContent).toContain("L4");
    expect(lensStrip.textContent).toContain("L24");
    expect(lensStrip.textContent).toContain("91%");
  });

  it("labels built-in synthetic demo with a DEMO badge and omits it for real sessions", () => {
    renderDemo();
    expect(screen.getByTestId("fr-demo-badge").textContent).toBe("DEMO");

    cleanup();
    const realSession = buildSyntheticDemoSession();
    realSession.manifest = {
      ...realSession.manifest,
      session_id: "real-run-042",
      model_id: "lain-moe-16m",
      metadata: {},
    };
    render(<FlightRecorderBar session={realSession} />);
    expect(screen.queryByTestId("fr-demo-badge")).toBeNull();
  });

  it("never triggers React update-during-render warnings when onSeek updates parent state during playback", () => {
    vi.useFakeTimers();
    const errSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    try {
      function StatefulHost() {
        const [step, setStep] = useState(0);
        const [session] = useState(() => buildSyntheticDemoSession());
        return (
          <div>
            <span data-testid="parent-step">{step}</span>
            <FlightRecorderBar session={session} onSeek={(idx) => setStep(idx)} />
          </div>
        );
      }

      render(<StatefulHost />);
      fireEvent.click(screen.getByRole("button", { name: "Play replay" }));
      act(() => {
        vi.advanceTimersByTime(970);
      });
      expect(Number(screen.getByTestId("parent-step").textContent)).toBeGreaterThanOrEqual(2);
      expect(errSpy).not.toHaveBeenCalled();
    } finally {
      errSpy.mockRestore();
    }
  });

  it("does not hijack Space key when focus is on a button, tab, or interactive control", () => {
    renderDemo();
    const playBtn = screen.getByRole("button", { name: "Play replay" });
    expect(playBtn.getAttribute("aria-pressed")).toBe("false");

    const extBtn = document.createElement("button");
    extBtn.textContent = "Other Control";
    document.body.appendChild(extBtn);
    extBtn.focus();
    fireEvent.keyDown(extBtn, { key: " ", code: "Space" });
    expect(playBtn.getAttribute("aria-pressed")).toBe("false");
    extBtn.remove();

    const extTab = document.createElement("div");
    extTab.setAttribute("role", "tab");
    extTab.tabIndex = 0;
    document.body.appendChild(extTab);
    extTab.focus();
    fireEvent.keyDown(extTab, { key: " ", code: "Space" });
    expect(playBtn.getAttribute("aria-pressed")).toBe("false");
    extTab.remove();
  });
});
