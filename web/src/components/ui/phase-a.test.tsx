import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, describe, expect, it, vi } from "vitest";
import { VIEW } from "../../gen/ids";
import {
  activeRouteOf,
  activeWebTabOf,
  getWorkbenchView,
  hintsForWebView,
  isWebRoute,
  listWebViews,
  registerWorkbenchView,
} from "../../shell/viewRegistry";
import { clearNotificationHistory, dismissToast, notifications } from "../../store/notifications";
import { status } from "../../store/store";
import { ActivityCenter } from "./ActivityCenter";
import { ClusterPill } from "./ClusterPill";
import { ErrorBoundary } from "./ErrorBoundary";
import { ToastStack } from "./ToastStack";

vi.mock("../../bus/client", () => ({
  call: vi.fn(async () => ({ runs: [], nodes: [] })),
}));

afterEach(() => {
  cleanup();
  clearNotificationHistory();
  for (const t of notifications.get().toasts) dismissToast(t.id);
});

describe("Phase A: Shell & Reliability Foundation", () => {
  it("resolves built-in and custom views through WorkbenchViewRegistry with per-view hints", () => {
    expect(isWebRoute("explore")).toBe(true);
    expect(isWebRoute("cluster")).toBe(true);
    expect(isWebRoute(VIEW.playground)).toBe(false);

    expect(activeWebTabOf({ webTab: null, exploreOpen: true })).toBe("explore");
    expect(activeRouteOf({ view: VIEW.lab, webTab: "security", exploreOpen: false })).toBe("security");
    expect(activeRouteOf({ view: VIEW.lab, webTab: null, exploreOpen: false })).toBe(VIEW.lab);

    expect(hintsForWebView("explore").some(([k]) => k === "R")).toBe(true);
    expect(hintsForWebView("security").some(([k]) => k === "⌘K")).toBe(true);
    expect(listWebViews("platform").map((v) => v.id)).toEqual(["cluster", "harness", "security"]);

    const unregister = registerWorkbenchView({
      id: "sae_explorer",
      title: "SAE Features",
      shortName: "SAE",
      key: "S",
      group: "research",
      kind: "web",
      tipTitle: "SAE Features",
      tipBody: "Sparse autoencoder feature browser",
      defaultInfo: "features",
      hints: [["F", "search features"]],
    });
    expect(getWorkbenchView("sae_explorer")?.title).toBe("SAE Features");
    expect(hintsForWebView("sae_explorer")).toEqual([["F", "search features"]]);
    unregister();
    expect(getWorkbenchView("sae_explorer")).toBeUndefined();
  });

  it("isolates runtime exceptions in ErrorBoundary and resets cleanly", () => {
    const spy = vi.spyOn(console, "error").mockImplementation(() => undefined);
    let shouldThrow = true;
    function FlakyPane() {
      if (shouldThrow) throw new Error("shader compile boom");
      return <div>healthy pane</div>;
    }

    const onHome = vi.fn();
    render(
      <ErrorBoundary label="3D Viewport" resetKey="a" onHome={onHome}>
        <FlakyPane />
      </ErrorBoundary>,
    );

    expect(screen.getByRole("alert")).toBeTruthy();
    expect(screen.getByText(/shader compile boom/)).toBeTruthy();

    shouldThrow = false;
    fireEvent.click(screen.getByRole("button", { name: "Retry 3D Viewport" }));
    expect(screen.getByText("healthy pane")).toBeTruthy();
    spy.mockRestore();
  });

  it("surfaces warn/error status messages in ToastStack and records all notices in history", () => {
    render(<ToastStack />);
    act(() => status("Routine info message"));
    expect(notifications.get().history[0]?.text).toBe("Routine info message");
    expect(screen.queryByText("Routine info message")).toBeNull();

    act(() => status("Cluster peer unreachable", "error"));
    expect(screen.getByRole("alert").textContent).toContain("Cluster peer unreachable");

    fireEvent.click(screen.getByRole("button", { name: "Dismiss notification" }));
    expect(screen.queryByText("Cluster peer unreachable")).toBeNull();
  });

  it("renders ActivityCenter and ClusterPill triggers cleanly inside QueryClientProvider", () => {
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={qc}>
        <ClusterPill />
        <ActivityCenter />
      </QueryClientProvider>,
    );
    expect(screen.getByRole("button", { name: /Cluster execution target: local/i })).toBeTruthy();
    expect(screen.getByRole("button", { name: /Activity and approvals/i })).toBeTruthy();
  });
});
