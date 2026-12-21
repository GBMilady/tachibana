import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import * as THREE from "three";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { buildDemoHybrid40L, HybridAnatomyPanel, validHybridSitesForLayer } from "./HybridAnatomyPanel";
import { buildHybridAnatomyScene, HYBRID_SCENE_BG } from "./scenes/hybrid";

describe("HybridAnatomyPanel & 3D Hybrid Scene", () => {
  let errSpy: ReturnType<typeof vi.spyOn>;
  let warnSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    errSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
  });

  afterEach(() => {
    cleanup();
    expect(errSpy).not.toHaveBeenCalled();
    expect(warnSpy).not.toHaveBeenCalled();
    errSpy.mockRestore();
    warnSpy.mockRestore();
  });

  it("renders the 40-layer hybrid map with all summary badges and 40 layer bands", () => {
    const map = buildDemoHybrid40L();
    render(<HybridAnatomyPanel anatomy={map} />);

    const badges = screen.getByRole("list", { name: "Hybrid anatomy badges" });
    expect(within(badges).getByText(/GDN\/SSM: 30/)).toBeTruthy();
    expect(within(badges).getByText(/SparseAttn: 10/)).toBeTruthy();
    expect(within(badges).getByText(/Dense: 0/)).toBeTruthy();
    expect(within(badges).getByText(/PLE: 1/)).toBeTruthy();
    expect(within(badges).getByText(/HC streams: 4/)).toBeTruthy();
    expect(within(badges).getByText(/Shared\+Routed MoE: 40L shared \+ 64E top-8/)).toBeTruthy();

    const ribbon = screen.getByRole("listbox", { name: "Hybrid layer bands" });
    const options = within(ribbon).getAllByRole("option");
    expect(options).toHaveLength(40);
    expect(options[0]?.textContent).toContain("L0 GDN +PLE");
    expect(options[3]?.textContent).toContain("L3 QSA");
    expect(options[39]?.textContent).toContain("L39 QSA");
  });

  it("inspects mixer, PLE, MoE, and valid hybrid site names when selecting layers", () => {
    const onSelectLayer = vi.fn();
    const onSelectSite = vi.fn();
    render(<HybridAnatomyPanel onSelectLayer={onSelectLayer} onSelectSite={onSelectSite} />);

    // Default L0 is GDN/SSM with PLE active
    expect(screen.getByTestId("selected-layer-heading").textContent).toContain("L0 · GDN/SSM (state=128, conv=4)");
    const sitesList = screen.getByRole("list", { name: "Valid hybrid sites" });
    expect(within(sitesList).getByRole("button", { name: "ple.0" })).toBeTruthy();
    expect(within(sitesList).getByRole("button", { name: "ssm_state.0.0" })).toBeTruthy();
    expect(within(sitesList).getByRole("button", { name: "ssm_gate.0" })).toBeTruthy();
    expect(within(sitesList).getByRole("button", { name: "shared_ffn.0" })).toBeTruthy();
    expect(within(sitesList).getByRole("button", { name: "routed_expert.0.0" })).toBeTruthy();
    expect(within(sitesList).queryByRole("button", { name: "qsa_indexer.0" })).toBeNull();

    // Click L3 (SparseAttn/QSA, no PLE)
    const ribbon = screen.getByRole("listbox", { name: "Hybrid layer bands" });
    fireEvent.click(within(ribbon).getByRole("option", { name: "L3 QSA" }));
    expect(onSelectLayer).toHaveBeenCalledWith(3);
    expect(screen.getByTestId("selected-layer-heading").textContent).toContain("L3 · SparseAttn/QSA (top_k_blocks=16)");

    const l3Sites = screen.getByRole("list", { name: "Valid hybrid sites" });
    const qsaBtn = within(l3Sites).getByRole("button", { name: "qsa_indexer.3" });
    fireEvent.click(qsaBtn);
    expect(onSelectSite).toHaveBeenCalledWith("qsa_indexer.3");
    expect(within(l3Sites).queryByRole("button", { name: "ple.3" })).toBeNull();
    expect(within(l3Sites).queryByRole("button", { name: "ssm_gate.3" })).toBeNull();
  });

  it("filters Hyper-Connection streams cleanly across All | C0..C3", () => {
    const onSelectStream = vi.fn();
    render(<HybridAnatomyPanel onSelectStream={onSelectStream} />);

    const streamGroup = screen.getByRole("group", { name: "Stream filter controls" });
    const allBtn = within(streamGroup).getByRole("button", { name: "All" });
    const c2Btn = within(streamGroup).getByRole("button", { name: "C2" });

    expect(allBtn.getAttribute("aria-pressed")).toBe("true");
    const sitesList = screen.getByRole("list", { name: "Valid hybrid sites" });
    expect(within(sitesList).getByRole("button", { name: "hc_stream.0.0" })).toBeTruthy();
    expect(within(sitesList).getByRole("button", { name: "hc_stream.0.2" })).toBeTruthy();
    expect(within(sitesList).getByRole("button", { name: "hc_stream.0.3" })).toBeTruthy();

    fireEvent.click(c2Btn);
    expect(onSelectStream).toHaveBeenCalledWith(2);
    expect(c2Btn.getAttribute("aria-pressed")).toBe("true");
    expect(allBtn.getAttribute("aria-pressed")).toBe("false");

    const filteredSites = screen.getByRole("list", { name: "Valid hybrid sites" });
    expect(within(filteredSites).getByRole("button", { name: "hc_stream.0.2" })).toBeTruthy();
    expect(within(filteredSites).queryByRole("button", { name: "hc_stream.0.0" })).toBeNull();
    expect(within(filteredSites).queryByRole("button", { name: "hc_stream.0.1" })).toBeNull();
    expect(within(filteredSites).queryByRole("button", { name: "hc_stream.0.3" })).toBeNull();

    // Restore All
    fireEvent.click(allBtn);
    expect(onSelectStream).toHaveBeenCalledWith(null);
    expect(within(screen.getByRole("list", { name: "Valid hybrid sites" })).getByRole("button", { name: "hc_stream.0.0" })).toBeTruthy();
  });

  it("builds, updates, and disposes the 3D Hybrid Anatomy scene on an obsidian-black background with zero leaks", () => {
    const map = buildDemoHybrid40L();
    const handle = buildHybridAnatomyScene({ anatomy: map, selectedLayer: 3, activeStream: null });

    expect(handle.backgroundHex).toBe(HYBRID_SCENE_BG);
    expect(handle.backgroundHex).toBe(0x020408);
    expect(handle.root).toBeInstanceOf(THREE.Group);
    expect(handle.animatedMaterials.length).toBeGreaterThanOrEqual(5); // 4 HC rails + 1 shared-expert spine
    expect(handle.pickables.length).toBe(41); // 40 layer bands + 1 routed MoE InstancedMesh

    const pleMarker = handle.root.getObjectByName("ple-marker-0");
    expect(pleMarker).toBeTruthy();
    expect(handle.root.getObjectByName("shared-expert-spine")).toBeTruthy();
    expect(handle.root.getObjectByName("hc-stream-rail-3")).toBeTruthy();
    expect(handle.root.getObjectByName("routed-moe-clusters")).toBeTruthy();

    const instancedMeshes: THREE.InstancedMesh[] = [];
    handle.root.traverse((obj) => {
      if (obj instanceof THREE.InstancedMesh) instancedMeshes.push(obj);
    });
    expect(instancedMeshes.length).toBeGreaterThanOrEqual(2);
    const instDisposeSpies = instancedMeshes.map((im) => vi.spyOn(im, "dispose"));

    handle.update({ elapsedSec: 1.5, streamEnergy: [0.9, 0.3, 0.8, 0.4], activeLayer: 7, activeStream: 2 });
    expect(handle.animatedMaterials[0]?.uniforms.uTime?.value).toBeCloseTo(1.5, 5);

    handle.dispose();
    for (const spy of instDisposeSpies) {
      expect(spy).toHaveBeenCalledTimes(1);
    }
    expect(handle.animatedMaterials).toHaveLength(0);
    expect(handle.pickables).toHaveLength(0);
    expect(handle.instanceMeta.size).toBe(0);

    // Double-dispose is a safe no-op.
    handle.dispose();
  });

  it("shows DEMO — 40L Hybrid Reference badge only when displaying demo anatomy", () => {
    render(<HybridAnatomyPanel />);
    expect(screen.getByTestId("hybrid-demo-badge").textContent).toBe("DEMO — 40L Hybrid Reference");

    cleanup();
    const map = buildDemoHybrid40L();
    render(<HybridAnatomyPanel anatomy={map} isDemo={false} />);
    expect(screen.queryByTestId("hybrid-demo-badge")).toBeNull();
  });

  it("generates accurate validHybridSitesForLayer across mixer types", () => {
    const map = buildDemoHybrid40L();
    const l0All = validHybridSitesForLayer(map.layers[0]!, null);
    expect(l0All).toEqual([
      "hc_stream.0.0",
      "hc_stream.0.1",
      "hc_stream.0.2",
      "hc_stream.0.3",
      "ssm_state.0.0",
      "ssm_gate.0",
      "ple.0",
      "shared_ffn.0",
      "routed_expert.0.0",
    ]);

    const l3Stream1 = validHybridSitesForLayer(map.layers[3]!, 1);
    expect(l3Stream1).toEqual([
      "hc_stream.3.1",
      "qsa_indexer.3",
      "shared_ffn.3",
      "routed_expert.3.0",
    ]);
  });
});
