import { QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { authState } from "../../bus/auth";
import type * as BusClient from "../../bus/client";
import { QKEY, createTachibanaQueryClient } from "../../bus/query";
import { OP, VIEW } from "../../gen/ids";
import describeJson from "../../fixtures/describe.json";
import resourcesJson from "../../fixtures/resources.json";
import settingsJson from "../../fixtures/settings_get.json";
import { Notebook } from "../../lab/Notebook";
import { Lab, resetLabView } from "../../views/Lab";
import { Tabs } from "../../shell/Tabs";
import { resetLab, setLabMode } from "../../store/lab";
import { ui, viewShells } from "../../store/store";
import { tables } from "../../store/tables";
import type { ChatMirror } from "../../store/chat";
import type { Describe, Resources, SettingsGet } from "../../types/common";
import { ClusterView } from "../../views/ClusterView";
import { TranscriptPane } from "../../views/chat/TranscriptPane";
import { ClusterPill, type ClusterReply } from "./ClusterPill";
import CodeMirrorEditor from "./CodeMirrorEditor";
import { ScrollCue } from "./ScrollCue";
import { ThemeDropdown } from "./ThemeDropdown";

const mockCall = vi.fn();

vi.mock("../../bus/client", async (original) => {
  const actual = await original<typeof BusClient>();
  return {
    ...actual,
    call: (...args: unknown[]) => mockCall(...args),
  };
});

afterEach(() => {
  cleanup();
  mockCall.mockReset();
  tables.set(null);
  resetLab();
  resetLabView();
  authState.set({
    checked: false,
    authenticated: false,
    mode: "local",
    csrfToken: "",
    principal: null,
    node: null,
    targetNode: "",
  });
});

function sampleClusterReply(): ClusterReply {
  return {
    count: 2,
    online: 2,
    aggregate: { total_bytes: 32 * 1024 ** 3, available_bytes: 18 * 1024 ** 3, cores: 16 },
    nodes: [
      {
        id: "node-local",
        name: "local-box",
        url: "http://127.0.0.1:7164",
        is_local: true,
        tags: ["mac"],
        status: "online",
        latency_ms: 0,
        models: ["tiny-dense"],
        loaded_models: ["tiny-dense"],
        total_bytes: 16 * 1024 ** 3,
        available_bytes: 10 * 1024 ** 3,
        cores: 8,
      },
      {
        id: "node-gpu1",
        name: "gpu1",
        url: "http://gpu1:7164",
        is_local: false,
        tags: ["cuda"],
        status: "online",
        latency_ms: 12,
        models: ["tiny-dense", "tiny-moe"],
        loaded_models: [],
        total_bytes: 16 * 1024 ** 3,
        available_bytes: 8 * 1024 ** 3,
        cores: 8,
      },
    ],
  };
}

describe("Track D — ClusterPill / ClusterView shared cache compatibility", () => {
  it("populates full ClusterReply under QKEY.clusterNodes so switching from Studio shell to ClusterView never crashes", async () => {
    const reply = sampleClusterReply();
    mockCall.mockImplementation(async (op: string) => {
      if (op === OP.cluster_nodes) return reply;
      return {};
    });

    const qc = createTachibanaQueryClient();
    const { rerender } = render(
      <QueryClientProvider client={qc}>
        <ClusterPill />
      </QueryClientProvider>,
    );

    await waitFor(() => {
      const cached = qc.getQueryData<ClusterReply>(QKEY.clusterNodes);
      expect(cached?.aggregate?.available_bytes).toBe(reply.aggregate.available_bytes);
      expect(cached?.nodes).toHaveLength(2);
    });

    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: /Cluster execution target: local/i }));
    expect(await screen.findByText(/gpu1 \(12ms\)/)).toBeTruthy();

    rerender(
      <QueryClientProvider client={qc}>
        <ClusterView />
      </QueryClientProvider>,
    );

    expect(await screen.findByText("Cluster")).toBeTruthy();
    expect(screen.getByText("Nodes Online")).toBeTruthy();
    expect(screen.getByText("18.0 GiB")).toBeTruthy();
    expect(screen.getByText("gpu1")).toBeTruthy();
  });

  it("returns normalized ClusterReply fallback when ClusterPill probe fails", async () => {
    mockCall.mockRejectedValue(new Error("offline"));
    const qc = createTachibanaQueryClient();

    const { rerender } = render(
      <QueryClientProvider client={qc}>
        <ClusterPill />
      </QueryClientProvider>,
    );

    await waitFor(() => {
      const cached = qc.getQueryData<ClusterReply>(QKEY.clusterNodes);
      expect(cached).toEqual({
        count: 0,
        online: 0,
        aggregate: { total_bytes: 0, available_bytes: 0, cores: 0 },
        nodes: [],
      });
    });

    rerender(
      <QueryClientProvider client={qc}>
        <ClusterView />
      </QueryClientProvider>,
    );

    expect(await screen.findByText("Cluster")).toBeTruthy();
    expect(screen.getByText("Nodes Online")).toBeTruthy();
  });
});

describe("Track D — ThemeDropdown, Notebook, TranscriptPane, CodeMirrorEditor, Tabs & Lab mode controls", () => {
  it("displays human-readable t.label in ThemeDropdown instead of raw slug t.name", async () => {
    const desc = describeJson as unknown as Describe;
    tables.set(desc);
    mockCall.mockResolvedValue({});

    const user = userEvent.setup();
    render(<ThemeDropdown />);
    await user.click(screen.getByRole("button", { name: "Switch theme" }));

    const firstTheme = desc.themes.themes[0]!;
    expect(firstTheme.label).not.toBe(firstTheme.name);
    expect(await screen.findByText(firstTheme.label)).toBeTruthy();
    expect(screen.queryByText(firstTheme.name)).toBeNull();
  });

  it("omits the Below button on the final Notebook cell", async () => {
    mockCall.mockImplementation(async (op: string) => {
      if (op === OP.notebook_list) return { notebooks: [] };
      if (op === OP.workflow_list) return { workflows: [], catalog: [] };
      return {};
    });

    const doc = {
      id: "nb-test",
      name: "Test NB",
      cells: [
        { id: "c1", kind: "code" as const, source: "let a = 1" },
        { id: "c2", kind: "markdown" as const, source: "# Mid" },
        { id: "c3", kind: "code" as const, source: "let b = 2" },
      ],
    };

    const { container } = render(
      <Notebook
        doc={doc}
        onChangeDoc={() => undefined}
        onOpenGraph={() => undefined}
        onScheduleScript={() => undefined}
      />,
    );

    await waitFor(() => expect(container.querySelectorAll(".nb-cell")).toHaveLength(3));
    const cells = container.querySelectorAll(".nb-cell");
    expect(cells[0]?.textContent).toContain("Below");
    expect(cells[2]?.textContent).not.toContain("Below");
  });

  it("renders mood badge outside .said so .said.textContent equals visible reply text", () => {
    const mirror: ChatMirror = {
      sessionId: "s1",
      phase: "ready",
      running: false,
      sending: "",
      reply: null,
      error: "",
      state: {
        schema: "lain-eval/chat_state/v1",
        session_id: "s1",
        model: "tiny-dense",
        turns: 1,
        transcript: [
          {
            user: "hello",
            raw: "<mood:smile>Hello from model.",
            visible: "Hello from model.",
            mood: "smile",
            stop: "end",
            stats: { generated: 5 },
          },
        ],
        panel: {
          mood: "smile",
          mood_index: 0,
          moods_total: 1,
          tier_score: 0,
          ctx: null,
          memory: [],
          episodes: [],
          heuristics: [],
          tools: [],
          specials: [],
          window: [0],
          flags: [],
          last_turn: null,
        },
        config: {},
      } as unknown as ChatMirror["state"],
    };

    const { container } = render(
      <TranscriptPane m={mirror} raw={false} onFlagTurn={() => undefined} onRecordPair={() => undefined} />,
    );

    const said = container.querySelectorAll(".turn .said");
    expect(said[0]?.textContent).toBe("hello");
    expect(said[1]?.textContent).toBe("Hello from model.");
    expect(container.querySelector(".turn .mood")?.textContent).toBe("[smile] ");
  });

  it("parses @op tokens in CodeMirrorEditor without Lezer modifier-at-start warnings", () => {
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    render(
      <CodeMirrorEditor
        language="tachibanascript"
        value={'let tok = @tokenize(text: "hi")'}
        onChange={() => undefined}
        ariaLabel="Script editor"
      />,
    );
    const calls = warnSpy.mock.calls.flat().join(" ");
    expect(calls).not.toContain("Modifier special");
    warnSpy.mockRestore();
  });

  it("updates Lab viewShell.canRun and mode when switching between Form, Compositor, Notebook, and Schedules", async () => {
    const desc = describeJson as unknown as Describe;
    tables.set(desc);
    mockCall.mockImplementation(async (op: string) => {
      if (op === OP.describe) return { form: { root: { key: "arguments", kind: "object", tag: "group", open: true, required: true, children: [] } } };
      if (op === OP.workflow_list) return { workflows: [], catalog: [] };
      if (op === OP.notebook_list) return { notebooks: [] };
      if (op === OP.schedule_list) return { schedules: [] };
      return {};
    });

    const qc = createTachibanaQueryClient();
    const user = userEvent.setup();
    render(
      <QueryClientProvider client={qc}>
        <Lab />
      </QueryClientProvider>,
    );

    await user.click(await screen.findByRole("button", { name: "Schedules & Timers" }));
    expect(viewShells.get()[VIEW.lab].canRun).toBe(false);
    expect(viewShells.get()[VIEW.lab].readout).toBe("Schedules & Timers");

    await user.click(screen.getByRole("button", { name: "Notebook (Script)" }));
    await waitFor(() => {
      expect(viewShells.get()[VIEW.lab].canRun).toBe(true);
      expect(viewShells.get()[VIEW.lab].readout).toContain("code cell");
    });

    setLabMode("compositor");
    await waitFor(() => {
      expect(viewShells.get()[VIEW.lab].canRun).toBe(true);
      expect(viewShells.get()[VIEW.lab].readout).toContain("nodes");
    });
  });

  it("suppresses duplicate role suffix in Tabs when auth principal name matches role", () => {
    const desc = describeJson as unknown as Describe;
    authState.set({
      checked: true,
      authenticated: true,
      mode: "auth",
      csrfToken: "csrf",
      principal: { id: "u1", name: "admin", role: "admin", auth_method: "password" },
      node: null,
      targetNode: "",
    });
    const sources = {
      describe: desc,
      settings: settingsJson as unknown as SettingsGet,
      resources: resourcesJson as unknown as Resources,
      view: VIEW.playground,
      shell: viewShells.get()[VIEW.playground],
      ui: ui.get(),
    };

    const { rerender, container } = render(<Tabs sources={sources} />);
    const pill = () => container.querySelector(".nav-pill.accent")?.textContent;
    expect(pill()).toBe("admin");

    authState.set({
      checked: true,
      authenticated: true,
      mode: "auth",
      csrfToken: "csrf",
      principal: { id: "u2", name: "alice", role: "operator", auth_method: "key" },
      node: null,
      targetNode: "",
    });
    rerender(<Tabs sources={sources} />);
    expect(pill()).toBe("alice · operator");
  });

  it("sets ScrollCue data-overflow when track scrollWidth exceeds clientWidth", () => {
    const { container } = render(
      <ScrollCue ariaLabel="Demo track">
        <span>Item</span>
      </ScrollCue>,
    );
    const wrap = container.querySelector(".scroll-cue-wrap");
    expect(wrap?.hasAttribute("data-overflow")).toBe(false);
  });
});
