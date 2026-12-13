import { act, cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { call } from "../bus/client";
import type * as Client from "../bus/client";
import { BusError } from "../bus/errors";
import { fakeServer, fixtures } from "../bus/fake";
import type { FakeServer } from "../bus/fake";
import chatJson from "../fixtures/chat.json";
import { GUARD_DIALOG, OP } from "../gen/ids";
import { Dialog } from "../shell/Dialog";
import { useSources } from "../shell/useSources";
import { settings } from "../store/settings";
import { ui } from "../store/store";
import { tables } from "../store/tables";
import type { ChatState } from "../types/chat";
import { openContextView, promptFigures } from "./ContextView";
import { flagArguments, openFlagDialog } from "./Flag";
import { askMemoryGuard, gib, refusalItems, refusalOf } from "./MemoryGuard";
import { openTokenPalette, paletteTokens } from "./TokenPalette";

vi.mock("../bus/client", async (original) => ({ ...(await original<typeof Client>()), call: vi.fn() }));

const state = (chatJson as unknown as { state: ChatState }).state;
let server: FakeServer;

function Host() {
  const sources = useSources();
  return sources ? <Dialog sources={sources} /> : null;
}

const statusText = () => ui.get().message;

beforeEach(() => {
  server = fakeServer();
  vi.mocked(call).mockImplementation(server.answer as never);
  tables.set(fixtures.describe);
  settings.set(structuredClone(fixtures.settings));
  ui.set({ ...ui.get(), dialog: null, menu: null, balloon: null, message: "", messageKind: "" });
  render(<Host />);
});

afterEach(cleanup);

describe("the flag dialog", () => {
  it("sends what was filled in, and leaves out what was not", () => {
    const blank = { scope: "reply" as const, label: "good" as const, tags: "", note: "", rating: 0, corrected: "", ledger: " /tmp/ledger " };
    expect(flagArguments("chat-1", blank)).toEqual({ session_id: "chat-1", scope: "reply", label: "good", ledger: "/tmp/ledger" });
    expect(flagArguments("chat-1", { ...blank, scope: "window", label: "bad", tags: "loop, off-topic ,", note: " why ", rating: 2, corrected: "better" })).toEqual({
      session_id: "chat-1",
      scope: "window",
      label: "bad",
      ledger: "/tmp/ledger",
      tags: ["loop", "off-topic"],
      note: "why",
      rating: 2,
      corrected_reply: "better",
    });
  });

  it("saves a flag into the ledger it shows, and exports the ledger beside it", async () => {
    const saved = vi.fn();
    server.more[OP.chat_flag] = () => ({ report: { ledger: "scratch/flags/flags.jsonl", records: 1, flag: { id: "f", kind: "reply", label: "bad", model: "m", preview: "" } } });
    act(() => openFlagDialog({ sessionId: "chat-1", model: "Tiny", flagged: "", windowTurns: 3, ledger: "scratch/flags", onSaved: saved }));
    const user = userEvent.setup();
    const dialog = await screen.findByRole("dialog", { name: "Flag with a note" });
    // the keyboard starts in the first field; Tab walks the form's own fields
    expect(document.activeElement).toBe(screen.getByRole("textbox", { name: "Tags" }));
    await user.keyboard("loop{Tab}too repetitive");
    expect((screen.getByRole("textbox", { name: "Note" }) as HTMLInputElement).value).toBe("too repetitive");
    await user.click(screen.getByRole("button", { name: "bad" }));
    await user.click(screen.getByRole("button", { name: "window" }));
    expect(dialog.textContent).toContain("the 3 turns of the latest prompt");
    await user.click(screen.getByRole("button", { name: /Save flag/ }));
    await waitFor(() => expect(saved).toHaveBeenCalledTimes(1));
    expect(server.calls.at(-1)).toEqual({ op: OP.chat_flag, arguments: { session_id: "chat-1", scope: "window", label: "bad", ledger: "scratch/flags", tags: ["loop"], note: "too repetitive" } });
    expect(statusText()).toBe("flag saved: window, bad → scratch/flags/flags.jsonl");

    act(() => openFlagDialog({ sessionId: "chat-1", model: "Tiny", flagged: "bad", windowTurns: 1, ledger: "scratch/flags", onSaved: saved }));
    await screen.findByRole("dialog", { name: "Flag with a note" });
    expect(screen.getByRole("button", { name: "bad" }).getAttribute("aria-pressed")).toBe("true");
    await user.click(screen.getByRole("button", { name: /Export training files/ }));
    await waitFor(() => expect(server.calls.at(-1)).toEqual({ op: OP.flags_export, arguments: { ledger: "scratch/flags", out_dir: "scratch/flags/export" } }));
  });
});

describe("the context view", () => {
  it("shows the last prompt as the model saw it, as text", async () => {
    // (written in parts: the page's own source never holds a tag that carries an address)
    const hostile = ["<im", "g s", "rc=x onerror=alert(1)>"].join("");
    server.more[OP.chat_state] = () => ({ ...state, last_prompt: { ids: [1, 2], text: `<|sys|>${hostile}<|end|>` } });
    await act(() => openContextView("chat-1", state.panel?.last_turn));
    const dialog = await screen.findByRole("dialog", { name: "Context view" });
    expect(server.calls.at(-1)?.arguments).toEqual({ session_id: "chat-1", include: ["last_prompt"] });
    expect(dialog.querySelector("pre")?.textContent).toBe(`<|sys|>${hostile}<|end|>`);
    expect(dialog.querySelectorAll("img").length).toBe(0);
    expect(dialog.querySelector(".meta")?.textContent).toBe("36 prompt tokens = 0 reused + 36 fed");
    expect(promptFigures(null)).toBe("");
  });

  it("says so when there is no turn yet", async () => {
    await act(() => openContextView("chat-1", null));
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(statusText()).toBe("No turn yet: the context view shows the prompt of the last turn.");
  });
});

describe("the token palette", () => {
  it("lists the core's special tokens and a tag per mood, and hands the chosen one over", async () => {
    const d = fixtures.describe;
    expect(paletteTokens()).toEqual([...d.tokens.specials.map((t) => t.text), ...d.tokens.moods.map((m) => `<mood:${m}>`)]);
    const picked = vi.fn();
    act(() => openTokenPalette(picked));
    const user = userEvent.setup();
    const dialog = await screen.findByRole("dialog", { name: "Token palette" });
    expect(dialog.querySelector(".meta")?.textContent).toBe("32 special tokens, 26 mood tags");
    await user.keyboard("mem:{ArrowDown}{Enter}");
    expect(picked).toHaveBeenCalledWith("<mem:like:");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(statusText()).toBe("<mem:like: is in the message");
  });
});

describe("the memory-guard dialog", () => {
  it("reads a refusal's numbers, and only a refusal's", () => {
    const refused = new BusError("resource_refused", "needs 2 GiB", { plan: "chat", needed_bytes: 2 ** 31 });
    expect(refusalOf(refused)).toEqual({ plan: "chat", needed_bytes: 2 ** 31, message: "needs 2 GiB" });
    expect(refusalOf(new BusError("failed", "no"))).toBeNull();
    expect(refusalOf(new Error("no"))).toBeNull();
    expect(refusalItems({ plan: "chat", needed_bytes: 2 ** 31 }, "x")).toEqual([{ name: "chat", bytes: 2 ** 31 }]);
    expect(refusalItems({}, "x")).toEqual([]);
    expect(gib(3 * 2 ** 29)).toBe("1.50 GiB");
  });

  it("offers the core's answers for each kind and makes the refused call again", async () => {
    const user = userEvent.setup();
    for (const kind of Object.values(GUARD_DIALOG)) {
      const retry = vi.fn();
      act(() => askMemoryGuard({ kind, lead: "This run was not started.", text: "why", items: [], retry, cancelled: "cancelled: nothing was loaded" }));
      const dialog = await screen.findByRole("dialog", { name: "Memory guard" });
      const choices = fixtures.describe.dialogs.memory_guard[kind];
      expect(Array.from(dialog.querySelectorAll(".choice")).map((c) => c.textContent)).toEqual(choices.map((c) => c.key + c.label));
      // the second answer: the policy of the scope the answer names, then the call again
      await user.keyboard("2");
      await waitFor(() => expect(retry).toHaveBeenCalledWith(false, "session"));
      const made = server.calls.filter((c) => c.op === OP.resources_policy).at(-1);
      expect(made).toEqual({ op: OP.resources_policy, arguments: { scope: "session", policy: "off" }, ...(choices[1]?.scope ? { scope: choices[1].scope } : {}) });
    }
    const retry = vi.fn();
    act(() => askMemoryGuard({ kind: GUARD_DIALOG.rerun, lead: "This run was not started.", text: "why", items: [], retry, cancelled: "cancelled: nothing was loaded" }));
    await screen.findByRole("dialog", { name: "Memory guard" });
    await user.keyboard("3");
    await waitFor(() => expect(retry).toHaveBeenCalledWith(false, "exit"));
    expect(server.calls.filter((c) => c.op === OP.resources_policy).at(-1)?.arguments).toEqual({ scope: "process", policy: "off" });
    act(() => askMemoryGuard({ kind: GUARD_DIALOG.rerun, lead: "x", text: "why", items: [], retry, cancelled: "cancelled: nothing was loaded" }));
    await screen.findByRole("dialog", { name: "Memory guard" });
    await user.keyboard("{Escape}");
    expect(statusText()).toBe("cancelled: nothing was loaded");
    expect(retry).toHaveBeenCalledTimes(1);
  });
});
