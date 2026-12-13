// The memory-guard dialog: something was not started (the ask-first budget of the arena,
// or a refusal of the governor with its numbers), and what to do about it. The answers are
// the core's (`describe`, `dialogs.memory_guard`): the first makes the refused call again
// past the guard, the next two are a call (`resources_policy`) made in the scope the
// answer names, and after any of the three the refused call is made again.

import { Fragment } from "react";
import { openDialog, performEffect } from "../actions/effects";
import { isBusError } from "../bus/errors";
import { LOCAL } from "../gen/ids";
import type { GuardDialog } from "../gen/ids";
import { status } from "../store/store";
import { tables } from "../store/tables";
import type { Assessment } from "../types/run";

/** How long an answer holds: this call, the session of its scope, or until the server exits. */
export type Lasts = "run" | "session" | "exit";

export interface GuardAsk {
  /** Which set of answers: the arena's, a view's rerun, the chat's context cap. */
  kind: GuardDialog;
  /** What did not happen: "This run was not started." */
  lead: string;
  /** Why: the governor's sentence, or the ask-first budget's. */
  text: string;
  /** What would be loaded, and how much each is. */
  items: { name: string; bytes: number }[];
  /** Makes the refused call again. `force`: past the guard, this once. */
  retry: (force: boolean, lasts: Lasts) => void;
  /** What the status line says after Cancel. */
  cancelled: string;
  /** "running anyway" / "context cap raised anyway", and what "this once" is called. */
  did?: string;
  once?: string;
  /** Where "this session" holds, in words: "until you leave the arena". */
  place?: string;
}

/** A byte count as the dialog shows it. */
export function gib(bytes: number): string {
  return `${(bytes / 2 ** 30).toFixed(2)} GiB`;
}

/** The numbers of a refusal of the governor as the dialog lists them. */
export function refusalItems(a: Assessment | undefined, otherwise: string): { name: string; bytes: number }[] {
  return a && typeof a.needed_bytes === "number" ? [{ name: a.plan ?? otherwise, bytes: a.needed_bytes }] : [];
}

/** The assessment a refused call carries, if the error is a refusal of the memory guard. */
export function refusalOf(e: unknown): Assessment | null {
  if (!isBusError(e) || e.kind !== "resource_refused") return null;
  const a = (e.assessment ?? {}) as Assessment;
  return { ...a, message: a.message ?? e.message };
}

export function askMemoryGuard(ask: GuardAsk): void {
  const choices = tables.get()?.dialogs.memory_guard[ask.kind] ?? [];
  const did = ask.did ?? "running anyway";
  const answers = choices.filter((c) => !(c.effect.kind === "local" && c.effect.name === LOCAL.cancel));
  const cancel = choices.find((c) => c.effect.kind === "local" && c.effect.name === LOCAL.cancel);
  openDialog({
    title: "Memory guard",
    lead: ask.lead,
    leadError: true,
    text: ask.text,
    body: ask.items.length ? (
      <dl className="sized">
        {ask.items.map((item) => (
          <Fragment key={item.name}>
            <dt>{item.name}</dt>
            <dd className="num">{gib(item.bytes)}</dd>
          </Fragment>
        ))}
      </dl>
    ) : undefined,
    choices: answers.map((choice) => ({
      key: choice.key,
      label: choice.label,
      run: () => {
        const effect = choice.effect;
        if (effect.kind !== "op") {
          status(`${did} (${ask.once ?? "this run only"})`);
          ask.retry(true, "run");
          return;
        }
        const lasts: Lasts = effect.arguments.scope === "process" ? "exit" : "session";
        void performEffect(effect, 1, "memory guard", undefined, choice.scope).then(() => {
          status(lasts === "exit" ? `${did}; the memory check is off until exit` : `${did}; the memory check is off ${ask.place ?? "for this window"}`);
          ask.retry(false, lasts);
        });
      },
    })),
    cancel: cancel?.label ?? "Cancel",
    onCancel: () => status(ask.cancelled),
  });
}
