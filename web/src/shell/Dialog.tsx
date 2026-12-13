// The dialog: one component for every kind. A title bar; a lead line (with `×` when
// something did not happen); text; a body; then the choices as a list with their keys,
// the last of which is always the way out (Esc). The keyboard stays inside it while it is
// open and goes back to where it was when it closes.

import { useEffect, useRef, useState } from "react";
import type { KeyboardEvent } from "react";
import * as RadixDialog from "@radix-ui/react-dialog";
import { perform } from "../actions/effects";
import { quit } from "../bus/client";
import { errorText } from "../bus/errors";
import { MENU } from "../gen/ids";
import { currentModel, models } from "../store/models";
import { patch, status, ui, useStore } from "../store/store";
import type { BuiltinDialog, DialogChoice, DialogSpec } from "../store/store";
import { menuEntries } from "../store/tables";
import type { ModelInfo } from "../types/common";
import { About } from "./About";
import { KeyReference } from "./KeyReference";
import type { Sources } from "./readout";

/** The dialogs the shell draws itself. */
function builtin(dialog: BuiltinDialog, sources: Sources): DialogSpec {
  const model = currentModel(models.get());
  switch (dialog.builtin) {
    case "keys":
      return { title: "All keys", meta: "from the action table", wide: true, body: <KeyReference sources={sources} /> };
    case "about":
      return { title: `About ${sources.describe.about.name}`, body: <About sources={sources} /> };
    case "model_actions": {
      // the entries of the Model menu up to its first rule: what can be done with the
      // highlighted model
      const all = menuEntries(sources.describe, MENU.Model, sources.view);
      const end = all.findIndex((e, i) => i > 0 && e.action.sep);
      const entries = all.slice(0, end < 0 ? all.length : end);
      return {
        title: "Model actions",
        meta: model?.display_name,
        cancel: "Cancel",
        choices: entries.map((e, i) => ({ key: String(i + 1), label: e.action.label, run: () => void perform(e.action, 1) })),
      };
    }
    case "config": {
      const info = dialog.info as ModelInfo;
      return { title: "Config", meta: `${info.display_name}   ${info.geometry}`, wide: true, body: <pre className="output">{JSON.stringify(info.config, null, 2)}</pre> };
    }
    case "quit":
      return {
        title: "Stop the server",
        lead: `This ends ${sources.describe.about.name} web.`,
        text: `Running generations and jobs are cancelled and the server exits. This page stays open without a connection; start it again with ${sources.describe.about.name} web.`,
        cancel: "Cancel",
        choices: [{ key: "1", label: "Stop the server", run: () => void quit().catch((e: unknown) => status(errorText(e), "error")) }],
      };
  }
}

export function Dialog({ sources }: { sources: Sources }) {
  const dialog = useStore(ui, (u) => u.dialog);
  if (!dialog) return null;
  return <DialogBox spec={"builtin" in dialog ? builtin(dialog, sources) : dialog} />;
}

function DialogBox({ spec }: { spec: DialogSpec }) {
  const box = useRef<HTMLDivElement>(null);
  const [active, setActive] = useState(0);
  const choices: DialogChoice[] = [...(spec.choices ?? []), { key: "Esc", label: spec.cancel ?? "Close", run: () => spec.onCancel?.() }];

  const focusInitial = () => {
    const target = box.current?.querySelector<HTMLElement>("[data-autofocus], input, textarea") ?? box.current;
    target?.focus();
  };

  useEffect(() => {
    const before = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    focusInitial();
    return () => {
      // back to where the keyboard was, unless what closed the dialog moved it on purpose
      const now = document.activeElement;
      if (before?.isConnected && (!now || now === document.body || !now.isConnected)) before.focus();
    };
  }, []);

  const pick = (i: number) => {
    const choice = choices[i];
    if (!choice) return;
    if (ui.get().dialog) patch(ui, { dialog: null });
    choice.run();
  };

  const key = (e: KeyboardEvent<HTMLDivElement>) => {
    const typing = e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement;
    const n = choices.length;
    if (typing && e.key !== "Escape" && e.key !== "Tab") return;
    if (e.key === "Escape") pick(n - 1);
    else if (e.key === "ArrowDown" || (e.key === "Tab" && !e.shiftKey)) setActive((active + 1) % n);
    else if (e.key === "ArrowUp" || (e.key === "Tab" && e.shiftKey)) setActive((active + n - 1) % n);
    else if (e.key === "Enter") pick(active);
    else {
      const at = choices.findIndex((c) => c.key.toLowerCase() === e.key.toLowerCase());
      // (PgUp, PgDn, Home, End and the rest scroll the dialog's body, as the browser does)
      if (at < 0) return;
      pick(at);
    }
    e.preventDefault();
    e.stopPropagation();
  };

  return (
    <RadixDialog.Root
      open
      modal={false}
      onOpenChange={(next) => {
        if (!next) pick(choices.length - 1);
      }}
    >
      <div className="scrim" onClick={() => pick(choices.length - 1)} />
      <RadixDialog.Content
        ref={box}
        className={spec.wide ? "dialog float wide" : "dialog float"}
        aria-modal="true"
        aria-label={spec.title}
        tabIndex={-1}
        onKeyDown={key}
        onEscapeKeyDown={(e) => e.preventDefault()}
        onOpenAutoFocus={(e) => {
          e.preventDefault();
          focusInitial();
        }}
        onCloseAutoFocus={(e) => e.preventDefault()}
        onPointerDownOutside={(e) => e.preventDefault()}
      >
        <RadixDialog.Title className="sr-only">{spec.title}</RadixDialog.Title>
        <RadixDialog.Description className="sr-only">
          {spec.lead ?? spec.text ?? spec.title}
        </RadixDialog.Description>
        <header>
          {spec.title}
          {spec.meta ? <span className="meta">{spec.meta}</span> : null}
        </header>
        <div className="body-scroll">
          {spec.lead ? <p className={spec.leadError ? "lead error" : "lead"}>{spec.lead}</p> : null}
          {spec.text ? <p className="text">{spec.text}</p> : null}
          {spec.body}
        </div>
        <div className="choices">
          {choices.map((c, i) => (
            <button key={`${c.key} ${c.label}`} type="button" className="choice" tabIndex={-1} data-active={String(i === active)} onClick={() => pick(i)}>
              <kbd>{c.key}</kbd>
              {c.label}
            </button>
          ))}
        </div>
      </RadixDialog.Content>
    </RadixDialog.Root>
  );
}
