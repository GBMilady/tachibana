// Where the keyboard is. A pane is an element with `data-pane="<pane id>"` and a tab stop;
// the strip is the last pane of every view. The browser's own Tab walks them; these
// helpers are for the actions that move the keyboard by name ("Next pane", "Edit prompt").

import { PANE } from "../gen/ids";
import type { PaneId } from "../gen/ids";

/** Whether an element is on screen (a column folded away by the window's width is not). */
export function isShown(el: Element | null): boolean {
  if (!el?.isConnected) return false;
  return typeof el.checkVisibility === "function" ? el.checkVisibility() : true;
}

/** The panes on screen, in the order of the document (the terminal's Tab order). */
export function panes(): HTMLElement[] {
  return Array.from(document.querySelectorAll<HTMLElement>("[data-pane]")).filter(isShown);
}

/** The pane the keyboard is in, if it is in one. */
export function paneOf(el: Element | null): HTMLElement | null {
  return el?.closest<HTMLElement>("[data-pane]") ?? null;
}

export function paneId(el: Element | null): PaneId | null {
  return (paneOf(el)?.dataset.pane as PaneId | undefined) ?? null;
}

/** What gets the keyboard when a pane is entered: the pane itself, or for the strip its
    first control, or for a text pane its field. */
function entry(pane: HTMLElement): HTMLElement {
  if (pane.dataset.pane === PANE.strip) return pane.querySelector<HTMLElement>(".ctl, .btn") ?? pane;
  return pane.querySelector<HTMLElement>("textarea, input") ?? pane;
}

/** Puts the keyboard into a pane by its id. False when the view has no such pane on screen. */
export function focusPane(id: PaneId): boolean {
  const pane = panes().find((p) => p.dataset.pane === id);
  if (!pane) return false;
  entry(pane).focus();
  return true;
}

/** Moves the keyboard to the next or the previous pane, round the view. */
export function movePane(by: 1 | -1): void {
  const all = panes();
  if (!all.length) return;
  const at = all.indexOf(paneOf(document.activeElement) as HTMLElement);
  const next = all[(at + by + all.length) % all.length];
  if (next) entry(next).focus();
}

/** Gives the keyboard to the view's first pane: the one marked `data-first`, else the first. */
export function focusFirstPane(): void {
  const all = panes().filter((p) => p.dataset.pane !== PANE.strip);
  const first = all.find((p) => p.dataset.first !== undefined) ?? all[0];
  first?.focus();
}

/** Whether an element is a text box: plain keys are typed into it, not taken. */
export function isTextBox(el: EventTarget | null): boolean {
  return el instanceof HTMLElement && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.isContentEditable);
}

/** Whether an element is a control of its own (a button, a stepper): Enter and Space are its. */
export function isControl(el: EventTarget | null): boolean {
  return el instanceof HTMLElement && el.closest("button, .ctl") !== null;
}
