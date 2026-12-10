// The memory guard's books: the policy in force, what is reserved, what the machine has
// free. Read with `resources` and kept current by the `resources` topic.

import { call } from "../bus/client";
import { listen, listenGap } from "../bus/events";
import { OP } from "../gen/ids";
import type { Resources } from "../types/common";
import { TOPIC } from "../types/events";
import type { BusEvent, ResourcesChanged, ResourcesWarning } from "../types/events";
import { createStore, status } from "./store";

export const resources = createStore<Resources | null>(null);

export async function loadResources(): Promise<void> {
  resources.set(await call(OP.resources, {}));
}

/** A byte count as the memory readout shows it: `128 MiB`, `192.0 GiB`. */
export function bytes(n: number | null | undefined): string {
  if (n === null || n === undefined) return "?";
  const gib = n / 2 ** 30;
  if (gib >= 1) return `${gib.toFixed(1)} GiB`;
  return `${Math.round(n / 2 ** 20)} MiB`;
}

/** The readout at the right of the tabs: the policy word, then reserved / available. */
export function memoryReadout(r: Resources | null): { policy: string; figures: string } {
  if (!r) return { policy: "", figures: "" };
  return { policy: r.effective_policy, figures: `${bytes(r.status.reserved_bytes)} / ${bytes(r.status.system.available_bytes)}` };
}

/** One event of the `resources` topic applied to the books. */
export function applyResourcesEvent(last: Resources | null, event: BusEvent): Resources | null {
  if (!last || event.kind !== "changed") return last;
  const d = event.data as unknown as ResourcesChanged;
  return {
    ...last,
    effective_policy: d.effective_policy,
    effective_scope: d.effective_scope,
    status: { ...last.status, reserved_bytes: d.reserved_bytes, system: { ...last.status.system, available_bytes: d.available_bytes ?? last.status.system.available_bytes } },
  };
}

export function followResources(): () => void {
  const reload = () => void loadResources().catch(() => undefined);
  const stops = [
    listen(TOPIC.resources, (event) => {
      if (event.kind === "warning") status((event.data as unknown as ResourcesWarning).message, "warn");
      else resources.set((last) => applyResourcesEvent(last, event));
    }),
    listenGap(reload),
  ];
  return () => stops.forEach((stop) => stop());
}
