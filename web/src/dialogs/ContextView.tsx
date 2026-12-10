// The context view: the prompt of the last turn as the model saw it (`chat_state` with
// `last_prompt`), with what it was made of.

import { openDialog } from "../actions/effects";
import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { OP } from "../gen/ids";
import { status } from "../store/store";
import type { Panel } from "../types/chat";

/** `39 prompt tokens = 0 reused + 39 fed`: what the last prompt was made of. */
export function promptFigures(last: Panel["last_turn"]): string {
  return last ? `${last.prompt_tokens} prompt tokens = ${last.reused} reused + ${last.fed} fed` : "";
}

export async function openContextView(sessionId: string, last: Panel["last_turn"]): Promise<void> {
  if (!sessionId || !last) return status("No turn yet: the context view shows the prompt of the last turn.");
  try {
    const state = await call(OP.chat_state, { session_id: sessionId, include: ["last_prompt"] });
    const text = state.last_prompt?.text ?? "";
    if (!text) return status("No turn yet: the context view shows the prompt of the last turn.");
    openDialog({
      title: "Context view",
      meta: promptFigures(last),
      wide: true,
      text: "The prompt of the last turn as the model saw it.",
      body: <pre className="output context-text">{text}</pre>,
    });
  } catch (e) {
    status(`context view: ${errorText(e)}`, "error");
  }
}
