// Every recorded answer and event of the chat operations, checked against the type the
// page reads it through. This file has no run-time content: `tsc --noEmit` is the test.

import chat from "../fixtures/chat.json";
import type { ChatOpen, ChatState, ChatTurn } from "./chat";
import type { Envelope, Widen } from "./common";
import type { BusEvent, ChatChanged, ChatDone, ChatPrime, ChatPrimed, ChatText, TokenData } from "./events";

type Recorded<D> = Widen<Omit<BusEvent<D>, "seq" | "at_ms">>;

chat.open satisfies Widen<ChatOpen>;
chat.send satisfies Widen<ChatTurn & Envelope>;
chat.state satisfies Widen<ChatState>;
chat.events satisfies Recorded<Partial<ChatChanged & ChatPrime & ChatPrimed & TokenData & ChatText & ChatDone>>[];
