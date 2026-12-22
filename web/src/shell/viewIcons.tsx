// The mark of each view, wherever a view is named: the rail and the command palette.

import {
  Archive,
  BarChart3,
  Bot,
  Box,
  FlaskConical,
  MessageSquare,
  Network,
  Puzzle,
  Shield,
  SlidersHorizontal,
  Sparkles,
  Swords,
} from "lucide-react";
import { VIEW } from "../gen/ids";
import type { ViewId } from "../gen/ids";

export function iconForView(id: ViewId, size = 15) {
  switch (id) {
    case VIEW.playground:
      return <Sparkles size={size} />;
    case VIEW.arena:
      return <Swords size={size} />;
    case VIEW.chat:
      return <MessageSquare size={size} />;
    case VIEW.eval:
      return <BarChart3 size={size} />;
    case VIEW.lab:
      return <FlaskConical size={size} />;
    case VIEW.settings:
      return <SlidersHorizontal size={size} />;
  }
}

export function iconForWebView(id: string, size = 15) {
  switch (id) {
    case "explore":
      return <Box size={size} />;
    case "artifacts":
      return <Archive size={size} />;
    case "cluster":
      return <Network size={size} />;
    case "harness":
      return <Bot size={size} />;
    case "security":
      return <Shield size={size} />;
    default:
      return <Puzzle size={size} />;
  }
}
