// Shared typed descriptor catalog for the Lab DAG Compositor, Stateful Notebook, and Form bridge.
// Loads all 128 registered ops + Flow & Control node descriptors from `workflow_list { include_catalog: true }`,
// with a deterministic fallback from `describe` so offline/test renders always stay populated.

import { call } from "../bus/client";
import { OP } from "../gen/ids";
import { activeModelId } from "../store/models";
import type { Describe } from "../types/common";

export type GraphNodeKind = "input" | "op" | "transform" | "fanout" | "script" | "branch" | "output";

export type PortType = "model" | "string" | "number" | "boolean" | "array" | "object" | "json" | "any";

export interface PortDescriptor {
  name: string;
  label: string;
  port_type: PortType | string;
  required?: boolean;
  description?: string;
  default?: unknown;
  enum_values?: string[];
}

export interface NodeDescriptor {
  id: string;
  kind: GraphNodeKind;
  op?: string | null;
  title: string;
  group: string;
  group_index: number;
  execution: string;
  role: string;
  summary: string;
  inputs: PortDescriptor[];
  outputs: PortDescriptor[];
  default_arguments: Record<string, unknown>;
}

export interface GraphNode {
  id: string;
  label: string;
  kind: GraphNodeKind;
  op?: string | null;
  node?: string | null;
  arguments: Record<string, unknown>;
  position: { x: number; y: number };
  continue_on_error?: boolean;
}

export interface GraphEdge {
  id: string;
  from_node: string;
  from_path: string;
  to_node: string;
  to_arg: string;
}

export interface WorkflowGraph {
  schema?: string;
  id: string;
  name: string;
  description?: string;
  tags?: string[];
  nodes: GraphNode[];
  edges: GraphEdge[];
}

let cachedCatalog: NodeDescriptor[] | null = null;

export async function loadNodeCatalog(describe: Describe | null): Promise<NodeDescriptor[]> {
  if (cachedCatalog) return cachedCatalog;
  try {
    const res = (await call(OP.workflow_list, { include_catalog: true } as Record<string, unknown>)) as {
      catalog?: NodeDescriptor[];
    };
    if (Array.isArray(res.catalog) && res.catalog.length > 0) {
      cachedCatalog = res.catalog;
      return cachedCatalog;
    }
  } catch {
    // fall back to describe tables when running against a minimal stub
  }
  return fallbackCatalog(describe);
}

export function fallbackCatalog(describe: Describe | null): NodeDescriptor[] {
  const flow: NodeDescriptor[] = [
    {
      id: "kind:input",
      kind: "input",
      title: "Input Parameters",
      group: "Flow & Control",
      group_index: 0,
      execution: "flow",
      role: "viewer",
      summary: "Provides typed workflow inputs and constants.",
      inputs: [],
      outputs: [
        { name: "", label: "all inputs", port_type: "object" },
        { name: "model", label: "model", port_type: "model" },
        { name: "prompt", label: "prompt", port_type: "string" },
      ],
      default_arguments: { model: activeModelId(), prompt: "Explain residual streams concisely:" },
    },
    {
      id: "kind:transform",
      kind: "transform",
      title: "Data Transform",
      group: "Flow & Control",
      group_index: 0,
      execution: "flow",
      role: "viewer",
      summary: "Pure JSON transform: extract, merge, template, math, filter, sort_top, diff_json, or switch.",
      inputs: [
        { name: "mode", label: "mode", port_type: "string", required: true, enum_values: ["extract", "merge", "template", "math", "filter", "sort_top", "diff_json", "switch"] },
        { name: "input", label: "input", port_type: "any" },
      ],
      outputs: [{ name: "", label: "output", port_type: "any" }],
      default_arguments: { mode: "merge" },
    },
    {
      id: "kind:fanout",
      kind: "fanout",
      op: OP.tokenize,
      title: "Parallel Fanout",
      group: "Flow & Control",
      group_index: 0,
      execution: "flow",
      role: "researcher",
      summary: "Maps an operation concurrently over an array of items.",
      inputs: [
        { name: "items", label: "items", port_type: "array", required: true },
        { name: "item_arg", label: "item arg", port_type: "string", required: true },
        { name: "base_arguments", label: "base arguments", port_type: "object" },
      ],
      outputs: [
        { name: "", label: "fanout result", port_type: "object" },
        { name: "results", label: "results", port_type: "array" },
        { name: "count", label: "count", port_type: "number" },
      ],
      default_arguments: { item_arg: "text", items: ["Alpha", "Beta"], base_arguments: {} },
    },
    {
      id: "kind:script",
      kind: "script",
      title: "TachibanaScript",
      group: "Flow & Control",
      group_index: 0,
      execution: "flow",
      role: "researcher",
      summary: "Evaluates inline TachibanaScript with wired inputs bound as scope variables.",
      inputs: [
        { name: "source", label: "source", port_type: "string", required: true },
        { name: "input", label: "input", port_type: "any" },
        { name: "a", label: "a", port_type: "any" },
        { name: "b", label: "b", port_type: "any" },
      ],
      outputs: [
        { name: "", label: "eval result", port_type: "object" },
        { name: "value", label: "value", port_type: "any" },
        { name: "outputs", label: "outputs", port_type: "array" },
      ],
      default_arguments: { source: "emit(input)\ninput" },
    },
    {
      id: "kind:branch",
      kind: "branch",
      title: "Conditional Branch",
      group: "Flow & Control",
      group_index: 0,
      execution: "flow",
      role: "viewer",
      summary: "Tests a predicate against `value` and routes to `true_out` or `false_out`.",
      inputs: [
        { name: "value", label: "value", port_type: "any", required: true },
        { name: "op", label: "predicate", port_type: "string", required: true, enum_values: ["truthy", "eq", "ne", "gt", "gte", "lt", "lte", "contains"] },
        { name: "compare_to", label: "compare to", port_type: "any" },
      ],
      outputs: [
        { name: "matched", label: "matched", port_type: "boolean" },
        { name: "true_out", label: "true out", port_type: "any" },
        { name: "false_out", label: "false out", port_type: "any" },
      ],
      default_arguments: { op: "truthy", compare_to: null },
    },
    {
      id: "kind:output",
      kind: "output",
      title: "Output Artifact",
      group: "Flow & Control",
      group_index: 0,
      execution: "flow",
      role: "viewer",
      summary: "Archives wired payloads as a named workflow output and artifact URI.",
      inputs: [
        { name: "name", label: "output name", port_type: "string", required: true },
        { name: "value", label: "value", port_type: "any" },
      ],
      outputs: [{ name: "", label: "archived payload", port_type: "any" }],
      default_arguments: { name: "lab_output" },
    },
  ];
  if (!describe) return flow;
  const ops: NodeDescriptor[] = describe.ops.map((o) => ({
    id: o.name,
    kind: "op",
    op: o.name,
    title: o.name,
    group: describe.groups[o.group] ?? "Operations",
    group_index: o.group + 1,
    execution: o.kind,
    role: "researcher",
    summary: o.summary,
    inputs: [{ name: "model", label: "model", port_type: "model" }],
    outputs: [{ name: "", label: "result", port_type: "object" }],
    default_arguments: {},
  }));
  return [...flow, ...ops];
}

export function descriptorForNode(node: GraphNode, catalog: NodeDescriptor[]): NodeDescriptor | undefined {
  if (node.kind === "op" && node.op) {
    return catalog.find((d) => d.kind === "op" && d.op === node.op);
  }
  return catalog.find((d) => d.kind === node.kind);
}

/** Returns live typed input & output sockets for a specific node instance (adapting Input keys & Transform modes). */
export function socketsForNode(
  node: GraphNode,
  catalog: NodeDescriptor[],
  incomingEdges: GraphEdge[],
): { inputs: PortDescriptor[]; outputs: PortDescriptor[] } {
  const desc = descriptorForNode(node, catalog);

  if (node.kind === "input") {
    const keys = Object.keys(node.arguments ?? {});
    const outputs: PortDescriptor[] = [
      { name: "", label: "all inputs", port_type: "object", description: "Whole input parameters object" },
      ...keys.map((k) => {
        const val = node.arguments[k];
        const pt: PortType =
          k === "model"
            ? "model"
            : Array.isArray(val)
              ? "array"
              : typeof val === "number"
                ? "number"
                : typeof val === "boolean"
                  ? "boolean"
                  : typeof val === "object" && val !== null
                    ? "object"
                    : "string";
        return { name: k, label: k, port_type: pt, description: `Input parameter \`${k}\`` };
      }),
    ];
    return { inputs: [], outputs };
  }

  if (node.kind === "transform") {
    const mode = String(node.arguments?.mode ?? "merge");
    const modeSockets: Record<string, { inputs: PortDescriptor[]; outputs: PortDescriptor[] }> = {
      extract: {
        inputs: [
          { name: "input", label: "input", port_type: "any", required: true, description: "Upstream payload to extract from" },
          { name: "path", label: "path", port_type: "string", description: "Dot-path or JSON pointer" },
        ],
        outputs: [{ name: "", label: "extracted", port_type: "any", description: "Extracted JSON value" }],
      },
      merge: {
        inputs: [
          { name: "items", label: "items", port_type: "array", description: "Array of objects to merge" },
          { name: "a", label: "a", port_type: "any", description: "Named field `a`" },
          { name: "b", label: "b", port_type: "any", description: "Named field `b`" },
        ],
        outputs: [{ name: "", label: "merged", port_type: "object", description: "Combined object" }],
      },
      template: {
        inputs: [
          { name: "vars", label: "vars", port_type: "object", description: "Template variable map" },
          { name: "topic", label: "topic", port_type: "string", description: "Placeholder value `{{topic}}`" },
        ],
        outputs: [
          { name: "text", label: "text", port_type: "string", description: "Rendered template string" },
          { name: "", label: "result", port_type: "object", description: "{text}" },
        ],
      },
      math: {
        inputs: [
          { name: "a", label: "a", port_type: "number", required: true },
          { name: "b", label: "b", port_type: "number", required: true },
        ],
        outputs: [
          { name: "value", label: "value", port_type: "number", description: "Numeric result" },
          { name: "", label: "result", port_type: "object" },
        ],
      },
      filter: {
        inputs: [
          { name: "items", label: "items", port_type: "array", required: true },
          { name: "value", label: "target", port_type: "any" },
        ],
        outputs: [
          { name: "items", label: "items", port_type: "array" },
          { name: "count", label: "count", port_type: "number" },
        ],
      },
      sort_top: {
        inputs: [{ name: "items", label: "items", port_type: "array", required: true }],
        outputs: [
          { name: "items", label: "items", port_type: "array" },
          { name: "count", label: "count", port_type: "number" },
        ],
      },
      diff_json: {
        inputs: [
          { name: "a", label: "a", port_type: "object", required: true },
          { name: "b", label: "b", port_type: "object", required: true },
        ],
        outputs: [
          { name: "changes", label: "changes", port_type: "array" },
          { name: "equal", label: "equal", port_type: "boolean" },
          { name: "diff_count", label: "diff count", port_type: "number" },
        ],
      },
      switch: {
        inputs: [
          { name: "condition", label: "condition", port_type: "boolean", required: true },
          { name: "when_true", label: "when true", port_type: "any" },
          { name: "when_false", label: "when false", port_type: "any" },
        ],
        outputs: [
          { name: "value", label: "value", port_type: "any" },
          { name: "condition", label: "condition", port_type: "boolean" },
        ],
      },
    };
    const fallbackMode = {
      inputs: [
        { name: "items", label: "items", port_type: "array", description: "Array of objects to merge" },
        { name: "a", label: "a", port_type: "any", description: "Named field `a`" },
        { name: "b", label: "b", port_type: "any", description: "Named field `b`" },
      ],
      outputs: [{ name: "", label: "merged", port_type: "object", description: "Combined object" }],
    };
    const base = modeSockets[mode] ?? fallbackMode;
    const inputs = [...base.inputs];
    for (const e of incomingEdges) {
      if (e.to_arg && !inputs.some((p) => p.name === e.to_arg)) {
        inputs.push({ name: e.to_arg, label: e.to_arg, port_type: "any", description: `Wired field \`${e.to_arg}\`` });
      }
    }
    return { inputs, outputs: base.outputs };
  }

  if (node.kind === "output") {
    const inputs: PortDescriptor[] = [{ name: "value", label: "value", port_type: "any", description: "Primary output payload" }];
    for (const e of incomingEdges) {
      if (e.to_arg && !inputs.some((p) => p.name === e.to_arg)) {
        inputs.push({ name: e.to_arg, label: e.to_arg, port_type: "any", description: `Output field \`${e.to_arg}\`` });
      }
    }
    return { inputs, outputs: [{ name: "", label: "artifact", port_type: "any" }] };
  }

  const baseInputs = (desc?.inputs ?? []).filter((p) => p.name !== "mem_guard" && p.name !== "wait_ms");
  const inputs = [...baseInputs];
  for (const e of incomingEdges) {
    if (e.to_arg && !inputs.some((p) => p.name === e.to_arg)) {
      inputs.push({ name: e.to_arg, label: e.to_arg, port_type: "any", description: `Wired argument \`${e.to_arg}\`` });
    }
  }
  const outputs = desc?.outputs ?? [{ name: "", label: "result", port_type: "object" }];
  return { inputs, outputs };
}

/** Formats an operation call with arguments as clean TachibanaScript `@op(k: v, ...)`. */
export function formatScriptOpCall(op: string, args: Record<string, unknown>, varName?: string): string {
  const entries = Object.entries(args).filter(([, v]) => v !== undefined && v !== null && v !== "");
  const parts = entries.map(([k, v]) => `${k}: ${JSON.stringify(v)}`);
  const callExpr = `@${op}(${parts.join(", ")})`;
  if (varName) return `let ${varName} = ${callExpr}\nemit(${varName})`;
  return callExpr;
}

/** Generates a starter TachibanaScript snippet for any catalog op using its required/default inputs. */
export function snippetForDescriptor(desc: NodeDescriptor): string {
  const args: Record<string, unknown> = {};
  for (const p of desc.inputs) {
    if (p.name.includes(".") || p.name === "mem_guard" || p.name === "wait_ms") continue;
    if (p.required) {
      if (p.port_type === "model") args[p.name] = activeModelId() || "model_id";
      else if (p.port_type === "string") args[p.name] = p.enum_values?.[0] ?? "sample text";
      else if (p.port_type === "number") args[p.name] = p.default ?? 1;
      else if (p.port_type === "boolean") args[p.name] = p.default ?? true;
      else if (p.port_type === "array") args[p.name] = [];
      else args[p.name] = {};
    } else if (p.default !== undefined && Object.keys(args).length < 4) {
      args[p.name] = p.default;
    }
  }
  const safeVar = desc.id.replace(/[^a-zA-Z0-9_]/g, "_");
  return formatScriptOpCall(desc.op ?? desc.id, args, `res_${safeVar}`);
}
