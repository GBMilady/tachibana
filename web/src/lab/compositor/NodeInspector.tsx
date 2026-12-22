// Right Inspector sidebar for the Lab Visual DAG Compositor: edits the selected node's
// schema-driven arguments, raw JSON, input parameters, wire mapping, workflow metadata,
// run outputs, and JSON bundle import/export.

import { useEffect, useState } from "react";
import { openExplore } from "../../actions/effects";
import { errorText } from "../../bus/errors";
import { CodeEditor } from "../../components/ui/CodeEditor";
import { OP } from "../../gen/ids";
import { status } from "../../store/store";
import { descriptorForNode } from "../catalog";
import type { GraphEdge, GraphNode, NodeDescriptor, WorkflowGraph } from "../catalog";
import type { NodeLayoutInfo } from "../FlowCanvas";
import { getNestedValue, setNestedValue } from "./graphUtils";
import type { WorkflowRunResult } from "./graphUtils";

export interface NodeInspectorProps {
  graph: WorkflowGraph;
  catalog: NodeDescriptor[];
  modelList: { id: string }[];
  nodeLayouts: Map<string, NodeLayoutInfo>;
  selectedNode: GraphNode | null;
  selectedEdge: GraphEdge | null;
  runState: WorkflowRunResult | null;
  bundleModal: { mode: "export" | "import"; text: string } | null;
  onChangeGraph: (next: WorkflowGraph) => void;
  onUpdateNode: (id: string, patchNode: Partial<GraphNode>) => void;
  onDuplicateNode: (node: GraphNode) => void;
  onDeleteNode: (id: string) => void;
  onUpdateEdge: (id: string, patchEdge: Partial<GraphEdge>) => void;
  onDeleteEdge: (id: string) => void;
  onSelectNode: (id: string | null) => void;
  onSelectEdge: (id: string | null) => void;
  onSetBundleModal: (next: { mode: "export" | "import"; text: string } | null) => void;
  onOpenInForm?: (op: string, args: Record<string, unknown>) => void;
  onInspectResult?: (op: string, raw: unknown) => void;
}

export function NodeInspector({
  graph,
  catalog,
  modelList,
  nodeLayouts,
  selectedNode,
  selectedEdge,
  runState,
  bundleModal,
  onChangeGraph,
  onUpdateNode,
  onDuplicateNode,
  onDeleteNode,
  onUpdateEdge,
  onDeleteEdge,
  onSelectNode,
  onSelectEdge,
  onSetBundleModal,
  onOpenInForm,
  onInspectResult,
}: NodeInspectorProps) {
  const [rawJsonMode, setRawJsonMode] = useState(false);
  const [argsDraft, setArgsDraft] = useState("");
  const [argsErr, setArgsErr] = useState("");
  const [newParamKey, setNewParamKey] = useState("");

  const selectedNodeId = selectedNode?.id ?? null;

  useEffect(() => {
    if (selectedNode) {
      setArgsDraft(JSON.stringify(selectedNode.arguments ?? {}, null, 2));
      setArgsErr("");
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedNodeId, rawJsonMode]);

  const updateNodeArg = (node: GraphNode, path: string, value: unknown) => {
    const nextArgs = setNestedValue(node.arguments ?? {}, path, value);
    onUpdateNode(node.id, { arguments: nextArgs });
    if (rawJsonMode) setArgsDraft(JSON.stringify(nextArgs, null, 2));
  };

  const selectedDesc = selectedNode ? descriptorForNode(selectedNode, catalog) : undefined;
  const selectedLayout = selectedNode ? nodeLayouts.get(selectedNode.id) : undefined;

  return (
    <aside className="comp-inspector">
      {selectedNode ? (
        <>
          <div className="plat-card-head">
            <span className="plat-title cut">{selectedNode.label || selectedNode.id}</span>
            <div className="plat-actions">
              <button type="button" className="plat-btn" onClick={() => onDuplicateNode(selectedNode)}>Dup</button>
              <button type="button" className="plat-btn danger" onClick={() => onDeleteNode(selectedNode.id)}>Del</button>
            </div>
          </div>
          {selectedDesc && (
            <div className="comp-desc-box">
              <div className="comp-desc-badges">
                <span className="plat-badge">{selectedDesc.group}</span>
                <span className="plat-badge">{selectedDesc.execution}</span>
                <span className="plat-badge">{selectedDesc.role}</span>
              </div>
              <div className="plat-sub">{selectedDesc.summary}</div>
              {selectedNode.kind === "op" && selectedNode.op && onOpenInForm && (
                <button
                  type="button"
                  className="plat-btn"
                  onClick={() => onOpenInForm(selectedNode.op!, selectedNode.arguments ?? {})}
                >
                  Open in Lab Form
                </button>
              )}
            </div>
          )}

          <label className="login-field">
            <span>Label</span>
            <input className="plat-input" value={selectedNode.label} onChange={(e) => onUpdateNode(selectedNode.id, { label: e.target.value })} />
          </label>

          {(selectedNode.kind === "op" || selectedNode.kind === "fanout") && (
            <>
              <label className="login-field">
                <span>Operation</span>
                <select
                  className="plat-select"
                  value={selectedNode.op ?? ""}
                  onChange={(e) => {
                    const nextOp = e.target.value;
                    const d = catalog.find((x) => x.kind === "op" && x.op === nextOp);
                    onUpdateNode(selectedNode.id, {
                      op: nextOp,
                      label: selectedNode.kind === "op" ? nextOp : selectedNode.label,
                      arguments: selectedNode.kind === "op" ? { ...(d?.default_arguments ?? {}) } : selectedNode.arguments,
                    });
                  }}
                >
                  {catalog
                    .filter((d) => d.kind === "op")
                    .map((d) => (
                      <option key={d.id} value={d.op ?? d.id}>
                        {d.id} ({d.group})
                      </option>
                    ))}
                </select>
              </label>
              <label className="login-field">
                <span>Cluster Target (`local`, `auto`, or peer)</span>
                <input className="plat-input" value={selectedNode.node ?? "local"} onChange={(e) => onUpdateNode(selectedNode.id, { node: e.target.value })} />
              </label>
            </>
          )}

          {/* Input Node Parameter Builder */}
          {selectedNode.kind === "input" && (
            <div className="plat-card">
              <div className="plat-card-head">
                <strong>Input Parameters</strong>
              </div>
              {Object.entries(selectedNode.arguments ?? {}).map(([k, v]) => (
                <div key={k} className="comp-kv-row">
                  <span className="mono">{k}</span>
                  {k === "model" && modelList.length > 0 ? (() => {
                    const strVal = String(v ?? "");
                    const hasMatch = strVal !== "" && modelList.some((m) => m.id === strVal);
                    return (
                      <select
                        className="plat-select"
                        value={strVal}
                        onChange={(e) => updateNodeArg(selectedNode, k, e.target.value)}
                      >
                        <option value="">(select model)</option>
                        {strVal !== "" && !hasMatch && (
                          <option value={strVal}>{strVal}</option>
                        )}
                        {modelList.map((m) => (
                          <option key={m.id} value={m.id}>{m.id}</option>
                        ))}
                      </select>
                    );
                  })() : (
                    <input
                      className="plat-input"
                      value={typeof v === "string" ? v : JSON.stringify(v)}
                      onChange={(e) => {
                        const raw = e.target.value;
                        let next: unknown = raw;
                        if (raw.startsWith("[") || raw.startsWith("{")) {
                          try {
                            next = JSON.parse(raw);
                          } catch {
                            next = raw;
                          }
                        }
                        updateNodeArg(selectedNode, k, next);
                      }}
                    />
                  )}
                  <button type="button" className="plat-btn danger" onClick={() => updateNodeArg(selectedNode, k, undefined)}>×</button>
                </div>
              ))}
              <div className="comp-kv-add">
                <input
                  className="plat-input"
                  placeholder="New key (e.g. prompt, texts)…"
                  value={newParamKey}
                  onChange={(e) => setNewParamKey(e.target.value)}
                />
                <button
                  type="button"
                  className="plat-btn"
                  onClick={() => {
                    const k = newParamKey.trim();
                    if (!k) return;
                    updateNodeArg(selectedNode, k, "");
                    setNewParamKey("");
                  }}
                >
                  + Add
                </button>
              </div>
            </div>
          )}

          {/* Schema-Driven Arguments vs Raw JSON Toggle */}
          {selectedNode.kind !== "input" && (
            <div className="plat-card">
              <div className="plat-card-head">
                <strong>Arguments</strong>
                <button type="button" className="plat-btn" onClick={() => setRawJsonMode((v) => !v)}>
                  {rawJsonMode ? "Typed Form" : "Raw JSON"}
                </button>
              </div>
              {rawJsonMode ? (
                <>
                  <textarea
                    className="plat-textarea"
                    value={argsDraft}
                    onChange={(e) => {
                      const text = e.target.value;
                      setArgsDraft(text);
                      try {
                        const parsed = JSON.parse(text) as Record<string, unknown>;
                        onUpdateNode(selectedNode.id, { arguments: parsed });
                        setArgsErr("");
                      } catch (err) {
                        setArgsErr(errorText(err));
                      }
                    }}
                  />
                  {argsErr && <div className="login-error">{argsErr}</div>}
                </>
              ) : (
                <div className="comp-schema-fields">
                  {(selectedLayout?.allInputs ?? []).map((p) => {
                    const wiredEdge = selectedLayout?.wiredIn.get(p.name);
                    const curVal = getNestedValue(selectedNode.arguments ?? {}, p.name);
                    return (
                      <div key={p.name} className="comp-field">
                        <div className="comp-field-head">
                          <span className="mono">
                            {p.name}
                            {p.required ? "*" : ""}
                          </span>
                          <span className="comp-type-pill" data-ptype={p.port_type}>{p.port_type}</span>
                        </div>
                        {wiredEdge ? (
                          <div className="comp-wired-pill">
                            ← {wiredEdge.from_node}.{wiredEdge.from_path || "*"}
                            <button type="button" className="plat-btn danger" onClick={() => onDeleteEdge(wiredEdge.id)}>×</button>
                          </div>
                        ) : p.name === "source" && selectedNode.kind === "script" ? (
                          <textarea
                            className="plat-textarea"
                            spellCheck={false}
                            value={String(curVal ?? "")}
                            onChange={(e) => updateNodeArg(selectedNode, p.name, e.target.value)}
                          />
                        ) : p.enum_values && p.enum_values.length > 0 ? (
                          <select
                            className="plat-select"
                            value={String(curVal ?? p.default ?? "")}
                            onChange={(e) => updateNodeArg(selectedNode, p.name, e.target.value)}
                          >
                            <option value="">(unset)</option>
                            {p.enum_values.map((v) => (
                              <option key={v} value={v}>{v}</option>
                            ))}
                          </select>
                        ) : p.port_type === "model" && modelList.length > 0 ? (() => {
                          const strVal = String(curVal ?? "");
                          const hasMatch = strVal !== "" && modelList.some((m) => m.id === strVal);
                          return (
                            <select
                              className="plat-select"
                              value={strVal}
                              onChange={(e) => updateNodeArg(selectedNode, p.name, e.target.value || undefined)}
                            >
                              <option value="">(select model or wire)</option>
                              {strVal !== "" && !hasMatch && (
                                <option value={strVal}>{strVal}</option>
                              )}
                              {modelList.map((m) => (
                                <option key={m.id} value={m.id}>{m.id}</option>
                              ))}
                            </select>
                          );
                        })() : p.port_type === "boolean" ? (
                          <label className="comp-check">
                            <input
                              type="checkbox"
                              checked={Boolean(curVal ?? p.default ?? false)}
                              onChange={(e) => updateNodeArg(selectedNode, p.name, e.target.checked)}
                            />
                            <span>{Boolean(curVal ?? p.default ?? false) ? "true" : "false"}</span>
                          </label>
                        ) : p.port_type === "number" ? (
                          <input
                            type="number"
                            className="plat-input"
                            value={curVal === undefined || curVal === null ? "" : String(curVal)}
                            placeholder={p.default !== undefined ? String(p.default) : ""}
                            onChange={(e) => updateNodeArg(selectedNode, p.name, e.target.value === "" ? undefined : Number(e.target.value))}
                          />
                        ) : p.port_type === "object" || p.port_type === "array" ? (
                          <input
                            className="plat-input"
                            placeholder={p.port_type === "array" ? "[...]" : "{...}"}
                            value={curVal === undefined ? "" : JSON.stringify(curVal)}
                            onChange={(e) => {
                              const raw = e.target.value.trim();
                              if (!raw) return updateNodeArg(selectedNode, p.name, undefined);
                              try {
                                updateNodeArg(selectedNode, p.name, JSON.parse(raw));
                              } catch {
                                // keep typing until valid JSON
                              }
                            }}
                          />
                        ) : (
                          <input
                            className="plat-input"
                            value={curVal === undefined || curVal === null ? "" : String(curVal)}
                            placeholder={p.description?.slice(0, 48) ?? ""}
                            onChange={(e) => updateNodeArg(selectedNode, p.name, e.target.value === "" ? undefined : e.target.value)}
                          />
                        )}
                        {p.description && <div className="comp-field-help">{p.description}</div>}
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          )}

          {/* Output Ports Descriptor Reference */}
          <div className="plat-card">
            <div className="plat-card-head">
              <strong>Outputs</strong>
              <span className="plat-badge">{selectedLayout?.allOutputs.length ?? 0}</span>
            </div>
            <div className="comp-out-list">
              {(selectedLayout?.allOutputs ?? []).map((o) => (
                <div key={o.name || "_root"} className="comp-out-item" title={o.description}>
                  <span className="mono">{o.name || "(root)"}</span>
                  <span className="comp-type-pill" data-ptype={o.port_type}>{o.port_type}</span>
                </div>
              ))}
            </div>
          </div>

          {/* Live Run Output */}
          {(() => {
            const nr = runState?.node_results[selectedNode.id];
            if (!nr) return null;
            return (
              <div className="plat-card">
                <div className="plat-card-head">
                  <span>Output ({nr.duration_ms}ms)</span>
                  <span className={`plat-badge ${nr.status}`}>{nr.status}</span>
                </div>
                <div className="plat-actions">
                  {selectedNode.op === OP.trace_flow && (
                    <button type="button" className="plat-btn primary" onClick={openExplore}>
                      Open in Observatory
                    </button>
                  )}
                  {onInspectResult && nr.output !== undefined && (
                    <button
                      type="button"
                      className="plat-btn"
                      onClick={() => onInspectResult(selectedNode.op ?? selectedNode.kind, nr.output)}
                    >
                      View in Lab Result
                    </button>
                  )}
                </div>
                {nr.artifact_uri && <div className="plat-sub mono">{nr.artifact_uri}</div>}
                <pre className="plat-pre">{JSON.stringify(nr.error ?? nr.output ?? {}, null, 2)}</pre>
              </div>
            );
          })()}
        </>
      ) : selectedEdge ? (
        (() => {
          const upLay = nodeLayouts.get(selectedEdge.from_node);
          const dnLay = nodeLayouts.get(selectedEdge.to_node);
          return (
            <>
              <div className="plat-card-head">
                <span className="plat-title">Wire Mapping</span>
                <button type="button" className="plat-btn danger" onClick={() => onDeleteEdge(selectedEdge.id)}>Unwire</button>
              </div>
              <div className="plat-sub mono">
                {selectedEdge.from_node} → {selectedEdge.to_node}
              </div>
              <label className="login-field">
                <span>Source Output Port</span>
                <select
                  className="plat-select"
                  value={selectedEdge.from_path}
                  onChange={(e) => onUpdateEdge(selectedEdge.id, { from_path: e.target.value })}
                >
                  {(upLay?.allOutputs ?? [{ name: "", label: "result", port_type: "any" }]).map((p) => (
                    <option key={p.name || "_root"} value={p.name}>
                      {p.name || "(root result)"} [{p.port_type}]
                    </option>
                  ))}
                </select>
              </label>
              <label className="login-field">
                <span>Custom Output Path (dot-path / JSON pointer)</span>
                <input
                  className="plat-input"
                  value={selectedEdge.from_path}
                  onChange={(e) => onUpdateEdge(selectedEdge.id, { from_path: e.target.value })}
                />
              </label>
              <label className="login-field">
                <span>Target Input Port</span>
                <select
                  className="plat-select"
                  value={selectedEdge.to_arg}
                  onChange={(e) => onUpdateEdge(selectedEdge.id, { to_arg: e.target.value })}
                >
                  {(dnLay?.allInputs ?? [{ name: "value", label: "value", port_type: "any" }]).map((p) => (
                    <option key={p.name} value={p.name}>
                      {p.name} [{p.port_type}]{p.required ? " *" : ""}
                    </option>
                  ))}
                </select>
              </label>
              <label className="login-field">
                <span>Custom Target Argument</span>
                <input
                  className="plat-input"
                  value={selectedEdge.to_arg}
                  onChange={(e) => onUpdateEdge(selectedEdge.id, { to_arg: e.target.value })}
                />
              </label>
            </>
          );
        })()
      ) : (
        <>
          <div className="plat-title">Workflow</div>
          <div className="plat-sub">
            Drag sockets to wire outputs to inputs, or select any node/wire to edit its schema arguments.
          </div>
          <label className="login-field">
            <span>Workflow ID</span>
            <input className="plat-input" value={graph.id} onChange={(e) => onChangeGraph({ ...graph, id: e.target.value })} />
          </label>
          <label className="login-field">
            <span>Description</span>
            <textarea
              className="plat-textarea"
              value={graph.description ?? ""}
              onChange={(e) => onChangeGraph({ ...graph, description: e.target.value })}
            />
          </label>
          {runState && (
            <div className="plat-card">
              <div className="plat-card-head">
                <span>Run {runState.run_id}</span>
                <span className={`plat-badge ${runState.state}`}>{runState.state}</span>
              </div>
              <div className="plat-sub">{runState.nodes_done}/{runState.nodes_total} nodes · {runState.elapsed_ms} ms</div>
              <pre className="plat-pre">{JSON.stringify(runState.outputs, null, 2)}</pre>
            </div>
          )}
        </>
      )}

      {/* Inline JSON Bundle Import/Export */}
      {bundleModal && (
        <div className="plat-card">
          <div className="plat-card-head">
            <strong>Workflow JSON</strong>
            <button type="button" className="plat-btn" onClick={() => onSetBundleModal(null)}>Close</button>
          </div>
          <CodeEditor
            language="json"
            ariaLabel="Workflow JSON"
            minRows={10}
            value={bundleModal.text}
            onChange={(next) => onSetBundleModal({ ...bundleModal, text: next })}
          />
          <div className="plat-actions">
            <button
              type="button"
              className="plat-btn"
              onClick={() => {
                void navigator.clipboard?.writeText(bundleModal.text).catch(() => undefined);
                status("Copied WorkflowGraph JSON to clipboard.");
              }}
            >
              Copy
            </button>
            <button
              type="button"
              className="plat-btn primary"
              onClick={() => {
                try {
                  const parsed = JSON.parse(bundleModal.text) as WorkflowGraph;
                  if (!Array.isArray(parsed.nodes) || !Array.isArray(parsed.edges)) {
                    throw new Error("missing nodes/edges arrays");
                  }
                  onChangeGraph(parsed);
                  onSelectNode(parsed.nodes[0]?.id ?? null);
                  onSelectEdge(null);
                  onSetBundleModal(null);
                  status(`Imported workflow ${parsed.name || parsed.id}`);
                } catch (e) {
                  status(`Invalid JSON: ${errorText(e)}`, "error");
                }
              }}
            >
              Apply JSON
            </button>
          </div>
        </div>
      )}
    </aside>
  );
}
