// Left Node Palette sidebar for the Lab Visual DAG Compositor (flow control nodes + typed ops).

import { useMemo, useState } from "react";
import type { NodeDescriptor } from "../catalog";

export interface NodePaletteProps {
  catalog: NodeDescriptor[];
  onAddNode: (desc: NodeDescriptor) => void;
}

export function NodePalette({ catalog, onAddNode }: NodePaletteProps) {
  const [paletteQuery, setPaletteQuery] = useState("");
  const [groupFilter, setGroupFilter] = useState<string>("all");

  const flowDescriptors = useMemo(() => catalog.filter((d) => d.kind !== "op"), [catalog]);
  const opGroups = useMemo(
    () => Array.from(new Set(catalog.filter((d) => d.kind === "op").map((d) => d.group))),
    [catalog],
  );

  const filteredOps = useMemo(() => {
    const q = paletteQuery.trim().toLowerCase();
    return catalog.filter((d) => {
      if (d.kind !== "op") return false;
      if (groupFilter !== "all" && d.group !== groupFilter) return false;
      if (!q) return true;
      return (
        d.id.toLowerCase().includes(q) ||
        d.group.toLowerCase().includes(q) ||
        d.summary.toLowerCase().includes(q) ||
        d.inputs.some((p) => p.name.toLowerCase().includes(q)) ||
        d.outputs.some((p) => p.name.toLowerCase().includes(q))
      );
    });
  }, [catalog, paletteQuery, groupFilter]);

  const groupedOps = useMemo(() => {
    const out: { group: string; items: NodeDescriptor[] }[] = [];
    const byGroup = new Map<string, NodeDescriptor[]>();
    for (const d of filteredOps) {
      const list = byGroup.get(d.group) ?? [];
      list.push(d);
      byGroup.set(d.group, list);
    }
    for (const [group, items] of byGroup) out.push({ group, items });
    return out;
  }, [filteredOps]);

  return (
    <aside className="comp-palette">
      <div className="comp-palette-head">
        <div className="plat-card-head">
          <span className="plat-title">Nodes</span>
          <span className="plat-badge">{filteredOps.length}</span>
        </div>
        <input
          type="text"
          className="plat-input"
          placeholder="Filter…"
          value={paletteQuery}
          onChange={(e) => setPaletteQuery(e.target.value)}
        />
        <select
          className="plat-select"
          value={groupFilter}
          onChange={(e) => setGroupFilter(e.target.value)}
          aria-label="Filter by Lab group"
        >
          <option value="all">All Lab groups</option>
          {opGroups.map((g) => (
            <option key={g} value={g}>{g}</option>
          ))}
        </select>
        <div className="comp-flow-grid">
          {flowDescriptors.map((d) => (
            <button
              key={d.id}
              type="button"
              className="comp-pal-btn special"
              data-kind={d.kind}
              title={d.summary}
              onClick={() => onAddNode(d)}
            >
              <span>+ {d.kind}</span>
            </button>
          ))}
        </div>
      </div>
      <div className="comp-palette-list">
        {groupedOps.map(({ group, items }) => (
          <div key={group} className="comp-pal-group">
            <div className="comp-pal-group-name">{group}</div>
            {items.map((d) => (
              <button
                key={d.id}
                type="button"
                className="comp-pal-btn"
                title={`${d.summary}\nInputs: ${d.inputs.length} · Outputs: ${d.outputs.length} · Role: ${d.role}`}
                onClick={() => onAddNode(d)}
              >
                <span className="cut">{d.title}</span>
                <span className="comp-pal-meta">
                  {d.execution === "job" ? "job " : ""}
                  {d.inputs.length}→{d.outputs.length}
                </span>
              </button>
            ))}
          </div>
        ))}
        {groupedOps.length === 0 && <div className="plat-sub">No operation matches.</div>}
      </div>
    </aside>
  );
}
