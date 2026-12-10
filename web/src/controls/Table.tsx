// A table: the header muted and sticky, the sorted column heavy with its mark, numbers in
// the measuring face and right aligned, the cursor row as in a list. `edge` puts the one
// vertical rule of the design before a column: between two groups of columns.

import type { ReactNode } from "react";

export interface TableColumn {
  key: string;
  label: ReactNode;
  /** A number: the measuring face, right aligned. */
  num?: boolean;
  edge?: boolean;
  tip?: string;
  className?: string;
}

export interface TableRow {
  key: string;
  cells: ReactNode[];
  className?: string;
  tip?: string;
}

export interface TableProps {
  label: string;
  columns: TableColumn[];
  rows: TableRow[];
  /** The key of the cursor row. */
  selected?: string;
  onSelect?: (key: string) => void;
  onOpen?: (key: string) => void;
  /** The sorted column and its direction; a click on a head asks for a sort. */
  sort?: { key: string; descending: boolean };
  onSort?: (key: string) => void;
  className?: string;
}

function cellClass(c: TableColumn): string | undefined {
  return [c.num ? "num" : "", c.edge ? "group-edge" : "", c.className ?? ""].filter(Boolean).join(" ") || undefined;
}

export function Table({ label, columns, rows, selected, onSelect, onOpen, sort, onSort, className }: TableProps) {
  return (
    <table className={className ? `table ${className}` : "table"} aria-label={label}>
      <thead>
        <tr>
          {columns.map((c) => (
            <th key={c.key} scope="col" className={cellClass(c)} data-tip={c.tip} aria-sort={sort?.key === c.key ? (sort.descending ? "descending" : "ascending") : undefined} onClick={onSort ? () => onSort(c.key) : undefined}>
              {c.label}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.key} className={r.className} data-tip={r.tip} aria-selected={selected === undefined ? undefined : selected === r.key} onClick={onSelect ? () => onSelect(r.key) : undefined} onDoubleClick={onOpen ? () => onOpen(r.key) : undefined}>
            {r.cells.map((cell, i) => (
              <td key={columns[i]?.key ?? i} className={columns[i] ? cellClass(columns[i]) : undefined}>
                {cell}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
