// Reusable high-density sortable, filterable, virtualized DataTable built on
// TanStack Table v9 (`@tanstack/react-table`) + TanStack Virtual (`@tanstack/react-virtual`).
// Uses tree-shakeable `tableFeatures(...)` and CSS custom properties (`vars(...)`) for
// virtual row positioning so CSP and `page/style-is-vars` stay 100% clean.

import { useRef, useState } from "react";
import {
  columnFilteringFeature,
  createFilteredRowModel,
  createSortedRowModel,
  filterFns,
  globalFilteringFeature,
  rowSortingFeature,
  sortFns,
  tableFeatures,
  useTable,
} from "@tanstack/react-table";
import type { ColumnDef, RowData, SortingState } from "@tanstack/react-table";
import { useVirtualizer } from "@tanstack/react-virtual";
import { vars } from "../../controls/vars";

export const dataTableFeatures = tableFeatures({
  columnFilteringFeature,
  globalFilteringFeature,
  rowSortingFeature,
  filteredRowModel: createFilteredRowModel(),
  sortedRowModel: createSortedRowModel(),
  filterFns,
  sortFns,
});

export type DataTableFeatures = typeof dataTableFeatures;
export type DataTableColumn<T extends RowData> = ColumnDef<DataTableFeatures, T, unknown>;

export interface DataTableProps<T extends RowData> {
  data: T[];
  columns: DataTableColumn<T>[];
  searchPlaceholder?: string;
  emptyText?: string;
  virtualized?: boolean;
  maxHeight?: number;
  rowHeight?: number;
  ariaLabel?: string;
  initialSorting?: SortingState;
  getRowId?: (row: T, index: number) => string;
}

export function DataTable<T extends RowData>({
  data,
  columns,
  searchPlaceholder,
  emptyText = "No rows.",
  virtualized = false,
  maxHeight = 360,
  rowHeight = 31,
  ariaLabel = "Data table",
  initialSorting = [],
  getRowId,
}: DataTableProps<T>) {
  const [sorting, setSorting] = useState<SortingState>(initialSorting);
  const [globalFilter, setGlobalFilter] = useState("");
  const scrollRef = useRef<HTMLDivElement | null>(null);

  const table = useTable(
    {
      features: dataTableFeatures,
      data,
      columns,
      state: { sorting, globalFilter },
      onSortingChange: setSorting,
      onGlobalFilterChange: setGlobalFilter,
      getRowId,
    },
    (state) => ({ sorting: state.sorting, globalFilter: state.globalFilter }),
  );

  const rows = table.getRowModel().rows;
  const virtualizer = useVirtualizer({
    count: virtualized ? rows.length : 0,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => rowHeight,
    overscan: 8,
  });

  const vItems = virtualized ? virtualizer.getVirtualItems() : [];
  const useVirtualWindow = virtualized && vItems.length > 0;
  const paddingTop = useVirtualWindow ? (vItems[0]?.start ?? 0) : 0;
  const paddingBottom = useVirtualWindow
    ? Math.max(0, virtualizer.getTotalSize() - (vItems[vItems.length - 1]?.end ?? 0))
    : 0;
  const visibleRows = useVirtualWindow ? vItems.map((vi) => rows[vi.index]!).filter(Boolean) : rows;

  return (
    <div className="dt-wrap">
      {searchPlaceholder ? (
        <div className="dt-toolbar">
          <input
            type="search"
            className="plat-input dt-search"
            placeholder={searchPlaceholder}
            aria-label={searchPlaceholder}
            value={globalFilter}
            onChange={(e) => setGlobalFilter(e.target.value)}
          />
          <span className="plat-sub mono">
            {rows.length}
            {rows.length !== data.length ? ` / ${data.length}` : ""} rows
          </span>
        </div>
      ) : null}

      <div
        ref={scrollRef}
        className={`dt-scroll${virtualized ? " dt-virtual" : ""}`}
        style={vars({ "--dt-max-h": `${maxHeight}px` })}
      >
        <table className="plat-table dt-table" aria-label={ariaLabel}>
          <thead>
            {table.getHeaderGroups().map((hg) => (
              <tr key={hg.id}>
                {hg.headers.map((header) => {
                  const canSort = header.column.getCanSort();
                  const dir = header.column.getIsSorted();
                  return (
                    <th
                      key={header.id}
                      className={canSort ? "dt-sortable" : undefined}
                      aria-sort={dir === "asc" ? "ascending" : dir === "desc" ? "descending" : "none"}
                      onClick={canSort ? header.column.getToggleSortingHandler() : undefined}
                    >
                      <span className="dt-th-inner">
                        {header.isPlaceholder ? null : <table.FlexRender header={header} />}
                        {canSort ? (
                          <span className={`dt-sort-ind${dir ? " active" : ""}`} aria-hidden="true">
                            {dir === "asc" ? "▴" : dir === "desc" ? "▾" : "⇅"}
                          </span>
                        ) : null}
                      </span>
                    </th>
                  );
                })}
              </tr>
            ))}
          </thead>
          <tbody>
            {paddingTop > 0 ? (
              <tr className="dt-spacer" style={vars({ "--dt-pad-h": `${paddingTop}px` })} aria-hidden="true">
                <td colSpan={columns.length} />
              </tr>
            ) : null}

            {visibleRows.length === 0 ? (
              <tr>
                <td colSpan={columns.length} className="dt-empty">
                  {emptyText}
                </td>
              </tr>
            ) : (
              visibleRows.map((row) => (
                <tr key={row.id}>
                  {row.getAllCells().map((cell) => (
                    <td key={cell.id}>
                      <table.FlexRender cell={cell} />
                    </td>
                  ))}
                </tr>
              ))
            )}

            {paddingBottom > 0 ? (
              <tr className="dt-spacer" style={vars({ "--dt-pad-h": `${paddingBottom}px` })} aria-hidden="true">
                <td colSpan={columns.length} />
              </tr>
            ) : null}
          </tbody>
        </table>
      </div>
    </div>
  );
}
