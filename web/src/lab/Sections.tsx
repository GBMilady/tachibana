// The sections of a result view: one component per kind (`heatmap`, `bars`, `table`,
// `scatter`, `text_pair`, `tokens`, `lines`). A section is drawn from what `result_view`
// gave and nothing else: the page shapes no number. Geometry that depends on data is a
// custom property (`--v`, `--cols`) or an attribute of an SVG element React builds; a
// colour is a role, named by the core and put on as the custom property `--c`.

import { Fragment } from "react";
import { heatClass } from "../controls/Tokens";
import { Meter } from "../controls/Meter";
import { Table } from "../controls/Table";
import { TextButton } from "../controls/TextButton";
import { vars } from "../controls/vars";
import type { BarsSection, HeatmapSection, Line, LinesSection, ScatterSection, Section, TableSection, TextPairSection, TokensSection, ViewToken } from "../types/lab";

/** What a section is drawn with besides itself: where its cursor is, how it is sorted,
    what its points are coloured by, and what a gesture on it asks for. */
export interface SectionUi {
  row: number;
  col: number;
  /** A table's sort by hand; undefined: the one the section starts with. */
  sort?: { column: number; descending: boolean } | null;
  /** A scatter's colouring by hand. */
  mode?: number;
  /** The log-probabilities at which the heat steps begin (`describe.tokens.heat`). */
  heat: readonly number[];
  onMove: (row: number, col: number) => void;
  /** Enter, a double click: a cell that opens, a row that asks again. */
  onOpen: (row: number, col: number) => void;
  onSort: (column: number) => void;
  onMode: (mode: number) => void;
}

/** Lines of words, each word in the role the core names. */
export function Lines({ lines, className }: { lines: Line[]; className?: string }) {
  if (!lines.length) return null;
  return (
    <div className={className ? `view-lines ${className}` : "view-lines"}>
      {lines.map((line, i) => (
        <p key={i}>
          {line.map((seg, j) => (
            <span key={j} className={seg.bold ? "seg bold" : "seg"} data-level={seg.level === undefined ? undefined : ""} style={vars({ "--c": `var(--${seg.role})`, "--v": seg.level })}>
              {seg.text}
            </span>
          ))}
        </p>
      ))}
    </div>
  );
}

// ---- heatmap -----------------------------------------------------------------------------------

/** How strongly a cell is marked, 0 to 1, on the section's own scale. */
function strength(v: number | null, scale: HeatmapSection["scale"]): number {
  if (v === null || scale.min === null || scale.max === null) return 0;
  if (scale.diverging) {
    const far = Math.max(Math.abs(scale.min), Math.abs(scale.max));
    return far > 0 ? Math.abs(v) / far : 0;
  }
  return scale.max > scale.min ? (v - scale.min) / (scale.max - scale.min) : 1;
}

function Heatmap({ s, ui }: { s: HeatmapSection; ui: SectionUi }) {
  const at = s.cells[ui.row]?.[ui.col];
  // the selected row's largest values, as bars
  const top = s.row_bars
    ? (s.cells[ui.row] ?? [])
        .map((cell, c) => ({ cell, c }))
        .filter((x) => x.cell.v !== null)
        .sort((a, b) => Math.abs(b.cell.v ?? 0) - Math.abs(a.cell.v ?? 0))
        .slice(0, 8)
    : [];
  return (
    <>
      <div className="heatmap" role="grid" aria-label={s.title} style={vars({ "--cols": s.cols.length })}>
        <span className="hm-head" />
        {s.cols.map((c, i) => (
          <span key={i} className="hm-head mono cut" title={c}>
            {c}
          </span>
        ))}
        {s.rows.map((label, r) => (
          <Fragment key={r}>
            <span className="hm-label mono muted cut" title={label}>
              {label}
            </span>
            {(s.cells[r] ?? []).map((cell, c) => (
              <span
                key={c}
                role="gridcell"
                className="hm-cell mono cut"
                aria-selected={r === ui.row && c === ui.col}
                data-below={s.scale.diverging && (cell.v ?? 0) < 0 ? "" : undefined}
                title={[cell.num, ...(cell.detail ?? [])].filter(Boolean).join("\n")}
                style={vars({ "--v": strength(cell.v, s.scale) })}
                onClick={() => ui.onMove(r, c)}
                onDoubleClick={() => ui.onOpen(r, c)}
              >
                {cell.text}
              </span>
            ))}
          </Fragment>
        ))}
      </div>
      {at ? (
        <p className="pad hm-at">
          <span className="muted">{`${s.rows[ui.row] ?? ""} × ${s.cols[ui.col] ?? ""}   `}</span>
          <span className="mono">{at.num ?? at.text}</span>
          {at.detail?.length ? <span className="muted">{`   ${at.detail.join("   ")}`}</span> : null}
          {s.drill ? <span className="faint">   Enter opens this cell</span> : null}
        </p>
      ) : null}
      {top.length ? (
        <div className="bars view-bars">
          {top.map(({ cell, c }) => (
            <Meter key={c} label={<span className="mono muted cut">{s.cols[c]}</span>} fraction={strength(cell.v, s.scale)} value={cell.num ?? cell.text} />
          ))}
        </div>
      ) : null}
    </>
  );
}

// ---- bars --------------------------------------------------------------------------------------

function Bars({ s, ui }: { s: BarsSection; ui: SectionUi }) {
  const far = Math.max(Math.abs(s.min), Math.abs(s.max));
  // sorted by hand: by size, largest first or smallest first
  const items = s.items.map((item, i) => ({ item, i }));
  if (ui.sort) items.sort((a, b) => (ui.sort?.descending ? b.item.value - a.item.value : a.item.value - b.item.value));
  return (
    <div className="bars view-bars">
      {items.map(({ item, i }) => (
        <div key={i} className="bar-row" aria-selected={i === ui.row} style={vars({ "--c": `var(--${item.tone})` })} onClick={() => ui.onMove(i, 0)}>
          <Meter
            label={<span className="mono cut">{item.label}</span>}
            fraction={far > 0 ? Math.abs(item.value) / far : 0}
            value={item.lo !== undefined && item.hi !== undefined ? `${item.display}   ${item.lo.toPrecision(4)} to ${item.hi.toPrecision(4)}` : item.display}
            text={`${item.label} ${item.display}`}
          />
        </div>
      ))}
    </div>
  );
}

// ---- table -------------------------------------------------------------------------------------

/** The rows of a table in the order they are shown, each with its place in the section. */
export function tableOrder(s: TableSection, sort: { column: number; descending: boolean } | null | undefined): number[] {
  const by = sort === undefined ? (s.sort ?? null) : sort;
  const order = s.rows.map((_, i) => i);
  if (!by) return order;
  const dir = by.descending ? -1 : 1;
  return order.sort((a, b) => {
    const x = s.rows[a]?.[by.column];
    const y = s.rows[b]?.[by.column];
    if (x === null || x === undefined) return y === null || y === undefined ? a - b : 1;
    if (y === null || y === undefined) return -1;
    const cmp = typeof x === "number" && typeof y === "number" ? x - y : String(x).localeCompare(String(y));
    return cmp * dir || a - b;
  });
}

function ViewTable({ s, ui }: { s: TableSection; ui: SectionUi }) {
  const by = ui.sort === undefined ? (s.sort ?? null) : ui.sort;
  const order = tableOrder(s, ui.sort);
  const detail = s.detail?.[ui.row] ?? [];
  return (
    <>
      {s.select ? (
        <p className="pad chips">
          <span className="muted">{s.select.label}</span>
          {s.select.items.map((item, i) => (
            <TextButton key={i} pressed={i === ui.row} onPress={() => ui.onMove(i, 0)}>
              {item}
            </TextButton>
          ))}
        </p>
      ) : null}
      <Table
        label={s.title}
        className="view-table"
        columns={s.columns.map((c, i) => ({ key: String(i), label: c.label, num: c.num }))}
        rows={order.map((r) => ({ key: String(r), cells: (s.text[r] ?? []).map((text) => text ?? "") }))}
        selected={String(ui.row)}
        onSelect={(key) => ui.onMove(Number(key), 0)}
        onOpen={(key) => ui.onOpen(Number(key), 0)}
        sort={by ? { key: String(by.column), descending: by.descending } : undefined}
        onSort={(key) => ui.onSort(Number(key))}
      />
      <Lines lines={detail} className="row-detail" />
    </>
  );
}

// ---- scatter -----------------------------------------------------------------------------------

function Scatter({ s, ui }: { s: ScatterSection; ui: SectionUi }) {
  const mode = Math.min(ui.mode ?? s.mode, Math.max(0, s.by.length - 1));
  const groups = s.groups[mode] ?? [];
  const roleOf = (group: string) => s.roles[Math.max(0, groups.indexOf(group)) % Math.max(1, s.roles.length)] ?? "text";
  const b = s.bounds;
  const w = b ? b.x1 - b.x0 : 1;
  const h = b ? b.y1 - b.y0 : 1;
  const at = s.points[ui.row];
  return (
    <>
      <p className="pad chips">
        <span className="muted">coloured by</span>
        {s.by.map((name, i) => (
          <TextButton key={name} pressed={i === mode} onPress={() => ui.onMode(i)}>
            {name}
          </TextButton>
        ))}
      </p>
      {b ? (
        <svg className="scatter" viewBox="0 0 100 100" preserveAspectRatio="none" role="img" aria-label={`${s.title}: ${s.points.length} points`}>
          {s.points.map((p, i) => (
            <line key={i} className="pt" x1={((p.x - b.x0) / w) * 100} y1={100 - ((p.y - b.y0) / h) * 100} x2={((p.x - b.x0) / w) * 100} y2={100 - ((p.y - b.y0) / h) * 100} data-at={i === ui.row ? "" : undefined} style={vars({ "--c": `var(--${roleOf(p.groups[mode] ?? "")})` })} onClick={() => ui.onMove(i, 0)}>
              <title>{`${p.label}   ${p.groups[mode] ?? ""}`}</title>
            </line>
          ))}
        </svg>
      ) : (
        <p className="empty">The projection has no points.</p>
      )}
      <p className="pad legend-groups">
        {groups.map((g) => (
          <span key={g} className="seg" style={vars({ "--c": `var(--${roleOf(g)})` })}>
            {`● ${g}`}
          </span>
        ))}
      </p>
      {at ? (
        <p className="pad hm-at">
          <span className="mono">{at.label}</span>
          <span className="muted">{`   ${at.groups.join("   ")}   ${at.x.toPrecision(4)}, ${at.y.toPrecision(4)}`}</span>
        </p>
      ) : null}
    </>
  );
}

// ---- text ----------------------------------------------------------------------------------------

function Pieces({ tokens, heat, from }: { tokens: ViewToken[]; heat: readonly number[]; from?: number }) {
  return (
    <>
      {tokens.map((t, i) => {
        const cls = [t.logprob === undefined ? "" : heatClass(t.logprob, heat), from !== undefined && i >= from ? "differs" : ""].filter(Boolean).join(" ");
        return (
          <span key={i} className={cls || undefined} title={t.logprob === undefined ? undefined : `log-p ${t.logprob.toFixed(3)}`}>
            {t.piece}
          </span>
        );
      })}
    </>
  );
}

function TextPair({ s, ui }: { s: TextPairSection; ui: SectionUi }) {
  const side = (x: TextPairSection["a"]) => (
    <div>
      <p className="pad muted">{x.label}</p>
      <div className="output view-text" data-heat="on">
        {x.tokens.length ? <Pieces tokens={x.tokens} heat={ui.heat} from={s.first_difference} /> : x.text}
      </div>
    </div>
  );
  return (
    <>
      <div className="text-pair">
        {side(s.a)}
        {side(s.b)}
      </div>
      <p className="pad muted">{s.first_difference === undefined ? `the two are the same for all ${s.common} tokens` : `the same for ${s.common} tokens; what differs from token ${s.first_difference + 1} on is heavy`}</p>
    </>
  );
}

function TokenRows({ s, ui }: { s: TokensSection; ui: SectionUi }) {
  return (
    <>
      {s.rows.map((row, i) => (
        <div key={i} className="token-row">
          {row.label ? <p className="pad muted">{row.label}</p> : null}
          <div className="output view-text" data-heat="on">
            <Pieces tokens={row.tokens} heat={ui.heat} />
          </div>
        </div>
      ))}
    </>
  );
}

function PlainLines({ s }: { s: LinesSection }) {
  // (the header of such a section is its lines, each word in its role)
  if (s.header.length) return null;
  return (
    <div className="view-lines">
      {s.lines.map((line, i) => (
        <p key={i}>{line}</p>
      ))}
    </div>
  );
}

/** A section of a result view: its header lines, the part its kind draws, its footer. */
export function SectionView({ section, ui }: { section: Section; ui: SectionUi }) {
  let body;
  switch (section.kind) {
    case "heatmap":
      body = <Heatmap s={section} ui={ui} />;
      break;
    case "bars":
      body = <Bars s={section} ui={ui} />;
      break;
    case "table":
      body = <ViewTable s={section} ui={ui} />;
      break;
    case "scatter":
      body = <Scatter s={section} ui={ui} />;
      break;
    case "text_pair":
      body = <TextPair s={section} ui={ui} />;
      break;
    case "tokens":
      body = <TokenRows s={section} ui={ui} />;
      break;
    case "lines":
      body = <PlainLines s={section} />;
      break;
  }
  return (
    <div className="section" data-kind={section.kind}>
      <Lines lines={section.header} className="section-head" />
      {body}
      <Lines lines={section.footer} className="section-foot" />
    </div>
  );
}
