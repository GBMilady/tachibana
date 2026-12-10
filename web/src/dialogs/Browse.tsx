// The directory browser: one directory as `fs_list` lists it (directories first, the way
// up, where `~` goes, why a directory is empty). The page reads no file system: every step
// is another call. Enter opens a directory or picks the row, Space picks the directory
// that is open, Left goes up, `.` shows dotfiles, `~` goes where file browsers open.
//
// `PickList` is the list of a dialog that has more rows than a dialog has answers: it
// keeps the keyboard, and the dialog's own answers stay below it.

import { useCallback, useEffect, useRef, useState } from "react";
import type { KeyboardEvent, ReactNode } from "react";
import { openDialog } from "../actions/effects";
import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { Item, List } from "../controls/List";
import { OP } from "../gen/ids";
import { patch, ui } from "../store/store";
import type { FsEntry, FsList } from "../types/lab";

export interface PickRow {
  key: string;
  cells: ReactNode;
  disabled?: boolean;
}

export interface PickListProps {
  label: string;
  rows: PickRow[];
  at: number;
  onMove: (at: number) => void;
  /** Enter, a double click. */
  onOpen: (at: number) => void;
  /** Any other key: true when it was used. */
  onKey?: (e: KeyboardEvent<HTMLDivElement>) => boolean;
  empty?: string;
}

/** A list with a cursor inside a dialog. It takes the keyboard when the dialog opens. */
export function PickList({ label, rows, at, onMove, onOpen, onKey, empty }: PickListProps) {
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    // a list that arrives after its dialog opened (a directory being read) takes the keyboard
    if (!(document.activeElement instanceof HTMLInputElement)) box.current?.focus();
  }, []);
  const key = (e: KeyboardEvent<HTMLDivElement>) => {
    const last = rows.length - 1;
    let used = true;
    if (e.key === "ArrowDown") onMove(Math.min(last, at + 1));
    else if (e.key === "ArrowUp") onMove(Math.max(0, at - 1));
    else if (e.key === "PageDown") onMove(Math.min(last, at + 10));
    else if (e.key === "PageUp") onMove(Math.max(0, at - 10));
    else if (e.key === "Home") onMove(0);
    else if (e.key === "End") onMove(Math.max(0, last));
    else if (e.key === "Enter") onOpen(at);
    else used = onKey?.(e) ?? false;
    if (!used) return;
    e.preventDefault();
    e.stopPropagation();
  };
  return (
    <div ref={box} className="pick-list scroll" tabIndex={-1} data-autofocus onKeyDown={key}>
      <List label={label} className="plain">
        {rows.map((row, i) => (
          <Item key={row.key} selected={i === at} disabled={row.disabled} onSelect={() => onMove(i)} onOpen={() => onOpen(i)}>
            {row.cells}
          </Item>
        ))}
      </List>
      {rows.length === 0 && empty ? <p className="empty">{empty}</p> : null}
    </div>
  );
}

export interface BrowseSpec {
  title: string;
  /** A directory or a file to start at; left out: where file browsers open (`paths.browse`). */
  start?: string;
  /** A file may be the answer; without it only a directory is. */
  files: boolean;
  done: (path: string) => void;
}

function join(dir: string, name: string): string {
  return dir.endsWith("/") || dir.endsWith("\\") ? `${dir}${name}` : `${dir}/${name}`;
}

function bytes(n: number | undefined): string {
  if (n === undefined) return "";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KiB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MiB`;
}

function Browser({ spec }: { spec: BrowseSpec }) {
  const [listing, setListing] = useState<FsList | null>(null);
  const [at, setAt] = useState(0);
  const [failed, setFailed] = useState("");
  const hidden = useRef(false);

  const read = useCallback((dir: string | undefined) => {
    call(OP.fs_list, { ...(dir === undefined ? {} : { dir }), hidden: hidden.current })
      .then((got) => {
        setListing(got);
        setFailed("");
        // the cursor starts on the row the core names (the file or directory asked for)
        const select = typeof got.select === "string" ? got.entries.findIndex((e) => e.name === got.select) : -1;
        setAt(select < 0 ? 0 : select + (got.parent ? 1 : 0));
      })
      .catch((e: unknown) => setFailed(errorText(e)));
  }, []);

  useEffect(() => read(spec.start), [read, spec.start]);

  const pick = (path: string) => {
    patch(ui, { dialog: null });
    // where the next browser opens, when the setting asks for that (the core decides)
    call(OP.settings_set, { state: { browse_dir: listing?.dir ?? path } }).catch(() => undefined);
    spec.done(path);
  };

  if (failed) return <p className="lead error">{failed}</p>;
  if (!listing) return <p className="pad muted">reading the directory</p>;

  const up: FsEntry[] = listing.parent ? [{ name: "..", kind: "dir" }] : [];
  const entries = [...up, ...listing.entries];
  const open = (i: number) => {
    const entry = entries[i];
    if (!entry) return;
    if (entry.name === ".." && listing.parent) return read(listing.parent);
    if (entry.kind === "dir") return read(join(listing.dir, entry.name));
    if (spec.files) pick(join(listing.dir, entry.name));
  };
  const key = (e: KeyboardEvent<HTMLDivElement>): boolean => {
    if (e.key === "ArrowLeft" || e.key === "Backspace") {
      if (listing.parent) read(listing.parent);
      return true;
    }
    if (e.key === "ArrowRight") return (open(at), true);
    if (e.key === " ") {
      // the row as it is: a file where a file is wanted, else the directory that is open
      const entry = entries[at];
      if (spec.files && entry && entry.kind === "file") pick(join(listing.dir, entry.name));
      else if (!spec.files) pick(entry && entry.kind === "dir" && entry.name !== ".." ? join(listing.dir, entry.name) : listing.dir);
      return true;
    }
    if (e.key === ".") {
      hidden.current = !hidden.current;
      read(listing.dir);
      return true;
    }
    if (e.key === "~") return (read(listing.home), true);
    return false;
  };

  return (
    <div className="browser">
      <p className="pad mono browser-dir">{listing.dir}</p>
      {listing.error ? <p className="pad warn">{`! ${listing.error}`}</p> : null}
      <PickList
        label={`Entries of ${listing.dir}`}
        at={Math.min(at, Math.max(0, entries.length - 1))}
        onMove={setAt}
        onOpen={open}
        onKey={key}
        empty={listing.error ? undefined : "This directory is empty."}
        rows={entries.map((entry) => ({
          key: entry.name,
          disabled: entry.kind === "file" && !spec.files,
          cells: (
            <>
              <span className="mono cut">{entry.kind === "dir" ? `${entry.name}/` : entry.name}</span>
              <span className="num muted">{entry.kind === "file" ? bytes(entry.bytes) : ""}</span>
            </>
          ),
        }))}
      />
      <p className="pad muted browser-keys">
        {`Enter opens a directory${spec.files ? " or picks a file" : ""} · Space picks ${spec.files ? "the file" : "the row as it is"} · ← up · . dotfiles${listing.hidden ? " (shown)" : ""} · ~ where file browsers open`}
        {listing.truncated ? " · the list is cut at its first 2,000 entries" : ""}
      </p>
      {spec.files ? null : (
        <p className="pad">
          <button type="button" className="btn" data-use-dir onClick={() => pick(listing.dir)}>
            use this directory
          </button>
        </p>
      )}
    </div>
  );
}

/** Opens the browser. */
export function browse(spec: BrowseSpec): void {
  openDialog({ title: spec.title, meta: spec.files ? "pick a file" : "pick a directory", wide: true, body: <Browser spec={spec} />, cancel: "Cancel" });
}
