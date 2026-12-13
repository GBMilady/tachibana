#!/usr/bin/env python3
"""Writes the blocks of the docs that are generated from the code.

A block is what stands between `<!-- generated:NAME -->` and `<!-- /generated:NAME -->`
in README.md or a page under docs/. This script is the only writer of such a block:

  settings-table    docs/settings.md   every setting, by group
  settings-scopes   docs/settings.md   the keys of each scope
  settings-fill     docs/settings.md   which argument a setting fills
  themes            docs/tui.md        the themes

Where the data comes from, and nothing else:

- `tachibana settings_get --json`: one row per setting of `settings::DEFS` (key, name,
  group, type, range, default, scope, tip, env, flag, fills, choices). The binary is run
  on the hermetic test root with a temporary home and no settings flag, so nothing saved
  on this machine is read; only the columns that define a setting are used, never its
  value in force.
- `tools/themes.json`: the themes (the table of `src/themes.rs` is written from the same
  file by `tools/gen_themes.py`).

  python3 tools/gen_docs.py            write the blocks
  python3 tools/gen_docs.py --check    write nothing; exit 1 when a block is out of date
  ... --bin PATH                       the tachibana binary (default: target/debug, then
                                       target/release, under the crate)

Plain Python 3, no packages. A second run changes nothing. `make docs` builds the binary
and runs this script; `make check-docs` runs `tools/check_docs.py`, whose first check is
that every block is what this script writes now.
"""
import json
import os
import re
import subprocess
import sys
import tempfile

CRATE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join("tests", "fixtures", "root_tiny")
# The words the Settings tab shows for a scope (`settings::Scope::label`).
SCOPE_WORDS = {"app": "this app", "shared": "shared", "profile": "profile"}
MARK = re.compile(r"(<!-- generated:([a-z0-9-]+) -->\n)(.*?)(<!-- /generated:\2 -->)", re.S)


def find_binary(argv):
    if "--bin" in argv:
        path = argv[argv.index("--bin") + 1]
        return path if os.path.isabs(path) else os.path.join(os.getcwd(), path)
    for profile in ("debug", "release"):
        path = os.path.join(CRATE, "target", profile, "tachibana")
        if os.path.exists(path):
            return path
    raise SystemExit("no tachibana binary under target/: run `cargo build` first, or give --bin PATH")


def run(binary, args, stdin=None):
    """Runs the binary in the crate directory with a temporary home and without the
    variables that change what a run reads. Returns its standard output."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("TACHIBANA_") and k not in ("LAIN_MODELS_ROOT", "NO_COLOR")}
    with tempfile.TemporaryDirectory() as home:
        env["HOME"] = home
        env["XDG_CONFIG_HOME"] = os.path.join(home, ".config")
        out = subprocess.run([binary, "--root", ROOT] + args, cwd=CRATE, env=env, input=stdin, capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"tachibana {' '.join(args)} failed ({out.returncode}): {out.stderr.strip()}")
    return out.stdout


def settings(binary):
    got = json.loads(run(binary, ["settings_get", "--json"]))
    if got.get("mode") != "builtin" or got.get("file") is not None:
        raise SystemExit("settings_get read a settings file: the run was not hermetic")
    return got["settings"]


def themes():
    return json.load(open(os.path.join(CRATE, "tools", "themes.json"), encoding="utf-8"))["themes"]


def code(s):
    return "`" + s + "`" if s else ""


def esc(s):
    """For a table cell: `|` escaped everywhere, `<` outside code spans (a renderer would
    take `<root>` for a tag and drop it)."""
    out = []
    for part in re.split(r"(`[^`]*`)", s):
        if len(part) >= 2 and part.startswith("`") and part.endswith("`"):
            out.append(part.replace("|", "\\|"))
        else:
            out.append(part.replace("|", "\\|").replace("<", "\\<"))
    return "".join(out)


def groups_of(rows):
    seen = []
    for r in rows:
        if r["group"] not in seen:
            seen.append(r["group"])
    return seen


def default_cell(r):
    """The stored default, and in words what `null` or a switch means."""
    cell = code(json.dumps(r["default"]))
    if r["type"] == "boolean":
        cell += " (on)" if r["default"] else " (off)"
    elif r["type"] == "directory":
        cell += f" ({code(r['default_place']) if '<' in r['default_place'] else r['default_place']})"
    elif r["type"] == "profile_name":
        cell += " (none)"
    elif r["type"] == "paths":
        cell += " (none)"
    return cell


def settings_table(rows, theme_count):
    out = []
    for g in groups_of(rows):
        out += [f"### {g}", "", "| Setting | Key | Stored value | Default | Applies to | Also set by | What it is |", "|---|---|---|---|---|---|---|"]
        for r in rows:
            if r["group"] != g:
                continue
            rng = r["range"]
            if r["key"] == "display.theme":
                if len(r["choices"]) != theme_count:
                    raise SystemExit("display.theme does not name every theme of tools/themes.json")
                rng = f"one of the {theme_count} theme names ([tui.md](tui.md#themes))"
            also = [code(e) for e in r.get("env", [])]
            if r.get("flag"):
                also.append(code(r["flag"]))
            cells = [esc(r["name"]), code(r["key"]), esc(rng), esc(default_cell(r)), SCOPE_WORDS[r["scope"]], ", ".join(also), esc(r["tip"])]
            out.append("| " + " | ".join(cells) + " |")
        out.append("")
    groups = groups_of(rows)
    counts = ", ".join(f"{g} {sum(1 for r in rows if r['group'] == g)}" for g in groups)
    out.append(f"{len(rows)} settings in {len(groups)} groups ({counts}).")
    return "\n".join(out)


def settings_scopes(rows):
    out = ["| Applies to | Settings |", "|---|---|"]
    for scope in ("shared", "profile", "app"):
        keys = [code(r["key"]) for r in rows if r["scope"] == scope]
        out.append(f"| {SCOPE_WORDS[scope]} ({len(keys)}) | {', '.join(keys)} |")
    return "\n".join(out)


def settings_fill(rows):
    out = ["| Setting | Fills |", "|---|---|"]
    for r in rows:
        fills = r.get("fills")
        if not fills:
            continue
        first = fills[0]
        if first.startswith("variant."):
            what = f"`{first.split('.', 1)[1]}` inside the top-level `variant` object"
        elif first.startswith("config."):
            what = f"`{first.split('.', 1)[1]}` inside `config` of `chat_open` and `chat_script`"
        elif fills == ["seed"]:
            what = "`seed`, only when the \"random seed\" switch that applies is set to off"
        else:
            what = " or ".join(code(x) for x in fills) + (" (the first one the op's schema declares)" if len(fills) > 1 else "")
        out.append(f"| `{r['key']}` | {what} |")
    return "\n".join(out)


def themes_table(rows, all_themes):
    choices = next(r["choices"] for r in rows if r["key"] == "display.theme")
    if choices != [t["name"] for t in all_themes]:
        raise SystemExit("tools/themes.json and the choices of display.theme differ (name or order)")
    out = ["| Name (the setting's value) | Shown as | Kind | Palette | About |", "|---|---|---|---|---|"]
    for t in all_themes:
        palette = "tachibana" if t["source"] == "tachibana" else f"{t['source']}, {t['licence'].split(' (')[0]}"
        out.append(f"| `{t['name']}` | {t['label']} | {t['kind']} | {palette} | {esc(t['description'])} |")
    return "\n".join(out)


def blocks(binary):
    rows, all_themes = settings(binary), themes()
    return {
        "settings-table": settings_table(rows, len(all_themes)),
        "settings-scopes": settings_scopes(rows),
        "settings-fill": settings_fill(rows),
        "themes": themes_table(rows, all_themes),
    }


def pages():
    out = sorted(f for f in os.listdir(CRATE) if f.endswith(".md") and os.path.isfile(os.path.join(CRATE, f)))
    out += sorted(os.path.join("docs", f) for f in os.listdir(os.path.join(CRATE, "docs")) if f.endswith(".md"))
    return out


def main(argv):
    check = "--check" in argv
    made = blocks(find_binary(argv))
    stale, used = [], set()
    for page in pages():
        path = os.path.join(CRATE, page)
        text = open(path, encoding="utf-8").read()

        def put(m):
            name = m.group(2)
            if name not in made:
                raise SystemExit(f"{page}: a block named {name}, which this script does not write")
            used.add(name)
            return m.group(1) + made[name] + "\n" + m.group(4)

        new = MARK.sub(put, text)
        if new != text:
            stale.append(page)
            if not check:
                open(path, "w", encoding="utf-8").write(new)
    missing = sorted(set(made) - used)
    if missing:
        raise SystemExit("no page has a block for: " + ", ".join(missing))
    if check:
        print("out of date: " + ", ".join(stale) if stale else "generated blocks: up to date")
        return 1 if stale else 0
    print("rewritten: " + ", ".join(stale) if stale else "generated blocks: nothing to change")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
