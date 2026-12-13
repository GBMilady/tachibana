#!/usr/bin/env python3
"""Checks README.md and docs/*.md against the code. Prints every finding; exit 1 if any.

What it compares the pages with:

- the binary: `--help` (flags, the operations and their kind), `settings_get --json` (the
  settings), `tools/list` of `tachibana mcp` (the operations and their arguments). It is
  run on the hermetic test root with a temporary home, as `tools/gen_docs.py` runs it;
- `tools/themes.json` (the themes);
- the source text of the TUI (`src/tui/*.rs`) and of `src/settings.rs`, searched for the
  labels and keys the pages quote. This is a text search, not a rendering: it says that a
  quoted label exists in the code, not where it is drawn.

What it checks:

 1. every `<!-- generated:NAME -->` block is what `tools/gen_docs.py` writes now;
 2. every setting key a page names is a setting, and docs/settings.md lists them all;
 3. every `--flag` a page names is in `--help`, is an operation's argument, or is on the
    list below of other programs' flags the pages cite;
 4. in the pages about the TUI, every quoted label is a string of the TUI's source;
 5. in those pages, every `Ctrl-` and function key is a key of the action table;
 6. the counts: operations, themes, settings, groups, roles; the split of the count in
    docs/mcp.md; one table row per operation there, with its kind;
 7. none of the strings of the earlier UI, and nothing the docs must not say;
 8. no machine path;
 9. every link between the pages, and every `#anchor`, resolves;
10. no `<` outside code that a renderer would take for a tag; no broken character;
11. every `json` block of docs/settings.md parses, and the settings file printed there
    loads without a problem.

The frames, menus and key tables between `<!-- snapshot:NAME -->` markers in docs/tui.md
and docs/tui-lab.md are not checked here beyond 4 and 5: nothing the binary prints
describes the action table or draws a frame.

  python3 tools/check_docs.py [--bin PATH]

Plain Python 3, no packages.
"""
import json
import os
import re
import sys
import tempfile

sys.dont_write_bytecode = True  # leave no __pycache__ beside the scripts
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_docs  # noqa: E402  (the generator: its blocks, and how it runs the binary)

CRATE = gen_docs.CRATE
TUI_PAGES = ["README.md", "docs/tui.md", "docs/tui-lab.md", "docs/settings.md"]

# Flags of other programs that the pages cite: cargo and the test harness, the fixture
# and training scripts of the models' own repositories.
FOREIGN_FLAGS = {
    "--release", "--bin", "--test", "--lib", "--no-fail-fast", "--nocapture", "--ignored", "--test-threads",
    "--check", "--vocab-size", "--corpus", "--stage", "--hidden-dim", "--distill-temp", "--soft-targets",
    "--soft-targets-tail", "--soft-targets-weights", "--tokenizer", "--anchor-data", "--anchor-ratio", "--bank", "--data",
    "--lm-src", "--train-dir", "--mode", "--record-weights", "--rejected-jsonl", "--training-repo", "--no-kv-int8-qat",
    "--train-tools", "--prompts-jsonl",
}

# Quoted phrases of the TUI pages that are not labels of the app.
NOT_LABELS = {"Stored value", "Raise anyway", "TUI", "The adapter", "A path: …"}

# Words of the earlier UI, and what the pages must not say.
STALE = [
    r"STATE sidebar", r"\bsidebar\b", r"\[\+\]", r"\[-\]", r"\[win\]", r"\[F3 record pair\]", r"F1 menu\b(?!s)", r"MEM <policy>", r"MEM enforce", r"\bLAB\b", r"JOBS panel",
    r"↔", r"≥", r"▶", r"✕", r"≡", r"N-WAY", r"PAIR ", r"Go to Lab", r"hints line", r"help overlay", r"`\?` overlay", r"title bar",
    r"There is no config file", r"The five override scopes", r"five views", r"`1`–`5`", r"`1`–`4`", r"72 operations", r"Logprob heat", r"N64 speed simulation", r"Export flags\b",
    r"menu \"Flag…\"", r"allowlist", r"safe glyph", r"only persistent", r"BROWSE", r"key-cap",
]
# Spelled so that this file does not contain one.
MACHINE = ["/" + "Users" + "/", "/" + "Volumes" + "/", "/" + "private" + "/tmp"]

findings = []


def bad(page, what):
    findings.append(f"{page}: {what}")


def flat(text):
    return " ".join(text.split())


def read(rel):
    return open(os.path.join(CRATE, rel), encoding="utf-8").read()


def outside_code(text):
    """The text outside fences, with code spans (which may run over a line end) taken out."""
    lines, fenced = [], False
    for line in text.split("\n"):
        if line.startswith("```"):
            fenced = not fenced
            continue
        if not fenced:
            lines.append(line)
    return re.sub(r"`[^`]*`", "", "\n".join(lines))


def slug(heading):
    h = re.sub(r"[`\"'()/,.:?*…<>|]", "", heading.strip().lower())
    return h.replace(" ", "-")


def tools_list(binary):
    lines = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "check-docs", "version": "0"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
    out = gen_docs.run(binary, ["mcp"], stdin="".join(json.dumps(l) + "\n" for l in lines))
    for line in out.splitlines():
        msg = json.loads(line)
        if msg.get("id") == 2:
            return msg["result"]["tools"]
    raise SystemExit("tachibana mcp did not answer tools/list")


def main(argv):
    binary = gen_docs.find_binary(argv)
    pages = {p: read(p) for p in gen_docs.pages()}
    settings = gen_docs.settings(binary)
    themes = json.load(open(os.path.join(CRATE, "tools", "themes.json"), encoding="utf-8"))
    helptext = gen_docs.run(binary, ["--help"])
    tools = tools_list(binary)
    tui_source = "\n".join(read(os.path.join("src", "tui", f)) for f in sorted(os.listdir(os.path.join(CRATE, "src", "tui"))) if f.endswith(".rs"))
    # tables every front end shares live in the library (`src/ui.rs`), not under `src/tui`
    shared_ui = read(os.path.join("src", "ui.rs")) if os.path.isfile(os.path.join(CRATE, "src", "ui.rs")) else ""
    tui_source += "\n" + shared_ui
    source = tui_source + "\n" + read(os.path.join("src", "settings.rs"))
    keymap = shared_ui

    # 1. generated blocks
    made = gen_docs.blocks(binary)
    for page, text in pages.items():
        for m in gen_docs.MARK.finditer(text):
            if m.group(2) not in made:
                bad(page, f"a generated block named {m.group(2)}, which tools/gen_docs.py does not write")
            elif m.group(3) != made[m.group(2)] + "\n":
                bad(page, f"the generated block {m.group(2)} is out of date: run tools/gen_docs.py")
    for name in made:
        if not any(f"<!-- generated:{name} -->" in t for t in pages.values()):
            bad("(docs)", f"no page has the generated block {name}")

    # 2. setting keys
    keys = {s["key"] for s in settings}
    prefixes = sorted({k.split(".")[0] for k in keys})
    key_re = re.compile(r"`((?:" + "|".join(prefixes) + r")\.[a-z_0-9]+)`")
    for page, text in pages.items():
        for k in sorted(set(key_re.findall(text))):
            if k not in keys and not k.endswith((".md", ".rs", ".json")):
                bad(page, f"names a setting key that is not a setting: {k}")
    for k in sorted(keys):
        if f"`{k}`" not in pages["docs/settings.md"]:
            bad("docs/settings.md", f"does not list {k}")

    # 3. flags
    help_flags = set(re.findall(r"--[a-z][a-z0-9-]*", helptext))
    arg_flags = {"--" + a.replace("_", "-") for t in tools for a in t["inputSchema"].get("properties", {})}
    known = help_flags | arg_flags | FOREIGN_FLAGS | {"--help"}
    for page, text in pages.items():
        for flag in sorted(set(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", text))):
            if flag not in known:
                bad(page, f"names a flag that neither --help nor an operation has: {flag}")
    for flag in ("--settings", "--profile", "--no-settings", "--settings-write"):
        if flag not in help_flags:
            bad("(binary)", f"--help does not name {flag}")
        for page in ("README.md", "docs/settings.md"):
            if flag not in pages[page]:
                bad(page, f"does not name {flag}")

    # 4. quoted labels of the TUI pages
    quoted = re.compile(r"\"([A-Z][^\"\n]{2,60})\"")
    for page in TUI_PAGES:
        for q in sorted(set(quoted.findall(flat(outside_code(pages[page]))))):
            if q in NOT_LABELS or q in source:
                continue
            bad(page, f"quotes a label the TUI's source does not have: \"{q}\"")

    # 5. control and function keys
    for page in TUI_PAGES + ["docs/flag.md"]:
        for k in sorted(set(re.findall(r"`(Ctrl-[A-Z]|F\d+)`", pages[page]))):
            if k not in keymap:
                bad(page, f"names a key the action table does not have: {k}")

    # 6. counts
    n_ops, n_themes, n_settings = len(tools), len(themes["themes"]), len(settings)
    n_setting_groups = len(gen_docs.groups_of(settings))
    lab_groups = re.search(r"pub const GROUPS: \[&str; (\d+)\]", shared_ui + "\n" + read(os.path.join("src", "tui", "lab.rs")))
    n_lab_groups = int(lab_groups.group(1)) if lab_groups else None
    if n_lab_groups is None:
        bad("(source)", "neither src/ui.rs nor src/tui/lab.rs has a `GROUPS: [&str; N]` to count the lab's groups from")
    for page, text in pages.items():
        t = flat(text)
        for n, word in re.findall(r"\b(\d+) (operations|ops)\b", t):
            if int(n) != n_ops:
                bad(page, f"says {n} {word}; the registry has {n_ops}")
        for n in re.findall(r"\b(\d+) (?:colour )?themes\b", t):
            if int(n) != n_themes:
                bad(page, f"says {n} themes; there are {n_themes}")
        for n in re.findall(r"\b(\d+) settings in", t):
            if int(n) != n_settings:
                bad(page, f"says {n} settings; there are {n_settings}")
        for n in re.findall(r"\b(\d+) groups\b", t):
            if int(n) not in (n_lab_groups, n_setting_groups):
                bad(page, f"says {n} groups; the lab has {n_lab_groups} and the settings {n_setting_groups}")
        for n in re.findall(r"\b(\d+) roles\b", t):
            if int(n) != len(themes["roles"]):
                bad(page, f"says {n} roles; a theme has {len(themes['roles'])}")
    words = {"Eighteen themes": n_themes == 18, "Eighteen, among them": n_themes == 18, "fifteen groups": n_lab_groups == 15, "the ten groups": n_setting_groups == 10}
    for page, text in pages.items():
        for w, ok in words.items():
            if w in text and not ok:
                bad(page, f"says \"{w}\", which the code does not")
    # "That is N operations: a from ..., b ..., and c for ...": the parts add up to N
    m = re.search(r"That is (\d+) operations: ([^.]*)\.", flat(pages["docs/mcp.md"]))
    parts = [int(x) for x in re.findall(r"\b\d+\b", m.group(2))] if m else []
    if not m or int(m.group(1)) != n_ops or sum(parts) != n_ops:
        bad("docs/mcp.md", "the count sentence does not add up to the registry")
    jobs = set(re.findall(r"^  ([a-z_0-9]+) .*\(job\)$", helptext, re.M))
    for t in tools:
        kind = "job" if t["name"] in jobs else "sync"
        if not re.search(r"^\| `" + re.escape(t["name"]) + r"` \| " + kind + r" \|", pages["docs/mcp.md"], re.M):
            bad("docs/mcp.md", f"has no table row `{t['name']}` | {kind}")
    for t in themes["themes"]:
        if f"`{t['name']}`" not in pages["docs/tui.md"]:
            bad("docs/tui.md", f"does not list the theme {t['name']}")

    # 7. stale words, 8. machine paths
    for page, text in pages.items():
        t = flat(text)
        for pat in STALE:
            for hit in re.finditer(pat, t):
                bad(page, f"a word of the earlier UI, or one the docs do not use: {pat!r} at ...{t[max(0, hit.start() - 40):hit.end() + 30]}...")
        for pat in MACHINE:
            if re.search(pat, text):
                bad(page, f"a machine path: {pat}")

    # 9. links
    anchors = {}
    for page, text in pages.items():
        found, fenced = set(), False
        for line in text.split("\n"):
            if line.startswith("```"):
                fenced = not fenced
            if not fenced and re.match(r"#{1,6} ", line):
                found.add(slug(re.sub(r"^#+ ", "", line)))
        anchors[page] = found
    for page, text in pages.items():
        for target in re.findall(r"\]\(([^)\s]+)\)", text):
            if target.startswith(("http://", "https://")):
                continue
            path, _, frag = target.partition("#")
            full = os.path.normpath(os.path.join(os.path.dirname(page), path)) if path else page
            if full.endswith(".md"):
                if full not in pages:
                    bad(page, f"links to a page that does not exist: {target}")
                elif frag and frag not in anchors[full]:
                    bad(page, f"links to a heading that does not exist: {target}")
            elif path and not os.path.exists(os.path.join(CRATE, full)):
                bad(page, f"links to a file that does not exist: {target}")

    # 10. what a renderer would drop or cannot show
    for page in TUI_PAGES + ["docs/flag.md", "docs/mcp.md", "docs/resources.md", "docs/resources-policy.md"]:
        bare = outside_code(pages[page])
        for hit in re.finditer(r"(?<!\\)<(?!!--)[A-Za-z/]", bare):
            bad(page, f"a bare < outside code, which a renderer drops: ...{bare[max(0, hit.start() - 30):hit.start() + 30]!r}...")
        if "�" in pages[page]:
            bad(page, "holds U+FFFD")

    # 11. the examples of docs/settings.md
    example = None
    for block in re.findall(r"```json\n(.*?)\n```", pages["docs/settings.md"], re.S):
        try:
            value = json.loads(block)
        except ValueError:
            try:
                value = json.loads("{" + block + "}")  # a member shown on its own
            except ValueError as e:
                bad("docs/settings.md", f"a json block does not parse: {e}")
                continue
        if isinstance(value, dict) and str(value.get("schema", "")).startswith("tachibana/settings/"):
            example = block
    if example is None:
        bad("docs/settings.md", "has no settings file example")
    else:
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "settings.json")
            open(path, "w", encoding="utf-8").write(example)
            try:
                got = json.loads(gen_docs.run(binary, ["--settings", path, "settings_get", "--json"]))
                if got["problems"]:
                    bad("docs/settings.md", f"the settings file example has problems: {got['problems']}")
                for profile in [p["name"] for p in got["profiles"]]:
                    gen_docs.run(binary, ["--settings", path, "--profile", profile, "settings_get", "--json"])
            except SystemExit as e:
                bad("docs/settings.md", "the settings file example does not load: " + str(e).split(": ", 1)[-1].replace(path, "<the example>"))

    print(f"checked {len(pages)} pages against {n_settings} settings, {n_ops} operations, {n_themes} themes")
    for f in findings:
        print("FINDING", f)
    print(f"{len(findings)} findings")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
