#!/bin/sh
# Writes what the page knows of the core, from the core:
#
#   web/src/gen/ops.ts       the argument type of every operation (from its JSON Schema)
#   web/src/gen/ids.ts       the names: operations, actions, settings, views, panes, roles, themes
#   web/src/fixtures/*.json  real answers and recorded event streams of the fixture root
#
# The generator is tests/web_page.rs (`the_web_contract_is_current`): the same code that
# fails `cargo test` when a committed file differs writes the files here. It needs cargo
# and nothing else: no Node, no settings file, nothing written under a models root.
#
# Run it after a change to an operation's schema, the action table, the settings or a
# result the page reads; then `make test-web`, which type-checks the page against the
# new files.
set -eu
cd "$(dirname "$0")/.."
TACHIBANA_WEB_WRITE=1 cargo test --test web_page the_web_contract_is_current -- --exact --nocapture
