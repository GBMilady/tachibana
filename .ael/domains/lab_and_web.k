import ael
import ael.impl
import ael.ref

# =============================================================================
# Domain Engines (eval_chat_lab, interp_engine) & Web Studio SPA
# =============================================================================

ael.Config(ref.component("eval_chat_lab"), "chat_kv_mode") {
    title = "Chat KV cache mode"
    set_at = "dynamic"
    values = ["reset", "prefix", "stream"]
    default = "prefix"
    statement = "Selects whether multi-turn chat resets the KV cache each turn, reuses the longest common prompt prefix, or rolls a streaming KV window."
}

# ---- States ----

ael.State(ref.component("eval_chat_lab"), "chat_conversation") {
    title = "Multi-turn chat conversation and memory card"
    form = "model"
    persistence = "memory"
    access = "owner_only"
    concurrency = "single_owner"
    statement = "Holds system prompt, structured agent memory card, turn transcript, and KV-cache prefix alignment for one chat session."
    preserves = [ref.invariant("chat_memory_card_preserved")]
}

ael.State(ref.component("web_app"), "web_bus_stream") {
    title = "Browser SSE cursor and gap recovery state"
    form = "stream"
    persistence = "memory"
    access = "owner_only"
    concurrency = "single_owner"
    statement = "Tracks the last observed bus sequence number in the browser, reconnects with exponential backoff, and dispatches gap listeners to refresh stores."
}

# ---- Invariants ----

ael.Invariant("chat_memory_card_preserved") {
    title = "Chat budgeting preserves memory card"
    category = "consistency"
    statement = "When trimming prompts to fit the reply budget, the chat composer keeps the system prompt and memory card and drops the oldest whole turns first."
    scope = [ref.component("eval_chat_lab")]
}

ael.Invariant("trace_site_grammar_roundtrip") {
    title = "Probe site grammar parses and prints losslessly"
    category = "consistency"
    statement = "Every white-box probe site label round-trips losslessly through the single site parser and rejects invalid or uneditable sites with explicit reasons."
    scope = [ref.component("interp_engine")]
}

ael.Invariant("web_contract_no_drift") {
    title = "Generated TypeScript contract matches Rust registry"
    category = "consistency"
    statement = "web/src/gen/ids.ts, web/src/gen/ops.ts, and scrubbed fixtures match the live Rust OPS registry with zero drift."
    scope = [ref.component("ops_platform"), ref.component("web_app")]
}

ael.Invariant("web_no_html_sinks_or_inline_code") {
    title = "Web studio forbids HTML sinks and inline code"
    category = "security"
    statement = "Browser source contains no unsafe DOM HTML sinks and the built SPA emits no inline scripts, inline styles, or inline event handlers."
    scope = [ref.component("web_app"), ref.component("web_controls")]
}

# ---- Measures & Constraints ----

ael.Measure("web_core_js_bytes") {
    title = "Web core bundle size"
    statement = "Uncompressed byte size of the main web/dist/assets/app-*.js bundle."
    scope = [ref.component("web_studio")]
    unit = "bytes"
}

ael.Measure("web_total_js_bytes") {
    title = "Web total JavaScript size"
    statement = "Uncompressed byte size of all JavaScript bundles including lazy-loaded Three.js, CodeMirror, and React Flow chunks."
    scope = [ref.component("web_studio")]
    unit = "bytes"
}

ael.Measure("web_css_bytes") {
    title = "Web stylesheet size"
    statement = "Uncompressed byte size of the built web/dist/assets/*.css stylesheets."
    scope = [ref.component("web_studio")]
    unit = "bytes"
}

ael.Constraint("web_bundle_budget") {
    title = "Web SPA uncompressed bundle budgets"
    category = "resource"
    statement = "CI enforces uncompressed SPA budgets of <960 KiB core JS, <3.5 MiB total JS (with heavy 3D/editor chunks code-split), and <176 KiB CSS."
    scope = [ref.component("web_studio")]
    bounds = [
        ael.Bound { measure = ref.measure("web_core_js_bytes"), op = "<", limit = 983040 }
        ael.Bound { measure = ref.measure("web_total_js_bytes"), op = "<", limit = 3670016 }
        ael.Bound { measure = ref.measure("web_css_bytes"), op = "<", limit = 180224 }
    ]
}

# ---- Decisions ----

ael.Decision("rust_registry_generates_web_contract") {
    title = "Rust operation registry generates web contract"
    statement = "Operation IDs, TypeScript types, and scrubbed JSON fixtures are generated from Rust ops::OPS and verified in CI by tests/web_page.rs."
    rationale = "Prevents silent schema drift between the 132 backend operations and the TypeScript SPA without duplicating type definitions by hand."
    motivated_by = [ref.requirement("unified_operation_bus"), ref.invariant("web_contract_no_drift")]
    governs = [ref.interface("web_generated_contract"), ref.component("web_app")]
    rejected_alternatives = {
        hand_maintained_ts_types = "Manually updating 132 TypeScript operation schemas whenever Rust ops evolve inevitably drifts and breaks views at runtime."
    }
}

# ---- Operations ----

ael.Operation(ref.component("eval_chat_lab"), "run_chat_turn") {
    title = "Compose prompt and execute chat turn"
    statement = "Composes system text, memory card, and retained turns within the reply budget, aligns KV cache per chat_kv_mode, runs generation, and parses agent tags."
    calls = [ref.component("tachibana_core").operation("step_session")]
    effects = ["allocates"]
    reads = [ref.component("eval_chat_lab").state("chat_conversation")]
    writes = [ref.component("eval_chat_lab").state("chat_conversation")]
    post = ["Refused or failed turns are not committed into conversation history."]
    satisfies = [ref.requirement("multi_turn_chat_and_eval")]
    preserves = [ref.invariant("chat_memory_card_preserved")]
}

ael.Operation(ref.component("interp_engine"), "run_trace_flow") {
    title = "Trace 3D residual stream flow"
    statement = "Captures residual activations, logit lens top-k predictions, attention edges, MoE routing, and optional edit doses across layers for 3D observatory visualization."
    calls = [ref.component("tachibana_core").operation("step_session")]
    effects = ["allocates"]
    satisfies = [ref.requirement("mechanistic_interpretability")]
    preserves = [ref.invariant("trace_site_grammar_roundtrip")]
}

ael.Operation(ref.component("web_app"), "web_bus_call") {
    title = "Invoke bus operation from browser"
    interface = ref.interface("http_daemon_api")
    statement = "Posts an operation request with X-Tachibana-Token CSRF header and client ID, decoding structured BusError outcomes and clearing auth state on 401."
    effects = ["io"]
    satisfies = [ref.requirement("interactive_workbenches")]
    preserves = [ref.invariant("web_contract_no_drift"), ref.invariant("web_no_html_sinks_or_inline_code")]
}

ael.Operation(ref.component("web_app"), "web_sse_subscribe") {
    title = "Tail bus SSE stream with gap recovery"
    interface = ref.interface("http_daemon_api")
    statement = "Maintains the browser SSE subscription from the last sequence cursor, reconnects with backoff, and triggers full store refresh upon bus/gap events."
    effects = ["io"]
    reads = [ref.component("web_app").state("web_bus_stream")]
    writes = [ref.component("web_app").state("web_bus_stream")]
    satisfies = [ref.requirement("interactive_workbenches"), ref.requirement("unified_operation_bus")]
}

# ---- Bindings ----

impl.Bind(ref.component("eval_chat_lab").config("chat_kv_mode")) {
    code = [impl.symbol("KvMode", file="src/chat.rs", purpose="Enumerates reset, prefix, and stream KV-cache modes for multi-turn chat.")]
}

impl.Bind(ref.component("eval_chat_lab").state("chat_conversation")) {
    code = [impl.symbol("Conversation", file="src/chat.rs", purpose="Owns system text, agent memory card, turn list, and scripted/model turn transitions.")]
}

impl.Bind(ref.component("eval_chat_lab").operation("run_chat_turn")) {
    code = [impl.symbol("run_turn", file="src/chat.rs", purpose="Executes one multi-turn chat step with prefix/stream KV handling and tag protocol.")]
    verified_by = [
        impl.symbol("prefix_reuse_matches_reset_and_saves_work", purpose="Verifies prefix KV reuse produces identical output to full reset while saving prompt prefill.")
        impl.symbol("stream_rolls_the_kv_window_past_the_cap", purpose="Verifies streaming KV mode rolls past context cap while preserving memory card.")
    ]
}

impl.Bind(ref.component("interp_engine").operation("run_trace_flow")) {
    code = [impl.symbol("run", file="src/trace/flow.rs", purpose="Runs 3D residual stream trace with optional activation edits and doses.")]
    verified_by = [
        impl.symbol("flow_traces_dense_and_moe_with_edits_and_doses", purpose="Tests trace_flow on dense and MoE models with edits and dose sweeps.")
    ]
}

impl.Bind(ref.component("web_app").state("web_bus_stream")) {
    code = [impl.symbol("openStream", file="web/src/bus/events.ts", purpose="Streams SSE events, tracks sequence cursor, and dispatches gap listeners.")]
}

impl.Bind(ref.component("web_app").operation("web_bus_call")) {
    code = [impl.symbol("call", file="web/src/bus/client.ts", purpose="Sends CSRF-authenticated POST /api/call requests and classifies BusError refusals.")]
    verified_by = [
        impl.symbol("call::posts_the_op_its_arguments_a_call_id_of_this_window_and_the_two_headers", file="web/src/bus/bus.test.ts", purpose="Verifies CSRF and client headers plus operation call framing.")
        impl.symbol("call::rejects_with_the_core_s_kind_message_and_assessment", file="web/src/bus/bus.test.ts", purpose="Verifies structured BusError refusal classification.")
        impl.symbol("call::cancels_the_call_on_the_server_when_its_signal_is_aborted", file="web/src/bus/bus.test.ts", purpose="Verifies abort signal triggers server-side call cancellation.")
    ]
}

impl.Bind(ref.component("web_app").operation("web_sse_subscribe")) {
    code = [impl.symbol("startStream", file="web/src/bus/events.ts", purpose="Reconnects SSE stream with backoff and resumes from last seen sequence number.")]
    verified_by = [
        impl.symbol("the_event_stream::opens_with_the_topics_and_the_headers_and_goes_on_after_the_last_event_it_saw", file="web/src/bus/bus.test.ts", purpose="Verifies browser SSE reconnects and resumes after last observed sequence number.")
        impl.symbol("a_reader_that_fell_behind_the_ring_is_told", purpose="Verifies server emits gap event to lagging SSE readers.")
    ]
}

impl.Bind(ref.invariant("chat_memory_card_preserved")) {
    verified_by = [
        impl.symbol("composer_drops_the_oldest_turns_to_leave_the_reply_budget", purpose="Verifies prompt composer drops oldest whole turns while preserving memory card and reply budget.")
        impl.symbol("system_text_goes_before_the_card_and_refused_turns_are_not_history", purpose="Verifies ordering and rollback of refused turns.")
    ]
}

impl.Bind(ref.invariant("trace_site_grammar_roundtrip")) {
    verified_by = [
        impl.symbol("every_site_label_round_trips_through_the_one_parser", purpose="Verifies lossless parse/print across all probe site labels.")
        impl.symbol("patch_names_why_a_site_is_refused", purpose="Verifies invalid or capture-only edit sites fail with explicit explanations.")
    ]
}

impl.Bind(ref.invariant("web_contract_no_drift")) {
    verified_by = [
        impl.symbol("the_web_contract_is_current", purpose="Regenerates web/src/gen/ids.ts, ops.ts, and fixtures in memory and fails on any diff against disk.")
    ]
}

impl.Bind(ref.invariant("web_no_html_sinks_or_inline_code")) {
    verified_by = [
        impl.symbol("the_page_source_has_no_sinks", purpose="Scans web/src for dangerous HTML injection sinks.")
        impl.symbol("the_built_page_has_nothing_inline", purpose="Scans built web/dist HTML for inline script, style, or event handler attributes.")
    ]
}

impl.Bind(ref.measure("web_core_js_bytes")) {
    verified_by = [impl.file("Makefile", "test-web target checks web/dist/assets/app-*.js < 983040 bytes.")]
}

impl.Bind(ref.measure("web_total_js_bytes")) {
    verified_by = [impl.file("Makefile", "test-web target checks web/dist/assets/*.js < 3670016 bytes.")]
}

impl.Bind(ref.measure("web_css_bytes")) {
    verified_by = [impl.file("Makefile", "test-web target checks web/dist/assets/*.css < 180224 bytes.")]
}
