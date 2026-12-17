import ael
import ael.impl
import ael.ref

# =============================================================================
# Top-level Intent: System Requirements & Core Constraints
# =============================================================================

ael.Requirement("portable_inference_and_probes") {
    title = "Portable transformer inference and probes"
    statement = "The core engine loads checkpoints and runs deterministic quantized inference, LoRA routing, and white-box probes without server dependencies."
}

ael.Requirement("unified_operation_bus") {
    title = "Unified operation registry and bus"
    statement = "Every front end executes the same 132 JSON operations through one bus and observes one ordered event stream."
}

ael.Requirement("production_auth_and_isolation") {
    title = "Authenticated multi-tenant daemon security"
    statement = "The networked daemon enforces fail-closed RBAC, scoped API keys with budgets, recursive path sandboxing, tenant event isolation, and audit logging."
}

ael.Requirement("swap_safe_memory_governance") {
    title = "Swap-safe memory governance"
    statement = "The memory governor estimates and reserves model, session, and capture bytes before execution and refuses over-budget plans under enforce policy."
}

ael.Requirement("headless_reproducibility") {
    title = "Reproducible headless pipelines"
    statement = "Headless CLI and batch runs ignore saved user settings unless opted in and return self-describing envelopes with weight provenance."
}

ael.Requirement("interactive_workbenches") {
    title = "Terminal and browser workbenches"
    statement = "Users inspect, compare, chat with, evaluate, and probe models identically through the native TUI and the decoupled React browser studio."
}

ael.Requirement("orchestration_and_cluster_mesh") {
    title = "Workflows, notebooks, harness, and cluster"
    statement = "Operators compose DAG workflows, stateful notebooks, approval-gated agent playbooks, schedules, and multi-node cluster dispatch over the same operation registry."
}

ael.Requirement("mechanistic_interpretability") {
    title = "White-box mechanistic interpretability"
    statement = "Researchers run logit lens, direct logit attribution, attention inspection, activation patching, 3D residual flow, neuron steering, and latent projections."
}

ael.Requirement("multi_turn_chat_and_eval") {
    title = "Multi-turn chat and evaluation lab"
    statement = "Researchers run persistent-KV multi-turn chats with memory cards alongside perplexity, precision ablation, bulk sweeps, RL environments, and flag ledgers."
}

ael.Requirement("dual_transport_mcp") {
    title = "Dual-transport MCP agent integration"
    statement = "External AI agents invoke every registered operation and read indexed artifacts over stdio JSON-RPC or authenticated Streamable HTTP /mcp."
}

ael.Constraint("no_node_required_for_cargo") {
    title = "Cargo builds without Node"
    category = "platform"
    statement = "Building and testing the Rust binary with Cargo succeeds without Node installed by falling back to an empty embedded asset table."
    scope = [ref.component("transports"), ref.component("web_studio")]
}

# =============================================================================
# Core Architectural Decisions
# =============================================================================

ael.Decision("portable_core_crate") {
    title = "Portable core crate"
    statement = "The inference core lives in tachibana-core with zero server, TUI, or application runtime dependencies."
    rationale = "Keeping tensor kernels, checkpoint loaders, tokenizers, and white-box probes isolated in a pure-Rust foundation crate prevents server or UI layers from coupling into model math."
    motivated_by = [ref.requirement("portable_inference_and_probes")]
    governs = [ref.component("tachibana_core")]
    rejected_alternatives = {
        monolithic_crate = "Keeping inference inside the server crate would pull async networking and UI dependencies into every standalone consumer and test."
    }
}

ael.Decision("single_bus_and_op_registry") {
    title = "Single bus and operation registry"
    statement = "Every transport and front end executes capabilities solely through the central operations registry and bus authorization door."
    rationale = "Routing CLI, TUI, local web, production daemon, MCP, workflows, and cluster peers through one door guarantees identical RBAC, sandbox, memory-guard, and provenance semantics."
    motivated_by = [ref.requirement("unified_operation_bus"), ref.requirement("production_auth_and_isolation")]
    governs = [ref.component("ops_platform"), ref.component("transports")]
    rejected_alternatives = {
        per_frontend_handlers = "Implementing model logic separately in TUI, HTTP handlers, and MCP would duplicate authorization and silently drift across surfaces."
    }
}

ael.Decision("isolated_domain_engines") {
    title = "Isolated domain engines"
    statement = "Evaluation, chat, and interpretability libraries depend only on tachibana-core and never on the bus, auth, or transport layers."
    rationale = "Pure domain engines stay reusable across headless tests, batch runners, and registry wrappers without cyclic runtime coupling."
    motivated_by = [ref.requirement("multi_turn_chat_and_eval"), ref.requirement("mechanistic_interpretability")]
    governs = [ref.component("domain_engines")]
    rejected_alternatives = {
        bus_coupled_engines = "Passing HTTP or bus handles into evaluation and tracing engines would tangle pure numerical analyses with session and network state."
    }
}

ael.Decision("decoupled_web_spa") {
    title = "Decoupled web SPA"
    statement = "The browser studio communicates with Tachibana exclusively over HTTP, SSE, and build-time generated contract types."
    rationale = "Keeping the React and Three.js frontend decoupled from Rust source internals lets Cargo builds succeed without Node while preserving strict wire compatibility."
    motivated_by = [ref.requirement("interactive_workbenches"), ref.constraint("no_node_required_for_cargo")]
    governs = [ref.component("web_studio")]
    rejected_alternatives = {
        server_side_rendering = "Coupling HTML rendering into Rust handlers would prevent interactive 3D observatory and DAG compositor views."
    }
}

# =============================================================================
# Core Interfaces
# =============================================================================

ael.Interface("core_inference_api") {
    title = "Core inference and probe API"
    mechanism = "api"
    statement = "Exposes checkpoint loading, quantized linear algebra, COW KV-cache stepping, LoRA adapters, and white-box probe hooks to upper crates."
    compatibility = "In-process Rust workspace crate re-exported at the tachibana crate root."
    preserves = [ref.invariant("qat_only_fp32_guard"), ref.invariant("cow_fork_parity")]
}

ael.Interface("bus_api") {
    title = "Unified bus and operation API"
    mechanism = "api"
    statement = "Accepts authenticated Caller operation invocations via Ctx::open_call and Ctx::call and streams ordered tenant-filtered delta events."
    delivery = "Ordered per-bus ring buffer of 65,536 events with explicit gap notifications on lag."
    preserves = [ref.invariant("fail_closed_rbac"), ref.invariant("event_ring_tenant_isolation")]
}

ael.Interface("http_daemon_api") {
    title = "Production daemon HTTP and SSE API"
    mechanism = "wire"
    statement = "Serves authenticated JSON call, cancel, auth session, SSE event stream, and Streamable HTTP /mcp endpoints over HTTP/1.1, HTTP/2, and optional Rustls TLS."
    compatibility = "Versioned under /api/v1/* and /api/auth/* with MCP protocol revision negotiation on /mcp."
    delivery = "Server-Sent Events fanned out asynchronously from shared broadcast channel with global and per-principal caps."
    preserves = [ref.invariant("daemon_csrf_and_auth_gate")]
}

ael.Interface("local_web_api") {
    title = "Local loopback web API"
    mechanism = "wire"
    statement = "Serves the embedded browser studio strictly on 127.0.0.1 behind a single-use 256-bit launch code, HttpOnly SameSite=Strict cookie, and CSRF token."
    preserves = [ref.invariant("local_web_loopback_and_single_use_code")]
}

ael.Interface("mcp_wire_api") {
    title = "MCP JSON-RPC wire protocol"
    mechanism = "wire"
    statement = "Exposes registered operations as JSON-Schema MCP tools and indexed harness outputs as tachibana://artifact/<id> resources over stdio or HTTP /mcp."
    compatibility = "Supports modern MCP revisions and legacy handshake negotiation."
    preserves = [ref.invariant("mcp_stdout_exclusivity")]
}

ael.Interface("web_generated_contract") {
    title = "Generated Rust-to-TypeScript contract"
    mechanism = "format"
    statement = "Generates TypeScript operation IDs, argument/result types, and scrubbed fixtures directly from the Rust operation registry."
    compatibility = "Verified on every CI run by cargo test --test web_page and web npm run typecheck."
    preserves = [ref.invariant("web_contract_no_drift")]
}

# =============================================================================
# Architecture: Components & Dependency Boundaries
# =============================================================================

ael.Component("tachibana_core") {
    title = "Tachibana core engine"
    statement = "Provides pure-Rust transformer inference, quantization kernels, tokenizers, GGUF and safetensors loaders, LoRA adapters, and white-box probes."
    runtime = "in_process_rust_crate"
    implements = [ref.interface("core_inference_api")]
    satisfies = [ref.requirement("portable_inference_and_probes")]
    forbids = [
        ael.Forbid(ref.component("domain_engines")) { per = [ref.decision("portable_core_crate")] }
        ael.Forbid(ref.component("ops_platform")) { per = [ref.decision("portable_core_crate")] }
        ael.Forbid(ref.component("transports")) { per = [ref.decision("portable_core_crate")] }
        ael.Forbid(ref.component("tui")) { per = [ref.decision("portable_core_crate")] }
        ael.Forbid(ref.component("cli")) { per = [ref.decision("portable_core_crate")] }
        ael.Forbid(ref.component("web_studio")) { per = [ref.decision("portable_core_crate")] }
    ]
}

ael.Component("domain_engines") {
    title = "Domain analysis engines"
    statement = "Groups pure evaluation, chat, reinforcement learning, corpus, and mechanistic interpretability libraries above tachibana-core."
    forbids = [
        ael.Forbid(ref.component("ops_platform")) { per = [ref.decision("isolated_domain_engines")] }
        ael.Forbid(ref.component("transports")) { per = [ref.decision("isolated_domain_engines")] }
        ael.Forbid(ref.component("tui")) { per = [ref.decision("isolated_domain_engines")] }
        ael.Forbid(ref.component("cli")) { per = [ref.decision("isolated_domain_engines")] }
        ael.Forbid(ref.component("web_studio")) { per = [ref.decision("isolated_domain_engines")] }
    ]
}

ael.Component("eval_chat_lab") {
    title = "Evaluation and chat engines"
    parent = ref.component("domain_engines")
    statement = "Implements model discovery, golden verification, evaluation suites, precision ablations, bulk runs, flag ledgers, multi-turn chat, RL environments, and corpus staging."
    runtime = "in_process_rust_module"
    uses = [
        ael.Use(ref.component("tachibana_core")) {
            purpose = "Loads checkpoints, tokenizers, quantized weights, and incremental KV-cache sessions."
            via = [ref.interface("core_inference_api")]
        }
    ]
    consumes = [ref.interface("core_inference_api")]
    satisfies = [ref.requirement("multi_turn_chat_and_eval")]
    forbids = [
        ael.Forbid(ref.component("interp_engine")) { reason = "Evaluation and chat libraries remain independent of white-box tracing, steering, and latent-space modules." }
    ]
}

ael.Component("interp_engine") {
    title = "Interpretability engine"
    parent = ref.component("domain_engines")
    statement = "Implements logit lens, direct logit attribution, attention inspection, activation patching, 3D residual flow, neuron steering, and latent-space projections."
    runtime = "in_process_rust_module"
    uses = [
        ael.Use(ref.component("tachibana_core")) {
            purpose = "Installs probe plans, activation edits, and captures during transformer forward steps."
            via = [ref.interface("core_inference_api")]
        }
        ael.Use(ref.component("eval_chat_lab")) {
            purpose = "Reuses evaluation scoring helpers and content hashing."
        }
    ]
    consumes = [ref.interface("core_inference_api")]
    satisfies = [ref.requirement("mechanistic_interpretability")]
}

ael.Component("ops_platform") {
    title = "Operations platform and bus"
    statement = "Owns the 132-operation registry, central bus and event ring, fail-closed auth and RBAC, memory governor, settings, providers, workflows, scripting, scheduler, harness, and cluster mesh."
    runtime = "in_process_rust_module"
    uses = [
        ael.Use(ref.component("tachibana_core")) {
            purpose = "Loads models, adapters, tokenizers, and inference sessions under memory-governor budgets."
            via = [ref.interface("core_inference_api")]
        }
        ael.Use(ref.component("eval_chat_lab")) {
            purpose = "Executes evaluation, precision, bulk, chat, RL, corpus, and flag operations."
        }
        ael.Use(ref.component("interp_engine")) {
            purpose = "Executes tracing, steering, and latent-space interpretability operations."
        }
    ]
    implements = [ref.interface("bus_api"), ref.interface("web_generated_contract")]
    consumes = [ref.interface("core_inference_api")]
    satisfies = [
        ref.requirement("unified_operation_bus")
        ref.requirement("production_auth_and_isolation")
        ref.requirement("swap_safe_memory_governance")
        ref.requirement("headless_reproducibility")
        ref.requirement("orchestration_and_cluster_mesh")
    ]
    forbids = [
        ael.Forbid(ref.component("transports")) { per = [ref.decision("single_bus_and_op_registry")] }
        ael.Forbid(ref.component("tui")) { per = [ref.decision("single_bus_and_op_registry")] }
        ael.Forbid(ref.component("cli")) { per = [ref.decision("single_bus_and_op_registry")] }
        ael.Forbid(ref.component("web_studio")) { per = [ref.decision("single_bus_and_op_registry")] }
    ]
}

ael.Component("transports") {
    title = "Network and protocol transports"
    statement = "Exposes the operations platform over the production async HTTP/SSE daemon, local loopback web server, stdio MCP server, remote client, build-time asset embedder, and crate root."
    runtime = "in_process_rust_module"
    uses = [
        ael.Use(ref.component("tachibana_core")) {
            purpose = "Re-exports core inference modules at the tachibana crate root."
            via = [ref.interface("core_inference_api")]
        }
        ael.Use(ref.component("ops_platform")) {
            purpose = "Routes authenticated HTTP, SSE, and MCP requests through Ctx::open_call and the bus."
            via = [ref.interface("bus_api")]
        }
    ]
    implements = [ref.interface("http_daemon_api"), ref.interface("local_web_api"), ref.interface("mcp_wire_api")]
    consumes = [ref.interface("bus_api")]
    satisfies = [ref.requirement("dual_transport_mcp"), ref.requirement("production_auth_and_isolation")]
    forbids = [
        ael.Forbid(ref.component("tui")) { per = [ref.decision("single_bus_and_op_registry")] }
        ael.Forbid(ref.component("cli")) { per = [ref.decision("single_bus_and_op_registry")] }
        ael.Forbid(ref.component("web_studio")) { per = [ref.decision("decoupled_web_spa")] }
    ]
}

ael.Component("tui") {
    title = "Terminal user interface"
    statement = "Renders the interactive ratatui workbench views as a client of the unified bus over local Ctx or RemoteClient."
    runtime = "terminal_ui_module"
    consumes = [ref.interface("bus_api"), ref.interface("http_daemon_api")]
    satisfies = [ref.requirement("interactive_workbenches")]
    forbids = [
        ael.Forbid(ref.component("cli")) { reason = "TUI views are driven by the CLI entry point and must not import main.rs." }
        ael.Forbid(ref.component("web_studio")) { per = [ref.decision("decoupled_web_spa")] }
    ]
}

ael.Component("cli") {
    title = "CLI binary entry point"
    statement = "Parses command-line flags, launches interactive or daemon modes, and invokes registered operations headless with structured exit codes."
    runtime = "rust_binary"
    uses = [
        ael.Use(ref.component("tui")) { purpose = "Launches the interactive ratatui workbench when no subcommand is given." }
    ]
    consumes = [ref.interface("bus_api"), ref.interface("http_daemon_api"), ref.interface("local_web_api"), ref.interface("mcp_wire_api")]
    satisfies = [ref.requirement("headless_reproducibility"), ref.requirement("unified_operation_bus")]
    forbids = [
        ael.Forbid(ref.component("web_studio")) { per = [ref.decision("decoupled_web_spa")] }
    ]
}

ael.Component("web_studio") {
    title = "Web studio SPA"
    statement = "Provides the browser workbench, 3D interpretability observatory, visual DAG compositor, scripting notebook, and security console in React and TypeScript."
    consumes = [ref.interface("http_daemon_api"), ref.interface("local_web_api"), ref.interface("web_generated_contract")]
    satisfies = [ref.requirement("interactive_workbenches")]
    forbids = [
        ael.Forbid(ref.component("tachibana_core")) { per = [ref.decision("decoupled_web_spa")] }
        ael.Forbid(ref.component("domain_engines")) { per = [ref.decision("decoupled_web_spa")] }
        ael.Forbid(ref.component("ops_platform")) { per = [ref.decision("decoupled_web_spa")] }
        ael.Forbid(ref.component("transports")) { per = [ref.decision("decoupled_web_spa")] }
    ]
}

ael.Component("web_types") {
    title = "Web domain and wire types"
    parent = ref.component("web_studio")
    statement = "Defines TypeScript interfaces for bus events, operation envelopes, runs, chats, labs, and settings."
    runtime = "browser_typescript"
    forbids = [
        ael.Forbid(ref.component("web_controls")) { reason = "Type definitions stay leaf-level with zero UI or store imports." }
        ael.Forbid(ref.component("web_app")) { reason = "Type definitions stay leaf-level with zero UI or store imports." }
        ael.Forbid(ref.component("web_sdk")) { reason = "Type definitions stay leaf-level with zero SDK imports." }
    ]
}

ael.Component("web_controls") {
    title = "Web primitive controls"
    parent = ref.component("web_studio")
    statement = "Provides stateless, accessible UI primitives and token strips shared across web views and dialogs."
    runtime = "browser_typescript"
    uses = [
        ael.Use(ref.component("web_types")) { purpose = "Types token-strip and control props against shared wire shapes." }
    ]
    forbids = [
        ael.Forbid(ref.component("web_app")) { reason = "Low-level UI controls stay reusable without depending on app stores or views." }
        ael.Forbid(ref.component("web_sdk")) { reason = "Low-level UI controls do not depend on the embeddable SDK facade." }
    ]
}

ael.Component("web_app") {
    title = "Web studio application"
    parent = ref.component("web_studio")
    statement = "Implements the bus HTTP/SSE client, reactive stores, views, Lab DAG compositor, Three.js 3D observatory, shell, dialogs, and in-browser self-test."
    runtime = "browser_typescript"
    uses = [
        ael.Use(ref.component("web_types")) { purpose = "Types bus requests, SSE events, and store slices." }
        ael.Use(ref.component("web_controls")) { purpose = "Renders accessible primitives and token strips inside views and dialogs." }
    ]
    consumes = [ref.interface("http_daemon_api"), ref.interface("local_web_api"), ref.interface("web_generated_contract")]
    forbids = [
        ael.Forbid(ref.component("web_sdk")) { reason = "Core web application does not import the external SDK wrapper." }
    ]
}

ael.Component("web_sdk") {
    title = "Embeddable web SDK"
    parent = ref.component("web_studio")
    statement = "Exports embeddable observatory, lab, shell, and store entry points for external TypeScript consumers."
    runtime = "browser_typescript"
    uses = [
        ael.Use(ref.component("web_app")) { purpose = "Re-exports observatory, lab, shell, and store modules as a public SDK surface." }
    ]
}

ael.Component("tools") {
    title = "Developer and verification tools"
    statement = "Provides Python generators, doc verification checks, theme codegen, fixture builders, HF oracle sidecar, and C parity harnesses."
    runtime = "python_and_c_cli_tools"
    forbids = [
        ael.Forbid(ref.component("tachibana_core")) { reason = "Build and verification scripts stay standalone outside Rust crates." }
        ael.Forbid(ref.component("web_studio")) { reason = "Build and verification scripts do not import TypeScript runtime modules." }
    ]
}

ael.Component("reference_lib") {
    title = "Reference Python implementation"
    statement = "Holds the reference Python Lain64 model implementation, fast tokenizer, and checkpoint export scripts used as parity oracles."
    runtime = "python_reference_library"
    forbids = [
        ael.Forbid(ref.component("tachibana_core")) { reason = "Reference Python models remain independent oracles for Rust parity checks." }
        ael.Forbid(ref.component("web_studio")) { reason = "Reference Python models have no browser dependencies." }
    ]
}

# =============================================================================
# File Ownership Bindings (100% of indexed production files)
# =============================================================================

impl.Bind(ref.component("tachibana_core")) {
    owns = [impl.glob("crates/tachibana-core/src/**", "Pure-Rust inference core, compute backends, quantization, loaders, tokenizers, LoRA, and probe engine.")]
}

impl.Bind(ref.component("eval_chat_lab")) {
    owns = [
        impl.glob("src/registry.rs", "Model discovery and support classification.")
        impl.glob("src/hash.rs", "SHA-256 weight and tokenizer provenance hashing.")
        impl.glob("src/golden.rs", "Golden checkpoint verification.")
        impl.glob("src/eval.rs", "Evaluation suite entry points and default variant selection.")
        impl.glob("src/eval/**", "Perplexity, cross-entropy, sparsity, and MoE load analysis.")
        impl.glob("src/agent.rs", "Agent memory card and tag protocol.")
        impl.glob("src/chat.rs", "Multi-turn chat composer, KV modes, and turn runner.")
        impl.glob("src/chat/**", "Chat scenario, recall, gates, and budget modules.")
        impl.glob("src/rl.rs", "RL rollout orchestration.")
        impl.glob("src/rl/**", "RL environment and reward scoring.")
        impl.glob("src/corpus.rs", "Corpus staging entry points.")
        impl.glob("src/corpus/**", "Corpus validation, repair, routing, and deduplication.")
        impl.glob("src/precision.rs", "Precision ablation entry points.")
        impl.glob("src/precision/**", "Precision matrix, what-if, KV precision, and reports.")
        impl.glob("src/bulk.rs", "Bulk prompt matrix and sweep runner.")
        impl.glob("src/bulk/**", "Bulk generation, prompt matrices, and soft-target dumps.")
        impl.glob("src/flag.rs", "Flag capture ledger.")
        impl.glob("src/flag/**", "Flag export writers.")
    ]
}

impl.Bind(ref.component("interp_engine")) {
    owns = [
        impl.glob("src/trace.rs", "Tracing entry points.")
        impl.glob("src/trace/**", "Site grammar, logit lens, DLA, attention, patching, and 3D residual flow.")
        impl.glob("src/steer.rs", "Steering entry points.")
        impl.glob("src/steer/**", "Neuron discovery, activation editing, steering vectors, and MoE router analytics.")
        impl.glob("src/latent.rs", "Latent space entry points.")
        impl.glob("src/latent/**", "Activation capture, stats, PCA projection, neighbors, and directions.")
    ]
}

impl.Bind(ref.component("ops_platform")) {
    owns = [
        impl.glob("src/ops/**", "132-operation registry, JSON schemas, guard rails, job manager, and result-view adapters.")
        impl.glob("src/bus.rs", "Single call door, CallFrame propagation, cancellation, and 65,536-event ordered ring.")
        impl.glob("src/auth.rs", "Argon2id auth, fail-closed RBAC, scoped tch_ keys, path sandbox, rate limiter, and audit log.")
        impl.glob("src/resources.rs", "Memory governor, OS probes, plan estimation, reservations, and 8-level policy scopes.")
        impl.glob("src/settings.rs", "Settings schema table, profiles, atomic merge saves, and headless isolation.")
        impl.glob("src/runs.rs", "Playground and arena run sessions.")
        impl.glob("src/modeldiff.rs", "Weight and activation diffing across checkpoints.")
        impl.glob("src/watch.rs", "Training checkpoint watcher.")
        impl.glob("src/providers/**", "Native and external OpenAI-compatible/sidecar provider adapters.")
        impl.glob("src/workflow.rs", "Visual DAG workflow validator, Kahn wave executor, and transforms.")
        impl.glob("src/script.rs", "TachibanaScript lexer, parser, evaluator, notebook kernel, and DAG compiler.")
        impl.glob("src/scheduler.rs", "Cron, interval, and one-shot background scheduler.")
        impl.glob("src/harness.rs", "Autonomous playbook runner, approval gates, and artifact registry.")
        impl.glob("src/cluster.rs", "Multi-node cluster peer registry, probing, auto-dispatch, and broadcast.")
        impl.glob("src/ui.rs", "Shared UI groups, labels, and action tables.")
        impl.glob("src/themes.rs", "Generated color theme tables.")
    ]
}

impl.Bind(ref.component("transports")) {
    owns = [
        impl.glob("src/server.rs", "Production async Axum/Tokio/Rustls daemon with auth, SSE fanout, and /mcp.")
        impl.glob("src/web/**", "Local loopback HTTP server, single-use session codes, SSE stream, and embedded assets.")
        impl.glob("src/mcp/**", "MCP JSON-RPC server over stdio and HTTP dispatch helper.")
        impl.glob("src/client.rs", "Authenticated HTTP+SSE remote client for --connect.")
        impl.glob("build.rs", "Compile-time web/dist asset embedder with zero-Node fallback.")
        impl.glob("src/lib.rs", "Tachibana library crate root and core re-exports.")
    ]
}

impl.Bind(ref.component("tui")) {
    owns = [impl.glob("src/tui/**", "Interactive ratatui TUI shell, views, bus client, and generic schema-driven Lab.")]
}

impl.Bind(ref.component("cli")) {
    owns = [impl.glob("src/main.rs", "Binary CLI argument parser, human renderers, subcommand dispatcher, and exit codes.")]
}

impl.Bind(ref.component("web_types")) {
    owns = [impl.glob("web/src/types/**", "Shared TypeScript wire and domain interfaces.")]
}

impl.Bind(ref.component("web_controls")) {
    owns = [impl.glob("web/src/controls/**", "Accessible low-level UI controls and token strips.")]
}

impl.Bind(ref.component("web_app")) {
    owns = [
        impl.glob("web/src/main.tsx", "Browser SPA bootstrap and selftest hook.")
        impl.glob("web/src/bus/**", "HTTP call/cancel client, SSE reconnection stream, and auth state.")
        impl.glob("web/src/store/**", "Reactive frontend state stores.")
        impl.glob("web/src/actions/**", "Keybindings and cross-store effects.")
        impl.glob("web/src/shell/**", "App shell, router, login gate, tabs, menus, and tooltips.")
        impl.glob("web/src/views/**", "Top-level workbench views (Playground, Arena, Chat, Eval, Lab, Settings, Cluster, Harness, Security).")
        impl.glob("web/src/lab/**", "Schema-driven Lab forms, Visual DAG Compositor, Notebook, and Schedules.")
        impl.glob("web/src/explore/**", "Lazy-loaded Three.js 3D interpretability observatory and surgery dock.")
        impl.glob("web/src/components/**", "Shared composite UI widgets (CodeMirror, DataTable, CommandPalette, ThemeDropdown).")
        impl.glob("web/src/dialogs/**", "Modal dialogs (memory refusal, file browse, context inspector).")
        impl.glob("web/src/panels/**", "Models and inspector side panels.")
        impl.glob("web/src/selftest/**", "In-browser self-test harness.")
    ]
}

impl.Bind(ref.component("web_sdk")) {
    owns = [impl.glob("web/src/sdk/**", "Public embeddable TypeScript SDK exports.")]
}

impl.Bind(ref.component("tools")) {
    owns = [impl.glob("tools/**", "Doc verifier, theme/fixture generators, HF oracle sidecar, and C parity harnesses.")]
}

impl.Bind(ref.component("reference_lib")) {
    owns = [
        impl.glob("library/reference/**", "Reference Python Lain64 model and fast tokenizer.")
        impl.glob("library/tools/**", "Checkpoint safetensors and tokenizer export scripts.")
    ]
}

impl.Bind(ref.constraint("no_node_required_for_cargo")) {
    unverified = [
        impl.Gap { reason = "build.rs emits BUILT=false when web/dist/index.html is absent, but no automated test runs cargo build in a clean checkout without web/dist to verify the notice-page fallback end-to-end." }
    ]
}
