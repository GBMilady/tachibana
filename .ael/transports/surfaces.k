import ael
import ael.impl
import ael.ref

# =============================================================================
# transports, tui, cli: Network Daemon, Local Web, MCP, RemoteClient, TUI, CLI
# =============================================================================

ael.Config(ref.component("transports"), "trust_proxy") {
    title = "Reverse proxy header trust"
    set_at = "boot"
    values = ["false", "true"]
    default = "false"
    statement = "Controls whether tachibana serve reads rightmost X-Forwarded-For and X-Forwarded-Proto headers from a reverse proxy."
}

ael.Config(ref.component("transports"), "web_assets_embedded") {
    title = "Embedded web asset bundle flag"
    set_at = "compile"
    values = ["true", "false"]
    default = "false"
    statement = "Set at build time by build.rs according to whether web/dist/index.html existed during cargo build."
}

# ---- States ----

ael.State(ref.component("transports"), "local_web_sessions") {
    title = "Local loopback single-use codes and sessions"
    form = "store"
    persistence = "memory"
    access = "owner_only"
    concurrency = "mutex"
    statement = "Holds unspent 256-bit launch codes and active loopback browser sessions with LRU eviction past MAX_SESSIONS."
    preserves = [ref.invariant("local_web_loopback_and_single_use_code")]
}

ael.State(ref.component("transports"), "daemon_sse_pool") {
    title = "Production daemon SSE connection pool"
    form = "pool"
    persistence = "memory"
    access = "owner_only"
    concurrency = "mutex"
    statement = "Enforces global (128) and per-principal (16) concurrent SSE stream limits via semaphore permits and per-principal counters."
}

# ---- Invariants ----

ael.Invariant("local_web_loopback_and_single_use_code") {
    title = "Local web binds loopback with single-use launch code"
    category = "security"
    statement = "tachibana web binds strictly to 127.0.0.1, redeems each 256-bit ?k= launch code at most once, and rejects foreign Host, Origin, or cross-site requests."
    scope = [ref.component("transports")]
}

ael.Invariant("daemon_csrf_and_auth_gate") {
    title = "Production daemon gates every API and MCP route"
    category = "security"
    statement = "tachibana serve returns 401 on unauthenticated /api/* and /mcp calls and requires matching X-Tachibana-Token CSRF headers on cookie-authenticated mutations."
    scope = [ref.component("transports")]
    assumes = [ref.assumption("trusted_proxy_rightmost_xff"), ref.assumption("rustls_handshake_timeout_bounds_slowloris")]
}

ael.Invariant("mcp_stdout_exclusivity") {
    title = "Stdio MCP owns stdout exclusively"
    category = "safety"
    statement = "No library module or operation writes directly to stdout so JSON-RPC framing on stdio MCP remains uncorrupted."
    scope = [ref.component("transports"), ref.component("ops_platform")]
}

ael.Invariant("cli_structured_exit_codes") {
    title = "CLI returns deterministic exit codes"
    category = "consistency"
    statement = "Headless CLI exits 0 on success, 1 on runtime failure, 2 on usage or BadArgs errors, and 3 on memory-guard refusal."
    scope = [ref.component("cli")]
}

# ---- Constraints ----

ael.Constraint("daemon_sse_and_tls_limits") {
    title = "Daemon SSE and TLS resource ceilings"
    category = "resource"
    statement = "The production daemon caps concurrent SSE streams at 128 globally (16 per principal) and caps TLS connections at 512 with a 10-second handshake timeout."
    scope = [ref.component("transports")]
}

# ---- Decisions & Assumptions ----

ael.Decision("dual_web_modes") {
    title = "Separate local loopback web and production daemon"
    statement = "Local single-user browser sessions run on a zero-config stdlib HTTP server bound to 127.0.0.1, while networked multi-user deployments use the async Axum/Tokio/Rustls daemon."
    rationale = "Developers get zero-setup local browser access without managing passwords, while networked deployments enforce mandatory auth, RBAC, TLS, and SSE connection caps."
    motivated_by = [ref.requirement("interactive_workbenches"), ref.requirement("production_auth_and_isolation")]
    governs = [ref.component("transports").operation("serve_local_web"), ref.component("transports").operation("serve_daemon_request")]
    rejected_alternatives = {
        unauthenticated_network_mode = "Allowing tachibana web to bind 0.0.0.0 with only a launch code would expose arbitrary local model execution without multi-user isolation."
    }
}

ael.Decision("optional_embedded_web_assets") {
    title = "Optional compile-time SPA embedding"
    statement = "build.rs embeds web/dist into the binary when present and otherwise compiles an empty table serving a build-instructions notice page."
    rationale = "Keeps pure-Rust cargo build and cargo test workflows completely free of Node toolchain requirements while shipping single-binary releases."
    motivated_by = [ref.constraint("no_node_required_for_cargo")]
    governs = [ref.component("transports").config("web_assets_embedded")]
    rejected_alternatives = {
        require_node_in_build_rs = "Invoking npm inside build.rs would break offline Rust builds and slow down every cargo test."
    }
}

ael.Assumption("rustls_handshake_timeout_bounds_slowloris") {
    title = "TLS handshake timeout bounds slow-client stalls"
    statement = "A 10-second Rustls handshake timeout combined with the 512-connection semaphore prevents unauthenticated TCP peers from starving daemon accepts."
    if_broken = "A slowloris flood of half-open TLS sockets could exhaust all 512 permits and deny legitimate clients."
}

# ---- Operations ----

ael.Operation(ref.component("transports"), "serve_daemon_request") {
    title = "Serve authenticated production daemon request"
    interface = ref.interface("http_daemon_api")
    statement = "Authenticates cookie+CSRF or Bearer tch_ credentials, enforces SSE pool caps, and forwards calls or Streamable HTTP /mcp requests to the bus."
    calls = [ref.component("ops_platform").operation("open_and_run_call")]
    effects = ["io", "blocking"]
    reads = [ref.component("transports").state("daemon_sse_pool")]
    writes = [ref.component("transports").state("daemon_sse_pool")]
    errors = {
        Unauthorized = "Missing, expired, or revoked cookie/Bearer token returns 401 before touching the bus."
        CsrfMismatch = "Browser cookie mutation lacking matching X-Tachibana-Token returns 403."
        TooManyStreams = "Global or per-principal SSE cap exceeded returns 429."
    }
    satisfies = [ref.requirement("production_auth_and_isolation"), ref.requirement("dual_transport_mcp")]
    preserves = [ref.invariant("daemon_csrf_and_auth_gate")]
}

ael.Operation(ref.component("transports"), "serve_local_web") {
    title = "Serve local loopback web session"
    interface = ref.interface("local_web_api")
    statement = "Redeems a single-use ?k= launch code on 127.0.0.1, enforces Host/Origin/Sec-Fetch-Site and CSP nonces, and dispatches bus calls."
    calls = [ref.component("ops_platform").operation("open_and_run_call")]
    effects = ["io", "blocking"]
    reads = [ref.component("transports").state("local_web_sessions")]
    writes = [ref.component("transports").state("local_web_sessions")]
    errors = {
        ForbiddenOrigin = "Foreign Host, Origin, cross-site Sec-Fetch-Site, or OPTIONS request is refused without CORS headers."
        CodeAlreadySpent = "Reusing a redeemed ?k= launch code fails to open a session."
    }
    satisfies = [ref.requirement("interactive_workbenches")]
    preserves = [ref.invariant("local_web_loopback_and_single_use_code")]
}

ael.Operation(ref.component("transports"), "serve_mcp_rpc") {
    title = "Serve MCP JSON-RPC request"
    interface = ref.interface("mcp_wire_api")
    statement = "Negotiates modern or legacy MCP protocol revisions, lists role-filtered tools and artifact resources, and executes tool calls over the bus."
    calls = [ref.component("ops_platform").operation("open_and_run_call")]
    effects = ["io", "blocking"]
    errors = {
        UnsupportedProtocolVersion = "Unsupported MCP protocol version returns JSON-RPC error during initialize."
        MethodNotFound = "Unknown JSON-RPC method returns standard -32601 error."
    }
    satisfies = [ref.requirement("dual_transport_mcp")]
    preserves = [ref.invariant("mcp_stdout_exclusivity")]
}

ael.Operation(ref.component("transports"), "remote_client_call") {
    title = "Call remote daemon over HTTP and SSE"
    interface = ref.interface("http_daemon_api")
    statement = "Sends authenticated Bearer JSON calls and subscribes to SSE streams on a remote tachibana serve daemon for --connect clients."
    effects = ["io", "blocking"]
    satisfies = [ref.requirement("unified_operation_bus")]
}

ael.Operation(ref.component("tui"), "tui_bus_dispatch") {
    title = "Dispatch TUI view request to bus"
    statement = "Submits interactive TUI view commands to either in-process Ctx or RemoteClient without blocking the render loop and drains streamed events."
    effects = ["allocates"]
    satisfies = [ref.requirement("interactive_workbenches")]
}

ael.Operation(ref.component("cli"), "cli_run_command") {
    title = "Execute CLI subcommand or interactive launch"
    statement = "Parses CLI flags and settings scope, runs the requested op or launches TUI/web/serve/mcp/auth, and maps outcomes to exit codes 0-3."
    effects = ["io", "blocking"]
    errors = {
        RuntimeError = "Exits with status code 1."
        BadArgs = "Exits with status code 2."
        ResourceRefused = "Exits with status code 3 when refused by the memory governor."
    }
    satisfies = [ref.requirement("headless_reproducibility"), ref.requirement("unified_operation_bus")]
    preserves = [ref.invariant("cli_structured_exit_codes")]
}

# ---- Flows ----

ael.Flow("browser_session_bootstrap_flow") {
    title = "Authenticated browser session bootstrap"
    statement = "Authenticates a browser user via password or Bearer key, issues an HttpOnly cookie and CSRF token, and starts SSE event streaming."
    mode = "pipeline"
    trigger = ref.component("transports").operation("serve_daemon_request")
    steps = [
        "Browser loads GET / with CSP nonce; unauthenticated shell presents LoginGate."
        "User submits credentials to POST /api/auth/login or Bearer key to POST /api/auth/token-login."
        "Daemon verifies Argon2id password or SHA-256 key, sets HttpOnly SameSite=Strict cookie, and returns csrf_token."
        "Web SPA attaches X-Tachibana-Token to POST /api/v1/call and opens GET /api/v1/events SSE stream."
    ]
    satisfies = [ref.requirement("production_auth_and_isolation"), ref.requirement("interactive_workbenches")]
    preserves = [ref.invariant("daemon_csrf_and_auth_gate")]
}

ael.Flow("mcp_stdio_rpc_flow") {
    title = "Stdio MCP JSON-RPC session"
    statement = "Negotiates MCP protocol version over stdin/stdout, serves registry tool schemas and artifacts, and dispatches tool calls via the bus."
    mode = "pipeline"
    trigger = ref.component("transports").operation("serve_mcp_rpc")
    steps = [
        "MCP client sends initialize on stdin; server negotiates modern or legacy protocol revision."
        "Client calls tools/list and resources/list generated directly from ops::OPS and HarnessManager artifacts."
        "Client calls tools/call; server executes via Ctx::open_call (or RemoteClient in --connect bridge mode) and writes framed JSON-RPC to stdout."
    ]
    satisfies = [ref.requirement("dual_transport_mcp")]
    preserves = [ref.invariant("mcp_stdout_exclusivity")]
}

# ---- Bindings ----

impl.Bind(ref.component("transports").state("local_web_sessions")) {
    code = [impl.symbol("Sessions", file="src/web/session.rs", purpose="Tracks single-use launch codes and active loopback browser sessions.")]
}

impl.Bind(ref.component("transports").state("daemon_sse_pool")) {
    code = [
        impl.symbol("SseGuard", file="src/server.rs", purpose="RAII guard releasing global semaphore permit and per-principal SSE count on drop.")
        impl.symbol("MAX_SSE_STREAMS", file="src/server.rs", purpose="Caps global concurrent SSE streams at 128.")
        impl.symbol("MAX_SSE_PER_PRINCIPAL", file="src/server.rs", purpose="Caps per-principal concurrent SSE streams at 16.")
        impl.symbol("MAX_TLS_CONNS", file="src/server.rs", purpose="Caps concurrent TLS handshakes and connections at 512.")
    ]
}

impl.Bind(ref.component("transports").config("web_assets_embedded")) {
    code = [
        impl.symbol("BUILT", file="src/web/assets.rs", purpose="Compile-time flag emitted by build.rs indicating whether web/dist is embedded.")
        impl.file("build.rs", "Generates OUT_DIR/web_assets.rs at build time with BUILT=false fallback when web/dist/index.html is absent.")
    ]
}

impl.Bind(ref.component("transports").operation("serve_daemon_request")) {
    code = [
        impl.symbol("build_router", file="src/server.rs", purpose="Wires Axum routes, body limit, security headers middleware, and auth gates.")
        impl.symbol("authenticate", file="src/server.rs", purpose="Authenticates Bearer token or session cookie + CSRF header.")
        impl.symbol("api_call", file="src/server.rs", purpose="Handles /api/call and /api/v1/call with optional cluster node routing.")
    ]
    verified_by = [
        impl.symbol("auth_acl_http_mcp_and_remote_client_end_to_end", purpose="Verifies 401 gate, login cookie+CSRF, Bearer /api/v1/call, /mcp, and RemoteClient.")
        impl.symbol("red_team_security_hardening_all_seven_findings", purpose="Exercises CSRF enforcement, rate limiting, XFF proxy parsing, and tenant SSE isolation.")
    ]
}

impl.Bind(ref.component("transports").operation("serve_local_web")) {
    code = [
        impl.symbol("Server::addr", file="src/web/mod.rs", purpose="Exposes bound loopback socket address.")
        impl.symbol("Inner::route", file="src/web/mod.rs", purpose="Enforces Host/Origin/Sec-Fetch-Site and routes loopback HTTP requests.")
    ]
    verified_by = [
        impl.symbol("binds_loopback_only", purpose="Verifies local web server binds strictly to 127.0.0.1.")
        impl.symbol("the_code_works_once", purpose="Verifies ?k= launch code redeems exactly once.")
        impl.symbol("foreign_origin_is_refused", purpose="Verifies foreign Origin headers are refused with no CORS headers.")
    ]
}

impl.Bind(ref.component("transports").operation("serve_mcp_rpc")) {
    code = [
        impl.symbol("Server::handle", file="src/mcp/mod.rs", purpose="Dispatches JSON-RPC initialize, tools/list, tools/call, and resources/*.")
        impl.symbol("handle_http_jsonrpc", file="src/mcp/mod.rs", purpose="Handles Streamable HTTP /mcp JSON-RPC requests.")
    ]
    verified_by = [
        impl.symbol("modern_session_end_to_end", purpose="Exercises modern MCP handshake, tool listing, and tool execution over stdio.")
        impl.symbol("legacy_handshake_is_still_served", purpose="Verifies backwards-compatible legacy MCP handshake.")
    ]
}

impl.Bind(ref.component("transports").operation("remote_client_call")) {
    code = [impl.symbol("RemoteClient::call", file="src/client.rs", purpose="Sends authenticated Bearer JSON op call to remote tachibana serve.")]
    verified_by = [impl.symbol("auth_acl_http_mcp_and_remote_client_end_to_end", purpose="Exercises RemoteClient against a live tachibana serve instance.")]
}

impl.Bind(ref.component("tui").operation("tui_bus_dispatch")) {
    code = [impl.symbol("Client::spawn", file="src/tui/client.rs", purpose="Spawns non-blocking bus calls on local Ctx or RemoteClient.")]
}

impl.Bind(ref.component("cli").operation("cli_run_command")) {
    code = [impl.symbol("real_main", file="src/main.rs", purpose="Parses CLI commands and maps errors to exit codes 0-3.")]
    verified_by = [
        impl.symbol("exit_codes", purpose="Verifies CLI exit codes 0, 1, 2.")
        impl.symbol("memory_guard_refusal_is_exit_3_and_every_cli_scope_overrides_it", purpose="Verifies memory-guard refusal exits with code 3 and respects CLI override flags.")
    ]
}

impl.Bind(ref.invariant("local_web_loopback_and_single_use_code")) {
    verified_by = [
        impl.symbol("binds_loopback_only", purpose="Confirms 127.0.0.1 bind address.")
        impl.symbol("the_code_works_once", purpose="Confirms single-use ?k= session code redemption.")
        impl.symbol("foreign_host_is_refused", purpose="Confirms DNS rebinding via foreign Host header is refused.")
        impl.symbol("no_cors_headers_anywhere", purpose="Confirms no Access-Control-Allow-Origin headers are emitted.")
    ]
}

impl.Bind(ref.invariant("daemon_csrf_and_auth_gate")) {
    verified_by = [
        impl.symbol("auth_acl_http_mcp_and_remote_client_end_to_end", purpose="Verifies unauthenticated /api/v1/call returns 401 and authenticated calls require valid session or Bearer token.")
        impl.symbol("red_team_security_hardening_all_seven_findings", purpose="Verifies CSRF rejection and authenticated daemon hardening.")
    ]
}

impl.Bind(ref.invariant("mcp_stdout_exclusivity")) {
    verified_by = [
        impl.symbol("library_never_prints_to_stdout", purpose="Asserts library and operation code never prints directly to stdout.")
    ]
}

impl.Bind(ref.invariant("cli_structured_exit_codes")) {
    verified_by = [
        impl.symbol("exit_codes", purpose="Checks exit codes 0, 1, and 2 across CLI invocations.")
        impl.symbol("memory_guard_refusal_is_exit_3_and_every_cli_scope_overrides_it", purpose="Checks exit code 3 on memory-guard refusal.")
    ]
}

impl.Bind(ref.constraint("daemon_sse_and_tls_limits")) {
    unverified = [
        impl.Gap { reason = "MAX_SSE_STREAMS (128), MAX_SSE_PER_PRINCIPAL (16), MAX_TLS_CONNS (512), and TLS_HANDSHAKE_TIMEOUT (10s) are enforced via constants and semaphores in src/server.rs, but no load test saturates those caps to verify 429 rejection and timeout eviction." }
    ]
}
