import ael
import ael.impl
import ael.ref

# =============================================================================
# ops_platform Security: Auth, Fail-Closed RBAC, Scoped Keys, Path Sandbox, Audit
# =============================================================================

ael.State(ref.component("ops_platform"), "auth_store") {
    title = "Persistent users, keys, and sessions"
    form = "store"
    persistence = "disk"
    access = "owner_only"
    concurrency = "mutex"
    statement = "Stores Argon2id user hashes, SHA-256-hashed tch_ API keys with persisted call/wall budgets, and live browser session references."
    description = "Persisted to auth.json (mode 0600); browser sessions store only principal IDs and re-resolve live user/key state on every request so revocations and role demotions apply immediately."
    preserves = [ref.invariant("monotonic_key_attenuation")]
}

ael.State(ref.component("ops_platform"), "audit_log_ring") {
    title = "Security audit ring and JSONL log"
    form = "log"
    persistence = "disk"
    access = "owner_only"
    concurrency = "mutex"
    statement = "Records every login, allowed operation, and denied attempt in a 2,048-entry memory ring and appends to audit.jsonl."
}

ael.State(ref.component("ops_platform"), "login_rate_window") {
    title = "Per-IP login failure rate limiter"
    form = "store"
    persistence = "memory"
    access = "owner_only"
    concurrency = "mutex"
    statement = "Tracks sliding-window failed password login timestamps per client IP and blocks after 10 failures within 5 minutes."
}

ael.Invariant("fail_closed_rbac") {
    title = "Fail-closed RBAC for every operation"
    category = "security"
    statement = "Every registered operation maps explicitly to one of viewer, researcher, operator, or admin, and any unlisted operation is denied by default."
    scope = [ref.component("ops_platform")]
}

ael.Invariant("sandbox_path_containment") {
    title = "Non-admin filesystem path containment"
    category = "security"
    statement = "For non-admin principals under tachibana serve, every read path stays inside models root or data dirs and every output writes strictly inside data dirs."
    description = "Targets are canonicalized via nearest existing ancestor to prevent relative .. and symlink traversal escapes; writes into the models root itself are forbidden."
    scope = [ref.component("ops_platform")]
}

ael.Invariant("monotonic_key_attenuation") {
    title = "Monotonic API key privilege and budget attenuation"
    category = "security"
    statement = "Creating a child API key never exceeds the caller's role, allow_ops subset, inherited deny_ops, or remaining parent call and wall-time budgets."
    scope = [ref.component("ops_platform")]
}

ael.Invariant("timing_equalized_login") {
    title = "Timing-equalized password authentication"
    category = "security"
    statement = "Password login executes Argon2id verification against a dummy hash for unknown usernames and runs off the global auth mutex."
    scope = [ref.component("ops_platform")]
    assumes = [ref.assumption("os_csprng_entropy")]
}

ael.Decision("central_authorization_door") {
    title = "Central authorization inside Call::run"
    statement = "RBAC, op scopes, execution budgets, path sandboxing, and audit logging execute centrally inside AuthManager::authorize_call invoked by the bus."
    rationale = "Checking authorization once in the bus guarantees HTTP, SSE, stdio MCP, HTTP /mcp, cluster dispatch, workflows, and scripts cannot bypass policy."
    motivated_by = [ref.requirement("production_auth_and_isolation"), ref.invariant("fail_closed_rbac")]
    governs = [ref.component("ops_platform").operation("authorize_call")]
    rejected_alternatives = {
        route_middleware_only = "Authorizing only at Axum routes would leave workflows, scripts, scheduled jobs, and remote cluster dispatch unchecked."
    }
}

ael.Decision("live_session_principal_resolution") {
    title = "Live principal resolution per request"
    statement = "Browser session cookies hold an opaque session ID whose user or API key record is re-resolved on every request."
    rationale = "Immediate revocation and role demotion take effect on the very next call instead of remaining valid until cookie expiration."
    motivated_by = [ref.requirement("production_auth_and_isolation")]
    governs = [ref.component("ops_platform").state("auth_store")]
    rejected_alternatives = {
        stateless_jwt = "Stateless signed JWTs would honor revoked keys or demoted roles until token expiry."
    }
}

ael.Assumption("os_csprng_entropy") {
    title = "OS CSPRNG supplies unguessable secrets"
    statement = "OsRng provides 192+ bits of cryptographically unpredictable entropy for tch_ API keys, session cookies, CSRF tokens, and call IDs."
    if_broken = "Attackers could guess active API keys, hijack browser sessions, or cancel another tenant's calls."
}

ael.Assumption("trusted_proxy_rightmost_xff") {
    title = "Reverse proxy appends true client IP rightmost"
    statement = "When --trust-proxy is enabled, the immediate reverse proxy appends the verified remote IP as the rightmost X-Forwarded-For entry."
    if_broken = "Untrusted clients could spoof X-Forwarded-For headers to evade the per-IP login brute-force rate limiter."
}

ael.Operation(ref.component("ops_platform"), "authorize_call") {
    title = "Authorize operation call and sandbox paths"
    interface = ref.interface("bus_api")
    statement = "Validates principal liveness, fail-closed RBAC tier, allow/deny op scopes, persistent budgets, and recursive read/write path policies before executing an op."
    effects = ["io"]
    reads = [ref.component("ops_platform").state("auth_store")]
    writes = [ref.component("ops_platform").state("auth_store"), ref.component("ops_platform").state("audit_log_ring")]
    errors = {
        ForbiddenRole = "Principal role is below required_role or operation is unlisted; nothing runs and an audit denial is recorded."
        BudgetExhausted = "Key or ancestor key exhausted max_calls or max_wall_ms; call is rejected with 403."
        SandboxEscape = "A read or write path argument resolves outside permitted directories; call is rejected before I/O."
    }
    satisfies = [ref.requirement("production_auth_and_isolation")]
    preserves = [ref.invariant("fail_closed_rbac"), ref.invariant("sandbox_path_containment")]
}

ael.Operation(ref.component("ops_platform"), "authenticate_password") {
    title = "Authenticate username and password"
    statement = "Checks per-IP brute-force limits, verifies Argon2id password hash off the auth lock (with dummy equalizer for missing users), and records audit outcome."
    effects = ["blocking", "io"]
    reads = [ref.component("ops_platform").state("auth_store"), ref.component("ops_platform").state("login_rate_window")]
    writes = [ref.component("ops_platform").state("login_rate_window"), ref.component("ops_platform").state("audit_log_ring")]
    errors = {
        RateLimited = "Client IP exceeded 10 failed logins in 5 minutes; returns 429 Too Many Requests."
        InvalidCredentials = "Unknown user or bad password fails uniformly after Argon2id work."
    }
    satisfies = [ref.requirement("production_auth_and_isolation")]
    preserves = [ref.invariant("timing_equalized_login")]
}

ael.Operation(ref.component("ops_platform"), "create_scoped_key") {
    title = "Mint attenuated Bearer API key"
    statement = "Generates a 192-bit tch_ secret whose role, op scope, and budgets are strictly attenuated within the creator's privileges and stores only its SHA-256 hash."
    effects = ["io"]
    reads = [ref.component("ops_platform").state("auth_store")]
    writes = [ref.component("ops_platform").state("auth_store")]
    post = ["Returns plaintext tch_ token exactly once; persisted auth.json stores only the SHA-256 hash."]
    errors = {
        PrivilegeEscalation = "Requested role, allow_ops, or budget exceeds caller ceiling; rejected with no key created."
        ZeroBudget = "Zero max_calls or max_wall_ms is rejected."
    }
    satisfies = [ref.requirement("production_auth_and_isolation")]
    preserves = [ref.invariant("monotonic_key_attenuation")]
}

ael.Operation(ref.component("ops_platform"), "revoke_scoped_key") {
    title = "Revoke API key and derived sessions"
    statement = "Revokes a target API key if caller outranks or matches authority rules, immediately invalidating the key and any browser sessions derived from it."
    effects = ["io"]
    reads = [ref.component("ops_platform").state("auth_store")]
    writes = [ref.component("ops_platform").state("auth_store")]
    errors = {
        InsufficientPrivilege = "Lower-tier caller cannot revoke a higher-privileged key (e.g. operator revoking admin key)."
    }
    satisfies = [ref.requirement("production_auth_and_isolation")]
    preserves = [ref.invariant("monotonic_key_attenuation")]
}

# ---- Bindings ----

impl.Bind(ref.component("ops_platform").state("auth_store")) {
    code = [impl.symbol("AuthManager", file="src/auth.rs", purpose="Owns persisted users, SHA-256 API keys, live sessions, and path policies.")]
}

impl.Bind(ref.component("ops_platform").state("audit_log_ring")) {
    code = [impl.symbol("AuditEntry", file="src/auth.rs", purpose="Structured audit record stored in AUDIT_RING_CAPACITY ring and audit.jsonl.")]
}

impl.Bind(ref.component("ops_platform").state("login_rate_window")) {
    code = [impl.symbol("LoginLimiter", file="src/auth.rs", purpose="Enforces 10-failures-per-5-minute per-IP sliding window.")]
}

impl.Bind(ref.component("ops_platform").operation("authorize_call")) {
    code = [
        impl.symbol("AuthManager::authorize_call", file="src/auth.rs", purpose="Central RBAC, scope, budget, and path sandbox enforcement.")
        impl.symbol("required_role", file="src/auth.rs", purpose="Exhaustive fail-closed mapping from op name to minimum Role.")
        impl.symbol("check_read_paths_recursive", file="src/auth.rs", purpose="Recursively inspects path-bearing JSON arguments against PathPolicy.")
    ]
    verified_by = [
        impl.symbol("auth_acl_http_mcp_and_remote_client_end_to_end", purpose="Exercises RBAC denials, scoped keys, sandbox escape 403s, and audit log capture over HTTP and /mcp.")
    ]
}

impl.Bind(ref.component("ops_platform").operation("authenticate_password")) {
    code = [impl.symbol("AuthManager::authenticate_password", file="src/auth.rs", purpose="Verifies Argon2id password with rate limiting and dummy hash timing equalizer.")]
    verified_by = [impl.symbol("nonexistent_user_still_executes_argon2_equalizer", purpose="Confirms unknown usernames incur Argon2id verification cost.")]
}

impl.Bind(ref.component("ops_platform").operation("create_scoped_key")) {
    code = [impl.symbol("AuthManager::create_key_as", file="src/auth.rs", purpose="Enforces monotonic attenuation of role, op scopes, and budgets when minting child keys.")]
    verified_by = [impl.symbol("password_hashing_demotion_and_scope_attenuation", purpose="Verifies child key cannot widen allow_ops, drop deny_ops, or exceed parent call budget.")]
}

impl.Bind(ref.component("ops_platform").operation("revoke_scoped_key")) {
    code = [impl.symbol("AuthManager::revoke_key_as", file="src/auth.rs", purpose="Revokes target key subject to role checks and invalidates derived sessions.")]
    verified_by = [impl.symbol("revoke_key_as_enforces_role_and_sibling_budgets_share_parent_quota", purpose="Asserts operator cannot revoke admin key and admin revocation invalidates principal immediately.")]
}

impl.Bind(ref.invariant("fail_closed_rbac")) {
    verified_by = [
        impl.symbol("every_registered_op_has_explicit_rbac_role", purpose="Checks every entry in ops::OPS returns Some(Role) and unknown names return None.")
    ]
}

impl.Bind(ref.invariant("sandbox_path_containment")) {
    verified_by = [
        impl.symbol("every_schema_path_argument_is_covered_by_sandbox", purpose="Audits every JSON schema property across all 132 ops against READ_PATH_KEYS, MODEL_REF_KEYS, guard::OUTPUTS, and audited non-FS exceptions.")
        impl.symbol("path_sandbox_blocks_readers_and_traversal", purpose="Tests relative ../ traversal, /etc/passwd reads, model dir escapes, and non-FS path exemptions.")
    ]
    unverified = [
        impl.Gap { reason = "Unit test checks relative ../ traversal and absolute paths outside allowed dirs, but does not create a live symlink inside workspace pointing outside allowed dirs to exercise symlink resolution end-to-end." }
    ]
}

impl.Bind(ref.invariant("monotonic_key_attenuation")) {
    verified_by = [
        impl.symbol("password_hashing_demotion_and_scope_attenuation", purpose="Verifies scope and budget attenuation on child key creation.")
        impl.symbol("revoke_key_as_enforces_role_and_sibling_budgets_share_parent_quota", purpose="Verifies sibling child keys share parent call quota and zero budgets are rejected.")
    ]
}

impl.Bind(ref.invariant("timing_equalized_login")) {
    verified_by = [
        impl.symbol("nonexistent_user_still_executes_argon2_equalizer", purpose="Measures elapsed Argon2id work on both existing and nonexistent usernames.")
    ]
    unverified = [
        impl.Gap { reason = "Timing test verifies >=2ms Argon2id execution on missing users, not statistical indistinguishability under high concurrency." }
    ]
}
