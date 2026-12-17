import ael
import ael.impl
import ael.ref

# =============================================================================
# ops_platform: Unified Bus, Event Ring, Job Manager, Memory Governor,
#               Settings, DAG Workflows, Harness, and Cluster Mesh
# =============================================================================

ael.Config(ref.component("ops_platform"), "mem_guard_policy") {
    title = "Memory guard enforcement policy"
    set_at = "dynamic"
    values = ["enforce", "warn", "off"]
    default = "enforce"
    statement = "Controls whether over-budget memory plans are refused, allowed with a warning, or unchecked across an 8-level scope precedence chain."
}

ael.Config(ref.component("ops_platform"), "settings_mode") {
    title = "Settings loading mode"
    set_at = "boot"
    values = ["builtin", "shared", "file", "interactive"]
    default = "builtin"
    statement = "Determines whether a process uses built-in defaults only (headless default), reads shared/profile settings, or loads and saves the interactive TUI settings file."
}

# ---- States ----

ael.State(ref.component("ops_platform"), "event_ring") {
    title = "Ordered bus event ring buffer"
    form = "stream"
    persistence = "memory"
    access = "owner_only"
    concurrency = "mutex"
    statement = "Retains the latest 65,536 monotonic sequenced bus events stamped with owning principals and emits gap notifications to lagging subscribers."
    preserves = [ref.invariant("event_ring_tenant_isolation")]
}

ael.State(ref.component("ops_platform"), "job_state") {
    title = "Background job lifecycle state"
    form = "store"
    persistence = "memory"
    access = "owner_only"
    concurrency = "mutex"
    statement = "Tracks each submitted long-running job from memory-governed queueing through execution to one irreversible terminal state."
    phases = ["queued", "running", "done", "failed", "cancelled"]
    transitions = [
        ael.Transition { from = "queued", to = "running", via = [ref.component("ops_platform").operation("submit_job")], condition = "Memory governor grants plan reservation at queue head." }
        ael.Transition { from = "queued", to = "cancelled", via = [ref.component("ops_platform").operation("cancel_job")] }
        ael.Transition { from = "queued", to = "failed", via = [ref.component("ops_platform").operation("submit_job")], condition = "Plan can never fit alone under enforce policy or runner unwinds." }
        ael.Transition { from = "running", to = "done", via = [ref.component("ops_platform").operation("submit_job")] }
        ael.Transition { from = "running", to = "failed", via = [ref.component("ops_platform").operation("submit_job")] }
        ael.Transition { from = "running", to = "cancelled", via = [ref.component("ops_platform").operation("cancel_job")] }
    ]
    preserves = [ref.invariant("job_terminal_states_irreversible")]
}

ael.State(ref.component("ops_platform"), "memory_books") {
    title = "Memory governor reservation ledger"
    form = "store"
    persistence = "memory"
    access = "owner_only"
    concurrency = "mutex"
    statement = "Tracks pending and resident byte reservations for cached models, sessions, jobs, and captures plus unload credits."
    preserves = [ref.invariant("memory_governor_no_swap_admission")]
}

ael.State(ref.component("ops_platform"), "settings_store") {
    title = "Layered settings and profiles"
    form = "store"
    persistence = "disk"
    access = "owner_only"
    concurrency = "rwlock"
    statement = "Holds built-in defaults, saved user settings, named profiles, and per-session overrides backed by atomic merge-on-write settings.json."
    preserves = [ref.invariant("headless_settings_isolation")]
}

ael.State(ref.component("ops_platform"), "harness_runs") {
    title = "Autonomous playbook run state"
    form = "store"
    persistence = "memory"
    access = "owner_only"
    concurrency = "mutex"
    statement = "Tracks multi-step agent playbook execution, human-in-the-loop approval gates, and indexed tachibana://artifact/<id> outputs."
    phases = ["running", "awaiting_approval", "done", "rejected", "failed"]
    transitions = [
        ael.Transition { from = "running", to = "awaiting_approval", via = [ref.component("ops_platform").operation("run_harness_playbook")], condition = "Step triggers approval gate policy." }
        ael.Transition { from = "awaiting_approval", to = "running", via = [ref.component("ops_platform").operation("control_harness_gate")], condition = "Operator approves pending gate." }
        ael.Transition { from = "awaiting_approval", to = "rejected", via = [ref.component("ops_platform").operation("control_harness_gate")], condition = "Operator rejects pending gate." }
        ael.Transition { from = "running", to = "done", via = [ref.component("ops_platform").operation("run_harness_playbook")] }
        ael.Transition { from = "running", to = "failed", via = [ref.component("ops_platform").operation("run_harness_playbook")] }
    ]
}

ael.State(ref.component("ops_platform"), "cluster_mesh") {
    title = "Cluster peer registry and snapshots"
    form = "store"
    persistence = "disk"
    access = "owner_only"
    concurrency = "mutex"
    statement = "Stores registered remote Tachibana peers, Bearer credentials, advertised tags, and probed RAM/model health snapshots."
    preserves = [ref.invariant("cluster_no_privilege_escalation")]
}

# ---- Invariants ----

ael.Invariant("event_ring_tenant_isolation") {
    title = "Tenant-scoped bus events stay isolated"
    category = "security"
    statement = "Events on tenant-scoped topics (call, run, chat, job, harness, workflow, script, schedule) are delivered only to their owning principal or admins."
    scope = [ref.component("ops_platform")]
}

ael.Invariant("job_terminal_states_irreversible") {
    title = "Job terminal states are irreversible"
    category = "consistency"
    statement = "Once a job enters done, failed, or cancelled under the state lock, no subsequent transition can alter it and running never follows cancelled."
    scope = [ref.component("ops_platform")]
}

ael.Invariant("memory_governor_no_swap_admission") {
    title = "Enforce policy refuses over-budget plans"
    category = "safety"
    statement = "Under mem_guard_policy enforce, any plan whose estimated bytes plus safety factor exceed available memory is refused before loading or starting."
    scope = [ref.component("ops_platform")]
    when = [ael.ConfigGate { config = ref.component("ops_platform").config("mem_guard_policy"), any_of = ["enforce"] }]
    assumes = [ref.assumption("os_memory_probe_accuracy")]
}

ael.Invariant("headless_settings_isolation") {
    title = "Headless runs ignore unsought user settings"
    category = "safety"
    statement = "In builtin settings mode, headless CLI and MCP runs ignore the user's saved settings file and refuse to overwrite corrupted or foreign schema files."
    scope = [ref.component("ops_platform")]
    when = [ael.ConfigGate { config = ref.component("ops_platform").config("settings_mode"), any_of = ["builtin"] }]
}

ael.Invariant("workflow_dag_acyclic") {
    title = "Workflow graphs are acyclic before execution"
    category = "safety"
    statement = "Workflow validation rejects cyclic graphs and tracks nested workflow depth so Kahn topological wave execution always terminates."
    scope = [ref.component("ops_platform")]
}

ael.Invariant("cluster_no_privilege_escalation") {
    title = "Cluster forwarding never escalates caller privileges"
    category = "security"
    statement = "Remote peer dispatch enforces both cluster_dispatch permission and full inner-operation RBAC, scope, sandbox, and budget checks locally before forwarding with a peer token."
    scope = [ref.component("ops_platform")]
}

# ---- Decisions, Tradeoffs, Assumptions ----

ael.Decision("memory_governor_over_fixed_caps") {
    title = "Byte-budgeted memory governor over fixed caps"
    statement = "Concurrency is bounded by estimated resident and pending bytes rather than hard limits on loaded models, chats, or jobs."
    rationale = "Small transformer checkpoints vary by orders of magnitude in RAM footprint; byte-based admission lets users run many tiny models concurrently while blocking OOM swaps."
    motivated_by = [ref.requirement("swap_safe_memory_governance")]
    governs = [ref.component("ops_platform").state("memory_books"), ref.component("ops_platform").operation("admit_plan")]
    rejected_alternatives = {
        fixed_slot_limits = "Hard caps on model count or concurrent jobs either waste RAM on tiny checkpoints or still allow OOM on large ones."
    }
}

ael.Decision("delta_ring_plus_state_truth") {
    title = "Bounded delta ring with state-op truth"
    statement = "The bus keeps a bounded 65,536-event delta ring and signals lagging readers with a gap event rather than unbounded per-client queues."
    rationale = "Slow SSE or MCP subscribers cannot exhaust daemon RAM; upon receiving gap they reconcile cleanly from authoritative state operations."
    motivated_by = [ref.requirement("unified_operation_bus")]
    governs = [ref.component("ops_platform").state("event_ring"), ref.flow("gap_recovery_flow")]
    rejected_alternatives = {
        unbounded_subscriber_queues = "Buffering every token event per slow browser tab would leak memory until process OOM."
    }
}

ael.Decision("headless_settings_opt_in") {
    title = "Headless runs opt in to saved settings"
    statement = "Headless CLI and batch commands default to built-in settings unless --settings is passed explicitly."
    rationale = "A user tweaking sampling or paths in the TUI must never silently alter unattended evaluation scripts or CI pipelines."
    motivated_by = [ref.requirement("headless_reproducibility")]
    governs = [ref.component("ops_platform").state("settings_store")]
    rejected_alternatives = {
        auto_load_user_config = "Silently reading ~/.config/tachibana/settings.json in CLI runs causes non-reproducible benchmark results."
    }
}

ael.Tradeoff("memory_safety_vs_concurrency") {
    title = "Swap safety versus optimistic concurrency"
    statement = "Reserving estimated peak bytes with a 1.10 safety factor before starting work prevents swapping at the cost of queueing jobs that might fit transiently."
    rationale = "Preventing swap thrashing on unified-memory developer machines outweighs squeezing marginally overlapping workloads."
    via = [ref.component("ops_platform").config("mem_guard_policy"), ref.component("ops_platform").operation("admit_plan")]
    sides = [
        ael.TradeoffSide {
            item = ref.invariant("memory_governor_no_swap_admission")
            direction = "improves"
            explanation = "Blocks plans whose peak working set would push the host into swap."
        }
        ael.TradeoffSide {
            item = ref.requirement("orchestration_and_cluster_mesh")
            direction = "degrades"
            explanation = "Conservative safety factors may queue concurrent fan-out jobs until earlier reservations drop."
        }
    ]
}

ael.Assumption("os_memory_probe_accuracy") {
    title = "Host OS memory counters reflect available RAM"
    statement = "macOS vm_stat and Linux /proc/meminfo accurately report reclaimable memory within the governor's 1.10 safety margin."
    if_broken = "External processes allocating memory simultaneously or inaccurate OS reclaim metrics can still trigger swapping despite admission."
}

# ---- Operations ----

ael.Operation(ref.component("ops_platform"), "open_and_run_call") {
    title = "Open, authorize, and execute bus call"
    interface = ref.interface("bus_api")
    statement = "Validates caller authorization, enters thread-local CallFrame, invokes the registered OpDef or queues a job, and publishes lifecycle events."
    calls = [
        ref.component("ops_platform").operation("authorize_call")
        ref.component("ops_platform").operation("publish_event")
    ]
    effects = ["io", "blocking"]
    errors = {
        BadArgs = "Invalid operation name or JSON schema arguments (CLI exit 2); no side effects occur."
        Forbidden = "RBAC, op scope, budget, or path sandbox denied the call; recorded in audit log."
        ResourceRefused = "Memory governor refused the plan under enforce policy (CLI exit 3)."
        Cancelled = "Caller or shutdown cancelled the call mid-flight."
    }
    satisfies = [ref.requirement("unified_operation_bus"), ref.requirement("headless_reproducibility")]
    preserves = [ref.invariant("fail_closed_rbac"), ref.invariant("event_ring_tenant_isolation")]
}

ael.Operation(ref.component("ops_platform"), "publish_event") {
    title = "Append event to bus ring"
    interface = ref.interface("bus_api")
    statement = "Appends a monotonic sequenced delta event stamped with the active principal to the 65,536-entry ring without disk or network I/O."
    effects = ael.EffectSpec {
        has = ["allocates"]
        forbids = ["io", "blocking"]
    }
    writes = [ref.component("ops_platform").state("event_ring")]
    satisfies = [ref.requirement("unified_operation_bus")]
    preserves = [ref.invariant("event_ring_tenant_isolation")]
}

ael.Operation(ref.component("ops_platform"), "admit_plan") {
    title = "Evaluate and reserve memory plan"
    statement = "Probes available host RAM, accounts for active reservations and unload credits, applies the 8-level policy chain, and atomically grants a Reservation or refuses."
    effects = ["io"]
    reads = [ref.component("ops_platform").state("memory_books")]
    writes = [ref.component("ops_platform").state("memory_books")]
    post = ["Granted Reservation holds bytes on the books until dropped, when unload credits apply immediately."]
    errors = {
        Refused = "Plan exceeds available RAM under enforce policy; returns structured numbers and override hints without starting work."
    }
    satisfies = [ref.requirement("swap_safe_memory_governance")]
    preserves = [ref.invariant("memory_governor_no_swap_admission")]
}

ael.Operation(ref.component("ops_platform"), "submit_job") {
    title = "Submit memory-governed background job"
    statement = "Queues a Job-kind op in FIFO memory-admission order, re-enters the caller's CallFrame on its worker thread, and releases its reservation on completion, cancel, or panic."
    calls = [ref.component("ops_platform").operation("admit_plan")]
    effects = ["io", "blocking"]
    writes = [ref.component("ops_platform").state("job_state")]
    errors = {
        ResourceRefused = "Job cannot fit even alone on an empty machine under enforce policy; rejected at submit."
    }
    satisfies = [ref.requirement("swap_safe_memory_governance"), ref.requirement("unified_operation_bus")]
    preserves = [ref.invariant("job_terminal_states_irreversible")]
}

ael.Operation(ref.component("ops_platform"), "cancel_job") {
    title = "Cancel queued or running job"
    statement = "Marks a job cancelled under the state lock after verifying principal ownership, waking queued waiters and signalling JobCtl."
    reads = [ref.component("ops_platform").state("job_state")]
    writes = [ref.component("ops_platform").state("job_state")]
    errors = {
        NotOwned = "Non-admin principal cannot cancel another principal's job."
    }
    satisfies = [ref.requirement("unified_operation_bus")]
    preserves = [ref.invariant("job_terminal_states_irreversible")]
}

ael.Operation(ref.component("ops_platform"), "save_settings") {
    title = "Merge-save settings atomically"
    statement = "Re-reads settings.json, overlays only keys modified by this run, and writes atomically via temp file while refusing corrupt or foreign schemas."
    effects = ["io"]
    reads = [ref.component("ops_platform").state("settings_store")]
    writes = [ref.component("ops_platform").state("settings_store")]
    errors = {
        ForeignOrCorruptFile = "Refuses to overwrite a settings file that fails JSON parse or schema version check."
    }
    satisfies = [ref.requirement("headless_reproducibility")]
    preserves = [ref.invariant("headless_settings_isolation")]
}

ael.Operation(ref.component("ops_platform"), "run_workflow") {
    title = "Validate and execute DAG workflow"
    statement = "Validates acyclicity and recursion depth, then executes workflow nodes in parallel Kahn topological waves through the bus."
    calls = [ref.component("ops_platform").operation("open_and_run_call")]
    effects = ["io", "blocking"]
    errors = {
        CycleDetected = "Cyclic graph or missing port reference fails validation before any node executes."
    }
    satisfies = [ref.requirement("orchestration_and_cluster_mesh")]
    preserves = [ref.invariant("workflow_dag_acyclic")]
}

ael.Operation(ref.component("ops_platform"), "run_harness_playbook") {
    title = "Run autonomous research playbook"
    statement = "Executes templated playbook steps with budgets, pauses at approval gates when required, and indexes outputs as tachibana://artifact/<id>."
    calls = [ref.component("ops_platform").operation("open_and_run_call")]
    effects = ["io", "blocking"]
    writes = [ref.component("ops_platform").state("harness_runs")]
    satisfies = [ref.requirement("orchestration_and_cluster_mesh")]
}

ael.Operation(ref.component("ops_platform"), "control_harness_gate") {
    title = "Approve or reject harness gate"
    statement = "Transitions a paused playbook from awaiting_approval to running or rejected under operator privileges."
    reads = [ref.component("ops_platform").state("harness_runs")]
    writes = [ref.component("ops_platform").state("harness_runs")]
    satisfies = [ref.requirement("orchestration_and_cluster_mesh")]
}

ael.Operation(ref.component("ops_platform"), "dispatch_cluster") {
    title = "Dispatch operation to cluster peer"
    statement = "Checks local caller inner-op authorization, enforces hop limits and self-URL guards, selects target or auto least-loaded peer, and forwards via HTTPS Bearer auth."
    calls = [ref.component("ops_platform").operation("authorize_call")]
    effects = ["io", "blocking"]
    reads = [ref.component("ops_platform").state("cluster_mesh")]
    errors = {
        HopLimitOrSelfLoop = "Hop depth exceeded or target resolves to local self URL; rejected before network I/O."
        InnerOpForbidden = "Caller lacks local RBAC, scope, sandbox, or budget permission for the inner operation."
    }
    satisfies = [ref.requirement("orchestration_and_cluster_mesh")]
    preserves = [ref.invariant("cluster_no_privilege_escalation")]
}

# ---- Flows ----

ael.Flow("authorized_bus_call_flow") {
    title = "Authorized operation call lifecycle"
    statement = "Authorizes a caller, admits its memory plan, runs the registered operation, and streams principal-stamped lifecycle events."
    mode = "pipeline"
    trigger = ref.component("ops_platform").operation("open_and_run_call")
    steps = [
        ael.Step(ref.component("ops_platform").operation("authorize_call")) {
            action = "Checks live principal, fail-closed RBAC role, op scopes, budgets, and recursive path sandbox."
        }
        ael.Step(ref.component("ops_platform").operation("admit_plan")) {
            action = "Estimates and reserves model, session, and capture bytes under the active memory-guard policy."
        }
        ael.Step(ref.component("ops_platform").operation("publish_event")) {
            action = "Publishes principal-stamped started, progress, item, and finished events onto the ordered ring."
        }
    ]
    satisfies = [ref.requirement("unified_operation_bus"), ref.requirement("production_auth_and_isolation")]
    preserves = [ref.invariant("fail_closed_rbac"), ref.invariant("memory_governor_no_swap_admission")]
}

ael.Flow("gap_recovery_flow") {
    title = "Lagging subscriber gap reconciliation"
    statement = "Signals lagging bus subscribers with a synthetic gap event so they reconcile from authoritative state operations."
    mode = "recovery"
    trigger = "Subscriber cursor falls behind the 65,536-event bus ring head."
    recovers = [ref.component("ops_platform").state("event_ring")]
    steps = [
        "Bus subscription detects cursor < ring.first() and yields a synthetic bus/gap event with lost sequence range."
        "Client receives gap event and re-queries authoritative state ops (run_state, chat_state, job_status, resources)."
        "Client resumes tailing the event stream from the current sequence cursor."
    ]
    satisfies = [ref.requirement("unified_operation_bus")]
}

ael.Flow("cluster_remote_dispatch_flow") {
    title = "Multi-node cluster dispatch with local RBAC"
    statement = "Enforces local caller RBAC and hop guards before forwarding an operation to a selected or least-loaded remote peer."
    mode = "pipeline"
    trigger = ref.component("ops_platform").operation("dispatch_cluster")
    steps = [
        ael.Step(ref.component("ops_platform").operation("authorize_call")) {
            action = "Validates caller holds cluster_dispatch permission AND full RBAC, scope, sandbox, and budget for the inner op."
        }
        "HopGuard increments cluster hop count and rejects self-URLs or loops exceeding MAX_CLUSTER_HOPS."
        "ClusterManager resolves explicit peer name or least-loaded online peer for auto mode and posts /api/v1/call with peer Bearer token."
    ]
    satisfies = [ref.requirement("orchestration_and_cluster_mesh")]
    preserves = [ref.invariant("cluster_no_privilege_escalation")]
}

# ---- Bindings ----

impl.Bind(ref.component("ops_platform").config("mem_guard_policy")) {
    code = [impl.symbol("Policy", file="src/resources.rs", purpose="Defines enforce, warn, and off memory-guard policies.")]
}

impl.Bind(ref.component("ops_platform").state("event_ring")) {
    code = [impl.symbol("Bus", file="src/bus.rs", purpose="Owns the 65,536-event ring buffer, subscriptions, and tenant filtering.")]
}

impl.Bind(ref.component("ops_platform").state("job_state")) {
    code = [impl.symbol("JobManager", file="src/ops/jobs.rs", purpose="Manages FIFO memory-admitted jobs and atomic terminal state transitions.")]
}

impl.Bind(ref.component("ops_platform").state("memory_books")) {
    code = [impl.symbol("Governor", file="src/resources.rs", purpose="Tracks pending/resident byte reservations and unload credits.")]
}

impl.Bind(ref.component("ops_platform").state("settings_store")) {
    code = [impl.symbol("Settings", file="src/settings.rs", purpose="Holds layered defaults, profiles, session overrides, and atomic file save.")]
}

impl.Bind(ref.component("ops_platform").state("harness_runs")) {
    code = [impl.symbol("HarnessManager", file="src/harness.rs", purpose="Manages playbook runs, approval gates, and artifact records.")]
}

impl.Bind(ref.component("ops_platform").state("cluster_mesh")) {
    code = [impl.symbol("ClusterManager", file="src/cluster.rs", purpose="Manages peer registry, snapshots, dispatch, and broadcast.")]
}

impl.Bind(ref.component("ops_platform").operation("open_and_run_call")) {
    code = [
        impl.symbol("Ctx::open_call", file="src/bus.rs", purpose="Validates and opens a call on the request thread.")
        impl.symbol("Call::run", file="src/bus.rs", purpose="Executes the authorized call on a worker thread with CallFrame propagation.")
        impl.symbol("run_op", file="src/ops/mod.rs", purpose="Dispatches registered OpDef by name with uniform envelope.")
    ]
    verified_by = [
        impl.symbol("every_op_answers_the_same_through_every_door", purpose="Asserts CLI, direct bus, web, and MCP doors return identical results.")
        impl.symbol("a_call_in_flight_is_cancelled_through_every_door", purpose="Verifies call cancellation propagates across every door.")
    ]
}

impl.Bind(ref.component("ops_platform").operation("publish_event")) {
    code = [
        impl.symbol("Bus::publish", file="src/bus.rs", purpose="Appends delta event into bounded ring.")
        impl.symbol("event_visible_to", file="src/bus.rs", purpose="Filters tenant-scoped topics by owning principal.")
    ]
    verified_by = [impl.symbol("a_call_streams_the_same_events_through_every_door", purpose="Verifies identical ordered event sequences across doors.")]
}

impl.Bind(ref.component("ops_platform").operation("admit_plan")) {
    code = [
        impl.symbol("plan_for", file="src/ops/guard.rs", purpose="Constructs memory plan for an operation's models, sessions, adapters, and captures.")
        impl.symbol("admit", file="src/ops/guard.rs", purpose="Admits plan against Governor under active override scope.")
    ]
    verified_by = [
        impl.symbol("fits_is_ok_and_over_budget_follows_the_policy", purpose="Verifies Ok, Warn, and Refuse verdicts match enforce/warn/off policies.")
        impl.symbol("reservations_add_up_across_threads_and_release_on_drop", purpose="Verifies concurrent reservations sum accurately and release on drop.")
    ]
}

impl.Bind(ref.component("ops_platform").operation("submit_job")) {
    code = [impl.symbol("JobManager::submit", file="src/ops/jobs.rs", purpose="Submits job op to FIFO memory-governed runner.")]
    verified_by = [
        impl.symbol("a_job_pushes_its_state_progress_and_rows_through_every_door", purpose="Verifies job lifecycle events stream identically through every door.")
    ]
}

impl.Bind(ref.component("ops_platform").operation("cancel_job")) {
    code = [impl.symbol("JobManager::cancel", file="src/ops/jobs.rs", purpose="Cancels a job atomically under state lock.")]
    verified_by = [impl.symbol("shutdown_cancels_calls_and_jobs", purpose="Verifies shutdown cancels all active calls and jobs.")]
}

impl.Bind(ref.component("ops_platform").operation("save_settings")) {
    code = [impl.symbol("Settings::save", file="src/settings.rs", purpose="Re-reads file, merges local deltas, and writes atomically.")]
    verified_by = [
        impl.symbol("a_save_lays_only_what_changed_over_the_file_as_it_is", purpose="Verifies concurrent edits to unrelated keys are preserved on save.")
        impl.symbol("saving_is_atomic_goes_only_to_the_target_and_stores_only_what_differs", purpose="Verifies atomic write stores only non-default diffs.")
    ]
}

impl.Bind(ref.component("ops_platform").operation("run_workflow")) {
    code = [
        impl.symbol("validate_graph", file="src/workflow.rs", purpose="Validates DAG acyclicity and port bindings.")
        impl.symbol("WorkflowManager::run_graph", file="src/workflow.rs", purpose="Executes validated DAG in parallel Kahn waves.")
    ]
    verified_by = [
        impl.symbol("harness_approval_gate_and_workflow_dag_execution", purpose="Exercises DAG execution end-to-end.")
        impl.symbol("workflow_cancel_enforces_ownership_and_marks_cancelled", purpose="Checks principal ownership on workflow cancellation.")
    ]
}

impl.Bind(ref.component("ops_platform").operation("run_harness_playbook")) {
    code = [impl.symbol("HarnessManager::start_playbook", file="src/harness.rs", purpose="Starts autonomous playbook with budget and gate enforcement.")]
    verified_by = [impl.symbol("harness_approval_gate_and_workflow_dag_execution", purpose="Verifies playbook execution, gate pause, and artifact creation.")]
}

impl.Bind(ref.component("ops_platform").operation("control_harness_gate")) {
    code = [impl.symbol("HarnessManager::control", file="src/harness.rs", purpose="Handles operator approve/reject actions on pending gates.")]
    verified_by = [impl.symbol("harness_approval_gate_and_workflow_dag_execution", purpose="Verifies operator gate approval resumes playbook to completion.")]
}

impl.Bind(ref.component("ops_platform").operation("dispatch_cluster")) {
    code = [impl.symbol("ClusterManager::dispatch", file="src/cluster.rs", purpose="Dispatches local-authorized op to target or least-loaded remote peer.")]
    verified_by = [impl.symbol("cluster_mesh_two_nodes_dispatch_and_broadcast", purpose="Verifies two-node peer registration, dispatch, and fan-out broadcast.")]
}

impl.Bind(ref.invariant("event_ring_tenant_isolation")) {
    verified_by = [
        impl.symbol("red_team_security_hardening_all_seven_findings", purpose="Tests cross-tenant event stream isolation and call cancellation ownership between alice, bob, viewer, and admin.")
    ]
}

impl.Bind(ref.invariant("job_terminal_states_irreversible")) {
    verified_by = [
        impl.symbol("a_cancel_during_admission_never_shows_running_after_cancelled", purpose="Races cancellation against memory admission and verifies running never follows cancelled.")
        impl.symbol("cancel_racing_admission_keeps_every_history_in_order", purpose="Stress-tests state history ordering under concurrent cancel and admission.")
    ]
}

impl.Bind(ref.invariant("memory_governor_no_swap_admission")) {
    verified_by = [
        impl.symbol("fits_is_ok_and_over_budget_follows_the_policy", purpose="Verifies enforce refuses over-budget plans while warn permits with warning.")
        impl.symbol("every_scope_overrides_and_the_most_specific_wins", purpose="Verifies 8-level memory-guard scope precedence.")
        impl.symbol("a_refusal_is_the_same_through_every_door", purpose="Verifies refusal behavior across CLI, bus, web, and MCP.")
    ]
    unverified = [
        impl.Gap { reason = "Tests mock or measure single-process peak RSS; concurrent external OS memory pressure during admission is unverified." }
    ]
}

impl.Bind(ref.invariant("headless_settings_isolation")) {
    verified_by = [
        impl.symbol("a_hostile_settings_file_never_reaches_a_headless_run", purpose="Confirms a hostile user settings file has zero effect on default headless runs.")
        impl.symbol("a_corrupt_or_foreign_file_is_refused_whole_and_left_alone", purpose="Confirms corrupt or mismatched-schema settings files are never overwritten.")
    ]
}

impl.Bind(ref.invariant("workflow_dag_acyclic")) {
    verified_by = [
        impl.symbol("validates_builtins_and_rejects_cycles", purpose="Verifies built-in DAGs pass validation and cyclic graphs are rejected.")
        impl.symbol("every_registered_op_has_complete_workflow_descriptor", purpose="Verifies every op in OPS has valid workflow port metadata.")
    ]
}

impl.Bind(ref.invariant("cluster_no_privilege_escalation")) {
    verified_by = [
        impl.symbol("red_team_security_hardening_all_seven_findings", purpose="Configures peer node-beta with an Admin mesh token and proves lower-tier callers on node-alpha cannot escalate privileges through cluster dispatch.")
        impl.symbol("hop_guard_restores_previous_context_and_rejects_self_urls", purpose="Verifies HopGuard blocks self-URL loops and restores thread-local hop state.")
    ]
}
