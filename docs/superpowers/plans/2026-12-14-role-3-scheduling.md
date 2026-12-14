# Role 3 — Warehouse Fleet Scheduling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver task allocation, multi-order scheduling, an exact optimization reference, coupled-versus-decoupled allocation, and live fault handover for the warehouse fleet.

**Architecture:** Implement live strategies against `BaseTaskAllocator`; the engine remains the sole owner of committed robot, order, and station state. Put multi-order schedules and solver results in a separate benchmark API rather than attempting to return a robot's entire queue through the single-dispatch interface.

**Tech Stack:** Python 3.11+, SciPy `linear_sum_assignment`, OR-Tools CP-SAT, PyYAML, and pytest; keep versions pinned by `requirements.txt`.

**Spec:** [Role 3 requirements](#role-3-requirements) below captures the relevant requirements from the supplied `warehouse_robot_fleet_project_technical_manual.md`, §§2.3–2.4, 3.3, 4, and 6.

## Role 3 requirements

1. Greedy nearest assignment and short-window batch Hungarian assignment.
2. SSI or CBBA marginal-cost bidding using travel, queued work, and battery. Choose CBBA so D2 can compare the algorithm named in the experiment matrix; an SSI implementation must not be labeled CBBA.
3. Flexible job-shop scheduling with three operations: travel to shelf and pick up, travel loaded to the preparation station, and process at the capacity-constrained station. Choose seeded simulated annealing over ALNS to avoid maintaining several adaptive operator policies for the initial scheduler.
4. An exact OR-Tools reference with robot task transitions, optional charging visits, start times, residual energy, tardiness, assignment exactly once, flow/acyclicity, preparation/charger capacity, and SoC bounds. Minimize weighted makespan, total tardiness, and energy. Choose CP-SAT over a separate MILP backend; interval and cumulative constraints cover the key resources directly. The module name remains `milp_solver.py` as specified in the manual.
5. Decoupled static distance then MAPF versus coupled MAPF congestion and Role 4 energy/charger estimates, with live reassignment when routing feedback warrants it.
6. Reclaim unfinished work on breakdown and prolonged degradation; promote urgent reclaimed work over lower-priority unpicked work if extra capacity is needed. Emit structured allocation and fault handover events and support Role 5's D2, D3, D4, and D6 runs.

## Current checkout and decisions

- Baseline is `origin/main` at `13d205f`. `src/scheduling/` and `src/mapf/` each contain only `__init__.py`. `src/core/scenario.py:132–170` accepts injected strategies and otherwise creates mocks. No tracked CI configuration or headless experiment runner exists at this revision.
- `src/core/interfaces.py:40–51`: `allocate(state: SimulationState, orders: list[Order], cost_fn: Callable[[RobotState, Order, SimulationState], float] | None = None) -> tuple[Assignments, list[DecisionEvent]]`; `Assignments` maps order ID to robot ID. `SimulationEngine._stage_4_task_allocation` forwards the cost callback and accepts at most one assignment per robot. The engine plans paths at stage 5 and verifies after motion. `RobotState.planned_order_queue` exists but has no engine consumer. Do not send extra live assignments or mutate this field from allocators.
- `src/core/engine.py:509–592` has a breakdown-only built-in handover; an injected handler replaces it. The current carried-order convention is re-pickup at the original shelf, not physical cargo transfer. Preserve the observable contract and centralize resets of engine-private pickup/verification state.
- `src/energy_moo/charging_policies.py` exposes `WarehouseEnergyManager.can_accept_task` and `evaluate_energy` (in SoC percentage points); `charger_manager.py` exposes queue estimates. Current estimates use Manhattan legs. Coupled mode needs one directed, reservation-aware travel input from Role 2 and must not equate Role 4's Manhattan estimates with exact directed travel. Agree on travel/energy adapter contracts before shared-file integration. Independent cost and solver testing need not wait for Role 2.
- Selected approach: retain the strategy boundary and add only narrow engine hooks. Putting route search inside scheduling would duplicate Role 2 and its reservations; extending every allocator to own robot queues would change the live contract and conflate tentative schedules with physical execution.

## Global constraints

- Develop on `feat/scheduling-milp`; branch from current `main`. Keep `main` untouched; use a PR for integration and get Roles 1, 2, and 4 review for shared changes. Do not push, rewrite reviewed history, or merge without authorization.
- Every slice is independently testable and one atomic commit (source, configuration, relevant tests, and usage notes together). In OMP use `commit.draft(repo="warehouse-multi-robot-fleet")`, restrict with `d.only(...)`, then `d.commit(subject)`. Never change an existing verification asset merely to turn a red check green. Keep user changes out of the commit.
- All tunables live in versioned YAML. Use sorted stable IDs, explicit tie rules, and a seeded pseudorandom generator. Compare deterministic outcomes, not wall-clock latency. Keep physical invariants in the existing verifier; never disable it for a benchmark.
- Live allocators consume only arrived `PENDING` orders with valid targets and robot pairs that can actually be dispatched. Only healthy `IDLE` robots with no active order or charging target can receive a new dispatch; an existing degraded robot keeps working until the handover rule triggers. Infeasible pairs (including `+inf` from the cost function) are not assignments; reject NaN and negative costs. Emit exactly one `ALLOCATION` event per committed assignment, with tick, robot/order IDs, strategy, and score; no events for speculative assignments.
- CP-SAT is exact only for the declared, discretized model. Paths are represented by directed leg durations, not collision-free trajectories. A proven optimum or bound is comparable only for the same instance, objective, resources, and units; do not present a partial estimate or `FEASIBLE` incumbent as a proven optimum.

## Review Focus

| Risk | Owning verification |
|---|---|
| Directed topology makes a geometrically close pair unreachable, or a closure invalidates cached distances | Task 1: `test_directed_cost_respects_closure_between_ticks` |
| Rectangular/sparse Hungarian matrix forces an impossible match, or batching starves old work | Task 2: `test_hungarian_matches_maximum_feasible_cardinality`, `test_batch_retries_unmatched_at_next_window` |
| Outbid agent retains a dependent bundle suffix or non-converged auction commits duplicate work | Task 3: `test_cbba_releases_suffix_and_rebids`, `test_round_limit_never_dispatches_unconfirmed_winners` |
| Tight station/charger capacity, energy scaling, or a solver timeout produces infeasible schedules or misleading gaps | Tasks 4–5: replay/charging fixtures and `test_feasible_incumbent_does_not_claim_optimality` |
| Route preview or fault recovery leaks side effects, loses ownership, or preempts picked work on a healthy robot | Tasks 6–7: `test_feedback_only_commits_improving_dispatch`, `test_fault_release_clears_pickup_tracking_and_action` and `test_only_unpicked_lower_priority_work_can_be_displaced` |

## Baseline and task procedure

Current smoke evidence: two unchanged default YAML runs on Python 3.12.10 each reached tick 200 with one completed order and identical non-latency KPIs. A pip dry run resolved the pinned requirements for this interpreter; pytest, SciPy, and OR-Tools were not installed globally. No full baseline test run is claimed.

At execution, from the checkout, run `py -3.12 -m venv .venv`, then `.venv/Scripts/python.exe -m pip install -r requirements.txt`, then `.venv/Scripts/python.exe -m pytest -q src/tests`. Expect exit 0 before feature work; record any baseline failure separately and fix it in its own scoped change if authorized. Commands below use `python` from the activated venv. For each task: write the listed narrow assertions, observe the red failure, implement, rerun the command for exit 0, and commit the named slice. Review this plan's new APIs with their owners before shared interface changes; run LSP references for any change to an existing exported symbol when a Python language server is available.

### Task 1 — Greedy strategy and directed eligibility

**Files:** Create `src/scheduling/greedy_allocator.py`, `src/scheduling/assignment_costs.py`, `src/tests/test_scheduling_greedy.py`; modify `src/core/scenario.py:132–170` and `simulation/configs/default_sim.yaml`.

**Interfaces:** `GreedyAllocator(BaseTaskAllocator)`; `directed_distance(state: SimulationState, start: Position, goal: Position) -> float`; `build_allocator(config: Mapping[str, Any]) -> BaseTaskAllocator` in `src/scheduling/__init__.py` (modify there). Directed distance uses current traversable state, nonnegative edge weights, and `math.inf` for no route. Cache reusable distances only within one allocation snapshot, never across topology changes.

- [ ] Add tests: nearer Manhattan but unreachable robot loses to reachable robot on a directed map; close/reopen a cell between ticks; reject charging and busy robots; shuffled insertion order gives the same assignment/event. At equal cost, use robot ID; process orders by priority descending, then due tick, arrival tick, ID. Greedy rank is robot-to-rack distance; a reachable rack-to-target route is a feasibility requirement, not a second rank term.
- [ ] Set `scheduling.allocator: greedy` in `default_sim.yaml`. Explicit allocator injection in `build_simulation_from_yaml` wins; configs without `scheduling` keep the existing core-only behavior. Unknown configured names fail with a clear config error. Change neither the default planner nor energy strategy in this slice.
- [ ] Verify `python -m pytest -q src/tests/test_scheduling_greedy.py src/tests/test_round5_role1_complete.py::test_build_simulation_from_yaml_is_deterministic_and_completes_orders`; expect no collisions or invariant errors and positive, reproducible completions. Commit `feat(scheduling): add directed greedy dispatch`.

### Task 2 — Hungarian batch windows

**Files:** Create `src/scheduling/hungarian_allocator.py`, `src/tests/test_scheduling_hungarian.py`; extend `src/scheduling/__init__.py` and `simulation/configs/default_sim.yaml`.

**Interfaces:** `HungarianAllocator(batch_window_ticks: int)` with the same `allocate` contract, reusing Task 1 eligibility and finite-cost rules. Proposed default `scheduling.batch_window_ticks: 4`.

- [ ] Test a two-robot/two-order cost table `[[1, 2], [2, 100]]` with total 4 rather than 101; a rectangular sparse case with no complete matching; no dispatch before the window boundary; next boundary retries an unmatched order; no duplicate when called twice with already-committed state.
- [ ] On ticks divisible by the positive batch window use all pending orders, including backlog. Call SciPy on a matrix with explicit unmatched choices: maximize feasible cardinality first, then minimize total finite cost. Sort rows and columns by stable IDs and ensure forbidden pairs cannot appear in the output even if a row has no feasible real partner. Do not track already-committed orders inside the strategy.
- [ ] Verify `python -m pytest -q src/tests/test_scheduling_hungarian.py`; expect the optimum, partial matching and window regressions to pass. Commit `feat(scheduling): add batch Hungarian dispatch`.

### Task 3 — CBBA consensus

**Files:** Create `src/scheduling/auction_cbba.py`, `src/tests/test_scheduling_cbba.py`; extend the allocator factory and YAML.

**Interfaces:** `CbbaAllocator(bundle_size: int, max_rounds: int, queue_weight: float, battery_weight: float)`; stable simulated peer rounds inside `allocate`, no networking. Keys under `scheduling.cbba`: `bundle_size: 3`, `max_rounds: 32`, `queue_weight: 1.0`, `battery_weight: 1.0` as initial configurable values.

- [ ] Test a three-agent contention case with a bundle loss, suffix release and useful rebid; test finite round exhaustion, shuffled inputs, and a longer queue/lower battery changing a winner. Verify a one-order-per-robot dispatch even when bundles are longer.
- [ ] Each eligible robot uses marginal insertion into its tentative ordered bundle, incorporating travel delta, projected queue time and SoC penalty, with feasibility from Task 1 and any supplied energy-aware cost. Exchange per-order winning assignments/bids across simulated peers; resolve equal bids by robot ID. Invalidate bundle suffixes on loss and re-bid in the next round. On reaching the round cap only emit globally agreed, dependency-valid head bids; leave the rest pending. Do not advertise bounded optimality for these cost models.
- [ ] Verify `python -m pytest -q src/tests/test_scheduling_cbba.py`; expect consistent winners and no unconfirmed or duplicate dispatch. Commit `feat(scheduling): add CBBA consensus allocation`.

### Task 4 — Shared scheduling instance and simulated annealing

**Files:** Create `src/scheduling/schedule_model.py`, `src/scheduling/jss_metaheuristic.py`, `src/tests/test_scheduling_jss.py`; extend scheduling YAML with `jss` controls and the common objective.

**Interfaces:** `build_instance(state: SimulationState, orders: list[Order], config: ScheduleConfig) -> SchedulingInstance`; `evaluate_schedule(instance: SchedulingInstance, schedule: Schedule) -> ScheduleMetrics`; `solve_jss(instance: SchedulingInstance, *, seed: int, iterations: int, initial_temperature: float, cooling: float) -> SolveResult`. `Schedule` maps each robot to its ordered timed visits (order ID or charger ID, start/end tick and residual energy); order visits include pickup, loaded-travel arrival and service start. `ScheduleMetrics` carries makespan, total tardiness, consumed energy, weighted objective. `SolveResult` carries status, schedule/metrics when available, optional lower bound, and runtime. A heuristic with no incumbent reports `UNKNOWN`, never proven `INFEASIBLE`.

- [ ] Snapshot robot starts/SoC, order release/due ticks, handling durations, station capacities, and directed reachable legs. The benchmark starts from idle robots and unreserved stations; reject incompatible live snapshots. Read `schedule.horizon_ticks: 1000`, `energy_units_per_soc: 100`, `min_soc: 5.0`, `max_soc: 100.0`, and the integer `objective` weights `makespan: 100`, `tardiness: 100`, `energy: 1`. Reuse Role 4's travel and handling drain with directed distances; round drain up and charge gain down. Use `engine.charge_rate_per_tick` as a constant charge rate for this reference, not live CC-CV. Count travel and handling drain, not background idle drain; permit at most one charge detour between order visits, including before the first. Document these limits in the results. Use `jss.iterations: 1000`, `initial_temperature: 10.0`, `cooling: 0.995`, and the scenario/benchmark seed.
- [ ] Test an order released at tick 3 never starts before tick 3, a capacity-1 station serializes two operations, capacity 2 permits overlap, and a charger-required instance either includes a feasible charge or has no reported incumbent. Check simulated annealing keeps the initial feasible incumbent or improves it and returns the same schedule/objective twice for the same seed.
- [ ] Build an initial schedule by feasible insertion, then use seeded task moves and swaps. Schedule visits through a single evaluator with station/charger calendars; retain best feasible candidate. Explicitly validate sample routes: no duplicates, reachability/precedence, available slot, energy at departure/arrival, and objective components; use the same evaluator to validate solver output in Task 5.
- [ ] Verify `python -m pytest -q src/tests/test_scheduling_jss.py`; expect deterministic feasible schedules with exact replayed metric components. Commit `feat(scheduling): add energy-aware job-shop annealing`.

### Task 5 — Exact CP-SAT reference

**Files:** Create `src/scheduling/milp_solver.py`, `src/tests/test_scheduling_exact.py`; add `scheduling.exact` settings to YAML. No new dependency.

**Interfaces:** `solve_exact(instance: SchedulingInstance, *, time_limit_seconds: float, seed: int) -> SolveResult`; `optimality_gap_pct(heuristic_objective: int, proven_optimum: int) -> float | None`. Set `exact.time_limit_seconds: 30.0`, use one worker and a fixed seed. Separately label incumbent-vs-bound gaps as bound gaps.

- [ ] Test exact objective against exhaustive enumeration for a tiny released-order fixture; test zero and positive optimum gap, infeasible disconnected order, a forced charger visit with contested slots, and deterministic result-status mapping for `FEASIBLE`/`UNKNOWN` (do not use a flaky wall-time race). Verify every claimed feasible schedule with Task 4's evaluator.
- [ ] Build per-robot source/sink flow and `x[r,i,j]` transition literals with no subtours (rank/MTZ or equivalent circuit constraints); use optional `z` charge visits with detour travel, occupancy intervals, and bounded recharge. Reify service and SoC propagation on selected arcs. Each order occurs once; add release/precedence, horizon, capacity via `AddCumulative` for preparation and charging, lower/upper SoC at each leg boundary, makespan, and tardiness. Use the shared integer objective and explicit solver statuses. `OPTIMAL` enables reference gap; `FEASIBLE` carries incumbent/bound but not optimum; no incumbent on `UNKNOWN` or `INFEASIBLE`. Zero optimum gives gap 0 only when the heuristic is also zero; otherwise return unavailable.
- [ ] Verify `python -m pytest -q src/tests/test_scheduling_exact.py`; expect equality with exhaustive search, no false optimality claim, and valid charge/resource schedules. Commit `feat(scheduling): add exact CP-SAT benchmark solver`.

### Task 6 — Coupled scoring and routing feedback

**Files:** Create `src/scheduling/architecture_modes.py`, `src/tests/test_scheduling_architecture.py`; extend `src/core/scenario.py:132–170` and the scheduling YAML. Real MAPF adapter lives in the Role 2 module owning the congestion planner; coordinate that change with Role 2 and Role 4.

**Interfaces:** `CoupledAllocator(BaseTaskAllocator)` wraps a strategy and consumes a read-only `CongestionEstimator.estimate_ticks(state, robot, order, tentative: Mapping[str, str]) -> float`, where `tentative` is order ID → robot ID. The estimator has access to the current planning reservations and scores a candidate with its own old assignment removed from contention. `EnergyQuote` contains `task_soc`, `charger_wait_ticks`, and `can_accept`; Role 4 owns the quote derived from its battery and charger models using travel durations consistent with the estimator. Missing real providers for a requested coupled run are explicit config errors, not Manhattan or zero-price fallbacks. Proposed YAML values: `mode: decoupled`, `coupled.congestion_threshold_ticks: 4`, `min_improvement: 1.0`, `energy_weight: 1.0`, `queue_weight: 1.0`.

- [ ] Test that decoupled mode ranks by static distance, identical conditions with coupled quotes choose the uncongested feasible robot, and reservation feedback changes the winner before dispatch. Confirm unchanged ownership and reservation state during preview, no reassignment if the proposal fails minimum improvement/drops cardinality, no duplicate events, and no extra pass while below threshold.
- [ ] Use a side-effect-free routing preview for tentative allocation in the current tick, at the allocation-to-MAPF boundary. Score travel ticks + weighted SoC cost + weighted predicted charger wait, with hard feasibility from Role 4. After the first proposal, feed the tentative goals to Role 2, then re-score at most once if congestion exceeds threshold. Compare complete proposals under the same quote/calculation rules, preserving cardinality; only emit events for the winner. Stage 5 runs actual `plan_paths` once against the committed goals. Keep Role 2 path state/reservations untouched by the preview and don't conflate a rolling-window path length with complete ETA.
- [ ] Verify `python -m pytest -q src/tests/test_scheduling_architecture.py`; expect evidence that preview triggers the alternative exactly when appropriate. Include a test using the real Role 2 and Role 4 adapters on a dense directed map before claiming D3 integration; fail clearly if those providers are missing. Commit `feat(scheduling): couple dispatch to routing and energy quotes`.

### Task 7 — Live handover and urgent redistribution

**Files:** Create `src/scheduling/contingency_handler.py`, `src/tests/test_scheduling_contingency.py`; modify `src/core/engine.py:509–592`, shared factory and YAML. Keep existing custom-contingency injection usable and avoid changing `Order` or `RobotState` unless Role 1 requires it.

**Interfaces:** `ContingencyHandler(degraded_after_ticks: int).propose(state: SimulationState) -> list[HandoverRequest]`, request containing `source_robot_id`, `order_id`, and `reason`. Engine owns application, including selection of an eligible healthy idle replacement or a feasible, lower-priority `ASSIGNED` incumbent that has not begun pickup. Track continuous degradation by simulation tick and reset on recovery. Proposed `scheduling.handover.degraded_after_ticks: 3`; respect `engine.enable_fault_preemption`.

- [ ] Test manual and scheduled `BREAKDOWN` before and after pickup, two-tick degradation that recovers, three-tick degradation that reassigns once, no substitute available, two urgent reclaims competing for the same robot, and no displacement of equal-priority or carrying healthy robots. Assert the degraded source does not reacquire the reclaimed order during the same degraded episode. Re-drive broken carrying orders through the original shelf and verify eventual completion at the required station.
- [ ] Reuse one engine-owned release path for breakdown and Role 3 reclaim: clear current ownership, payload, pickup/action tracking, stale paths and reservations as appropriate; reset picked-up verification for re-pickup and increment the reclaim count exactly once. Keep a broken robot physically blocked. Release the source even when no replacement is ready, then keep its work pending. For an urgent reclaim, choose eligible healthy idle before a lower-priority unpicked substitute; validate both ends before swapping, defer the displaced order, and commit registry changes together before logging. Handover bypasses Hungarian's batch delay; ordinary arrivals keep the configured cadence. Emit `FAULT_HANDOVER` with reason, original/replacement IDs (if assigned), and displaced order ID if any. Use the existing static/no-handover setting for the D6 control.
- [ ] Verify `python -m pytest -q src/tests/test_scheduling_contingency.py src/tests/test_round3_hardening.py src/tests/test_round5_role1_complete.py`; expect no phantom pickup, count inflation, stale target, or duplicate ownership, and unchanged existing engine contracts. Commit `feat(scheduling): redistribute work during live faults`.

### Task 8 — Experiment handoff and merge gate

**Files:** Create `scripts/run_scheduling_experiments.py`, `simulation/configs/role3_experiments.yaml`, `src/tests/test_scheduling_experiments.py`; update `README.md` sections 03, 07, and 08 with actual Role 3 settings and commands. Publish the parameter schema and metrics to Role 5; do not implement their dashboard/SQLite runner here.

**Interfaces:** CLI `python -m scripts.run_scheduling_experiments --config simulation/configs/role3_experiments.yaml --suite {smoke,D2,D3,D4,D6} --output <csv>`; rows include seed, scenario hash, allocator/solver, architecture, objective and units, status, bound and scoped gaps, completion/tardiness, allocation/path latency, and fault metadata when applicable. Use paths relative to repo/explicit output; don't overwrite team result assets. D2 compares Hungarian/CBBA at 5/10/20/35/50/75 robots; D3 compares static/coupled and the small exact reference on 4–6 and 15–20 robot cases; D4 sweeps 3–8 robots and 8–25 orders; D6 uses identical 10–25% fault schedules with handover off/on, measuring recovery/tardiness. Use at least five paired seeds for published results.

- [ ] Add smoke tests for CSV schema, paired seeds/config and no false optimum/gap on timeout. For D6 use the manual's return to 90% of pre-fault steady-state throughput; report censored/non-recovered runs and unavailable metrics (e.g. zero baseline) explicitly. Keep CPU latency and timeout measurements separate from deterministic KPI assertions. Compare CBS or other MAPF methods in Role 5's end-to-end runs; do not compute a JSS objective gap against a different MAPF objective.
- [ ] Verify `python -m pytest -q src/tests/test_scheduling_experiments.py` and `python -m scripts.run_scheduling_experiments --config simulation/configs/role3_experiments.yaml --suite smoke --output results/role3_smoke.csv`; expect exit 0, paired methods and a proven tiny optimum with valid metrics. Before the PR run `python -m pytest -q src/tests` once, then run the same CLI for each of `D2`, `D3`, `D4`, and `D6` with a distinct output path and actual providers; require the engine verifier to stay enabled and record any timeout or unsupported input truthfully. Full D3/D6 claims depend on the real Role 2 integration and Role 5's runner/reporting. Commit `feat(scheduling): expose reproducible experiment inputs and metrics`.
- [ ] After merge, add the manual's four-column `README.md` progress-log entry in its own documentation commit/PR. The first PR's CV is a team-member-supplied asset, not part of the scheduling implementation or something to fabricate.
