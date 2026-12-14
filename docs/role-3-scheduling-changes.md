# Role 3 — Scheduling changes

## Summary

- Added YAML-selectable directed greedy, batch Hungarian, and CBBA dispatch. The default scenario selects greedy dispatch.
- Added seeded job-shop annealing and a CP-SAT reference with order precedence, station and charger capacities, and battery bounds. Results distinguish an incumbent from a proven optimum.
- Added reservation-aware scoring and feedback through the Role 2 estimator interface, with directed travel, battery admission, and charger queue quotes from Role 4.
- Added live task reclamation for breakdowns and prolonged degradation. Carried orders are reclaimed for pickup at the original shelf, not transferred physically between robots.
- Added a paired CSV experiment runner for the scheduling benchmarks and documented its configuration in the README.

## Integration closeout

The benchmark runner now instantiates the merged Role 2 planner and Role 4 energy manager directly. It no longer needs an external provider module. Run from the repository root, using a fresh output path for each suite:

```sh
python -m scripts.run_scheduling_experiments --config simulation/configs/role3_experiments.yaml --suite D3 --output results/d3-rerun.csv
```

Substitute `D2`, `D4`, or `D6` for the other matrices. Live rows come from the simulation with its verifier enabled; offline rows come from replay-validated job-shop schedules. Comparisons in each suite share the order workload, robot starts, and seed. D6 also shares the fault tick and exact robot IDs between its control and treatment.

The congestion estimator reports a routing score and elapsed ticks separately. Density and reverse-flow penalties influence assignment ranking but are not treated as physical idle time by the battery quote.

## Results

- **D2:** [60 live runs](../results/role3/d2.csv) on PIBT, comparing 30 Hungarian/CBBA pairs across six fleet sizes. Counts are orders completed within the fixed horizon, not all orders scheduled.
- **D3:** [80 rows](../results/role3/d3.csv) for 20 workloads on the narrow-aisle map: two live modes with Congestion-Aware Space-Time A*, plus two offline methods. Coupled and decoupled averaged 6.4 completions per run; 15 of 20 pairs tied. CP-SAT returned `UNKNOWN` on all 20 references at the four-second budget, so D3 has no proven gaps.
- **D4:** [90 offline rows](../results/role3/d4.csv) for 45 workloads, covering 3–8 robots and 8–25 orders. Annealing found a feasible schedule in every case. With the four-second limit, CP-SAT reported 13 feasible incumbents and 32 `UNKNOWN` results, with no proven optima. For example, the 3-robot, 8-order case at seed 11 has a certified lower bound of 5,115 and a replay-validated feasible upper bound of 13,265 in the shared objective units.
- **D6:** [20 live runs](../results/role3/d6.csv) on PIBT with deterministic sidestep recovery in both arms. Handover produced 35 order reclaims versus zero in the control. Two pairs recovered in both arms; the other eight had zero pre-fault throughput in the measurement window, so recovery time was unavailable. All non-timing fields matched on a second full run.

Verification: the merged suite passed 194 tests after the routing-unit fix, and the small smoke case proved the offline optimum (objective 4,538). The standalone D6 replay additionally verified the final sidestep-only configuration.

## Interpretation limits

CP-SAT is an exact reference for the discretized job-shop model, not collision-free MAPF or live CC-CV charging. The CSV only reports an optimality gap against a proven optimum for the same offline objective. Runs that do not prove optimality under the configured time limit are retained, not discarded. The suites ran concurrently on one workstation; the runtime and p95 columns are diagnostic and should not be used for controlled latency claims without an isolated rerun. The project-wide dashboard, MAPF algorithm ranking, and academic statistical analysis remain with the shared experiment/reporting work.
