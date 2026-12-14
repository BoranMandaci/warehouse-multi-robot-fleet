# Role 3 — Scheduling changes

## Summary

- Added YAML-selectable directed greedy, batch Hungarian, and CBBA dispatch. The default scenario selects greedy dispatch.
- Added seeded job-shop annealing and a CP-SAT reference with order precedence, station and charger capacities, and battery bounds. Results distinguish an incumbent from a proven optimum.
- Added reservation-aware scoring and feedback through the Role 2 estimator interface, with directed travel, battery admission, and charger queue quotes from Role 4.
- Added live task reclamation for breakdowns and prolonged degradation. Carried orders are reclaimed for pickup at the original shelf, not transferred physically between robots.
- Added a paired CSV experiment runner for the scheduling benchmarks and documented its configuration in the README.

## Verification

- `python -m pytest -q src/tests` — 93 passed.
- The CLI smoke run produced paired annealing and CP-SAT rows; CP-SAT proved the optimum for the smoke instance.
- The D2 sweep produced 60 runs with the checkout's baseline path planner.

## Integration limits

The exact result applies to the discretized scheduling model, not collision-free MAPF or live CC-CV charging. Coupled feedback was verified at the provider boundary; this checkout does not contain the real Role 2 congestion estimator. D3 and D6 have not been run end to end, and the full D4 sweep was not run.
