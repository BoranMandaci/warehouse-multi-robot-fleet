"""Rol 5 ortak strateji fabrikasi ve butunlesik simulasyon testleri."""
from __future__ import annotations

import pytest

from simulation.factory import (
    DEFAULT_CONFIG_PATH,
    build_integrated_simulation,
    create_strategies,
    list_available_options,
    load_yaml_config,
)


def test_factory_builds_all_roles_and_runs_deterministically() -> None:
    overrides = {
        "scenario": {"num_robots": 4, "seed": 17, "horizon_ticks": 30},
        "mapf": {"planner": "prioritized_st_astar", "enable_deadlock_recovery": True},
        "scheduling": {"allocator": "hungarian", "mode": "decoupled"},
        "energy": {"charging_policy": "proactive"},
    }
    eng1, cfg1, _ = build_integrated_simulation(DEFAULT_CONFIG_PATH, overrides=overrides)
    eng2, cfg2, _ = build_integrated_simulation(DEFAULT_CONFIG_PATH, overrides=overrides)

    eng1.run(cfg1.horizon_ticks)
    eng2.run(cfg2.horizon_ticks)

    k1 = eng1.build_kpi_summary()
    k2 = eng2.build_kpi_summary()
    k1.pop("latency_ms", None)
    k2.pop("latency_ms", None)
    assert k1 == k2


@pytest.mark.parametrize("planner", ["independent_astar", "congestion_astar", "pibt", "rhcr"])
def test_factory_supports_coupled_and_multiple_planners(planner: str) -> None:
    overrides = {
        "scenario": {"num_robots": 3, "seed": 7, "horizon_ticks": 15},
        "mapf": {"planner": planner, "enable_deadlock_recovery": True},
        "scheduling": {"allocator": "greedy", "mode": "coupled"},
        "energy": {"charging_policy": "opportunistic"},
    }
    engine, cfg, _ = build_integrated_simulation(DEFAULT_CONFIG_PATH, overrides=overrides)
    engine.run(cfg.horizon_ticks)
    assert engine.state.tick == 15


def test_create_strategies_compatible_with_role3_provider_contract() -> None:
    cfg = load_yaml_config(DEFAULT_CONFIG_PATH)
    strategies = create_strategies(cfg)
    assert "path_planner" in strategies
    assert "energy_manager" in strategies
    opts = list_available_options()
    assert len(opts["maps"]) >= 4
    assert "ecbs" in opts["planners"]
    assert "cbba" in opts["allocators"]


def test_scenario_seed_override_syncs_order_generator_seed() -> None:
    eng1, _, _ = build_integrated_simulation(
        DEFAULT_CONFIG_PATH, overrides={"scenario": {"seed": 11}}
    )
    eng2, _, _ = build_integrated_simulation(
        DEFAULT_CONFIG_PATH, overrides={"scenario": {"seed": 99}}
    )
    assert eng1.order_generator.config.seed == 11
    assert eng2.order_generator.config.seed == 99


def test_coupled_mode_wraps_non_congestion_planner_with_estimate_assignment() -> None:
    from simulation.factory import _CoupledEstimatorWrapper

    eng, _, _ = build_integrated_simulation(
        DEFAULT_CONFIG_PATH,
        overrides={
            "scenario": {"num_robots": 3, "seed": 7, "horizon_ticks": 10},
            "mapf": {"planner": "prioritized_st_astar", "enable_deadlock_recovery": False},
            "scheduling": {"allocator": "hungarian", "mode": "coupled"},
        },
    )
    assert isinstance(eng.path_planner, _CoupledEstimatorWrapper)
    assert callable(getattr(eng.path_planner, "estimate_assignment", None))
    assert eng.allocation_cost_fn is None  # coupled mode uses quote_assignment directly


def test_decoupled_mode_wires_energy_admission_cost_fn() -> None:
    eng, _, _ = build_integrated_simulation(
        DEFAULT_CONFIG_PATH,
        overrides={
            "scenario": {"num_robots": 3, "seed": 7, "horizon_ticks": 10, "initial_battery_soc": 5.0},
            "scheduling": {"allocator": "hungarian", "mode": "decoupled"},
            "energy": {"charging_policy": "proactive"},
        },
    )
    assert eng.allocation_cost_fn is not None

