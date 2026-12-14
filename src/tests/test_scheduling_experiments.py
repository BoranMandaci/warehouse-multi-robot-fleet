def test_smoke_publishes_paired_methods_and_proven_gap(tmp_path):
    from csv import DictReader
    from scripts.run_scheduling_experiments import main

    output = tmp_path / 'scheduling.csv'
    main(['--config', 'simulation/configs/role3_experiments.yaml', '--suite', 'smoke', '--output', str(output)])
    with output.open(newline='', encoding='utf-8') as stream:
        rows = list(DictReader(stream))
    assert {row['method'] for row in rows} == {'annealing', 'cp-sat'}
    assert len({(row['seed'], row['scenario_hash']) for row in rows}) == 1
    exact = next(row for row in rows if row['method'] == 'cp-sat')
    assert exact['status'] == 'OPTIMAL'
    for row in rows:
        assert float(row['optimality_gap_pct']) >= 0


def test_d3_runs_both_live_modes_with_the_merged_planner(tmp_path):
    from pathlib import Path

    import yaml

    from scripts.run_scheduling_experiments import run

    config = yaml.safe_load(Path('simulation/configs/role3_experiments.yaml').read_text(encoding='utf-8'))
    config['D3'].update(robots=[2], orders=[2], seeds=[11], map_path='assets/maps/mini_warehouse.yaml')
    path = tmp_path / 'experiment.yaml'
    path.write_text(yaml.safe_dump(config), encoding='utf-8')

    rows = list(run(path, 'D3'))
    live = [row for row in rows if row['architecture'] in ('decoupled', 'coupled')]
    assert {row['architecture'] for row in live} == {'decoupled', 'coupled'}
    assert all(row['planner'] == 'congestion_astar' and row['completed_orders'] == 2 for row in live)
    assert all(row.get('optimality_gap_pct') is None for row in live)
    assert len({row['scenario_hash'] for row in rows}) == 1
