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
