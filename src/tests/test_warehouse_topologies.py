from pathlib import Path
import pytest

from src.core.models import CellType
from src.core.warehouse import (
    export_all_standard_maps,
    load_warehouse_from_yaml,
    validate_warehouse_graph,
)

EXPECTED_MAPS = [
    "standard_bidirectional",
    "narrow_aisle_passing_bays",
    "one_way_aisle",
    "asymmetric_bottleneck",
]


@pytest.mark.parametrize("map_name", EXPECTED_MAPS)
def test_standard_maps_load_and_are_strongly_connected(map_name: str):
    map_path = Path("assets/maps") / f"{map_name}.yaml"
    assert map_path.exists(), f"Harita bulunamadi: {map_path}"

    graph, stations = load_warehouse_from_yaml(map_path)
    summary = validate_warehouse_graph(graph, stations)

    assert summary["strongly_connected"] is True
    assert summary["racks"] >= 10
    assert summary["picking_stations"] >= 2
    assert summary["charging_stations"] >= 2


def test_racks_cannot_shortcut_to_adjacent_racks():
    graph, _ = load_warehouse_from_yaml("assets/maps/standard_bidirectional.yaml")
    for pos, cell_type in graph.cells.items():
        if cell_type != CellType.RACK:
            continue
        for nb in graph.get_neighbors(pos):
            assert graph.cells[nb] == CellType.AISLE


def test_narrow_aisle_has_passing_bays():
    graph, _ = load_warehouse_from_yaml("assets/maps/narrow_aisle_passing_bays.yaml")
    bays = [p for p, c in graph.cells.items() if c == CellType.PASSING_BAY]
    assert len(bays) >= 4


def test_one_way_aisle_enforces_direction():
    graph, _ = load_warehouse_from_yaml("assets/maps/one_way_aisle.yaml")
    # Ust ana arter (y=1) sadece doguya (+x) gitmeli, batiya (-x) gidememeli
    assert (3, 1) in graph.get_neighbors((2, 1))
    assert (1, 1) not in graph.get_neighbors((2, 1))
    # Sol dikey koridor (x=1) sadece kuzeye (-y) gitmeli, guneye (+y) gidememeli
    assert (1, 3) in graph.get_neighbors((1, 4))
    assert (1, 5) not in graph.get_neighbors((1, 4))


def test_export_creates_all_four_maps_in_tmp_dir(tmp_path: Path):
    paths = export_all_standard_maps(tmp_path)
    assert len(paths) == 4
    for p in paths:
        assert p.exists()