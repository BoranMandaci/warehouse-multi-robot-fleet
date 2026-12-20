from __future__ import annotations

from pathlib import Path
from typing import Any
import networkx as nx
import yaml

from src.core.models import CellType, Position, StationState, WarehouseGraph

SYMBOL_TO_CELL: dict[str, CellType] = {
    ".": CellType.AISLE,
    "R": CellType.RACK,
    "B": CellType.PASSING_BAY,
    "P": CellType.PICKING_STATION,
    "C": CellType.CHARGING_STATION,
    "#": CellType.OBSTACLE,
}

DIRECTION_DELTAS: dict[str, tuple[int, int]] = {
    "north": (0, -1),
    "south": (0, 1),
    "east": (1, 0),
    "west": (-1, 0),
}

VALID_ROW_DIRECTIONS = {"east", "west"}
VALID_COL_DIRECTIONS = {"north", "south"}


def _parse_one_way_rules(
    raw_rules: Any,
    valid_dirs: set[str],
    field_name: str,
) -> dict[int, str]:
    parsed: dict[int, str] = {}
    for k, v in (raw_rules or {}).items():
        direction = str(v).lower()
        if direction not in valid_dirs:
            raise ValueError(
                f"{field_name} icinde gecersiz yon '{v}' (satir/sutun {k}). "
                f"Gecerli degerler: {sorted(valid_dirs)}"
            )
        parsed[int(k)] = direction
    return parsed


def _parse_cells_and_stations(
    layout: list[str],
    default_cap: int,
    station_caps: dict[str, Any],
) -> tuple[dict[Position, CellType], dict[Position, int], dict[str, StationState]]:
    height = len(layout)
    width = len(layout[0]) if height > 0 else 0
    cells: dict[Position, CellType] = {}
    cell_capacities: dict[Position, int] = {}
    stations: dict[str, StationState] = {}
    picking_idx = 1
    charging_idx = 1

    picking_cap = int(station_caps.get("picking", 1))
    charging_cap = int(station_caps.get("charging", 1))
    if picking_cap < 1 or charging_cap < 1:
        raise ValueError(
            f"station_capacities degerleri en az 1 olmalidir: picking={picking_cap}, charging={charging_cap}"
        )

    for y, row in enumerate(layout):
        if len(row) != width:
            raise ValueError(f"Satir {y} genisligi tutarsiz: beklenen {width}, gelen {len(row)}")
        for x, ch in enumerate(row):
            if ch not in SYMBOL_TO_CELL:
                raise ValueError(f"Bilinmeyen harita sembolu '{ch}' konum ({x}, {y})")
            pos = (x, y)
            cell_type = SYMBOL_TO_CELL[ch]
            cells[pos] = cell_type
            cell_capacities[pos] = default_cap

            if cell_type == CellType.PICKING_STATION:
                sid = f"P{picking_idx}"
                picking_idx += 1
                stations[sid] = StationState(
                    station_id=sid,
                    station_type=CellType.PICKING_STATION,
                    position=pos,
                    capacity=picking_cap,
                )
            elif cell_type == CellType.CHARGING_STATION:
                sid = f"C{charging_idx}"
                charging_idx += 1
                stations[sid] = StationState(
                    station_id=sid,
                    station_type=CellType.CHARGING_STATION,
                    position=pos,
                    capacity=charging_cap,
                )

    return cells, cell_capacities, stations


def _build_adjacency(
    cells: dict[Position, CellType],
    one_way_rows: dict[int, str],
    one_way_cols: dict[int, str],
    allow_rack_traversal: bool,
    rack_horizontal_access_only: bool,
) -> dict[Position, dict[Position, float]]:
    adjacency: dict[Position, dict[Position, float]] = {}
    for (x, y), cell_type in cells.items():
        if cell_type == CellType.OBSTACLE:
            continue

        neighbors: dict[Position, float] = {}
        for dir_name, (dx, dy) in DIRECTION_DELTAS.items():
            if y in one_way_rows and dir_name in VALID_ROW_DIRECTIONS and dir_name != one_way_rows[y]:
                continue
            if x in one_way_cols and dir_name in VALID_COL_DIRECTIONS and dir_name != one_way_cols[x]:
                continue

            nxt = (x + dx, y + dy)
            if nxt not in cells or cells[nxt] == CellType.OBSTACLE:
                continue

            if not allow_rack_traversal:
                if cell_type == CellType.RACK and cells[nxt] != CellType.AISLE:
                    continue
                if cells[nxt] == CellType.RACK and cell_type != CellType.AISLE:
                    continue

            if rack_horizontal_access_only:
                if (cell_type == CellType.RACK or cells[nxt] == CellType.RACK) and dy != 0:
                    continue

            neighbors[nxt] = 1.0

        adjacency[(x, y)] = neighbors
    return adjacency


def load_warehouse_from_dict(
    data: dict[str, Any],
) -> tuple[WarehouseGraph, dict[str, StationState]]:
    """Sozluk (parsed YAML) yapisindan WarehouseGraph ve StationState uretir."""
    if not isinstance(data, dict) or not data.get("layout"):
        raise ValueError("Gecersiz harita verisi: bos olmayan 'layout' alani zorunludur.")

    layout: list[str] = data["layout"]
    height = len(layout)
    width = len(layout[0]) if height > 0 else 0
    default_cap = int(data.get("default_cell_capacity", 1))
    if default_cap < 1:
        raise ValueError(f"default_cell_capacity en az 1 olmalidir, gelen: {default_cap}")

    station_caps = data.get("station_capacities") or {}
    allow_rack_traversal = bool(data.get("allow_rack_traversal", False))
    rack_horizontal_access_only = bool(data.get("rack_horizontal_access_only", False))
    one_way_rows = _parse_one_way_rules(
        data.get("one_way_rows"), VALID_ROW_DIRECTIONS, "one_way_rows"
    )
    one_way_cols = _parse_one_way_rules(
        data.get("one_way_cols"), VALID_COL_DIRECTIONS, "one_way_cols"
    )

    cells, cell_capacities, stations = _parse_cells_and_stations(
        layout, default_cap, station_caps
    )
    adjacency = _build_adjacency(
        cells,
        one_way_rows,
        one_way_cols,
        allow_rack_traversal,
        rack_horizontal_access_only,
    )

    graph = WarehouseGraph(
        name=str(data.get("name", "unnamed_warehouse")),
        width=width,
        height=height,
        cells=cells,
        adjacency=adjacency,
        cell_capacities=cell_capacities,
    )
    return graph, stations


def load_warehouse_from_yaml(
    file_path: str | Path,
) -> tuple[WarehouseGraph, dict[str, StationState]]:
    path = Path(file_path)
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Bos veya gecersiz harita YAML dosyasi: {path}")
    if "name" not in data:
        data["name"] = path.stem
    return load_warehouse_from_dict(data)


def save_warehouse_spec_to_yaml(spec: dict[str, Any], file_path: str | Path) -> Path:
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(spec, f, sort_keys=False, allow_unicode=True)
    return path


def validate_warehouse_graph(
    graph: WarehouseGraph,
    stations: dict[str, StationState],
) -> dict[str, Any]:
    dg = nx.DiGraph()
    for u, neighbors in graph.adjacency.items():
        dg.add_node(u)
        for v, cost in neighbors.items():
            dg.add_edge(u, v, weight=cost)

    if dg.number_of_nodes() == 0:
        raise ValueError(f"{graph.name}: Yuruyebilir dugum bulunamadi.")

    if not nx.is_strongly_connected(dg):
        scc_count = nx.number_strongly_connected_components(dg)
        raise ValueError(
            f"{graph.name}: Graf guclu baglantili degil ({scc_count} ayri bilesen var)."
        )

    rack_count = sum(1 for c in graph.cells.values() if c == CellType.RACK)
    picking_count = sum(
        1 for s in stations.values() if s.station_type == CellType.PICKING_STATION
    )
    charging_count = sum(
        1 for s in stations.values() if s.station_type == CellType.CHARGING_STATION
    )

    if rack_count == 0 or picking_count == 0 or charging_count == 0:
        raise ValueError(
            f"{graph.name}: En az 1 raf ({rack_count}), 1 hazirlama ({picking_count}) "
            f"ve 1 sarj ({charging_count}) istasyonu olmali."
        )

    return {
        "name": graph.name,
        "nodes": dg.number_of_nodes(),
        "edges": dg.number_of_edges(),
        "racks": rack_count,
        "picking_stations": picking_count,
        "charging_stations": charging_count,
        "strongly_connected": True,
    }


def _validate_topology_dims(
    name: str,
    num_rack_blocks: int,
    shelf_height: int,
    min_shelf_height: int = 3,
) -> None:
    if num_rack_blocks < 1:
        raise ValueError(f"{name} icin num_rack_blocks en az 1 olmalidir, gelen: {num_rack_blocks}")
    if shelf_height < min_shelf_height:
        raise ValueError(
            f"{name} icin shelf_height en az {min_shelf_height} olmalidir, gelen: {shelf_height}"
        )


def _charging_station_rows(height: int) -> list[int]:
    if height - 4 > 3:
        return [3, height - 4]
    return [2, height - 3]


def _create_walled_grid(width: int, height: int) -> list[list[str]]:
    grid = [["." for _ in range(width)] for _ in range(height)]
    for x in range(width):
        grid[0][x] = "#"
        grid[height - 1][x] = "#"
    for y in range(height):
        grid[y][0] = "#"
        grid[y][width - 1] = "#"
    return grid


def _place_rack_column_pair(
    grid: list[list[str]],
    start_x: int,
    shelf_height: int,
    skip_rows: set[int] | None = None,
) -> None:
    skip = skip_rows or set()
    for y in range(2, 2 + shelf_height):
        if y in skip:
            continue
        grid[y][start_x] = "R"
        grid[y][start_x + 1] = "R"


def _place_edge_stations(
    grid: list[list[str]],
    col: int,
    symbol: str,
    rows: list[int],
) -> None:
    for r in rows:
        if 1 <= r < len(grid) - 1:
            grid[r][col] = symbol


def _base_spec(
    name: str,
    description: str,
    grid: list[list[str]],
    one_way_rows: dict[int, str] | None = None,
    one_way_cols: dict[int, str] | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "default_cell_capacity": 1,
        "allow_rack_traversal": False,
        "rack_horizontal_access_only": True,
        "station_capacities": {"picking": 1, "charging": 1},
        "one_way_rows": one_way_rows or {},
        "one_way_cols": one_way_cols or {},
        "layout": ["".join(row) for row in grid],
    }


def build_standard_bidirectional_spec(
    num_rack_blocks: int = 3,
    shelf_height: int = 7,
) -> dict[str, Any]:
    _validate_topology_dims("standard_bidirectional", num_rack_blocks, shelf_height)
    height = shelf_height + 4
    width = 1 + 2 + num_rack_blocks * 4 + 1
    grid = _create_walled_grid(width, height)

    mid_row = 2 + shelf_height // 2
    for b in range(num_rack_blocks):
        _place_rack_column_pair(grid, 3 + b * 4, shelf_height, skip_rows={mid_row})

    _place_edge_stations(grid, 0, "P", [2, mid_row, height - 3])
    _place_edge_stations(grid, width - 1, "C", _charging_station_rows(height))

    return _base_spec(
        "standard_bidirectional",
        "Genis 2-hucreli cift yonlu koridorlu standart depo yerlesimi",
        grid,
    )


def build_narrow_aisle_passing_bays_spec(
    num_rack_blocks: int = 4,
    shelf_height: int = 7,
) -> dict[str, Any]:
    _validate_topology_dims(
        "narrow_aisle_passing_bays",
        num_rack_blocks,
        shelf_height,
        min_shelf_height=4,
    )
    height = shelf_height + 4
    width = 1 + 1 + num_rack_blocks * 3 + 1
    grid = _create_walled_grid(width, height)

    bay_row_left = 2 + shelf_height // 3
    bay_row_right = 2 + (2 * shelf_height) // 3

    for b in range(num_rack_blocks):
        start_x = 2 + b * 3
        _place_rack_column_pair(grid, start_x, shelf_height)
        grid[bay_row_left][start_x] = "B"
        grid[bay_row_left][start_x + 1] = "#"
        grid[bay_row_right][start_x] = "#"
        grid[bay_row_right][start_x + 1] = "B"

    _place_edge_stations(grid, 0, "P", [2, height // 2, height - 3])
    _place_edge_stations(grid, width - 1, "C", _charging_station_rows(height))

    return _base_spec(
        "narrow_aisle_passing_bays",
        "Tek hucre genisliginde dar koridorlar ve gecis cepleri (kilitlenme stres testi)",
        grid,
    )


def build_one_way_aisle_spec(
    num_rack_blocks: int = 5,
    shelf_height: int = 7,
) -> dict[str, Any]:
    _validate_topology_dims("one_way_aisle", num_rack_blocks, shelf_height)
    height = shelf_height + 4
    width = 1 + 1 + num_rack_blocks * 3 + 1
    grid = _create_walled_grid(width, height)

    aisle_cols: list[int] = [1]
    for b in range(num_rack_blocks):
        start_x = 2 + b * 3
        _place_rack_column_pair(grid, start_x, shelf_height)
        aisle_cols.append(start_x + 2)

    one_way_cols: dict[int, str] = {}
    for idx, col in enumerate(aisle_cols):
        if idx == 0:
            one_way_cols[col] = "north"
        elif idx == len(aisle_cols) - 1:
            one_way_cols[col] = "south"
        else:
            one_way_cols[col] = "south" if idx % 2 == 1 else "north"

    one_way_rows = {1: "east", height - 2: "west"}

    _place_edge_stations(grid, 0, "P", [2, height // 2, height - 3])
    _place_edge_stations(grid, width - 1, "C", _charging_station_rows(height))

    return _base_spec(
        "one_way_aisle",
        "Alternatif tek yonlu dikey koridorlar ve dairesel ana arterler",
        grid,
        one_way_rows=one_way_rows,
        one_way_cols=one_way_cols,
    )


def build_asymmetric_bottleneck_spec(
    num_rack_blocks: int = 3,
    shelf_height: int = 7,
) -> dict[str, Any]:
    _validate_topology_dims("asymmetric_bottleneck", num_rack_blocks, shelf_height)
    height = shelf_height + 4
    storage_width = 1 + 1 + num_rack_blocks * 3
    bridge_start_x = storage_width
    bridge_len = 2
    station_hall_width = 3
    width = storage_width + bridge_len + station_hall_width + 1
    grid = _create_walled_grid(width, height)

    for b in range(num_rack_blocks):
        _place_rack_column_pair(grid, 2 + b * 3, shelf_height)

    bridge_y = height // 2
    for y in range(1, height - 1):
        for bx in range(bridge_start_x, bridge_start_x + bridge_len):
            grid[y][bx] = "." if y == bridge_y else "#"

    if height >= 11:
        picking_rows = [2, 4]
        charging_rows = [height - 5, height - 3]
    else:
        picking_rows = [1, 2]
        charging_rows = [height - 3, height - 2]

    _place_edge_stations(grid, width - 1, "P", picking_rows)
    _place_edge_stations(grid, width - 1, "C", charging_rows)

    return _base_spec(
        "asymmetric_bottleneck",
        "Tum hazirlama ve sarj istasyonlarinin dar bir kopru arkasinda toplandigi yerlesim",
        grid,
    )


def export_all_standard_maps(output_dir: str | Path = "assets/maps") -> list[Path]:
    specs = [
        build_standard_bidirectional_spec(),
        build_narrow_aisle_passing_bays_spec(),
        build_one_way_aisle_spec(),
        build_asymmetric_bottleneck_spec(),
    ]
    saved_paths: list[Path] = []
    out_dir = Path(output_dir)

    for spec in specs:
        graph, stations = load_warehouse_from_dict(spec)
        validate_warehouse_graph(graph, stations)
        saved_paths.append(save_warehouse_spec_to_yaml(spec, out_dir / f"{spec['name']}.yaml"))

    return saved_paths


if __name__ == "__main__":
    paths = export_all_standard_maps()
    for p in paths:
        g, st = load_warehouse_from_yaml(p)
        info = validate_warehouse_graph(g, st)
        print(f"OK -> {p}: {info}")