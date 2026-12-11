from __future__ import annotations

from pathlib import Path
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

# Yon kurallari: (dx, dy)
DIRECTION_DELTAS: dict[str, tuple[int, int]] = {
    "north": (0, -1),
    "south": (0, 1),
    "east": (1, 0),
    "west": (-1, 0),
}


def load_warehouse_from_yaml(
    file_path: str | Path,
) -> tuple[WarehouseGraph, dict[str, StationState]]:
    """YAML harita sablonundan WarehouseGraph ve StationState sozlugu uretir."""
    path = Path(file_path)
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    layout: list[str] = data["layout"]
    height = len(layout)
    width = len(layout[0]) if height > 0 else 0
    default_cap = int(data.get("default_cell_capacity", 1))
    station_caps = data.get("station_capacities", {})
    one_way_rows: dict[int, str] = {
        int(k): str(v).lower() for k, v in data.get("one_way_rows", {}).items()
    }
    one_way_cols: dict[int, str] = {
        int(k): str(v).lower() for k, v in data.get("one_way_cols", {}).items()
    }

    cells: dict[Position, CellType] = {}
    cell_capacities: dict[Position, int] = {}
    stations: dict[str, StationState] = {}
    picking_idx = 1
    charging_idx = 1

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
                cap = int(station_caps.get("picking", 1))
                stations[sid] = StationState(
                    station_id=sid,
                    station_type=CellType.PICKING_STATION,
                    position=pos,
                    capacity=cap,
                )
            elif cell_type == CellType.CHARGING_STATION:
                sid = f"C{charging_idx}"
                charging_idx += 1
                cap = int(station_caps.get("charging", 1))
                stations[sid] = StationState(
                    station_id=sid,
                    station_type=CellType.CHARGING_STATION,
                    position=pos,
                    capacity=cap,
                )

    # Yonlu komsuluk grafi olustur
    adjacency: dict[Position, dict[Position, float]] = {}
    for (x, y), cell_type in cells.items():
        if cell_type == CellType.OBSTACLE:
            continue

        neighbors: dict[Position, float] = {}
        for dir_name, (dx, dy) in DIRECTION_DELTAS.items():
            # Tek yonlu satir/sutun kisitlarini uygula
            if y in one_way_rows and dir_name in ("east", "west") and dir_name != one_way_rows[y]:
                continue
            if x in one_way_cols and dir_name in ("north", "south") and dir_name != one_way_cols[x]:
                continue

            nxt = (x + dx, y + dy)
            if nxt in cells and cells[nxt] != CellType.OBSTACLE:
                neighbors[nxt] = 1.0

        adjacency[(x, y)] = neighbors

    graph = WarehouseGraph(
        name=str(data.get("name", path.stem)),
        width=width,
        height=height,
        cells=cells,
        adjacency=adjacency,
        cell_capacities=cell_capacities,
    )
    return graph, stations