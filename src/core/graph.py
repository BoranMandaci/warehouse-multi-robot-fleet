from __future__ import annotations

from heapq import heappop, heappush
from math import inf

from src.core.models import Position, SimulationState

"""Depo gorafi uzerinde en kisa yol hesaplari.

Bu modul yalniz `SimulationState`/`WarehouseGraph` ilkelerine (adjacency,
is_cell_traversable) dayanir; Rol 3 (gorev dagitimi) ya da Rol 4 (enerji)
katmanlarina ozgu hicbir kural icermez. Boylece her iki katman da ayni
mesafe hesaplamasini Rol 1 (core) uzerinden, birbirlerinin modullerini
import etmeden paylasabilir.
"""


def shortest_distances(state: SimulationState, start: Position) -> dict[Position, float]:
    """`start` hucresinden erisilebilen tum hucrelere olan en kisa mesafeler."""
    distances: dict[Position, float] = {start: 0.0}
    queue: list[tuple[float, Position]] = [(0.0, start)]
    while queue:
        cost, position = heappop(queue)
        if cost != distances[position]:
            continue
        for neighbor, weight in state.warehouse.adjacency.get(position, {}).items():
            if not state.is_cell_traversable(neighbor):
                continue
            candidate = cost + weight
            if candidate < distances.get(neighbor, inf):
                distances[neighbor] = candidate
                heappush(queue, (candidate, neighbor))
    return distances


def directed_distance(state: SimulationState, start: Position, goal: Position) -> float:
    """`start` -> `goal` en kisa mesafe; hedef gecilemezse `inf`."""
    if not state.is_cell_traversable(goal):
        return inf
    return shortest_distances(state, start).get(goal, inf)
