from dataclasses import dataclass

from src.core.models import RobotStatus, SimulationState


@dataclass(frozen=True)
class HandoverRequest:
    source_robot_id: str
    order_id: str
    reason: str


class ContingencyHandler:
    def __init__(self, degraded_after_ticks: int):
        if type(degraded_after_ticks) is not int or degraded_after_ticks < 1:
            raise ValueError('degraded_after_ticks must be a positive integer')
        self.degraded_after_ticks = degraded_after_ticks
        self._since: dict[str, int] = {}

    def propose(self, state: SimulationState) -> list[HandoverRequest]:
        self._since = {rid: self._since.get(rid, state.tick) for rid, robot in state.robots.items()
                       if robot.is_degraded}
        requests = []
        for rid, robot in sorted(state.robots.items()):
            if robot.active_order_id is None:
                continue
            if robot.status == RobotStatus.BROKEN:
                requests.append(HandoverRequest(rid, robot.active_order_id, 'breakdown'))
            elif rid in self._since and state.tick - self._since[rid] + 1 >= self.degraded_after_ticks:
                requests.append(HandoverRequest(rid, robot.active_order_id, 'prolonged degradation'))
        return requests
