"""FastAPI + WebSocket canli depo simulasyon kontrol merkezi (Rol 5).

JSON delta akisi, Wait-For Graph kilitlenme oklari, koridor yogunluk isi haritasi,
canli DecisionEvent gunlugu ve calisma ani ariza/engel enjeksiyonu saglar.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from simulation.factory import (
    DEFAULT_CONFIG_PATH,
    MAPS_DIR,
    ROOT_DIR,
    build_integrated_simulation,
    list_available_options,
)
from src.core.engine import SimulationEngine
from src.core.faults import FaultInjector
from src.core.scenario import ScenarioConfig
from src.mapf.deadlock import find_wait_for_cycles

STATIC_DIR = Path(__file__).resolve().parent / "static"

DEMO_PRESETS: dict[str, dict[str, Any]] = {
    "narrow_corridor_congestion": {
        "label": "Demo 1: Dar Koridor Tikanikligi (Independent A* vs Congestion)",
        "overrides": {
            "scenario": {
                "map_path": "assets/maps/narrow_aisle_passing_bays.yaml",
                "num_robots": 10,
                "seed": 42,
                "horizon_ticks": 400,
                "initial_battery_soc": 100.0,
            },
            "order_generator": {"profile": "burst", "base_rate": 0.35},
            "mapf": {"planner": "congestion_astar", "enable_deadlock_recovery": True},
            "scheduling": {"allocator": "hungarian", "mode": "coupled"},
            "energy": {"charging_policy": "proactive"},
        },
    },
    "charging_stress": {
        "label": "Demo 2: Sarj Darbogazi (Reaktif vs Proaktif / Firsatci)",
        "overrides": {
            "scenario": {
                "map_path": "assets/maps/asymmetric_bottleneck.yaml",
                "num_robots": 8,
                "seed": 42,
                "horizon_ticks": 400,
                "initial_battery_soc": 45.0,
            },
            "order_generator": {"profile": "burst", "base_rate": 0.30},
            "mapf": {"planner": "prioritized_st_astar", "enable_deadlock_recovery": True},
            "scheduling": {"allocator": "hungarian", "mode": "decoupled"},
            "energy": {"charging_policy": "proactive"},
        },
    },
    "live_fault_handover": {
        "label": "Demo 3: Canli Ariza & Gorev Devri (Standart Depo)",
        "overrides": {
            "scenario": {
                "map_path": "assets/maps/standard_bidirectional.yaml",
                "num_robots": 8,
                "seed": 42,
                "horizon_ticks": 400,
                "initial_battery_soc": 90.0,
            },
            "order_generator": {"profile": "poisson", "base_rate": 0.30},
            "mapf": {"planner": "prioritized_st_astar", "enable_deadlock_recovery": True},
            "scheduling": {"allocator": "hungarian", "mode": "decoupled"},
            "energy": {"charging_policy": "proactive"},
        },
    },
}


class ConfigureRequest(BaseModel):
    map_path: Optional[str] = None
    num_robots: Optional[int] = Field(default=None, ge=1, le=100)
    seed: Optional[int] = Field(default=None, ge=0)
    horizon_ticks: Optional[int] = Field(default=None, ge=10, le=5000)
    initial_battery_soc: Optional[float] = Field(default=None, gt=0.0, le=100.0)
    order_profile: Optional[str] = None
    order_base_rate: Optional[float] = Field(default=None, gt=0.0, le=5.0)
    planner: Optional[str] = None
    enable_deadlock_recovery: Optional[bool] = None
    allocator: Optional[str] = None
    scheduling_mode: Optional[str] = None
    charging_policy: Optional[str] = None
    enable_turn_penalty: Optional[bool] = None
    preset: Optional[str] = None


class ControlRequest(BaseModel):
    action: str  # play | pause | step | reset | set_speed
    tps: Optional[float] = Field(default=None, ge=0.5, le=60.0)


class BreakdownFaultRequest(BaseModel):
    robot_id: str
    duration_ticks: Optional[int] = Field(default=40, ge=1)
    reason: str = "Canli kontrol panelinden manuel ariza enjekte edildi."


class DegradedFaultRequest(BaseModel):
    robot_id: str
    speed_divisor: int = Field(default=2, ge=2, le=5)
    duration_ticks: Optional[int] = Field(default=50, ge=1)
    reason: str = "Canli kontrol panelinden manuel yavaslama enjekte edildi."


class AisleBlockRequest(BaseModel):
    cells: list[list[int]]
    duration_ticks: Optional[int] = Field(default=40, ge=1)
    reason: str = "Canli kontrol panelinden koridor gecici olarak kapatildi."


class RecoverFaultRequest(BaseModel):
    fault_id: str


class LiveSimulationManager:
    """Canli simulasyon oturumunu, WebSocket abonelerini ve zaman dongusunu yonetir."""

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG_PATH) -> None:
        self.config_path = Path(config_path)
        self.current_overrides: dict[str, Any] = {}
        self.engine: SimulationEngine
        self.scenario_cfg: ScenarioConfig
        self.merged_cfg: dict[str, Any]
        self.running: bool = False
        self.tps: float = 6.0
        self.clients: set[WebSocket] = set()
        self._lock = asyncio.Lock()
        self._loop_task: Optional[asyncio.Task[None]] = None
        self.reset()

    def reset(self, overrides: Optional[dict[str, Any]] = None) -> None:
        if overrides is not None:
            self.current_overrides = overrides
        self.running = False
        self.engine, self.scenario_cfg, self.merged_cfg = build_integrated_simulation(
            self.config_path,
            overrides=self.current_overrides,
        )

    def _extract_wait_for(self) -> dict[str, Any]:
        """Wait-For Graph oklarini, dongulerini ve livelock robotlarini cikarir."""
        last_det = getattr(self.engine.path_planner, "last_detection", None)
        if last_det is not None:
            edges = [[u, v] for u, v in last_det.wait_for_edges]
            cycles = [list(c) for c in last_det.cycles]
            livelocked = sorted(last_det.livelocked_robots)
            return {"edges": edges, "cycles": cycles, "livelocked": livelocked}

        pos_to_robot = {r.position: rid for rid, r in self.engine.state.robots.items()}
        graph: dict[str, set[str]] = {}
        for rid, r in self.engine.state.robots.items():
            if len(r.path) >= 2:
                next_cell = r.path[1]
                holder = pos_to_robot.get(next_cell)
                if holder is not None and holder != rid:
                    graph.setdefault(rid, set()).add(holder)
        edges = [[u, v] for u, vs in sorted(graph.items()) for v in sorted(vs)]
        cycles = [list(c) for c in find_wait_for_cycles(graph)]
        return {"edges": edges, "cycles": cycles, "livelocked": []}

    def _extract_active_faults(self) -> list[dict[str, Any]]:
        fi = self.engine.fault_injector
        if not isinstance(fi, FaultInjector):
            return []
        active: list[dict[str, Any]] = []
        for fid, af in fi._active.items():
            active.append(
                {
                    "fault_id": fid,
                    "fault_type": af.fault_type.value,
                    "robot_id": af.robot_id,
                    "blocked_cells": [[c[0], c[1]] for c in sorted(af.blocked_cells)],
                    "end_tick": af.end_tick,
                }
            )
        return active

    def build_payload(
        self,
        include_static_map: bool = False,
        include_events: bool = True,
    ) -> dict[str, Any]:
        snap = self.engine.to_snapshot(include_static_map=include_static_map)
        if not include_events:
            snap["events"] = []
        snap["type"] = "init" if include_static_map else "delta"
        snap["running"] = self.running
        snap["tps"] = self.tps
        snap["horizon_ticks"] = self.scenario_cfg.horizon_ticks
        snap["heatmap"] = self.engine.get_congestion_heatmap()
        snap["wait_for"] = self._extract_wait_for()
        snap["active_faults"] = self._extract_active_faults()
        snap["active_config"] = {
            "map_path": self.merged_cfg.get("scenario", {}).get("map_path"),
            "num_robots": self.merged_cfg.get("scenario", {}).get("num_robots"),
            "seed": self.merged_cfg.get("scenario", {}).get("seed"),
            "horizon_ticks": self.merged_cfg.get("scenario", {}).get("horizon_ticks"),
            "initial_battery_soc": self.merged_cfg.get("scenario", {}).get("initial_battery_soc"),
            "order_profile": self.merged_cfg.get("order_generator", {}).get("profile"),
            "order_base_rate": self.merged_cfg.get("order_generator", {}).get("base_rate"),
            "planner": self.merged_cfg.get("mapf", {}).get("planner"),
            "enable_deadlock_recovery": self.merged_cfg.get("mapf", {}).get("enable_deadlock_recovery"),
            "allocator": self.merged_cfg.get("scheduling", {}).get("allocator"),
            "scheduling_mode": self.merged_cfg.get("scheduling", {}).get("mode"),
            "charging_policy": self.merged_cfg.get("energy", {}).get("charging_policy"),
            "enable_turn_penalty": self.merged_cfg.get("engine", {}).get("enable_turn_penalty"),
        }
        return snap

    async def broadcast(self, payload: dict[str, Any]) -> None:
        if not self.clients:
            return
        dead: list[WebSocket] = []
        for ws in list(self.clients):
            try:
                await asyncio.wait_for(ws.send_json(payload), timeout=2.0)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    async def step_once(self) -> dict[str, Any]:
        async with self._lock:
            did_step = False
            if self.engine.state.tick >= self.scenario_cfg.horizon_ticks:
                self.running = False
            else:
                await asyncio.to_thread(self.engine.step)
                did_step = True
                if self.engine.state.tick >= self.scenario_cfg.horizon_ticks:
                    self.running = False
            payload = self.build_payload(include_static_map=False, include_events=did_step)
        await self.broadcast(payload)
        return payload

    async def _run_loop(self) -> None:
        while True:
            if self.running:
                t0 = asyncio.get_running_loop().time()
                await self.step_once()
                elapsed = asyncio.get_running_loop().time() - t0
                interval = 1.0 / max(0.5, self.tps)
                await asyncio.sleep(max(0.005, interval - elapsed))
            else:
                await asyncio.sleep(0.05)

    def start_background_loop(self) -> None:
        if self._loop_task is None or self._loop_task.done():
            self._loop_task = asyncio.create_task(self._run_loop())

    async def stop_background_loop(self) -> None:
        self.running = False
        if self._loop_task is not None:
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass
            self._loop_task = None


def create_app(config_path: str | Path = DEFAULT_CONFIG_PATH) -> FastAPI:
    manager = LiveSimulationManager(config_path=config_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        manager.start_background_loop()
        try:
            yield
        finally:
            await manager.stop_background_loop()

    app = FastAPI(
        title="AMR Fleet Live Control Center (Rol 5)",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.manager = manager

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Dashboard static files not found.")
        return FileResponse(str(index_file))

    @app.get("/api/options")
    async def get_options() -> dict[str, Any]:
        opts = list_available_options()
        opts["presets"] = {k: v["label"] for k, v in DEMO_PRESETS.items()}
        opts["active_config"] = manager.build_payload(include_static_map=False)["active_config"]
        return opts

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        async with manager._lock:
            return manager.build_payload(include_static_map=True)

    @app.post("/api/configure")
    async def configure(req: ConfigureRequest) -> dict[str, Any]:
        overrides: dict[str, Any] = {}
        if req.preset:
            if req.preset not in DEMO_PRESETS:
                raise HTTPException(status_code=400, detail=f"Bilinmeyen preset: {req.preset}")
            overrides = DEMO_PRESETS[req.preset]["overrides"]
        else:
            scen: dict[str, Any] = {}
            if req.map_path is not None:
                candidate = Path(req.map_path)
                if not candidate.is_absolute():
                    candidate = (ROOT_DIR / candidate).resolve()
                else:
                    candidate = candidate.resolve()
                maps_root = MAPS_DIR.resolve()
                try:
                    candidate.relative_to(maps_root)
                except ValueError as exc:
                    raise HTTPException(
                        status_code=400,
                        detail="map_path yalnizca assets/maps/ dizini icindeki YAML haritalari olabilir.",
                    ) from exc
                if not candidate.exists() or candidate.suffix.lower() != ".yaml":
                    raise HTTPException(status_code=400, detail=f"Harita dosyasi bulunamadi: {req.map_path}")
                scen["map_path"] = candidate.relative_to(ROOT_DIR.resolve()).as_posix()
            if req.num_robots is not None:
                scen["num_robots"] = req.num_robots
            if req.seed is not None:
                scen["seed"] = req.seed
            if req.horizon_ticks is not None:
                scen["horizon_ticks"] = req.horizon_ticks
            if req.initial_battery_soc is not None:
                scen["initial_battery_soc"] = req.initial_battery_soc
            if scen:
                overrides["scenario"] = scen

            og: dict[str, Any] = {}
            if req.order_profile is not None:
                og["profile"] = req.order_profile
            if req.order_base_rate is not None:
                og["base_rate"] = req.order_base_rate
            if og:
                overrides["order_generator"] = og

            mapf: dict[str, Any] = {}
            if req.planner is not None:
                mapf["planner"] = req.planner
            if req.enable_deadlock_recovery is not None:
                mapf["enable_deadlock_recovery"] = req.enable_deadlock_recovery
            if mapf:
                overrides["mapf"] = mapf

            sched: dict[str, Any] = {}
            if req.allocator is not None:
                sched["allocator"] = req.allocator
            if req.scheduling_mode is not None:
                sched["mode"] = req.scheduling_mode
            if sched:
                overrides["scheduling"] = sched

            if req.charging_policy is not None:
                overrides["energy"] = {"charging_policy": req.charging_policy}

            if req.enable_turn_penalty is not None:
                overrides["engine"] = {"enable_turn_penalty": req.enable_turn_penalty}

        try:
            async with manager._lock:
                manager.reset(overrides=overrides)
                payload = manager.build_payload(include_static_map=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        await manager.broadcast(payload)
        return payload

    @app.post("/api/control")
    async def control(req: ControlRequest) -> dict[str, Any]:
        action = req.action.strip().lower()
        if action == "play":
            async with manager._lock:
                did_reset = False
                if manager.engine.state.tick >= manager.scenario_cfg.horizon_ticks:
                    manager.reset()
                    did_reset = True
                manager.running = True
                payload = manager.build_payload(
                    include_static_map=did_reset,
                    include_events=False,
                )
            await manager.broadcast(payload)
            return payload
        if action == "pause":
            async with manager._lock:
                manager.running = False
                payload = manager.build_payload(include_static_map=False, include_events=False)
            await manager.broadcast(payload)
            return payload
        if action == "step":
            return await manager.step_once()
        if action == "reset":
            async with manager._lock:
                manager.reset()
                payload = manager.build_payload(include_static_map=True, include_events=False)
            await manager.broadcast(payload)
            return payload
        if action == "set_speed":
            if req.tps is None:
                raise HTTPException(status_code=400, detail="tps degeri zorunludur.")
            async with manager._lock:
                manager.tps = float(req.tps)
                payload = manager.build_payload(include_static_map=False, include_events=False)
            await manager.broadcast(payload)
            return payload
        raise HTTPException(status_code=400, detail=f"Bilinmeyen kontrol komutu: {action}")

    def _serialize_event(ev) -> dict[str, Any]:
        return {
            "tick": ev.tick,
            "category": ev.category.value,
            "actors": list(ev.actors),
            "reason": ev.reason,
            "cost_delta": ev.cost_delta,
            "metadata": dict(ev.metadata),
        }

    @app.post("/api/fault/breakdown")
    async def inject_breakdown(req: BreakdownFaultRequest) -> dict[str, Any]:
        try:
            async with manager._lock:
                event = manager.engine.trigger_breakdown(
                    robot_id=req.robot_id,
                    duration_ticks=req.duration_ticks,
                    reason=req.reason,
                )
                payload = manager.build_payload(include_static_map=False, include_events=False)
                payload["events"] = [_serialize_event(event)]
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        await manager.broadcast(payload)
        return {"event": event.reason, "state": payload}

    @app.post("/api/fault/degraded")
    async def inject_degraded(req: DegradedFaultRequest) -> dict[str, Any]:
        try:
            async with manager._lock:
                event = manager.engine.trigger_degraded(
                    robot_id=req.robot_id,
                    speed_divisor=req.speed_divisor,
                    duration_ticks=req.duration_ticks,
                    reason=req.reason,
                )
                payload = manager.build_payload(include_static_map=False, include_events=False)
                payload["events"] = [_serialize_event(event)]
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        await manager.broadcast(payload)
        return {"event": event.reason, "state": payload}

    @app.post("/api/fault/aisle_block")
    async def inject_aisle_block(req: AisleBlockRequest) -> dict[str, Any]:
        cells = [(int(c[0]), int(c[1])) for c in req.cells if len(c) == 2]
        if not cells:
            raise HTTPException(status_code=400, detail="En az bir gecerli hucre koordinati gerekir.")
        try:
            async with manager._lock:
                event = manager.engine.trigger_aisle_block(
                    cells=cells,
                    duration_ticks=req.duration_ticks,
                    reason=req.reason,
                )
                payload = manager.build_payload(include_static_map=False, include_events=False)
                payload["events"] = [_serialize_event(event)]
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        await manager.broadcast(payload)
        return {"event": event.reason, "state": payload}

    @app.post("/api/fault/recover")
    async def recover_fault(req: RecoverFaultRequest) -> dict[str, Any]:
        async with manager._lock:
            event = manager.engine.recover_fault(req.fault_id)
            if event is None:
                raise HTTPException(status_code=404, detail=f"Aktif ariza bulunamadi: {req.fault_id}")
            payload = manager.build_payload(include_static_map=False, include_events=False)
            payload["events"] = [_serialize_event(event)]
        await manager.broadcast(payload)
        return {"event": event.reason, "state": payload}

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            async with manager._lock:
                init_payload = manager.build_payload(include_static_map=True)
            await websocket.send_json(init_payload)
            manager.clients.add(websocket)

            while True:
                msg = await websocket.receive_json()
                cmd = str(msg.get("action", "")).lower()
                if cmd == "ping":
                    await websocket.send_json({"type": "pong"})
                elif cmd in ("play", "pause", "step", "reset", "set_speed"):
                    await control(ControlRequest(action=cmd, tps=msg.get("tps")))
        except WebSocketDisconnect:
            pass
        finally:
            manager.clients.discard(websocket)

    return app


app = create_app()
