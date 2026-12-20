"""Rol 5 FastAPI + WebSocket canli kontrol paneli dogrulama testleri."""
from __future__ import annotations

from fastapi.testclient import TestClient

from simulation.dashboard.server import create_app


def test_dashboard_rest_and_websocket_lifecycle() -> None:
    app = create_app()
    with TestClient(app) as client:
        # 1. Index HTML & Options
        res_idx = client.get("/")
        assert res_idx.status_code == 200
        assert "warehouse-canvas" in res_idx.text

        opts = client.get("/api/options").json()
        assert len(opts["maps"]) >= 4
        assert "narrow_corridor_congestion" in opts["presets"]

        # 2. Configure small scenario
        cfg_res = client.post(
            "/api/configure",
            json={
                "num_robots": 4,
                "seed": 11,
                "horizon_ticks": 50,
                "planner": "congestion_astar",
                "allocator": "hungarian",
                "scheduling_mode": "coupled",
                "charging_policy": "proactive",
                "enable_deadlock_recovery": True,
            },
        )
        assert cfg_res.status_code == 200
        state = cfg_res.json()
        assert state["type"] == "init"
        assert len(state["robots"]) == 4
        assert state["warehouse"]["cells"]

        # 3. Step + WebSocket delta streaming
        with client.websocket_connect("/ws") as ws:
            init_msg = ws.receive_json()
            assert init_msg["type"] == "init"
            assert init_msg["tick"] == 0

            step_res = client.post("/api/control", json={"action": "step"})
            assert step_res.status_code == 200
            delta = ws.receive_json()
            assert delta["type"] == "delta"
            assert delta["tick"] == 1
            assert "heatmap" in delta
            assert "wait_for" in delta

        # 4. Live fault injection (breakdown + degraded + aisle_block + recover)
        robot_id = state["robots"][0]["id"]
        brk = client.post(
            "/api/fault/breakdown",
            json={"robot_id": robot_id, "duration_ticks": 20},
        )
        assert brk.status_code == 200
        active_faults = brk.json()["state"]["active_faults"]
        assert len(active_faults) == 1
        fault_id = active_faults[0]["fault_id"]

        rec = client.post("/api/fault/recover", json={"fault_id": fault_id})
        assert rec.status_code == 200
        assert len(rec.json()["state"]["active_faults"]) == 0

        # 5. Preset switching
        preset_res = client.post("/api/configure", json={"preset": "charging_stress"})
        assert preset_res.status_code == 200
        assert preset_res.json()["active_config"]["num_robots"] == 8

        # 6. Path traversal rejection (R5-7)
        bad_map = client.post("/api/configure", json={"map_path": "../README.md"})
        assert bad_map.status_code == 400

        # 7. Pause/set_speed should not replay previous tick events (R5-7)
        pause_res = client.post("/api/control", json={"action": "pause"})
        assert pause_res.status_code == 200
        assert pause_res.json()["events"] == []

