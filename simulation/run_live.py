"""Canli web simulasyon baslaticisi (Rol 5).

Kullanim:
    python -m simulation.run_live
    python simulation/run_live.py --port 8000 --open-browser
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import threading
import time
import webbrowser

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import uvicorn

from simulation.dashboard.server import create_app
from simulation.factory import DEFAULT_CONFIG_PATH


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AMR Depo Filosu Canli Web Kontrol Panelini baslatir."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Dinlenecek IP/host (varsayilan: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Dinlenecek port (varsayilan: 8000)")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Baslangic YAML yapilandirma dosyasi",
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Sunucu acildiginda varsayilan tarayiciyi otomatik acar",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app(config_path=args.config)
    url = f"http://{args.host}:{args.port}"
    print(f"[AMR Live Control Center] Sunucu baslatiliyor: {url}")

    if args.open_browser:
        def _open() -> None:
            time.sleep(1.0)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
