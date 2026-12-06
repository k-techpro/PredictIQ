"""Start PredictIQ:  python run.py [--port 8000] [--no-browser]"""
import socket
import sys
import webbrowser
from pathlib import Path

import uvicorn

BACKEND = Path(__file__).resolve().parent / "backend"
sys.path.insert(0, str(BACKEND))


def free_port(preferred: int) -> int:
    """Use the preferred port if it is free, otherwise the next free one."""
    for port in range(preferred, preferred + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise SystemExit("No free port found.")


if __name__ == "__main__":
    preferred = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8000
    port = free_port(preferred)
    url = f"http://127.0.0.1:{port}"
    print(f"\n  PredictIQ is running at {url}\n")
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    uvicorn.run("main:app", host="127.0.0.1", port=port, app_dir=str(BACKEND))
