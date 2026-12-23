"""Match screens in the browser. The server runs on this computer and is closed to the network."""

from __future__ import annotations

import threading
import webbrowser

from ..config import find_root
from .server import create_app

__all__ = ["create_app", "serve"]


def serve(port: int, browser: bool = True) -> None:
    import uvicorn

    app = create_app(find_root() / "data" / "sessions")
    url = f"http://127.0.0.1:{port}"
    print(f"Tennis Motion AI is at {url}. Press Ctrl+C to stop.")
    if browser:
        threading.Timer(1, webbrowser.open, [url]).start()
    try:
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
    finally:
        app.state.jobs.stop()
