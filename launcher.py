"""
CustomBG Studio — One-Click Standalone Windows Desktop Launcher.

Starts the local FastAPI + PyTorch AI backend in a daemon thread and opens
a native WebView2 desktop window (zero browser tabs, clean exit).
"""

from __future__ import annotations

import ctypes
import socket
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# Under pythonw.exe (no console window), sys.stdout and sys.stderr are None.
# Uvicorn's default logger calls stream.isatty() and crashes immediately on None.
LOG_DIR = BASE_DIR / "workspace_data"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "app.log"

if sys.stdout is None:
    sys.stdout = open(LOG_FILE, "a", encoding="utf-8", buffering=1)
if sys.stderr is None:
    sys.stderr = open(LOG_FILE, "a", encoding="utf-8", buffering=1)


def _show_error(title: str, message: str) -> None:
    try:
        ctypes.windll.user32.MessageBoxW(0, message, title, 0x10)
    except Exception:
        pass


def find_free_port(preferred: int = 17865) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]


def wait_for_server(url: str, timeout: float = 20.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.15)
    return False


def main() -> None:
    import uvicorn
    from backend.main import app, set_native_window
    from backend.sam2_engine import sam2_engine

    port = find_free_port(17865)
    host = "127.0.0.1"
    url = f"http://{host}:{port}/"

    class QuietServer(uvicorn.Server):
        def install_signal_handlers(self):
            # Required on Windows when running uvicorn in a background thread
            pass

    config = uvicorn.Config(app=app, host=host, port=port, log_level="warning", log_config=None)
    server = QuietServer(config=config)

    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    ready = wait_for_server(f"http://{host}:{port}/api/system", timeout=25.0)
    if not ready:
        _show_error(
            "CustomBG Studio - Startup Error",
            f"The local AI server did not respond in time.\nCheck log file:\n{LOG_FILE}",
        )
        return

    try:
        import webview  # type: ignore

        win = webview.create_window(
            title="CustomBG Studio - Local AI Custom Removal",
            url=url,
            width=1280,
            height=780,
            min_size=(980, 620),
            maximized=True,
            background_color="#0d0e11",
        )
        set_native_window(win)
        webview.start(gui="edgechromium", debug=False)
    except Exception as exc:
        # Clean fallback if PyWebView is missing: open default browser window
        import webbrowser

        print(f"PyWebView unavailable ({exc}), opening in browser: {url}")
        webbrowser.open(url)
        try:
            while server_thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
    finally:
        # Release GPU memory & shut down server cleanly with zero orphan processes
        try:
            sam2_engine.unload_all()
        except Exception:
            pass
        server.should_exit = True
        server_thread.join(timeout=2.0)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        tb = traceback.format_exc()
        try:
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] CRASH:\n{tb}\n")
        except Exception:
            pass
        _show_error("CustomBG Studio - Error", f"Failed to launch:\n\n{tb[-600:]}\n\nLog: {LOG_FILE}")
