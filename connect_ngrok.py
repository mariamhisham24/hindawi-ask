"""
Connect the running Hindawi Ask backend to a public ngrok endpoint.

Usage:
1. In the ngrok dashboard, copy your authtoken (or the whole
   `ngrok config add-authtoken ...` command) to the clipboard.
2. Run this script. It reads the token from the clipboard locally
   (the token is never printed), opens a tunnel to the backend on
   port 8000, writes the public URL to ngrok_url.txt, and starts a
   second Streamlit UI on port 8502 whose API_URL is the ngrok URL —
   so the UI demonstrably talks to the public endpoint.
3. Keep this window open while presenting; Ctrl+C stops the tunnel.
"""

import os
import re
import site
import subprocess
import sys
import webbrowser
from pathlib import Path

HERE = Path(__file__).parent
BACKEND_PORT = 8000
UI_PORT = 8502


def token_from_clipboard() -> str:
    import tkinter

    root = tkinter.Tk()
    root.withdraw()
    try:
        text = root.clipboard_get()
    finally:
        root.destroy()
    match = re.search(r"add-authtoken\s+(\S+)", text)
    if match:
        return match.group(1).strip("'\"")
    token = text.strip()
    if re.fullmatch(r"[A-Za-z0-9_\-]{20,}", token):
        return token
    raise SystemExit(
        "Clipboard does not contain an ngrok authtoken. Copy it from "
        "https://dashboard.ngrok.com/get-started/your-authtoken and retry."
    )


def main(token: str | None = None) -> None:
    token = (token or "").strip() or token_from_clipboard()
    print("Authtoken read from clipboard (not displayed). Installing pyngrok...")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "pyngrok", "streamlit", "pandas", "requests"]
    )
    user_site = site.getusersitepackages()
    if user_site not in sys.path:
        sys.path.insert(0, user_site)
    import importlib

    importlib.invalidate_caches()
    from pyngrok import ngrok

    ngrok.set_auth_token(token)
    tunnel = ngrok.connect(BACKEND_PORT, "http")
    public_url = tunnel.public_url
    (HERE / "ngrok_url.txt").write_text(public_url, encoding="utf-8")
    print(f"ngrok endpoint is live: {public_url}")
    print(f"API docs: {public_url}/docs")

    env = {
        **os.environ,
        "API_URL": public_url,
        "PYTHONPATH": site.getusersitepackages()
        + os.pathsep
        + os.environ.get("PYTHONPATH", ""),
    }
    ui = subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run",
            str(HERE / "streamlit_app.py"),
            "--server.port", str(UI_PORT),
            "--server.headless", "true",
        ],
        cwd=HERE,
        env=env,
    )
    webbrowser.open(f"http://localhost:{UI_PORT}")
    print(f"UI (talking to the ngrok endpoint): http://localhost:{UI_PORT}")
    print("Keep this window open. Press Ctrl+C to stop the tunnel.")
    try:
        ui.wait()
    except KeyboardInterrupt:
        pass
    finally:
        ui.terminate()
        ngrok.disconnect(public_url)
        ngrok.kill()


if __name__ == "__main__":
    main()
