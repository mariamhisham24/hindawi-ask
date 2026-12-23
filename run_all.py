"""
One-command launcher for Hindawi Ask.

    python run_all.py            # backend + Streamlit UI (local endpoint)
    python run_all.py --ngrok    # also open an ngrok tunnel to the backend
                                 # (needs: pip install pyngrok and the
                                 #  NGROK_AUTHTOKEN environment variable)

Starts the FastAPI backend on port 8000, waits until /health answers,
then starts Streamlit with API_URL pointing at the backend (or at the
ngrok public URL when --ngrok is used, which is the Lab Task 4 setup).
Press Ctrl+C to stop everything.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path
import time

import requests

BACKEND_PORT = 8000
UI_PORT = 8501


def wait_for_health(url: str, timeout: float = 30.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if requests.get(f"{url}/health", timeout=2).ok:
                return True
        except requests.RequestException:
            time.sleep(0.5)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Hindawi Ask")
    parser.add_argument(
        "--ngrok",
        action="store_true",
        help="expose the backend through ngrok and point the UI at it",
    )
    args, _ = parser.parse_known_args()  # tolerate IDLE/Jupyter argv

    here = Path(__file__).parent
    backend_log = open(here / "backend.log", "w", encoding="utf-8")
    backend = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn", "main:app",
            "--host", "0.0.0.0", "--port", str(BACKEND_PORT),
        ],
        cwd=here,
        stdout=backend_log,
        stderr=subprocess.STDOUT,
    )
    processes = [backend]
    try:
        local_url = f"http://localhost:{BACKEND_PORT}"
        if not wait_for_health(local_url):
            backend_log.flush()
            print("Backend did not start. Last log lines:")
            print((here / "backend.log").read_text(encoding="utf-8")[-2000:])
            return
        print(f"Backend ready: {local_url}  (API docs: {local_url}/docs)")

        api_url = local_url
        if args.ngrok:
            token = os.getenv("NGROK_AUTHTOKEN")
            if not token:
                print(
                    "NGROK_AUTHTOKEN is not set, so no tunnel was opened. "
                    "Get a free token from https://dashboard.ngrok.com, "
                    "then:  $env:NGROK_AUTHTOKEN='your-token'"
                )
            else:
                from pyngrok import ngrok

                ngrok.set_auth_token(token)
                tunnel = ngrok.connect(BACKEND_PORT, "http")
                api_url = tunnel.public_url
                print(f"ngrok tunnel: {api_url}  <- the UI will call this endpoint")

        env = {**os.environ, "API_URL": api_url}
        ui = subprocess.Popen(
            [
                sys.executable, "-m", "streamlit", "run", "streamlit_app.py",
                "--server.port", str(UI_PORT),
            ],
            env=env,
            cwd=here,
        )
        processes.append(ui)
        print(f"Opening the UI at http://localhost:{UI_PORT} ...")
        ui.wait()
    except KeyboardInterrupt:
        print("\nStopping Hindawi Ask...")
    finally:
        for process in reversed(processes):
            process.terminate()
        for process in reversed(processes):
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == "__main__":
    main()
