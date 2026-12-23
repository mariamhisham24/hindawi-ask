"""
Double-click / Run-module entry point for Hindawi Ask.

Installs the project dependencies into the current Python (first run only
takes a while), then starts the backend + Streamlit UI via run_all.py.
Safe to run again: pip skips anything already installed.
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent


def main() -> None:
    print("Installing Hindawi Ask dependencies (first run may take a few minutes)...")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-r", str(HERE / "requirements.txt")]
    )
    print("Dependencies ready. Starting backend + UI...")
    sys.path.insert(0, str(HERE))
    import run_all

    run_all.main()


if __name__ == "__main__":
    main()
