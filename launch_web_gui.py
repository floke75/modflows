"""One-click launcher that installs dependencies and starts the web GUI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Sequence

EXTRA_PACKAGES: Sequence[str] = (
    "streamlit",
    "huggingface-hub",
    "tqdm",
)


def install_dependencies(requirements_path: Path) -> None:
    """Install base and GUI-specific requirements using pip.

    Args:
        requirements_path: Path to the project's ``requirements.txt`` file.
    """

    subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(requirements_path)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", *EXTRA_PACKAGES], check=True)


def launch_streamlit(app_path: Path) -> None:
    """Start the Streamlit server that hosts the Web GUI.

    Args:
        app_path: Location of ``webui/app.py``.
    """

    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_path),
            "--server.headless",
            "true",
            "--server.address",
            "0.0.0.0",
            "--server.port",
            "8501",
        ],
        check=True,
    )


def main() -> None:
    """Install dependencies (if needed) and launch the ModFlows Web GUI."""

    project_root = Path(__file__).parent
    requirements_path = project_root / "requirements.txt"
    app_path = project_root / "webui" / "app.py"

    if not requirements_path.exists():
        raise FileNotFoundError("requirements.txt not found. Please run from the repository root.")
    if not app_path.exists():
        raise FileNotFoundError("webui/app.py not found. Please ensure the Web GUI is present.")

    install_dependencies(requirements_path)
    launch_streamlit(app_path)


if __name__ == "__main__":
    main()
