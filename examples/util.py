# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from datetime import datetime
from pathlib import Path

from polyprobe import PolyprobeManager


def load_manager_and_model() -> PolyprobeManager:
    script_dir = Path(__file__).resolve().parent
    manager = PolyprobeManager("Qwen/Qwen3-4B")
    manager.load_model(script_dir / "qwen3_model.pt")
    return manager


def get_timestamped_log_filename() -> str:
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    return f"log_{timestamp}.txt"
