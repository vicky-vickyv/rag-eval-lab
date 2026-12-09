"""Read settings such as API keys from a .env file, without any extra package.

The file is git-ignored, so keys stay on this computer. Variables that are
already set in the environment are never overwritten.
"""

import os
from pathlib import Path


def load_env(path: str | Path = ".env") -> None:
    file = Path(path)
    if not file.exists():
        return
    for line in file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip().strip("\"'"))
