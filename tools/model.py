"""Fetch the pinned local LLM when the default local profile is used."""

import os
import shutil
from urllib.request import urlopen
from pathlib import Path
from tools.bootstrap import ROOT

REV = "91cad51170dc346986eccefdc2dd33a9da36ead9"
FILE = "qwen2.5-1.5b-instruct-q4_k_m.gguf"


def main():
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            key, value = line.split("=", 1)
            os.environ.setdefault(key, value)
    if os.getenv("COMPOSE_LLM_URL") or "local" not in os.getenv(
        "COMPOSE_PROFILES", "local"
    ).split(","):
        return
    folder = ROOT / os.getenv("MODEL_DIR", ".models")
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / "qwen.gguf"
    if not dest.exists():
        tmp = folder / "qwen.gguf.part"
        url = f"https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/{REV}/{FILE}?download=true"
        with urlopen(url, timeout=150) as response, tmp.open("wb") as file:
            shutil.copyfileobj(response, file, 1024 * 1024)
        tmp.replace(dest)


if __name__ == "__main__":
    main()
