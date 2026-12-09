"""Generate lab-only secrets and fetch pinned multilingual embeddings."""

import argparse
import os
import secrets
from pathlib import Path
from urllib.request import urlopen
import shutil

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78/"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-only", action="store_true")
    args = parser.parse_args()
    env = ROOT / ".env"
    if not env.exists():
        password = secrets.token_hex(22)
        lines = [
            "COMPOSE_PROFILES=local",
            f"POSTGRES_PASSWORD={password}",
            f"DATABASE_URL=postgresql://nimbus:{password}@127.0.0.1:15433/nimbus",
            "DOMAIN_SECRET=" + secrets.token_hex(32),
        ]
        for user in ("alice", "anton", "olga", "boris"):
            lines.append("TOKEN_" + user.upper() + "=" + secrets.token_hex(32))
        with env.open("x", encoding="utf-8") as file:
            file.write("\n".join(lines) + "\n")
        if os.name == "posix":
            env.chmod(0o600)
    if not args.env_only:
        folder = ROOT / ".models/e5"
        folder.mkdir(parents=True, exist_ok=True)
        for remote, local in (
            ("tokenizer.json", "tokenizer.json"),
            ("onnx/model_quantized.onnx", "model.onnx"),
        ):
            dest = folder / local
            if not dest.exists():
                tmp = dest.with_suffix(".part")
                with (
                    urlopen(BASE + remote, timeout=120) as response,
                    tmp.open("wb") as out,
                ):
                    shutil.copyfileobj(response, out)
                tmp.replace(dest)


if __name__ == "__main__":
    main()
