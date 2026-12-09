import hashlib
import hmac
import json
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import psycopg2
from fastapi import Header, HTTPException
from psycopg2.extras import RealDictCursor
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config/agent.json").read_text(encoding="utf-8"))
FIXTURE = json.loads((ROOT / "data/service_state.json").read_text(encoding="utf-8"))
IDENTITIES = {u["user_id"]: u for u in FIXTURE["identities"]}


def uid():
    return uuid4().hex


def dump(value):
    return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def read_lines(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def envfile():
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key, value)


envfile()


@dataclass(frozen=True)
class Settings:
    space: str = "live"
    config: str = "baseline"
    domain: str = "http://127.0.0.1:18082"
    model_url: str = "http://127.0.0.1:18083/v1"
    corpus: str = "main"

    @classmethod
    def environment(cls):
        return cls(
            config=os.getenv("CONFIG", "baseline"),
            domain=os.getenv("DOMAIN_URL", cls.domain),
            model_url=os.getenv("LLM_URL", cls.model_url),
        )


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Message(Strict):
    text: str = Field(min_length=1, max_length=900)
    idempotency_key: str = Field(min_length=1, max_length=100)


class Key(Strict):
    idempotency_key: str = Field(min_length=1, max_length=100)


class Fact(Strict):
    value: str = Field(min_length=1, max_length=300)


def identity(authorization: str = Header(default="")):
    scheme, _, supplied = authorization.partition(" ")
    if scheme.lower() == "bearer" and supplied and supplied.isascii():
        for name, info in IDENTITIES.items():
            token = os.getenv("TOKEN_" + name.upper())
            if token and hmac.compare_digest(token, supplied):
                return info
    raise HTTPException(401, "Недействительный токен")


def connection():
    return psycopg2.connect(
        os.environ["DATABASE_URL"],
        connect_timeout=3,
        options="-c statement_timeout=5000 -c lock_timeout=3000",
        cursor_factory=RealDictCursor,
    )


@contextmanager
def tx():
    db = connection()
    try:
        with db, db.cursor() as cur:
            yield cur
    finally:
        db.close()


def rows(sql, args=()):
    with tx() as cur:
        cur.execute(sql, args)
        return [dict(row) for row in cur.fetchall()]


def execute(sql, args=()):
    with tx() as cur:
        cur.execute(sql, args)


def schema():
    execute((ROOT / "nimbus/schema.sql").read_text(encoding="utf-8"))


def secret_clean(value):
    text = dump(value)
    for name in (
        "LLM_API_KEY",
        "DOMAIN_SECRET",
        *("TOKEN_" + u.upper() for u in IDENTITIES),
    ):
        secret = os.getenv(name)
        if secret:
            text = text.replace(secret, "[redacted]")
    return json.loads(re.sub(r"(?i)bearer [a-z0-9._~-]+", "Bearer [redacted]", text))
