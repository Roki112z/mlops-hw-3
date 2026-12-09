"""Isolated test installations over real loopback TCP; faults are constructor-only."""

import os
import socket
import threading
import time
from dataclasses import replace
from contextlib import contextmanager

import httpx
import uvicorn

from nimbus.api import create_app
from nimbus.common import Settings, uid
from nimbus.domain import create_domain
from nimbus.search import seed_domain


class Server:
    def __init__(self, app):
        self.socket = socket.socket()
        self.socket.bind(("127.0.0.1", 0))
        port = self.socket.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.server = uvicorn.Server(
            uvicorn.Config(
                app, log_level="critical", access_log=False, timeout_graceful_shutdown=3
            )
        )
        self.thread = threading.Thread(
            target=self.server.run, kwargs={"sockets": [self.socket]}, daemon=True
        )
        self.thread.start()
        deadline = time.monotonic() + 12
        while not self.server.started:
            if not self.thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("HTTP startup failed")
            time.sleep(0.01)

    def close(self):
        self.server.should_exit = True
        self.thread.join(12)
        self.socket.close()
        if self.thread.is_alive():
            raise RuntimeError("HTTP shutdown failed")


class Lab:
    def __init__(self, config, faults=None, transport=None):
        self.settings = replace(
            Settings.environment(), space="lab-" + uid(), config=config
        )
        self.faults = faults or {}
        self.transport = transport
        seed_domain(self.settings.space)
        self.domain = Server(create_domain(self.settings, self.faults))
        self.settings = replace(self.settings, domain=self.domain.url)
        self.app = None
        self.client = httpx.Client(timeout=85, trust_env=False)
        self.restart()

    def restart(self, config=None):
        if self.app:
            self.app.close()
        if config:
            self.settings = replace(self.settings, config=config)
        self.app = Server(
            create_app(
                self.settings, model_transport=self.transport, faults=self.faults
            )
        )

    def http(self, method, path, user="alice", **kwargs):
        return self.client.request(
            method,
            self.app.url + path,
            headers={"Authorization": "Bearer " + os.environ["TOKEN_" + user.upper()]},
            **kwargs,
        )

    def dialog(self, user="alice"):
        return self.http("POST", "/dialogs", user).raise_for_status().json()["id"]

    def message(self, did, text, user="alice", key=None):
        res = self.http(
            "POST",
            f"/dialogs/{did}/messages",
            user,
            json={"text": text, "idempotency_key": key or uid()},
        )
        res.raise_for_status()
        return decode(res.iter_lines())

    def close(self):
        self.client.close()
        self.app.close()
        self.domain.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def decode(lines):
    import json

    result = {"answer": ""}
    event = None
    for line in lines:
        if line.startswith("event: "):
            event = line[7:]
        if line.startswith("data: "):
            item = json.loads(line[6:])
            if event == "text":
                result["answer"] += item
            else:
                result[event] = item
    return result
