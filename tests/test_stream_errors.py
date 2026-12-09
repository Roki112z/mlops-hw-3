import asyncio
import json
import httpx
import pytest

from nimbus.common import CONFIG, dump, schema
from nimbus.search import index
from tools.harness import Lab
from test_nimbus import Simulator


class BrokenAnswer(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield (
            "data: "
            + dump({"choices": [{"delta": {"content": "Часть ответа"}}]})
            + "\n\n"
        ).encode()
        raise httpx.ReadError("controlled mid-generation disconnect")


def test_partial_generation_is_terminal():
    schema()
    index()
    normal = Simulator()

    async def provider(request):
        if "response_format" in json.loads(request.content):
            return await normal(request)
        return httpx.Response(200, stream=BrokenAnswer())

    with Lab("baseline", transport=httpx.MockTransport(provider)) as env:
        did = env.dialog()
        response = env.message(did, "Сколько дней хранится корзина?", key="partial")
        assert "Часть ответа" in response["answer"]
        assert response["end"]["state"] == "error"
        trace = env.http("GET", "/runs/" + response["start"]["id"]).json()["trace"]
        assert sum(s["name"] == "llm.answer" for s in trace["spans"]) == 1
        assert env.http("GET", "/dialogs/" + did).json() == []
        assert (
            env.http(
                "POST",
                f"/dialogs/{did}/messages",
                json={
                    "text": "Сколько дней хранится корзина?",
                    "idempotency_key": "partial",
                },
            ).status_code
            == 409
        )


def test_request_deadline(monkeypatch):
    schema()
    index()
    monkeypatch.setitem(CONFIG, "request_seconds", 0.5)

    async def blocked(request):
        await asyncio.sleep(4)
        return httpx.Response(503)

    with Lab("baseline", transport=httpx.MockTransport(blocked)) as env:
        did = env.dialog()
        result = env.message(did, "Вопрос")
        assert result["end"]["state"] == "limit"
        assert not env.http("GET", "/dialogs/" + did).json()
