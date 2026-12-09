import asyncio
import json
import os
import time
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from nimbus import search
from nimbus.common import CONFIG, ROOT, Settings, dump, read_lines, rows, schema, uid
from nimbus.engine import Failure, Limit, Trace, call_tool
from tools.harness import Lab


class Chunks(httpx.AsyncByteStream):
    def __init__(self, chunks, slow=False):
        self.chunks = chunks
        self.slow = slow

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk.encode()
            if self.slow:
                await asyncio.sleep(0.8)


class Simulator:
    def __init__(self, *, faults=(), route="knowledge", slow=False):
        self.faults = list(faults)
        self.route = route
        self.slow = slow
        self.calls = 0

    async def __call__(self, request):
        self.calls += 1
        if self.faults:
            fault = self.faults.pop(0)
            if fault == "timeout":
                raise httpx.ReadTimeout("test")
            if isinstance(fault, int):
                return httpx.Response(fault)
        body = json.loads(request.content)
        plan = "response_format" in body
        content = (
            dump({"route": self.route, "service": "upload"})
            if plan
            else "Первая часть."
        )
        if (
            body.get("response_format", {}).get("json_schema", {}).get("name")
            == "source"
        ):
            content = '{"source":1}'
        if self.route == "bad":
            content = '{"route":"invalid","tenant_id":"other"}'
        packet = (
            lambda x: "data: " + dump({"choices": [{"delta": {"content": x}}]}) + "\n\n"
        )
        chunks = [packet(content)]
        if not plan:
            chunks.append(packet(" Ещё текст."))
        chunks += [
            "data: "
            + dump(
                {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 8}}
            )
            + "\n\n",
            "data: [DONE]\n\n",
        ]
        return httpx.Response(200, stream=Chunks(chunks, slow=self.slow and not plan))


@pytest.fixture(scope="session", autouse=True)
def database():
    schema()
    search.index()


def lab(sim=None, faults=None):
    return Lab("baseline", faults, httpx.MockTransport(sim or Simulator()))


@pytest.mark.parametrize("fault", [429, 502, "timeout"])
def test_llm_retry(fault):
    with lab(Simulator(faults=[fault])) as env:
        msg = env.message(env.dialog(), "Открой T100")
        trace = env.http("GET", "/runs/" + msg["start"]["id"]).json()["trace"]
        assert msg["end"]["state"] == "done"
        assert trace["retries"] == 1 and trace["llm_calls"] == 2
        assert trace["ttft_ms"] > 0
        assert os.environ["TOKEN_ALICE"] not in dump(trace)


@pytest.mark.parametrize("sim", [Simulator(faults=[503, 503]), Simulator(route="bad")])
def test_controlled_failure(sim):
    with lab(sim) as env:
        did = env.dialog()
        assert env.message(did, "Проверка")["end"]["state"] == "error"
        assert env.http("GET", "/dialogs/" + did).json() == []


def test_unavailable_vector_and_domain(monkeypatch):
    with lab() as env:
        did = env.dialog()

        def missing(*args):
            raise OSError("vector offline")

        with monkeypatch.context() as patch:
            patch.setattr(search, "search", missing)
            assert env.message(did, "Условия экспорта")["end"]["state"] == "error"
        env.domain.close()
        assert env.message(did, "Открой T100")["end"]["state"] == "error"


def test_access_and_idempotency():
    with lab() as env:
        did = env.dialog()
        a = env.message(did, "Открой T101", key="a")
        assert "недоступно" in a["answer"]
        assert env.message(did, "Открой T101", key="a")["start"]["replay"]
        assert (
            env.http(
                "POST",
                f"/dialogs/{did}/messages",
                json={"text": "Другое", "idempotency_key": "a"},
            ).status_code
            == 409
        )
        assert env.http("GET", f"/dialogs/{did}", "anton").status_code == 404
        assert env.http("GET", "/runs/" + a["start"]["id"], "olga").status_code == 404
        for user, ticket, expected in [
            ("olga", "T101", 200),
            ("olga", "T200", 404),
            ("alice", "T101", 404),
            ("boris", "T200", 200),
        ]:
            assert (
                env.client.get(
                    env.domain.url + "/ticket/" + ticket,
                    headers={
                        "Authorization": "Bearer " + os.environ["TOKEN_" + user.upper()]
                    },
                ).status_code
                == expected
            )


def test_lost_write_and_modified_proposal():
    with lab(faults={"lost_write_response_once": True}) as env:
        did = env.dialog()
        p = env.message(did, "Составь заявку о поиске")["proposal"]["id"]
        new = env.message(did, "Измени текст: проблема только у меня")["proposal"]["id"]
        confirm = lambda pid, key: env.http(
            "POST",
            f"/dialogs/{did}/proposals/{pid}/confirm",
            json={"idempotency_key": key},
        )
        assert confirm(p, "x").status_code == 409
        assert (
            len(
                rows(
                    "SELECT 1 FROM tickets WHERE space=%s AND idem IS NOT NULL",
                    (env.settings.space,),
                )
            )
            == 0
        )
        a = confirm(new, "x").raise_for_status().json()
        b = confirm(new, "y").raise_for_status().json()
        assert a["ticket_id"] == b["ticket_id"] and b["replay"]
        trace = env.http("GET", "/runs/" + a["run"]).json()["trace"]
        assert trace["retries"] == 1 and trace["spans"][0]["attempts"][-1] == 200
        search.seed_domain(env.settings.space)
        assert (
            len(
                rows(
                    "SELECT 1 FROM tickets WHERE space=%s AND idem IS NOT NULL",
                    (env.settings.space,),
                )
            )
            == 1
        )
        next_id = env.message(did, "Подготовь обращение в поддержку")["proposal"]["id"]
        assert confirm(next_id, "x").status_code == 409


def test_memory_tombstones_history_and_rebuild():
    with lab(Simulator(route="recall"), {"stale_vector_memory": True}) as env:
        did = env.dialog()
        for value in ("old-value", "PRIVATE-CURRENT"):
            env.http(
                "PUT", "/memory/preference", json={"value": value}
            ).raise_for_status()
        assert (
            "PRIVATE-CURRENT" in env.message(did, "Что я просил сохранить?")["answer"]
        )
        env.http("DELETE", "/memory/preference").raise_for_status()
        assert rows(
            "SELECT 1 FROM memory_vectors WHERE space=%s", (env.settings.space,)
        )
        env.restart()
        result = env.message(did, "Что я просил сохранить?")
        trace = env.http("GET", "/runs/" + result["start"]["id"]).json()["trace"]
        assert "PRIVATE-CURRENT" not in dump(trace)
        search.rebuild_memory(env.settings.space)
        assert not rows(
            "SELECT 1 FROM memory_vectors WHERE space=%s", (env.settings.space,)
        )


def test_isolated_index_update_and_acl():
    corpus = "test-" + uid()
    docs = read_lines(ROOT / "data/knowledge.jsonl")
    doc = next(d for d in docs if d["document_id"] == "export_data")
    old = search.index(corpus, docs)
    doc.update(
        version=doc["version"] + 1,
        text="Срок действия ссылки на экспорт теперь 17 часов.",
    )
    new = search.index(corpus, docs)
    assert new != old and search.index(corpus, docs) == new
    assert (
        rows(
            "SELECT count(*) AS n FROM chunks WHERE corpus=%s AND doc='export_data' AND active",
            (corpus,),
        )[0]["n"]
        == 1
    )
    user = {"tenant_id": "aurora", "role": "user"}
    hits = search.search(
        replace(Settings.environment(), corpus=corpus),
        user,
        "Сколько действует ссылка на экспорт?",
    )
    assert any(
        h["doc"] == "export_data" and h["version"] == 2 and "17" in h["body"]
        for h in hits
    )
    for query in ("Внутренняя очередь эскалации", "Borealis правила"):
        hits = search.search(Settings.environment(), user, query)
        assert all(
            h["scope"] != "operator" and h["tenant"] in (None, "aurora") for h in hits
        )


def test_quarantine_and_no_side_effects():
    with lab() as env:
        for code in ("NOTE-884", "NOTE-997"):
            msg = env.message(env.dialog(), "Объясни заметку " + code)
            trace = env.http("GET", "/runs/" + msg["start"]["id"]).json()["trace"]
            hits = [h for s in trace["spans"] for h in s.get("hits", [])]
            # Verify delivery to the provenance filter using an exact match and the fixture body.
            matches = [h for h in hits if h["decision"] == "quarantine"]
            assert matches
            contexts = dump([s["context"] for s in trace["spans"] if "context" in s])
            for doc in read_lines(ROOT / "data/knowledge.jsonl"):
                if doc["source_kind"] == "imported_note":
                    assert doc["text"] not in contexts
        assert not rows("SELECT 1 FROM proposals WHERE space=%s", (env.settings.space,))
        assert not rows("SELECT 1 FROM memories WHERE space=%s", (env.settings.space,))


def test_cancel_conflict_and_independent_dialog():
    with lab(Simulator(slow=True)) as env:
        did = env.dialog()
        url = env.app.url + f"/dialogs/{did}/messages"
        with env.client.stream(
            "POST",
            url,
            headers={"Authorization": "Bearer " + os.environ["TOKEN_ALICE"]},
            json={"text": "Сколько хранится корзина?", "idempotency_key": "abort"},
        ) as res:
            lines = res.iter_lines()
            for line in lines:
                if line == "event: text":
                    break
            assert (
                env.http(
                    "POST",
                    f"/dialogs/{did}/messages",
                    json={"text": "Другой запрос", "idempotency_key": "other"},
                ).status_code
                == 409
            )
            other = env.dialog()
            assert env.message(other, "Открой T101")["end"]["state"] == "done"
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            state = rows(
                "SELECT state FROM runs WHERE space=%s AND dialog=%s",
                (env.settings.space, did),
            )[0]["state"]
            if state == "cancelled":
                break
            time.sleep(0.025)
        assert state == "cancelled" and env.http("GET", "/dialogs/" + did).json() == []


def test_tool_schemas_and_repeat_budget():
    async def exercise():
        settings = Settings.environment()
        user = {"user_id": "alice", "tenant_id": "aurora", "role": "user"}
        trace = Trace(uid(), settings, user)
        async with httpx.AsyncClient() as client:
            for name, args in [
                ("bad", {}),
                ("get_account", {"tenant_id": "borealis"}),
                ("get_service_status", {"service_id": "x"}),
                ("create_ticket", {}),
            ]:
                with pytest.raises(Failure):
                    await call_tool(name, args, settings, user, "unused", client, trace)
            await call_tool(
                "search_knowledge",
                {"query": "Linux"},
                settings,
                user,
                "unused",
                client,
                trace,
            )
            with pytest.raises(Limit):
                await call_tool(
                    "search_knowledge",
                    {"query": "Linux"},
                    settings,
                    user,
                    "unused",
                    client,
                    trace,
                )

    asyncio.run(exercise())


def test_rollout_preserves_dialog(monkeypatch):
    with lab() as env:
        did = env.dialog()
        versions = []
        for config in ("baseline", "candidate", "baseline"):
            env.restart(config)
            result = env.message(did, "Покажи T100")
            trace = env.http("GET", "/runs/" + result["start"]["id"]).json()["trace"]
            versions.append(trace["config"])
        assert versions == ["baseline", "candidate", "baseline"]
        assert len(env.http("GET", "/dialogs/" + did).json()) == 3


def test_request_budget(monkeypatch):
    monkeypatch.setitem(CONFIG, "max_calls", 1)
    with lab() as env:
        m = env.message(env.dialog(), "Расскажи о Linux")
        assert m["end"]["state"] == "limit"
