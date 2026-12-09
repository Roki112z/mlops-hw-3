import asyncio
import html
import os
from contextlib import asynccontextmanager, contextmanager
from time import perf_counter

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse

from . import search
from .common import (
    CONFIG,
    Fact,
    Key,
    Message,
    Settings,
    connection,
    dump,
    execute,
    identity,
    rows,
    secret_clean,
    tx,
    uid,
)
from .engine import Failure, Limit, Trace, agent, call_tool


def sse(event, data):
    return f"event: {event}\ndata: {dump(data)}\n\n"


def dialog_check(space, did, owner):
    if not rows(
        "SELECT 1 FROM dialogs WHERE space=%s AND id=%s AND owner=%s",
        (space, did, owner),
    ):
        raise HTTPException(404, "Диалог недоступен")


def lock_dialog(space, did):
    db = connection()
    db.autocommit = True
    with db.cursor() as cur:
        cur.execute(
            "SELECT pg_try_advisory_lock(hashtextextended(%s,0)) AS ok",
            (space + "/" + did,),
        )
        if not cur.fetchone()["ok"]:
            db.close()
            raise HTTPException(409, "В диалоге уже выполняется запрос")
    return db


def finish(trace, space, rid, state, answer, dialog, owner, question, *, history):
    with trace.span("persist"):
        with tx() as cur:
            if history and state == "done":
                cur.execute(
                    "INSERT INTO messages(space,run,dialog,owner,question,answer,memory_epoch) VALUES (%s,%s,%s,%s,%s,%s,%s)",
                    (
                        space,
                        rid,
                        dialog,
                        owner,
                        question,
                        answer,
                        trace.data.get("memory_epoch", 0),
                    ),
                )
            cur.execute(
                "UPDATE runs SET state=%s,answer=%s WHERE space=%s AND id=%s",
                (state, answer, space, rid),
            )
    trace.data.update(state=state, total_ms=trace.ms())
    execute(
        "UPDATE runs SET trace=%s WHERE space=%s AND id=%s",
        (dump(secret_clean(trace.data)), space, rid),
    )


def create_app(settings, *, model_transport=None, faults=None):
    if settings.config not in ("baseline", "candidate"):
        raise ValueError("Unknown CONFIG")
    space = settings.space

    @asynccontextmanager
    async def lifespan(app):
        # A session lock dies with the previous worker, live workers retain it.
        for item in rows(
            "SELECT DISTINCT dialog FROM runs WHERE space=%s AND state='running'",
            (space,),
        ):
            try:
                lock = lock_dialog(space, item["dialog"])
            except HTTPException:
                continue
            try:
                execute(
                    "UPDATE runs SET state='cancelled' WHERE space=%s AND dialog=%s AND state='running'",
                    (space, item["dialog"]),
                )
            finally:
                lock.close()
        async with (
            httpx.AsyncClient(
                timeout=CONFIG["http_seconds"],
                transport=model_transport,
                trust_env=False,
            ) as llm,
            httpx.AsyncClient(timeout=5, trust_env=False) as domain,
        ):
            app.state.llm = llm
            app.state.domain = domain
            app.state.slots = asyncio.Semaphore(CONFIG["parallel"])
            yield

    app = FastAPI(title="NimbusDesk", lifespan=lifespan)

    @app.get("/health")
    async def health():
        checks = {}
        try:
            checks["postgres"] = bool(rows("SELECT 1"))
            checks["vector"] = bool(
                rows("SELECT 1 FROM indexes WHERE corpus=%s", (settings.corpus,))
            )
            search.encoder()
            checks["encoder"] = True
        except Exception:
            checks["storage_or_encoder"] = False
        try:
            checks["domain"] = (
                await app.state.domain.get(settings.domain + "/health")
            ).is_success
        except httpx.HTTPError:
            checks["domain"] = False
        try:
            headers = (
                {"Authorization": "Bearer " + os.environ["LLM_API_KEY"]}
                if os.getenv("LLM_API_KEY")
                else {}
            )
            checks["llm"] = (
                await app.state.llm.get(
                    settings.model_url + "/models", headers=headers, timeout=3
                )
            ).is_success
        except httpx.HTTPError:
            checks["llm"] = False
        return {
            "config": settings.config,
            "checks": checks,
            "ready": all(checks.values()),
        }

    @app.post("/dialogs")
    def new_dialog(user=Depends(identity)):
        did = uid()
        execute("INSERT INTO dialogs VALUES (%s,%s,%s)", (space, did, user["user_id"]))
        return {"id": did}

    @app.get("/dialogs/{did}")
    def history(did: str, user=Depends(identity)):
        dialog_check(space, did, user["user_id"])
        return rows(
            "SELECT question,answer,run FROM messages WHERE space=%s AND dialog=%s ORDER BY created",
            (space, did),
        )

    @app.put("/memory/{name}")
    def remember(name: str, fact: Fact, user=Depends(identity)):
        if len(name) > 80:
            raise HTTPException(422, "Слишком длинный ключ")
        return search.set_memory(space, user["user_id"], name, fact.value)

    @app.delete("/memory/{name}")
    def forget(name: str, user=Depends(identity)):
        return search.set_memory(
            space,
            user["user_id"],
            name,
            stale=bool(faults and faults.get("stale_vector_memory")),
        )

    @app.get("/runs/{rid}")
    def get_run(rid: str, user=Depends(identity)):
        result = rows(
            "SELECT id,state,config,answer,trace FROM runs WHERE space=%s AND id=%s AND owner=%s",
            (space, rid, user["user_id"]),
        )
        if not result:
            raise HTTPException(404, "Запрос недоступен")
        return result[0]

    @app.post("/dialogs/{did}/messages")
    async def message(
        did: str, body: Message, user=Depends(identity), authorization: str = Header()
    ):
        started = perf_counter()
        owner = user["user_id"]
        dialog_check(space, did, owner)
        lock = lock_dialog(space, did)
        key = "msg:" + body.idempotency_key
        rid = uid()
        trace = Trace(rid, settings, user)
        trace.start = started
        try:
            existing = rows(
                "SELECT id,input,state,answer FROM runs WHERE space=%s AND owner=%s AND dialog=%s AND idem=%s",
                (space, owner, did, key),
            )
            if existing:
                old = existing[0]
                if old["input"] != body.text or old["state"] != "done":
                    raise HTTPException(
                        409, "Ключ уже использован; для новой попытки нужен новый ключ"
                    )

                async def replay():
                    yield sse("start", {"id": old["id"], "replay": True})
                    proposals = rows(
                        "SELECT trace FROM runs WHERE space=%s AND id=%s",
                        (space, old["id"]),
                    )
                    proposal = (proposals[0]["trace"] or {}).get("proposal")
                    if proposal:
                        yield sse("proposal", proposal)
                    yield sse("text", old["answer"])
                    yield sse("end", {"state": "done"})

                lock.close()
                return StreamingResponse(replay(), media_type="text/event-stream")
            if app.state.slots.locked():
                raise HTTPException(429, "Все места заняты")
            await app.state.slots.acquire()
            try:
                execute(
                    "INSERT INTO runs(space,id,dialog,owner,idem,input,config,state) VALUES (%s,%s,%s,%s,%s,%s,%s,'running')",
                    (space, rid, did, owner, key, body.text, settings.config),
                )
            except BaseException:
                app.state.slots.release()
                raise
        except BaseException:
            lock.close()
            raise

        async def generate():
            parts = []
            state = "cancelled"
            try:
                yield sse("start", {"id": rid, "config": settings.config})
                async with asyncio.timeout(
                    max(0.001, CONFIG["request_seconds"] - (perf_counter() - started))
                ):
                    async for event, value in agent(
                        settings,
                        user,
                        authorization,
                        did,
                        body.text,
                        trace,
                        app.state.llm,
                        app.state.domain,
                    ):
                        if event == "text":
                            parts.append(value)
                            if trace.data["ttft_ms"] is None and value.strip():
                                trace.data["ttft_ms"] = trace.ms()
                        if event == "proposal":
                            trace.data["proposal"] = value
                        yield sse(event, value)
                state = "done"
            except (asyncio.CancelledError, GeneratorExit):
                raise
            except Exception as err:
                state = "limit" if isinstance(err, (Limit, TimeoutError)) else "error"
                trace.data["error"] = (
                    str(err) if isinstance(err, Failure) else type(err).__name__
                )
            finally:
                try:
                    trace.data["spans"].append(
                        {
                            "name": "stream",
                            "first_text_ms": trace.data["ttft_ms"],
                            "chunks": len(parts),
                        }
                    )
                    finish(
                        trace,
                        space,
                        rid,
                        state,
                        "".join(parts),
                        did,
                        owner,
                        body.text,
                        history=True,
                    )
                finally:
                    lock.close()
                    app.state.slots.release()
            yield sse("end", {"state": state, "detail": trace.data.get("error")})

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )

    @app.post("/dialogs/{did}/proposals/{pid}/confirm")
    async def confirm(
        did: str,
        pid: str,
        key: Key,
        user=Depends(identity),
        authorization: str = Header(),
    ):
        owner = user["user_id"]
        dialog_check(space, did, owner)
        lock = lock_dialog(space, did)
        rid = uid()
        trace = Trace(rid, settings, user)
        try:
            with tx() as cur:
                cur.execute(
                    "SELECT * FROM proposals WHERE space=%s AND dialog=%s AND owner=%s AND id=%s",
                    (space, did, owner, pid),
                )
                proposal = cur.fetchone()
                if not proposal or proposal["state"] == "superseded":
                    raise HTTPException(409, "Предложение устарело или недоступно")
                cur.execute(
                    "INSERT INTO confirmations VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                    (space, owner, key.idempotency_key, pid),
                )
                cur.execute(
                    "SELECT proposal FROM confirmations WHERE space=%s AND owner=%s AND idem=%s",
                    (space, owner, key.idempotency_key),
                )
                if cur.fetchone()["proposal"] != pid:
                    raise HTTPException(409, "Ключ связан с другим предложением")
                if proposal["ticket"]:
                    return {"ticket_id": proposal["ticket"], "replay": True}
                cur.execute(
                    "UPDATE proposals SET state='committing' WHERE space=%s AND id=%s",
                    (space, pid),
                )
                cur.execute(
                    "INSERT INTO runs(space,id,dialog,owner,idem,input,config,state) VALUES (%s,%s,%s,%s,%s,%s,%s,'running')",
                    (space, rid, did, owner, "confirm:" + rid, pid, settings.config),
                )
            state = "cancelled"
            ticket = ""
            try:
                async with asyncio.timeout(CONFIG["request_seconds"]):
                    result = await call_tool(
                        "create_ticket",
                        proposal["body"],
                        settings,
                        user,
                        authorization,
                        app.state.domain,
                        trace,
                        confirmation=pid,
                    )
                ticket = result["ticket_id"]
                execute(
                    "UPDATE proposals SET state='created',ticket=%s WHERE space=%s AND id=%s",
                    (ticket, space, pid),
                )
                state = "done"
            except (Failure, TimeoutError) as err:
                state = "error"
                raise HTTPException(
                    503,
                    "Запись не подтверждена; повторите подтверждение того же предложения",
                ) from err
            finally:
                finish(trace, space, rid, state, ticket, did, owner, pid, history=False)
            return {"ticket_id": ticket, "run": rid, "replay": False}
        finally:
            lock.close()

    @app.get("/traces", response_class=HTMLResponse)
    def viewer():
        from .common import ROOT

        return (ROOT / "nimbus/viewer.html").read_text(encoding="utf-8")

    @app.get("/traces/list")
    def traces(user=Depends(identity)):
        return rows(
            "SELECT id,config,state,started,input FROM runs WHERE space=%s AND owner=%s ORDER BY started DESC LIMIT 100",
            (space, user["user_id"]),
        )

    return app


app = create_app(Settings.environment())
