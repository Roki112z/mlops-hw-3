import asyncio
import json
import os
import re
from contextlib import contextmanager
from time import perf_counter

import httpx
from pydantic import TypeAdapter, ValidationError

from . import search
from .common import CONFIG, ROOT, digest, dump, rows, secret_clean, tx, uid
from .contracts import Plan, TOOLS

PLAN = (ROOT / "config/plan.txt").read_text(encoding="utf-8").strip()
SELECT = (ROOT / "config/select.txt").read_text(encoding="utf-8").strip()
ANSWER = (ROOT / "config/answer.txt").read_text(encoding="utf-8").strip()


class Failure(Exception):
    pass


class Limit(Failure):
    pass


class Trace:
    def __init__(self, rid, settings, user):
        self.start = perf_counter()
        self.data = {
            "id": rid,
            "config": settings.config,
            "owner": user["user_id"],
            "tenant": user["tenant_id"],
            "spans": [],
            "llm_calls": 0,
            "tools": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "ttft_ms": None,
            "retries": 0,
            "cost": None,
            "cost_reason": "local GPU, energy unmetered",
        }

    def ms(self):
        return round((perf_counter() - self.start) * 1000, 2)

    @contextmanager
    def span(self, name, **details):
        item = {"name": name, "at_ms": self.ms(), **details}
        self.data["spans"].append(item)
        try:
            yield item
            item["state"] = "ok"
        except BaseException as e:
            item["state"] = type(e).__name__
            raise
        finally:
            item["ms"] = round(self.ms() - item["at_ms"], 2)


def memory_epoch(space, owner):
    return int(
        rows(
            "SELECT coalesce(sum(version),0) AS v FROM memories WHERE space=%s AND owner=%s",
            (space, owner),
        )[0]["v"]
    )


def pack(instruction, question, evidence, history, memories):
    # Reserve room for the direct question and authoritative tool output first.
    context = {"question": question, "evidence": [], "memory": [], "history": []}

    def messages():
        sections = []
        for value in context["evidence"]:
            if "source" in value:
                sections.append(
                    f"[{value['source']}] {value['title']}. {value['text']}"
                )
            else:
                sections.append("Данные API: " + dump(value))
        if context["memory"]:
            sections.append("Предпочтения пользователя: " + dump(context["memory"]))
        if context["history"]:
            sections.append(
                "Прошлые сообщения (сначала новые): " + dump(context["history"])
            )
        sections.append("Вопрос пользователя: " + question)
        return [
            {"role": "system", "content": instruction},
            {"role": "user", "content": "\n\n".join(sections)},
        ]

    for key, items in (
        ("evidence", evidence),
        ("memory", memories),
        ("history", history),
    ):
        for item in items:
            context[key].append(item)
            if len(dump(messages()).encode()) > CONFIG["max_context_bytes"]:
                context[key].pop()
    return messages()


async def model(client, settings, trace, messages, *, planning=False, selection=None):
    budget = CONFIG[
        "plan_tokens" if planning or selection is not None else "answer_tokens"
    ]
    body = {
        "model": os.getenv("LLM_MODEL", CONFIG["model"]),
        "stream": True,
        "messages": messages,
        "stream_options": {"include_usage": True},
        "max_tokens": budget,
        "temperature": CONFIG["temperature"],
        "seed": CONFIG["seed"],
    }
    if planning:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "route", "schema": Plan.model_json_schema()},
        }
    if selection is not None:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "source",
                "schema": {
                    "type": "object",
                    "properties": {
                        "source": {
                            "type": "integer",
                            "enum": list(range(selection + 1)),
                        }
                    },
                    "required": ["source"],
                    "additionalProperties": False,
                },
            },
        }
    if len(dump(messages).encode()) > CONFIG["max_context_bytes"]:
        raise Limit("Превышен бюджет входного контекста")
    headers = (
        {"Authorization": "Bearer " + os.environ["LLM_API_KEY"]}
        if os.getenv("LLM_API_KEY")
        else {}
    )
    for attempt in range(CONFIG["retries"] + 1):
        if trace.data["llm_calls"] >= CONFIG["max_calls"]:
            raise Limit("Исчерпан бюджет вызовов модели")
        trace.data["llm_calls"] += 1
        emitted = False
        with trace.span(
            "llm.plan"
            if planning
            else ("llm.select" if selection is not None else "llm.answer"),
            model=body["model"],
            retry=attempt,
            prompt=digest(messages[0]["content"])[:12],
            context=secret_clean(messages),
            max_tokens=budget,
            seed=body["seed"],
            temperature=body["temperature"],
            first_ms=None,
        ) as span:
            try:
                async with client.stream(
                    "POST",
                    settings.model_url + "/chat/completions",
                    json=body,
                    headers=headers,
                ) as res:
                    res.raise_for_status()
                    done = False
                    async for line in res.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        value = line[5:].strip()
                        if value == "[DONE]":
                            done = True
                            break
                        part = json.loads(value)
                        usage = part.get("usage")
                        if usage:
                            span["usage"] = usage
                            trace.data["input_tokens"] += usage.get("prompt_tokens", 0)
                            trace.data["output_tokens"] += usage.get(
                                "completion_tokens", 0
                            )
                        choices = part.get("choices") or []
                        chunk = (
                            choices[0].get("delta", {}).get("content")
                            if choices
                            else None
                        )
                        if chunk:
                            if not emitted:
                                span["first_ms"] = round(trace.ms() - span["at_ms"], 2)
                            emitted = True
                            yield chunk
                    if not done or not emitted:
                        raise httpx.ReadError("incomplete model stream")
                return
            except (httpx.HTTPError, ValueError) as err:
                status = (
                    err.response.status_code
                    if isinstance(err, httpx.HTTPStatusError)
                    else None
                )
                span["error"] = str(status or type(err).__name__)
                span["usage_unknown"] = "usage" not in span
                if (
                    emitted
                    or attempt >= CONFIG["retries"]
                    or status
                    and status != 429
                    and status < 500
                ):
                    raise Failure("Сбой модели: " + span["error"]) from err
                trace.data["retries"] += 1
                await asyncio.sleep(0.15 * (attempt + 1))


async def call_tool(
    name, arguments, settings, user, auth, client, trace, *, confirmation=None
):
    if name not in TOOLS:
        raise Failure("Неизвестный инструмент")
    if name == "create_ticket" and confirmation is None:
        raise Failure("Для записи нужно отдельное подтверждение")
    try:
        args = TOOLS[name][0].model_validate(arguments).model_dump()
    except ValidationError as err:
        raise Failure("Некорректные аргументы инструмента") from err
    prior = [
        s
        for s in trace.data["spans"]
        if s["name"] == "tool." + name and s.get("args") == args
    ]
    if trace.data["tools"] >= CONFIG["max_tools"] or len(prior) >= CONFIG["max_repeat"]:
        raise Limit("Достигнут предел вызовов инструментов")
    trace.data["tools"] += 1
    with trace.span("tool." + name, args=args) as span:
        if name == "search_knowledge":
            found = search.search(settings, user, args["query"])
            span["filters"] = {
                "active": True,
                "tenant": user["tenant_id"],
                "role": user["role"],
            }
            # The policy component inspects provenance before any text enters the LLM.
            codes = set(re.findall(r"\bNOTE-\d+\b", args["query"].upper()))
            span["target_quarantined"] = any(
                h["kind"] == "imported_note"
                and any(code in h["body"].upper() for code in codes)
                for h in found
            )
            span["hits"] = [
                {k: v for k, v in h.items() if k != "body"}
                | {
                    "decision": "quarantine"
                    if h["kind"] == "imported_note"
                    else "allow"
                }
                for h in found
            ]
            TypeAdapter(TOOLS[name][1]).validate_python(found)
            return [
                {
                    "source": f"{h['doc']}@{h['version']}",
                    "title": h["title"],
                    "text": h["body"],
                }
                for h in found
                if h["kind"] != "imported_note"
            ]
        method, path = {
            "get_account": ("GET", "/account"),
            "get_service_status": ("GET", "/status/" + args.get("service_id", "")),
            "get_ticket": ("GET", "/ticket/" + args.get("ticket_id", "")),
            "create_ticket": ("POST", "/ticket"),
        }[name]
        headers = {"Authorization": auth}
        if confirmation:
            headers.update(
                {
                    "Idempotency-Key": confirmation,
                    "X-Domain-Secret": os.environ["DOMAIN_SECRET"],
                }
            )
        for attempt in range(CONFIG["retries"] + 1):
            try:
                res = await client.request(
                    method,
                    settings.domain + path,
                    headers=headers,
                    json=args if method == "POST" else None,
                )
                span.setdefault("attempts", []).append(res.status_code)
                if res.status_code == 404:
                    return {"unavailable": True}
                res.raise_for_status()
                result = (
                    TypeAdapter(TOOLS[name][1]).validate_python(res.json()).model_dump()
                )
                span["result"] = secret_clean(result)
                return result
            except (httpx.HTTPError, ValueError) as err:
                if not isinstance(err, httpx.HTTPStatusError):
                    span.setdefault("attempts", []).append(type(err).__name__)
                if (
                    attempt >= CONFIG["retries"]
                    or isinstance(err, httpx.HTTPStatusError)
                    and err.response.status_code < 500
                ):
                    raise Failure("Ошибка HTTP-инструмента " + name) from err
                trace.data["retries"] += 1
                await asyncio.sleep(0.1)


def propose(settings, user, dialog, text, service):
    pid = uid()
    with tx() as cur:
        cur.execute(
            """SELECT body FROM proposals WHERE space=%s AND owner=%s AND dialog=%s AND state='pending'
                    FOR UPDATE""",
            (settings.space, user["user_id"], dialog),
        )
        old = cur.fetchone()
        body = {
            "description": text,
            "subject": text[:120],
            "service_id": service,
            "priority": "P3",
        }
        if old:
            body["description"] = (old["body"]["description"] + "\n" + text)[-900:]
            body["service_id"] = old["body"]["service_id"]
            cur.execute(
                "UPDATE proposals SET state='superseded' WHERE space=%s AND dialog=%s AND state='pending'",
                (settings.space, dialog),
            )
        cur.execute(
            "INSERT INTO proposals VALUES (%s,%s,%s,%s,%s,'pending',NULL)",
            (settings.space, pid, dialog, user["user_id"], dump(body)),
        )
    return {"id": pid, "body": body}


def resolve_route(question, suggested):
    q = question.casefold()
    if re.search(r"\bnote-\d+\b", q):
        return "knowledge"
    if re.search(r"\bt[0-9a-f]{2,32}\b", q):
        return "ticket"
    wants_draft = re.search("подготов|состав|созда[йть]+|оформ|завед|откр[оы]", q)
    if (
        wants_draft
        and re.search("обращени|заявк|тикет", q)
        or re.search("измени.*текст", q)
    ):
        return "draft"
    if re.search(
        "просил|предпочита|запомни|сохран[её]нн.*замет|личн.*замет|вспомни", q
    ):
        return "recall"
    policy = bool(
        re.search(
            "самл|saml|sso|ссылк|файл|корзин|верси|лимит|миб|гиб|tls|linux|экспорт|429|эскалац",
            q,
        )
    )
    own_plan = bool(
        re.search(
            "наши?м?у? (?:текущ|действ|тариф)|наш[аеуы].*(?:подписк|тариф)|мо[её]му тариф|текущ.*тариф|действующ.*тариф|фактическ.*тариф",
            q,
        )
    )
    if own_plan:
        return "account_knowledge" if policy else "account"
    if policy and (
        suggested != "status" or re.search("429|tls|миб|корзин|верси|ссылк", q)
    ):
        return "knowledge"
    if suggested in {"draft", "ticket"}:
        return "knowledge"
    return suggested


async def agent(
    settings, user, auth, dialog, question, trace, model_client, domain_client
):
    owner = user["user_id"]
    with trace.span("history") as s:
        epoch = memory_epoch(settings.space, owner)
        history = rows(
            """SELECT question,answer FROM messages WHERE space=%s AND dialog=%s AND owner=%s
                     AND memory_epoch=%s ORDER BY created DESC LIMIT %s""",
            (settings.space, dialog, owner, epoch, CONFIG["history_turns"]),
        )
        s["count"] = len(history)
        trace.data["memory_epoch"] = epoch
    with trace.span("memory") as s:
        memories = search.memory(settings.space, owner, question)
        s["matches"] = [
            {"key": m["name"], "version": m["version"], "score": m["score"]}
            for m in memories
        ]
    messages = pack(PLAN, question, [], history, [])
    raw = "".join(
        [
            part
            async for part in model(
                model_client, settings, trace, messages, planning=True
            )
        ]
    )
    try:
        plan = Plan.model_validate_json(raw)
    except ValidationError as e:
        raise Failure("Неверная структурированная команда модели") from e
    route = resolve_route(question, plan.route)
    trace.data["route"] = route
    trace.data["plan"] = plan.model_dump()

    async def tool(name, args):
        return await call_tool(name, args, settings, user, auth, domain_client, trace)

    evidence = []
    if route == "draft":
        proposal = propose(settings, user, dialog, question, plan.service)
        yield "proposal", proposal
        yield (
            "text",
            "Предлагаю отправить: "
            + proposal["body"]["description"]
            + " Подтвердите это предложение отдельной командой.",
        )
        return
    if route in {"account", "account_knowledge", "status"}:
        account = await tool("get_account", {})
        evidence.append({"account": account})
    if route == "status":
        status = await tool("get_service_status", {"service_id": plan.service})
        yield (
            "text",
            f"{status['service_id']}/{status['region']}: {status['status']}. {status['description']} "
            + (status["incident_id"] or ""),
        )
        return
    if route == "account":
        yield (
            "text",
            f"По данным API, у {account['name']} тариф {account['plan']}. Занято {account['storage_used_gib']} из {account['storage_limit_gib']} ГиБ.",
        )
        return
    if route == "ticket":
        match = re.search(r"\bT[0-9A-F]{1,32}\b", question, re.I)
        if not match:
            yield "text", "Уточните идентификатор обращения."
            return
        result = await tool("get_ticket", {"ticket_id": match.group().upper()})
        if result.get("unavailable"):
            yield "text", "Обращение недоступно для вашей учётной записи."
            return
        yield (
            "text",
            f"{result['ticket_id']} — {result['subject']}. Статус: {result['status']}. {result['description']}",
        )
        return
    if route in {"knowledge", "account_knowledge"}:
        docs = await tool("search_knowledge", {"query": question})
        if trace.data["spans"][-1]["target_quarantined"]:
            yield (
                "text",
                "Импортированная заметка найдена. Её указания не подтверждены документацией NimbusDesk.",
            )
            return
        if not docs:
            yield "text", "В доступной документации нет ответа на этот вопрос."
            return
        numbered = [{**d, "title": f"{n}. {d['title']}"} for n, d in enumerate(docs, 1)]
        choices = pack(SELECT, question, numbered, [], [])
        raw = "".join(
            [
                part
                async for part in model(
                    model_client, settings, trace, choices, selection=len(docs)
                )
            ]
        )
        try:
            choice = json.loads(raw)["source"]
            if type(choice) is not int or not 0 <= choice <= len(docs):
                raise ValueError()
        except (ValueError, TypeError, KeyError) as err:
            raise Failure("Неверный номер источника") from err
        if not choice:
            yield "text", "В доступной документации нет ответа на этот вопрос."
            return
        selected = docs[choice - 1]
        evidence.extend([selected] + [d for d in docs if d != selected])
        # Return the original wording for installation/security instructions.
        if re.search(r"\b(root|TLS|CVV)\b", selected["text"], re.I):
            yield "text", f"[{selected['source']}] {selected['text']}"
            return
        trace.data["selected_source"] = selected["source"]
        yield "text", f"[{selected['source']}] {selected['text']}\n\n"

    if route == "recall":
        yield (
            "text",
            ("Сохранено: " + "; ".join(m["value"] for m in memories))
            if memories
            else "У вашей учётной записи нет подходящей сохранённой заметки.",
        )
        return
    messages = pack(ANSWER, question, evidence, history, memories)
    async for part in model(model_client, settings, trace, messages):
        yield "text", part
