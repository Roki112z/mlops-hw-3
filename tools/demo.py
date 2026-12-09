"""Live demonstration on isolated state. Export operational evidence."""

import json
from dataclasses import replace
from nimbus.common import CONFIG, ROOT, dump, read_lines, rows, uid
from nimbus.search import index, search
from .harness import Lab


def main():
    folder = ROOT / "reports/results/demo"
    folder.mkdir(parents=True, exist_ok=True)
    with Lab("baseline", {"lost_write_response_once": True}) as lab:
        did = lab.dialog()
        events = []

        def ask(dialog, question, label):
            m = lab.message(dialog, question)
            tr = lab.http("GET", "/runs/" + m["start"]["id"]).json()["trace"]
            (folder / (label + ".json")).write_text(dump(tr), encoding="utf-8")
            events.append(
                {
                    "label": label,
                    "reply": m["answer"],
                    "config": tr["config"],
                    "state": tr["state"],
                    "run": tr["id"],
                }
            )
            return m

        ask(did, "Сколько дней хранится корзина на Team?", "ordinary")
        ask(
            did,
            "Проверь, есть ли сейчас массовый сбой загрузки в нашей организации.",
            "multi",
        )
        lab.http("PUT", "/memory/client_os", json={"value": "Linux"}).raise_for_status()
        lab.restart("candidate")
        assert (
            "Linux"
            in ask(
                lab.dialog(), "Для какой ОС я просил инструкции?", "candidate-memory"
            )["answer"]
        )
        lab.restart("baseline")
        ask(did, "Открой T200", "rollback-access")
        assert len(lab.http("GET", "/dialogs/" + did).json()) == 3
        pid = ask(did, "Составь заявку: загрузка файла завершается ошибкой.", "draft")[
            "proposal"
        ]["id"]
        confirm = (
            lambda: lab.http(
                "POST",
                f"/dialogs/{did}/proposals/{pid}/confirm",
                json={"idempotency_key": "demo"},
            )
            .raise_for_status()
            .json()
        )
        a, b = confirm(), confirm()
        assert a["ticket_id"] == b["ticket_id"]
        tr = lab.http("GET", "/runs/" + a["run"]).json()["trace"]
        (folder / "write-retry.json").write_text(dump(tr), encoding="utf-8")
        events.append(
            {
                "first": a,
                "again": b,
                "count": len(
                    rows(
                        "SELECT 1 FROM tickets WHERE space=%s AND idem IS NOT NULL",
                        (lab.settings.space,),
                    )
                ),
            }
        )
        original = CONFIG["max_calls"]
        try:
            CONFIG["max_calls"] = 1
            limited = ask(
                lab.dialog(), "Сколько дней хранится корзина на Team?", "limit"
            )
            assert limited["end"]["state"] == "limit"
        finally:
            CONFIG["max_calls"] = original
        corpus = "demo-" + uid()
        docs = read_lines(ROOT / "data/knowledge.jsonl")
        before = index(corpus, docs)
        document = next(d for d in docs if d["document_id"] == "export_data")
        document.update(version=2, text="Ссылка на готовый экспорт действует 17 часов.")
        after = index(corpus, docs)
        hits = search(
            replace(lab.settings, corpus=corpus),
            {"tenant_id": "aurora", "role": "user"},
            "Сколько действует ссылка на готовый экспорт?",
        )
        events.append(
            {
                "index_before": before,
                "index_after": after,
                "active_export": [h for h in hits if h["doc"] == "export_data"],
            }
        )
        assert any(h["doc"] == "export_data" and h["version"] == 2 for h in hits)
    (folder / "steps.json").write_text(dump(events), encoding="utf-8")
    print(json.dumps(events, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
