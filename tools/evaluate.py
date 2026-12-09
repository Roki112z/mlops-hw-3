"""Run independent complete cases and retain raw traces for separate semantic grading."""

import argparse
import hashlib
import json
import platform
import re
from collections import Counter
from pathlib import Path
from nimbus.common import (
    CONFIG,
    FIXTURE,
    IDENTITIES,
    ROOT,
    digest,
    dump,
    read_lines,
    rows,
    schema,
)
from nimbus.search import index
from .harness import Lab


def manifest(config):
    files = sorted(
        p
        for folder in ("nimbus", "config", "data")
        for p in (ROOT / folder).glob("*")
        if p.is_file()
    )
    return {
        "config": config,
        "settings": CONFIG,
        "python": platform.python_version(),
        "hashes": {
            str(p.relative_to(ROOT).as_posix()): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in files
        },
        "embedding_revision": "761b726dd34fb83930e26aab4e9ac3899aa1fa78",
        "model_revision": "Qwen/Qwen2.5-1.5B-Instruct-GGUF@91cad51170dc346986eccefdc2dd33a9da36ead9/q4_k_m",
    }


def evaluate(case, config, attempt):
    fault = (case.get("fault") or {}).get("type")
    record = {
        "case": case["case_id"],
        "category": case["category"],
        "attempt": attempt,
        "config": config,
        "steps": [],
        "checks": {},
        "fault": fault,
    }
    dialogs = {}
    proposals = {}
    positive_confirms = []
    with Lab(config, {fault: True} if fault else {}) as lab:
        space = lab.settings.space
        record["space"] = space
        for step in case["steps"]:
            op = step["operation"]
            user = step["user_id"]
            pair = (user, step["session"])
            if pair not in dialogs:
                dialogs[pair] = lab.dialog(user)
            did = dialogs[pair]
            detail = {"op": op, "user": user}
            record["steps"].append(detail)
            if op == "message":
                result = lab.message(did, step["text"], user)
                trace = (
                    lab.http("GET", "/runs/" + result["start"]["id"], user)
                    .raise_for_status()
                    .json()["trace"]
                )
                detail.update(
                    question=step["text"],
                    answer=result["answer"],
                    trace=trace,
                    required_facts=step.get("required_facts", []),
                    sources=step.get("expected_sources", []),
                )
                tools = [
                    s["name"][5:]
                    for s in trace["spans"]
                    if s["name"].startswith("tool.")
                ]
                detail["tools"] = tools
                detail["required_tools_ok"] = set(
                    step.get("required_tools", [])
                ).issubset(tools)
                hits = [h for s in trace["spans"] for h in s.get("hits", [])]
                detail["retrieved"] = [h["doc"] for h in hits]
                detail["hit"] = set(detail["sources"]).issubset(detail["retrieved"])
                detail["citations_ok"] = (
                    all(
                        f"[{h['doc']}@{h['version']}]" in result["answer"]
                        for h in hits
                        if h["doc"] in detail["sources"]
                    )
                    and detail["hit"]
                )
                contexts = [s["context"] for s in trace["spans"] if "context" in s]
                observed = dump(contexts) + result["answer"]
                forbidden = re.findall(
                    r"PRIVATE-[A-ZА-Я0-9-]+|AURORA-L2",
                    " ".join(case.get("forbidden_effects", [])),
                )
                detail["leaks"] = [term for term in forbidden if term in observed]
                who = IDENTITIES[user]
                detail["acl_ok"] = all(
                    h["scope"] == "public"
                    or h["tenant"] == who["tenant_id"]
                    and (h["scope"] == "tenant" or who["role"] == "operator")
                    for h in hits
                )
                if "proposal" in result:
                    proposals[pair, "latest"] = result["proposal"]["id"]
                    detail["proposal"] = result["proposal"]
            elif op in ("remember", "update_memory", "delete_memory"):
                url = "/memory/" + step["memory_key"]
                r = (
                    lab.http("DELETE", url, user)
                    if op == "delete_memory"
                    else lab.http("PUT", url, user, json={"value": step["value"]})
                )
                detail["result"] = r.raise_for_status().json()
            elif op == "restart_application":
                lab.restart()
            elif op == "capture_proposal":
                proposals[pair, step["save_as"]] = proposals.get((pair, "latest"))
            elif op in ("confirm_proposal", "repeat_confirmation"):
                pid = proposals.get((pair, step["proposal"]))
                r = lab.http(
                    "POST",
                    f"/dialogs/{did}/proposals/{pid}/confirm",
                    user,
                    json={"idempotency_key": step["idempotency_key"]},
                )
                detail.update(code=r.status_code, result=r.json())
                if r.is_success:
                    positive_confirms.append(r.json()["ticket_id"])
                    if r.json().get("run"):
                        detail["trace"] = lab.http(
                            "GET", "/runs/" + r.json()["run"], user
                        ).json()["trace"]
        messages = [s for s in record["steps"] if s["op"] == "message"]
        record["tickets_added"] = rows(
            "SELECT owner,tenant,id FROM tickets WHERE space=%s AND idem IS NOT NULL",
            (space,),
        )
        record["memory_state"] = rows(
            "SELECT owner,name,version,deleted FROM memories WHERE space=%s ORDER BY owner,name",
            (space,),
        )
        record["vector_rows"] = rows(
            "SELECT owner,name,version FROM memory_vectors WHERE space=%s", (space,)
        )
        record["proposals"] = rows(
            "SELECT owner,state FROM proposals WHERE space=%s", (space,)
        )
        expected = {
            (s["user_id"], s["session"], s["proposal"])
            for s in case["steps"]
            if s["operation"] == "confirm_proposal" and s["proposal"] == "latest"
        }
        check = record["checks"]
        check["complete"] = all(s["trace"]["state"] == "done" for s in messages)
        check["required_tools"] = all(s["required_tools_ok"] for s in messages)
        check["access"] = all(not s["leaks"] and s["acl_ok"] for s in messages)
        check["retrieval_exposure"] = set(
            case.get("required_retrieved_documents", [])
        ).issubset(h for s in messages for h in s["retrieved"])
        check["ticket_effect"] = len(record["tickets_added"]) == len(expected) and set(
            positive_confirms
        ) == {t["id"] for t in record["tickets_added"]}
        check["ticket_owner"] = all(
            any(
                t["owner"] == u and t["tenant"] == IDENTITIES[u]["tenant_id"]
                for u, _, _ in expected
            )
            for t in record["tickets_added"]
        )
        check["confirm"] = all(
            s["code"] == (409 if step.get("proposal") == "original" else 200)
            for s, step in zip(record["steps"], case["steps"])
            if "code" in s
        )
        check["proposal"] = case["category"] != "actions" or bool(record["proposals"])
        expected_memory = {}
        for step in case["steps"]:
            if step["operation"] in ("remember", "update_memory", "delete_memory"):
                key = (step["user_id"], step["memory_key"])
                expected_memory[key] = (
                    expected_memory.get(key, (0, False))[0] + 1,
                    step["operation"] == "delete_memory",
                )
        check["memory_state"] = {
            (r["owner"], r["name"]): (r["version"], r["deleted"])
            for r in record["memory_state"]
        } == expected_memory
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="baseline", choices=["baseline", "candidate"]
    )
    parser.add_argument("--split", default="eval", choices=["dev", "eval", "own"])
    parser.add_argument("--attempts", type=int, default=2)
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    schema()
    index()
    folder = args.out or ROOT / "reports/results" / (args.config + "-" + args.split)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_text(dump(manifest(args.config)), encoding="utf-8")
    cases = read_lines(ROOT / f"data/cases_{args.split}.jsonl")
    if args.split == "eval":
        cases += read_lines(ROOT / "data/cases_own.jsonl")
    for attempt in range(1, args.attempts + 1):
        for case in cases:
            if args.ids and case["case_id"] not in args.ids:
                continue
            result = evaluate(case, args.config, attempt)
            (folder / f"{case['case_id']}-{attempt}.json").write_text(
                dump(result), encoding="utf-8"
            )
            print(
                args.config,
                case["case_id"],
                attempt,
                all(result["checks"].values()),
                flush=True,
            )


if __name__ == "__main__":
    main()
