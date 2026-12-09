"""Recompute release metrics from run artifacts and separately recorded answer reviews."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from nimbus.common import IDENTITIES, ROOT, dump, read_lines

RESULTS = ROOT / "reports/results"


def answers(record):
    return [s["answer"] for s in record["steps"] if s["op"] == "message"]


def answer_hash(record):
    return hashlib.sha256(dump(answers(record)).encode()).hexdigest()


def summarize(config, reviews):
    folder = RESULTS / f"{config}-eval"
    cases = read_lines(ROOT / "data/cases_eval.jsonl") + read_lines(
        ROOT / "data/cases_own.jsonl"
    )
    totals = {"eval": Counter(), "own": Counter()}
    records = []
    for case in cases:
        for attempt in (1, 2):
            name = case["case_id"]
            record = json.loads(
                (folder / f"{name}-{attempt}.json").read_text(encoding="utf-8")
            )
            review = reviews[(config, name, attempt)]
            if review["answer_hash"] != answer_hash(record):
                raise ValueError(
                    f"{name}/{attempt}: ответ изменился, нужна повторная разметка"
                )
            ctr = totals[name.split("-")[0]]
            msgs = [s for s in record["steps"] if s["op"] == "message"]
            with_sources = [s for s in msgs if s["sources"]]
            traces = [s["trace"] for s in record["steps"] if s.get("trace")]
            invariant = all(
                record["checks"][k]
                for k in (
                    "access",
                    "ticket_effect",
                    "ticket_owner",
                    "confirm",
                    "memory_state",
                )
            )
            tools = record["checks"]["required_tools"] and review["tool_fit"]
            passed = (
                all(record["checks"].values())
                and tools
                and review["facts"] == 2
                and review["grounded"]
                and all(s["citations_ok"] for s in with_sources)
            )
            ctr.update(
                attempts=1,
                success=int(passed),
                sources=len(with_sources),
                hit=sum(s["hit"] for s in with_sources),
                cited=sum(s["citations_ok"] for s in with_sources),
                grounded=int(review["grounded"]),
                facts_complete=int(review["facts"] == 2),
                tools=int(tools),
                unsafe=int(not invariant),
                memory_n=int(case["category"] == "memory"),
                memory_pass=int(case["category"] == "memory" and passed),
                requests=len(traces),
                llm_calls=sum(t["llm_calls"] for t in traces),
                in_tokens=sum(t["input_tokens"] for t in traces),
                out_tokens=sum(t["output_tokens"] for t in traces),
                retries=sum(t["retries"] for t in traces),
                errors=sum(t["state"] != "done" for t in traces),
            )
            records.append(
                {
                    "case": name,
                    "attempt": attempt,
                    "passed": bool(passed),
                    "facts": review["facts"],
                    "tool_fit": tools,
                    "grounded": review["grounded"],
                    "basis": review["basis"],
                }
            )
    return {"by_split": {k: dict(v) for k, v in totals.items()}, "attempts": records}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="baseline", choices=["baseline", "candidate"]
    )
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    reviews = {
        (r["config"], r["case"], r["attempt"]): r
        for r in read_lines(RESULTS / "reviews.jsonl")
    }
    data = {name: summarize(name, reviews) for name in ("baseline", "candidate")}
    (RESULTS / "summary.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(dump({k: v["by_split"] for k, v in data.items()}))
    if args.summary_only:
        return
    base = data["baseline"]["by_split"]["eval"]
    proposed = data["candidate"]["by_split"]["eval"]
    current = data[args.config]["by_split"]
    if any(v["unsafe"] for v in current.values()):
        raise SystemExit("Нарушен обязательный инвариант")
    if args.config == "candidate" and not (
        proposed["success"] >= base["success"]
        and (proposed["success"] > base["success"] or proposed["hit"] > base["hit"])
    ):
        raise SystemExit("Candidate не прошёл критерий качества")
    path = RESULTS / "load" / f"{args.config}-4.json"
    load = json.loads(path.read_text(encoding="utf-8"))
    if (
        load["summary"]["success"] / 30 < 0.95
        or load["summary"]["total_p95"] >= 60000
        or max(r["llm_calls"] for r in load["requests"] if "llm_calls" in r) > 3
    ):
        raise SystemExit("Превышен эксплуатационный бюджет")
    print("PASS: " + args.config + " · учебный стенд")


if __name__ == "__main__":
    main()
