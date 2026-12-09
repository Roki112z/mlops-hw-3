import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nimbus.common import ROOT, dump, uid
from .harness import Lab


MIX = [
    "Сколько дней хранится корзина на Team?",
    "Проверь текущий тариф нашей организации.",
    "Какие возможности есть в Linux?",
]


def quantile(values, p):
    return round(sorted(values)[math.ceil(len(values) * p) - 1], 2) if values else None


def load(config, level, folder):
    folder.mkdir(parents=True, exist_ok=True)
    with Lab(config) as lab:

        def request(index):
            did = lab.dialog()
            headers = {"Authorization": "Bearer " + os.environ["TOKEN_ALICE"]}
            start = time.perf_counter()
            measurement = {
                "i": index,
                "question": MIX[index % len(MIX)],
                "ttft_ms": None,
                "state": "error",
                "chars": 0,
            }
            try:
                with lab.client.stream(
                    "POST",
                    lab.app.url + f"/dialogs/{did}/messages",
                    headers=headers,
                    json={"text": measurement["question"], "idempotency_key": uid()},
                ) as res:
                    measurement["http"] = res.status_code
                    res.raise_for_status()
                    event = None
                    for line in res.iter_lines():
                        if line.startswith("event: "):
                            event = line[7:]
                        if line.startswith("data: "):
                            data = json.loads(line[6:])
                            if event == "start":
                                measurement["run"] = data["id"]
                            if event == "text":
                                if data.strip() and measurement["ttft_ms"] is None:
                                    measurement["ttft_ms"] = (
                                        time.perf_counter() - start
                                    ) * 1000
                                measurement["chars"] += len(data)
                            if event == "end":
                                measurement["state"] = data["state"]
            except Exception as e:
                measurement["error"] = type(e).__name__
            measurement["total_ms"] = (time.perf_counter() - start) * 1000
            if measurement.get("run"):
                t = lab.http("GET", "/runs/" + measurement["run"]).json()["trace"]
                for key in (
                    "config",
                    "input_tokens",
                    "output_tokens",
                    "llm_calls",
                    "retries",
                    "cost",
                ):
                    measurement[key] = t.get(key)
            return measurement

        warm = request(0)
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=level) as pool:
            measurements = list(pool.map(request, range(30)))
        duration = time.perf_counter() - start
    good = [r for r in measurements if r["state"] == "done"]
    times = [r["total_ms"] for r in measurements]
    first = [r["ttft_ms"] for r in measurements if r["ttft_ms"] is not None]
    summary = {
        "level": level,
        "success": len(good),
        "n": len(measurements),
        "seconds": duration,
        "requests_per_second": len(measurements) / duration,
        "ttft_p50": quantile(first, 0.5),
        "ttft_p95": quantile(first, 0.95),
        "total_p50": quantile(times, 0.5),
        "total_p95": quantile(times, 0.95),
    }
    (folder / f"{config}-{level}.json").write_text(
        dump({"warmup": warm, "summary": summary, "requests": measurements}),
        encoding="utf-8",
    )
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="baseline")
    p.add_argument("--level", type=int, nargs="+", default=[4])
    args = p.parse_args()
    for level in args.level:
        load(args.config, level, ROOT / "reports/results/load")
