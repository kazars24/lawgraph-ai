"""Closed-loop HTTP benchmark, including authorization and answer validation."""

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from time import perf_counter
from urllib.request import urlopen

from demo import BASE, CASES, ask

parser = argparse.ArgumentParser()
parser.add_argument("--workers", type=int, default=4)
parser.add_argument("--count", type=int, default=400)
parser.add_argument(
    "--mode", choices=["extractive", "llm-select"], default="extractive"
)
args = parser.parse_args()
with urlopen(BASE + "/health", timeout=10) as response:
    config = json.load(response)
if bool(config["llm"] or config["embedding"]) != (args.mode == "llm-select"):
    raise SystemExit("Проверьте режим сервиса. Для vLLM требуется --mode llm-select.")


def measure(i):
    role, q, expected, via = CASES[i % 2]
    start = perf_counter()
    try:
        reply = ask(role, q)
        ok = (
            expected in reply["answer"]
            and bool(reply["path"]) == via
            and reply["mode"] == args.mode
            and reply["answer"] in reply["sources"][-1]["body"]
        )
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        ok = False
    return (perf_counter() - start) * 1000, ok


assert all(measure(i)[1] for i in range(6)), "Warm-up failed"
with ThreadPoolExecutor(max_workers=args.workers) as pool:
    start = perf_counter()
    results = list(pool.map(measure, range(args.count)))
    elapsed = perf_counter() - start
latencies = sorted(t for t, ok in results if ok)
print(
    json.dumps(
        dict(
            utc=datetime.now(timezone.utc).isoformat(),
            **vars(args),
            errors=len(results) - len(latencies),
            seconds=round(elapsed, 3),
            rps=round(len(latencies) / elapsed, 2),
            ms={
                f"p{p}": round(latencies[math.ceil(p / 100 * len(latencies)) - 1], 2)
                for p in (50, 95, 99)
            }
            if latencies
            else {},
        )
    )
)
