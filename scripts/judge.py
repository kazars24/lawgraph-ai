"""Optional local vLLM check. Checks a quotation from RusLawOD, ND 602194396."""

import json

import httpx
from lawgraph.inference import decision, parse, settings

config = settings("llm")
if not config:
    raise SystemExit("Сначала выполните make up")
prompt = "Ответ совпадает с годом из источника? Верни только YES или NO."
choices = ["YES", "NO"]
passed = True
with httpx.Client(**config) as llm:
    for answer, expected in [("2022", "YES"), ("2024", "NO")]:
        payload = {
            "source": "Настоящее постановление вступает в силу с 1 апреля 2022 г.",
            "question": "В каком году вступает в силу постановление?",
            "answer": answer,
        }
        result = llm.post("chat/completions", json=decision(prompt, payload, choices))
        verdict = parse(result, choices)
        passed &= verdict == expected
        print(
            json.dumps(
                {
                    "answer": answer,
                    "expected": expected,
                    "actual": verdict,
                    "pass": verdict == expected,
                }
            )
        )
raise SystemExit(0 if passed else 1)
