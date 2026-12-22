"""Integration checks against a running stack. Uses only RusLawOD records."""

import json
from urllib.request import Request, urlopen

from demo import BASE, CASES, KEYS, ask

with urlopen(BASE + "/") as response:
    assert "Корпоративная база знаний" in response.read().decode()
with urlopen(BASE + "/app.js") as response:
    assert "text/javascript" in response.headers["Content-Type"]
    assert "/stream" in response.read().decode()
with urlopen(BASE + "/health") as health:
    models = json.load(health)
for role, question, expected, via in CASES:
    req = Request(
        BASE + "/stream",
        data=json.dumps({"question": question}).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + KEYS[role],
        },
    )
    with urlopen(req, timeout=60) as response:
        assert response.headers["Content-Type"].startswith("text/event-stream")
        text = response.read().decode()
    frames = [
        (event[7:], json.loads(line[6:]))
        for event, line in (frame.splitlines() for frame in text.strip().split("\n\n"))
    ]
    answer = "".join(value for event, value in frames if event == "delta")
    assert (
        expected in answer
        and frames[-1][0] == "result"
        and frames[-1][1]["answer"] == answer
    )
    if role == "USER_B_KEY":
        assert "индикаторов" not in text and "608031808" not in text
    assert bool(frames[-1][1]["path"]) == via
    if models["llm"] and frames[-1][1]["sources"]:
        assert frames[-1][1]["mode"] == "llm-select"
        assert frames[-1][1]["sources"][0]["retrieval"] == models["embedding"]
    print(role, frames[-1][1]["mode"], "SSE OK")
answer = ask("USER_B_KEY", "Какие сведения о выгодоприобретателе?")
if answer["mode"] == "abstain":
    assert not answer["sources"] and not answer["path"]
    print("Free question: abstained")
else:
    assert answer["answer"] in answer["sources"][-1]["body"]
    if models["llm"]:
        assert answer["mode"] == "llm-select"
    print("Free question", answer["mode"], answer["sources"][-1]["title"])
