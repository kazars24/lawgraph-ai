import json
import urllib.request
from pathlib import Path
from urllib.parse import urlencode

KEYS = dict(
    line.split("=", 1)
    for line in (Path(__file__).resolve().parents[1] / "infra/.env")
    .read_text()
    .splitlines()
    if "=" in line and not line.lstrip().startswith("#")
)
BASE = "http://127.0.0.1:8017"
CASES = [
    (
        "USER_B_KEY",
        "Когда вступает в силу постановление со ссылкой на НД-102166684?",
        "1 апреля 2022",
        True,
    ),
    (
        "USER_B_KEY",
        "Кому поручено утвердить положение по НД-102041274?",
        "Минфину",
        False,
    ),
    (
        "USER_A_KEY",
        "Какой федеральный закон одобрил Совет Федерации по ссылке НД-608031808?",
        "Об администраторах финансовых и товарных индикаторов",
        False,
    ),
    (
        "USER_B_KEY",
        "Какой федеральный закон одобрил Совет Федерации по ссылке НД-608031808?",
        "недостаточно",
        False,
    ),
]


def post(role, path, body, mime="application/json"):
    request = urllib.request.Request(
        BASE + path,
        data=body,
        headers={"Authorization": "Bearer " + KEYS[role], "Content-Type": mime},
    )
    with urllib.request.urlopen(request, timeout=200) as r:
        return json.load(r)


def ask(role, q):
    return post(role, "/ask", json.dumps({"question": q}).encode())


def upload(file, access):
    if file.suffix.lower() != ".txt":
        raise ValueError("Поддерживается только текст UTF-8 в файле .txt")
    kind = "txt"
    return post(
        "INGEST_KEY",
        "/ingest?" + urlencode({"kind": kind, "title": file.name, "access": access}),
        file.read_bytes(),
        "application/octet-stream",
    )


if __name__ == "__main__":
    for role, question, expected, via in CASES:
        reply = ask(role, question)
        print(role, question, reply["mode"], reply["answer"], reply["path"][1:2])
        assert expected in reply["answer"] and bool(reply["path"]) == via
        if expected == "недостаточно":
            assert not reply["sources"] and reply["mode"] == "abstain"
        else:
            assert reply["answer"] in reply["sources"][-1]["body"]
