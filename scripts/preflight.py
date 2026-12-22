"""Inspect resolved Compose config without printing secrets. No downloads."""

import argparse
import json
import subprocess

from models import LOCK, require_server

COMPOSE = ["docker", "compose", "-f", "infra/compose.yaml", "-f", "infra/vllm.yaml"]


def argument(service, name):
    return next(
        s.split("=", 1)[1]
        for s in service["command"]
        if s.startswith("--" + name + "=")
    )


def inspect_stack(services):
    fractions = []
    devices = []
    for name, folder in (("llm", "qwen3-8b"), ("embed", "e5-small")):
        service = services[name]
        if set(service["networks"]) != {"private"} or service.get("ports"):
            raise SystemExit("Порт модели должен оставаться во внутренней сети")
        if service["environment"].get("HF_HUB_OFFLINE") != "1":
            raise SystemExit("Требуется автономный режим vLLM")
        expected = LOCK[folder]["repo"].split("/")[-1].lower()
        if argument(service, "served-model-name") != expected:
            raise SystemExit(f"Несовпадение имени {name}")
        fractions.append(float(argument(service, "gpu-memory-utilization")))
        devices.append(
            service["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"]
        )
    if not all(0 < x < 1 for x in fractions) or sum(fractions) > 1:
        raise SystemExit("Проверьте доли видеопамяти")
    if len(devices[0]) != 1 or devices[0] != devices[1]:
        raise SystemExit("Ожидается одна общая видеокарта")
    return devices[0][0]


def check_gpu(image, device):
    require_server()
    # Use the exact runtime image to verify the driver, device access and dtype.
    code = """import torch
if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
    raise SystemExit("Требуется доступная NVIDIA GPU с Compute Capability 8.0 или выше")
x=torch.ones((16,16),device='cuda',dtype=torch.bfloat16)
if (x @ x)[0,0].item()!=16:
    raise SystemExit("Ошибка матричного умножения BF16")
free,total=torch.cuda.mem_get_info()
print(torch.cuda.get_device_name(), 'free/total GiB:', round(free/2**30,1),round(total/2**30,1))
if free < 14*2**30:
    print('Предупреждение: меньше 14 ГиБ свободной памяти. Проверьте конфигурацию.')
"""
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--pull=never",
            "--network=none",
            "--gpus",
            f"device={device}",
            "--entrypoint",
            "python3",
            image,
            "-c",
            code,
        ],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(subprocess.check_output([*COMPOSE, "config", "--format", "json"]))
    if not cfg["networks"]["private"].get("internal"):
        raise SystemExit("Требуется изолированная сеть моделей")
    device = inspect_stack(cfg["services"])
    print("Compose OK · GPU", device)
    if args.gpu:
        check_gpu(cfg["services"]["llm"]["image"], device)
