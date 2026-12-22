"""Stage pinned files on the GPU server or verify them entirely offline."""

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / "infra/models.lock.json").read_text())


def valid(path, spec):
    if not path.is_file() or path.stat().st_size != spec["size"]:
        return False
    if "sha256" in spec:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024**2), b""):
                digest.update(block)
        return digest.hexdigest() == spec["sha256"]
    # Hugging Face identifies small, non-LFS files by their Git blob ID.
    return (
        hashlib.sha1(f"blob {spec['size']}\0".encode() + path.read_bytes()).hexdigest()
        == spec["git_blob"]
    )


def require_server():
    if platform.system() != "Linux" or not shutil.which("nvidia-smi"):
        raise SystemExit(
            "Загрузка предусмотрена только для Linux-сервера с NVIDIA GPU."
        )
    subprocess.run(["nvidia-smi", "-L"], check=True)


def stage(download=False):
    if download:
        require_server()
    for folder, model in LOCK.items():
        base = ROOT / "models" / folder
        for filename, spec in model["files"].items():
            path = base / filename
            if valid(path, spec):
                continue
            if not download:
                raise SystemExit(
                    f"Отсутствует или изменён {folder}/{filename}. Выполните make prepare на сервере."
                )
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(path.name + ".part")
            url = f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{filename}"
            print(f"Получение {folder}/{filename}", flush=True)
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "4",
                    "--proto",
                    "=https",
                    url,
                    "-o",
                    str(temp),
                ],
                check=True,
            )
            if not valid(temp, spec):
                raise SystemExit(f"Неверная контрольная сумма {filename}")
            temp.replace(path)
        print(f"Проверена модель {model['repo']} @ {model['revision']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--download", action="store_true", help="Разрешить получение весов на сервере"
    )
    stage(parser.parse_args().download)
