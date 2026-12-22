"""Generate once. Never overwrite an existing deployment."""

import os
import secrets
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "infra" / ".env"
if not path.exists():
    with os.fdopen(
        os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w"
    ) as file:
        for key in ("USER_A_KEY", "USER_B_KEY", "INGEST_KEY"):
            print(f"{key}={secrets.token_hex(32)}", file=file)
