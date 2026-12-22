"""Reproduce the sample with pyarrow and curl. No network calls at runtime."""

import json
import subprocess
import tempfile
from pathlib import Path

import pyarrow.parquet as pq

REV = "2e7fab2ae7f637f79a98b1a86503a44116e9d129"
URL = f"https://huggingface.co/datasets/irlspbru/RusLawOD/resolve/{REV}/ruslawod_01.parquet"
SELECT = [21, 36, 72, 111, 141, 155, 160, 178, 203, 256, 313, 345]
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "sample.parquet"
    with path.open("wb") as file:
        # Metadata columns, initial text pages and footer of this exact revision.
        for start, end in [
            (0, 4466854),
            (421447568, 430447568),
            (593427289, 593492824),
        ]:
            data = subprocess.check_output(
                ["curl", "-fsSL", "--retry", "3", "-r", f"{start}-{end}", URL]
            )
            if len(data) != end - start + 1:
                raise ValueError("Unexpected byte range")
            file.seek(start)
            file.write(data)
    rows = next(
        pq.ParquetFile(path).iter_batches(
            batch_size=500,
            columns=[
                "pravogovruNd",
                "docdateIPS",
                "docNumberIPS",
                "headingIPS",
                "issuedByIPS",
                "textIPS",
            ],
        )
    ).to_pylist()
    result = [dict(rows[i], row=i) for i in SELECT]
    Path("data/ruslawod.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
