from pathlib import Path
import os

os.chdir(Path(__file__).resolve().parent.parent.parent)

import csv
import re
import pyarrow.parquet as pq

out = "data/parse/formal.csv"
LIMIT = 2000

sent = re.compile(r"(?<=[.!?…])\s+")


def split(text: str, min: int = 2, count: int = 5) -> list[str]:
    if not text or not isinstance(text, str):
        return []

    sents = sent.split(text.strip())
    sents = [s.strip() for s in sents if len(s.strip()) > 10]

    if len(sents) < min:
        return [text.strip()] if 30 <= len(text.strip()) <= 1500 else []

    return [" ".join(sents[i:i + count]) for i in range(0, len(sents), count) if len(sents[i:i + count]) >= min]


path = "data/raw/ruslawod.parquet"

pf = pq.ParquetFile(path)

available = pf.schema_arrow.names

col = next((c for c in ("text", "textIPS", "body", "content") if c in available), None)

if col is None:
    raise ValueError()

rows = []

for batch in pf.iter_batches(columns=[col], batch_size=1000):
    for text in batch.column(0).to_pylist():
        if len(rows) >= LIMIT:
            break

        text = str(text or "")

        for frag in split(text):
            rows.append({"id": len(rows), "text": frag})

            if len(rows) >= LIMIT:
                break

    if len(rows) >= LIMIT:
        break

with open(out, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["id", "text"], quoting=csv.QUOTE_ALL)
    writer.writeheader()

    writer.writerows(rows)

print(len(rows))
