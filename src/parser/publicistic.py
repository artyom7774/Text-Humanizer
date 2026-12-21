from pathlib import Path
import os

os.chdir(Path(__file__).resolve().parent.parent.parent)

import pandas as pd
import csv
import re

out = "data/parse/publicistic.csv"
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


df = pd.read_csv("data/raw/final_lenta_new.csv")

col = next((c for c in ("news", "body", "text", "content", "article") if c in df.columns), None)

if col is None:
    raise ValueError()

rows = []

for _, row in df.iterrows():
    if len(rows) >= LIMIT:
        break

    body = str(row.get(col) or "")
    title = str(row.get("title") or "")

    full = f"{title}. {body}".strip(". ") if title else body

    for frag in split(full):
        rows.append({"id": len(rows), "text": frag})

        if len(rows) >= LIMIT:
            break

with open(out, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["id", "text"], quoting=csv.QUOTE_ALL)
    writer.writeheader()

    writer.writerows(rows)

print(len(rows))
