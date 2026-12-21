from pathlib import Path
import os

os.chdir(Path(__file__).resolve().parent.parent.parent)

import pandas as pd
import csv
import re

out = "data/parse/publicistic.csv"
LIMIT = 4000

sent = re.compile(r"(?<=[.!?…])\s+")


def split(text: str, min: int = 2, count: int = 5) -> list[str]:
    if not text or not isinstance(text, str):
        return []

    sents = sent.split(text.strip())
    sents = [s.strip() for s in sents if len(s.strip()) > 10]

    if len(sents) < min:
        return [text.strip()] if 30 <= len(text.strip()) <= 1500 else []

    return [" ".join(sents[i:i + count]) for i in range(0, len(sents), count) if len(sents[i:i + count]) >= min]


path = "data/raw/final_lenta_new.csv"

header = pd.read_csv(path, nrows=0).columns.tolist()
col = next((c for c in ("news", "body", "text", "content", "article") if c in header), None)

if col is None:
    raise ValueError(f"нет текстовой колонки в {header}")

use_cols = [col] + (["title"] if "title" in header else [])

rows = []

skipped = 0

for chunk in pd.read_csv(path, chunksize=1000, usecols=use_cols):
    if len(rows) >= LIMIT:
        break

    texts = chunk[col].tolist()
    titles = chunk["title"].tolist() if "title" in use_cols else [""] * len(texts)

    for text, title in zip(texts, titles):
        if len(rows) >= LIMIT:
            break

        try:
            body = str(text) if text is not None else ""
            head = str(title) if title is not None else ""

            full = f"{head}. {body}".strip(". ") if head else body

            for frag in split(full):
                rows.append({"id": len(rows), "text": frag})

                if len(rows) >= LIMIT:
                    break

        except Exception:
            skipped += 1
            continue

with open(out, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["id", "text"], quoting=csv.QUOTE_ALL)
    writer.writeheader()

    writer.writerows(rows)

print(len(rows))
