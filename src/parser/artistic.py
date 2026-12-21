from pathlib import Path
import os

os.chdir(Path(__file__).resolve().parent.parent.parent)

import csv
import re

out = "data/parse/artistic.csv"
LIMIT = 4000

sent = re.compile(r"(?<=[.!?…])\s+")
doc = re.compile(r"<startoftext>(.*?)<endoftext>", re.DOTALL)


def split(text: str, min: int = 2, count: int = 5) -> list[str]:
    if not text or not isinstance(text, str):
        return []

    sents = sent.split(text.strip())
    sents = [s.strip() for s in sents if len(s.strip()) > 10]

    if len(sents) < min:
        return [text.strip()] if 30 <= len(text.strip()) <= 1500 else []

    return [" ".join(sents[i:i + count]) for i in range(0, len(sents), count) if len(sents[i:i + count]) >= min]


rows = []

for path in sorted(Path("data/raw").glob("OIMASIRUTEXT*.txt")):
    if len(rows) >= LIMIT:
        break

    raw = path.read_text(encoding="utf-8")

    for match in doc.finditer(raw):
        if len(rows) >= LIMIT:
            break

        text = match.group(1).strip()

        for frag in split(text):
            rows.append({"id": len(rows), "text": frag})

            if len(rows) >= LIMIT:
                break

with open(out, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["id", "text"], quoting=csv.QUOTE_ALL)
    writer.writeheader()

    writer.writerows(rows)

print(len(rows))
