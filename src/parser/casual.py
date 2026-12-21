from pathlib import Path
import os

os.chdir(Path(__file__).resolve().parent.parent.parent)

import json
import csv
import re

out = "data/parse/casual.csv"
LIMIT = 4000

sent = re.compile(r"(?<=[.!?…])\s+")

kazakh = re.compile(r"[әғқңөұүһіӘҒҚҢӨҰҮҺІ]")
cyr = re.compile(r"[А-Яа-яЁё]")


def is_ru(text: str) -> bool:
    if not text or len(text.strip()) < 20:
        return False

    if kazakh.search(text):
        return False

    letters = [c for c in text if c.isalpha()]

    if not letters:
        return False

    if sum(1 for c in letters if cyr.match(c)) / len(letters) < 0.7:
        return False

    if sum(1 for c in text if cyr.match(c)) / len(text) < 0.4:
        return False

    return True


def split(text: str, min: int = 2, count: int = 5) -> list[str]:
    if not text or not isinstance(text, str):
        return []

    sents = sent.split(text.strip())
    sents = [s.strip() for s in sents if len(s.strip()) > 10]

    if len(sents) < min:
        return [text.strip()] if 30 <= len(text.strip()) <= 1500 else []

    return [" ".join(sents[i:i + count]) for i in range(0, len(sents), count) if len(sents[i:i + count]) >= min]


rows = []

with open("data/raw/russian_colloquial_sft.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        if len(rows) >= LIMIT:
            break

        obj = json.loads(line)

        try:
            target = obj["messages"][1]["content"]

        except (KeyError, IndexError, TypeError):
            continue

        if not is_ru(target):
            continue

        for frag in split(target):
            rows.append({"id": len(rows), "text": frag})

            if len(rows) >= LIMIT:
                break

with open(out, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["id", "text"], quoting=csv.QUOTE_ALL)
    writer.writeheader()

    writer.writerows(rows)

print(len(rows))
