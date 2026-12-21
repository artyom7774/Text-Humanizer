from pathlib import Path
import os

os.chdir(Path(__file__).resolve().parent.parent.parent)

import pandas as pd
import numpy as np
import csv
import re

out = "data/parse/academic.csv"
LIMIT = 2000

sent = re.compile(r"(?<=[.!?…])\s+")
numbered = re.compile(r"^\s*\d+\.\s*", re.MULTILINE)
meta = re.compile(r"^\s*(УТВЕРЖДЕНО|Вариант\s+\d+|Протокол\s+№|/Председатель)", re.MULTILINE)


def is_test_doc(text: str) -> bool:
    if not text or not isinstance(text, str) or len(text.strip()) < 200:
        return False

    lines = [l.strip() for l in text.split("\n") if l.strip()]

    if not lines:
        return False

    numbered_ratio = sum(1 for l in lines if numbered.match(l)) / len(lines)
    short_ratio = sum(1 for l in lines if len(l) < 60) / len(lines)
    has_meta = bool(meta.search(text))
    question_ratio = text.count("?") / max(1, len(lines))

    return has_meta or numbered_ratio > 0.15 or (short_ratio > 0.5 and question_ratio > 0.1)


def to_text(value) -> str:
    if value is None:
        return ""

    if isinstance(value, str):
        return value

    if isinstance(value, (list, tuple)):
        return "\n".join(str(v) for v in value if v)

    if isinstance(value, np.ndarray):
        return "\n".join(str(v) for v in value.tolist() if v)

    try:
        if pd.isna(value):
            return ""

    except (TypeError, ValueError):
        pass

    return str(value)


def split(text: str, min: int = 2, count: int = 5) -> list[str]:
    if not text or not isinstance(text, str):
        return []

    sents = sent.split(text.strip())
    sents = [s.strip() for s in sents if len(s.strip()) > 10]

    if len(sents) < min:
        return [text.strip()] if 30 <= len(text.strip()) <= 1500 else []

    return [" ".join(sents[i:i + count]) for i in range(0, len(sents), count) if len(sents[i:i + count]) >= min]


def read_parquet(path: str, cols: tuple, label: str) -> list[dict]:
    if not Path(path).exists():
        return []

    df = pd.read_parquet(path)

    col = next((c for c in cols if c in df.columns), None)

    if col is None:
        raise ValueError()

    out_rows = []
    skipped_empty = 0
    skipped_test = 0

    for _, row in df.iterrows():
        if len(rows) + len(out_rows) >= LIMIT:
            break

        text = to_text(row.get(col))

        if len(text.strip()) < 30:
            skipped_empty += 1
            continue

        if is_test_doc(text):
            skipped_test += 1
            continue

        for frag in split(text):
            out_rows.append({"text": frag})

            if len(rows) + len(out_rows) >= LIMIT:
                break

    return out_rows


rows = []

rows += read_parquet("data/raw/documents.parquet", ("document_text", "text", "body", "content"), "documents")
rows += read_parquet("data/raw/presentations.parquet", ("slide_text", "text", "body", "content"), "presentations")

for i, row in enumerate(rows):
    row["id"] = i

with open(out, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["id", "text"], quoting=csv.QUOTE_ALL)
    writer.writeheader()

    writer.writerows(rows)

print(len(rows))