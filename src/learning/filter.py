from pathlib import Path
import sys
import os

root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(root))
os.chdir(root)

import json
import re
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.validate.predict import score
from src.validate.embed import embed


IN = "data/learning/responses.jsonl"
OUT = "data/learning/pairs.jsonl"

TARGET_STYLE_MIN = 0.6
SOURCE_STYLE_MAX = 0.3
COSINE_MIN = 0.85

META_KEYWORDS = (
    "переписываю", "перерабатываю", "перефразирую", "перепишу",
    "сохраняю", "сохраняя", "сохранив", "передаю", "оставляю", "адаптирую",
    "уточняю", "планирую", "формулирую", "редактирую", "проверяю",
    "переформулирую", "выбираю", "трансформирую", "переработаю",
    "результат", "вот",
    "here is", "here's", "rewriting", "rewritten", "rewrite",
    "refining", "improving", "polishing", "enhancing",
    "adjusting", "preserving", "keeping", "editing", "revising",
    "planning", "formulating", "choosing", "adopting", "transforming",
    "clarifying", "restructuring", "adapting", "rewording",
)

LEADING_META_STAR_RE = re.compile(r"^\s*\*{1,3}([^*\n]{1,250})\*{1,3}\s*")
MARKDOWN_PAIR_RE = re.compile(r"\*{1,3}([^*\n]+?)\*{1,3}")


def strip_leading_meta_star(text: str) -> str:
    m = LEADING_META_STAR_RE.match(text)
    if m and any(kw in m.group(1).lower() for kw in META_KEYWORDS):
        return text[m.end():].lstrip()
    return text


def strip_leading_meta_plain(text: str) -> str:
    if not text:
        return text

    text_lower = text.lower()
    best_kw = None
    for kw in META_KEYWORDS:
        if text_lower.startswith(kw.lower()):
            if best_kw is None or len(kw) > len(best_kw):
                best_kw = kw

    if best_kw is None:
        return text

    after = text[len(best_kw):].lstrip(" \t\n:;,.-–—")

    if not after:
        return text

    for i, ch in enumerate(after):
        if ch.isupper():
            return after[i:]

    return text


def strip_markdown(text: str) -> str:
    text = MARKDOWN_PAIR_RE.sub(r"\1", text)
    return text.replace("*", "")


def strip_meta(text: str) -> str:
    if not text:
        return text

    t = text
    for _ in range(3):
        prev = t
        t = strip_leading_meta_star(t)
        t = strip_leading_meta_plain(t)
        if t == prev:
            break

    t = strip_markdown(t).strip()
    return t if t else text


def cosine(a, b) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def pair_ok(source: str, target: str, target_style: str) -> tuple[bool, dict]:
    target_clean = strip_meta(target)

    s_src = score(source)
    s_tgt = score(target_clean)

    emb_src = embed([source])[0]
    emb_tgt = embed([target_clean])[0]
    cos = cosine(emb_src, emb_tgt)

    ok = (
        s_tgt[target_style] > TARGET_STYLE_MIN
        and s_src[target_style] < SOURCE_STYLE_MAX
        and cos > COSINE_MIN
    )

    return ok, {
        "source_score": round(float(s_src[target_style]), 3),
        "target_score": round(float(s_tgt[target_style]), 3),
        "cosine": round(cos, 3),
        "meta_removed": len(target) - len(target_clean),
    }


def filter_pairs():
    kept = 0
    dropped = 0
    drop_reasons = {"style": 0, "source_already": 0, "semantic": 0}
    failed_samples = []

    with open(IN, encoding="utf-8") as fin, open(OUT, "w", encoding="utf-8") as fout:
        for line in tqdm(fin, desc="filter", unit="pair"):
            r = json.loads(line)
            ok, info = pair_ok(r["source"], r["target"], r["target_style"])

            if ok:
                record = {**r, "target": strip_meta(r["target"]), **info}
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                kept += 1
            else:
                dropped += 1
                if info["target_score"] <= TARGET_STYLE_MIN:
                    drop_reasons["style"] += 1
                elif info["source_score"] >= SOURCE_STYLE_MAX:
                    drop_reasons["source_already"] += 1
                else:
                    drop_reasons["semantic"] += 1

                if len(failed_samples) < 10:
                    failed_samples.append({
                        "target_style": r["target_style"],
                        "source_style": r.get("source_style"),
                        "target_score": info["target_score"],
                        "source_score": info["source_score"],
                        "cosine": info["cosine"],
                        "meta_removed": info["meta_removed"],
                        "target_preview": strip_meta(r["target"])[:120],
                    })

    print()
    print(f"Kept: {kept}, dropped: {dropped}")
    print(f"Reasons: {drop_reasons}")

    if failed_samples:
        print()
        print("Top-10 failed samples (for diagnosis):")
        for s in failed_samples:
            print("  ", s)

    return kept, dropped


def yield_table():
    if not Path(OUT).exists():
        print(f"\n{OUT} not found — skip yield table")
        return None

    df = pd.read_json(OUT, lines=True)

    if df.empty or "source_style" not in df.columns or "target_style" not in df.columns:
        print(f"\n{OUT} is empty (0 pairs kept) — skip yield table")
        print("Fix meta-prefixes and/or lower TARGET_STYLE_MIN, then re-run.")
        return None

    total = pd.read_json(IN, lines=True)

    yield_df = (
        total.groupby(["source_style", "target_style"]).size().rename("total")
        .to_frame()
        .join(
            df.groupby(["source_style", "target_style"]).size().rename("kept"),
            how="left",
        )
        .fillna(0)
    )
    yield_df["yield_%"] = (yield_df["kept"] / yield_df["total"] * 100).round(1)

    print()
    print(yield_df.sort_values("yield_%").to_string())

    return yield_df


if __name__ == "__main__":
    kept, dropped = filter_pairs()
    yield_table()
    print()
    print(f"Output: {OUT}")
