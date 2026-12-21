from pathlib import Path

import sys
import os

root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(root))
os.chdir(root)

import pandas as pd

import random
import json

STYLES = ["formal", "casual", "academic", "publicistic", "artistic"]
N_PER_DIRECTION = 1000

tasks = []

for src_style in STYLES:
    df = pd.read_csv(f"data/clean/{src_style}.csv")

    need = min(N_PER_DIRECTION, len(df))

    sample = df.sample(n=need, random_state=42).reset_index(drop=True)

    for tgt_style in STYLES:
        if tgt_style == src_style:
            continue

        for _, row in sample.iterrows():
            tasks.append({
                "source": row["text"],

                "source_style": src_style,
                "target_style": tgt_style,
            })

random.seed(42)

random.shuffle(tasks)

with open("data/learning/tasks.jsonl", "w", encoding="utf-8") as f:
    for t in tasks:
        f.write(json.dumps(t, ensure_ascii=False) + "\n")

print(len(tasks))
