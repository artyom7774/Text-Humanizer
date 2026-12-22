from pathlib import Path

import sys
import os

root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(root))
os.chdir(root)

import torch

THREADS = 4

torch.set_num_threads(THREADS)
torch.set_num_interop_threads(1)

from src.validate.predict import score
from src.validate.model import STYLES

import pandas as pd

import tqdm
import time
import csv

paths = sorted(Path("data/parse").glob("*.csv"))

total = 0

for path in paths:
    try:
        total += len(pd.read_csv(path, usecols=["text"], encoding="utf-8"))

    except Exception:
        pass

overall = tqdm.tqdm(total=total, desc="Total", unit="text", dynamic_ncols=True)

summary = []

for path in paths:
    df = pd.read_csv(path, encoding="utf-8")

    texts = df["text"].tolist()
    n = len(texts)

    t0 = time.perf_counter()

    rows = []

    for i, text in enumerate(texts):
        s = score(text, max_length=128)

        rows.append({"id": df["id"].iat[i] if "id" in df.columns else i, "text": text, **s})

        overall.update(1)

    dt = time.perf_counter() - t0

    out = pd.DataFrame(rows)

    out["dominant"] = out[STYLES].values.argmax(axis=1)
    out["dominant"] = [STYLES[i] for i in out["dominant"]]

    out.to_csv(f"data/score/{path.stem}.csv", index=False, quoting=csv.QUOTE_ALL, encoding="utf-8")

    dominant_counts = out["dominant"].value_counts().to_dict()
    means = {s: round(float(out[s].mean()), 3) for s in STYLES}

    summary.append({
        "dataset": path.stem,
        "n": n,
        "sec": round(dt, 1),
        "per_sec": round(n / dt, 1),
        "top_dominant": out["dominant"].mode().iloc[0],
    })

    overall.write(f"")
    overall.write(f"✓ [{path.stem}] {n} texts, {dt:.1f} sec, {n / dt:.1f} text/sec")
    overall.write(f"dominant: {dominant_counts}")
    overall.write(f"mean: {means}")

overall.close()
