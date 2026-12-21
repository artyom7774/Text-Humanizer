from pathlib import Path

import sys
import os

root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(root))
os.chdir(root)

from src.validate.predict import score

import pandas as pd

for style in ["formal", "casual", "academic", "publicistic", "artistic"]:
    df = pd.read_csv(f"data/clean/{style}.csv").sample(30, random_state=42)

    scores = [score(t)[style] for t in df["text"]]

    print(f"{style:12s} real texts: mean={sum(scores)/len(scores):.3f}, min={min(scores):.3f}, max={max(scores):.3f}")
