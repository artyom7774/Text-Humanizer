from pathlib import Path

import sys
import os

root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(root))
os.chdir(root)

import pandas as pd

for style in ["formal", "casual", "academic", "publicistic", "artistic"]:
    df = pd.read_csv(f"data/score/{style}.csv")

    clean = df[df["dominant"] == style].reset_index(drop=True)
    clean.to_csv(f"data/clean/{style}.csv", index=False, quoting=1, encoding="utf-8")

    print(f"{style}: {len(clean)}")
