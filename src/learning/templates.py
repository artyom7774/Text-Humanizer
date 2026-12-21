from pathlib import Path

import sys
import os

root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(root))
os.chdir(root)

import pandas as pd

import json

df = pd.read_csv("data/styles/styles.csv")

TEMPLATES = {}

for style in ["formal", "casual", "academic", "publicistic", "artistic"]:
    top = df.sort_values(style, ascending=False).head(3)

    TEMPLATES[style] = top["text"].tolist()

with open("data/learning/templates.json", "w", encoding="utf-8") as f:
    json.dump(TEMPLATES, f, ensure_ascii=False, indent=2)

print({k: len(v) for k, v in TEMPLATES.items()})
