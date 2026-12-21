from pathlib import Path

import sys
import os

root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(root))
os.chdir(root)

from transformers import AutoTokenizer, AutoModel, logging

import pandas as pd
import numpy as np

import torch

logging.set_verbosity_error()

MODEL_NAME = "DeepPavlov/rubert-base-cased"
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModel.from_pretrained(MODEL_NAME).to(device)
model.eval()


def mean(last_hidden, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()

    summed = (last_hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)

    return summed / counts


def embed(texts, batch_size=16, max_length=256):
    out = []

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]

            enc = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            hidden = model(**enc).last_hidden_state

            out.append(mean(hidden, enc["attention_mask"]).numpy())

    return np.vstack(out)


if __name__ == "__main__":
    df = pd.read_csv("data/styles/styles.csv", encoding="utf-8")

    X = embed(df["text"].tolist())

    np.save("data/styles/styles.npy", X)

    print("matrix shape:", X.shape)
