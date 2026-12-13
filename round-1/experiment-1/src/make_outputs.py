"""Partial output: clean-label (e=0) predictions for n=250, seed 0, both models, on the fixed 2133-item test set.

This is ONE cell of the planned grid, written so the output files hold real predictions. It is not the study result.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import method as M  # noqa: E402

WS = os.path.dirname(os.path.abspath(__file__))
df, train_idx, test_idx = M.load_split(os.path.join(WS, "results"))
labels = df["label"].values.astype(int)
texts = df["text"].values
sub = M.stratified_subset(train_idx, labels, 250, 0)
tf = TfidfVectorizer(ngram_range=(1, 2))
Xtr = tf.fit_transform(texts[sub])
Xte = tf.transform(texts[test_idx])
y = labels[sub]
lr = LogisticRegression(C=100.0, penalty="l2", max_iter=2000).fit(Xtr, y)
nb = MultinomialNB(alpha=0.3).fit(Xtr, y)
p_lr = lr.predict(Xte)
p_nb = nb.predict(Xte)
examples = []
for k, i in enumerate(test_idx):
    examples.append({
        "input": str(texts[i]),
        "output": str(int(labels[i])),
        "metadata_fold": 0,
        "metadata_split": "test",
        "metadata_n_train": 250,
        "metadata_seed": 0,
        "predict_LR_C100": str(int(p_lr[k])),
        "predict_NB_alpha0.3": str(int(p_nb[k])),
    })
full = {"datasets": [{"dataset": "rotten_tomatoes", "examples": examples}]}
mini = {"datasets": [{"dataset": "rotten_tomatoes", "examples": examples[:3]}]}
preview = {"datasets": [{"dataset": "rotten_tomatoes", "examples": examples[:1]}]}
for name, obj in [("full_method_out.json", full), ("mini_method_out.json", mini), ("preview_method_out.json", preview)]:
    with open(os.path.join(WS, name), "w") as f:
        json.dump(obj, f, indent=1)
acc_lr = float((p_lr == labels[test_idx]).mean())
acc_nb = float((p_nb == labels[test_idx]).mean())
print(f"examples={len(examples)} clean n=250 seed=0 acc LR={acc_lr:.4f} NB={acc_nb:.4f}")
