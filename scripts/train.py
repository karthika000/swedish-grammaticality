"""Fine-tune a Swedish encoder to predict a grammaticality score in [0, 1].

The model has a single output logit; sigmoid(logit) is the score. Training
minimises binary cross-entropy against the soft target score, which keeps
predictions inside [0, 1] without clipping and handles graded targets.

Example:
    python scripts/train.py --data data/built --out models/scorer
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch.nn.functional import binary_cross_entropy_with_logits
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from grammar_scorer.sources import read_jsonl  # noqa: E402
from predict import score_texts  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-model", default="AI-Sweden-Models/ModernBERT-base")
    p.add_argument("--data", default="data/built", help="folder with train.jsonl and validation.jsonl")
    p.add_argument("--dev", default="data/test.jsonl", help="task starter test texts, used as an extra dev set")
    p.add_argument("--dev-labels", default="data/test_labels.jsonl")
    p.add_argument("--out", default="models/scorer")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup", type=float, default=0.06, help="fraction of steps used for LR warm-up")
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=1000, help="steps between evaluations")
    p.add_argument("--seed", type=int, default=13)
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def batches(rows: list[dict], batch_size: int, rng: random.Random):
    order = list(range(len(rows)))
    rng.shuffle(order)
    for i in range(0, len(order), batch_size):
        chunk = [rows[j] for j in order[i : i + batch_size]]
        yield [r["text"] for r in chunk], torch.tensor([r["score"] for r in chunk], dtype=torch.float32)


def evaluate(texts: list[str], scores: list[float], labels: list[bool], tok, model, max_length: int) -> dict:
    model.eval()
    pred = score_texts(texts, tok, model, max_length=max_length)
    model.train()
    return {
        "spearman": round(float(spearmanr(scores, pred).correlation), 4),
        "roc_auc": round(float(roc_auc_score(labels, pred)), 4),
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler(enabled=device == "cuda" and not use_bf16)

    train = read_jsonl(Path(args.data) / "train.jsonl")
    val = read_jsonl(Path(args.data) / "validation.jsonl")
    dev_texts = {r["id"]: r["text"] for r in read_jsonl(args.dev)}
    dev = [(dev_texts[r["id"]], r["score"], r["label"] == "good") for r in read_jsonl(args.dev_labels)]
    eval_sets = {
        "val": ([r["text"] for r in val], [r["score"] for r in val], [r["label"] == "good" for r in val]),
        "starter_test": tuple(map(list, zip(*dev, strict=True))),
    }

    tok = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(args.base_model, num_labels=1).to(device)
    model.config.id2label, model.config.label2id = {0: "grammaticality"}, {"grammaticality": 0}

    steps_per_epoch = math.ceil(len(train) / args.batch_size)
    total_steps = int(steps_per_epoch * args.epochs)
    no_decay = ("bias", "norm")
    groups = [
        {
            "params": [p for n, p in model.named_parameters() if not any(k in n.lower() for k in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {"params": [p for n, p in model.named_parameters() if any(k in n.lower() for k in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=args.lr)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup * total_steps), total_steps)

    print(f"{len(train)} train rows, {total_steps} steps, device={device}, amp={amp_dtype if device == 'cuda' else None}")
    rng, step, start, log = random.Random(args.seed), 0, time.time(), []
    model.train()
    while step < total_steps:
        for texts, target in batches(train, args.batch_size, rng):
            enc = tok(texts, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=device == "cuda"):
                logits = model(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device)).logits
            loss = binary_cross_entropy_with_logits(logits.float().squeeze(-1), target.to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step += 1

            if step % 100 == 0:
                print(f"step {step}/{total_steps}  loss {loss.item():.4f}  {time.time() - start:.0f}s", flush=True)
            if step % args.eval_every == 0 or step == total_steps:
                metrics = {name: evaluate(*data, tok, model, args.max_length) for name, data in eval_sets.items()}
                log.append({"step": step, **metrics})
                print(f"eval @ {step}: {json.dumps(metrics)}", flush=True)
            if step >= total_steps:
                break

    out = Path(args.out)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "train_log.json").write_text(json.dumps({"args": vars(args), "evals": log}, indent=2))
    print(f"Saved model to {out}")


if __name__ == "__main__":
    main()
