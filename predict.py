"""Score Swedish texts for grammatical correctness (0 = poor, 1 = good).

    python predict.py --input test.jsonl --output scores.jsonl

Each input line is {"id": ..., "text": "..."}; each output line is {"id": ..., "score": float}.
Only torch and transformers are needed.
"""

from __future__ import annotations

import argparse
import json
import os

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Set this to your published model. GRAMMAR_SCORER_MODEL overrides it (e.g. a local folder).
DEFAULT_MODEL = os.environ.get("GRAMMAR_SCORER_MODEL", "veeravanenikarthika/swedish-grammaticality-modernbert-base")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(model_id: str = DEFAULT_MODEL):
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id).to(DEVICE).eval()
    if DEVICE == "cuda":
        model.half()
    return tok, model


@torch.inference_mode()
def score_texts(texts: list[str], tok, model, batch_size: int = 64, max_length: int = 512) -> list[float]:
    """Return one score in [0, 1] per text.

    Texts are processed shortest-first so each batch is padded only to the
    length of its own longest text; scores are returned in input order.
    """
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    scores = [0.0] * len(texts)
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        logits = model(input_ids=enc["input_ids"].to(DEVICE), attention_mask=enc["attention_mask"].to(DEVICE)).logits
        for i, s in zip(idx, torch.sigmoid(logits.float().squeeze(-1)).tolist(), strict=True):
            scores[i] = s
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="JSONL with one {'id', 'text'} per line")
    parser.add_argument("--output", required=True, help="JSONL to write one {'id', 'score'} per line")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model ID or local folder")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    tok, model = load_model(args.model)
    scores = score_texts([r["text"] for r in rows], tok, model, batch_size=args.batch_size)

    with open(args.output, "w", encoding="utf-8") as f:
        for r, s in zip(rows, scores, strict=True):
            f.write(json.dumps({"id": r["id"], "score": min(max(s, 0.0), 1.0)}) + "\n")


if __name__ == "__main__":
    main()
