"""Checks the predict.py interface with a tiny randomly initialised model (no download)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers
from transformers import AutoModelForSequenceClassification, ModernBertConfig, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
TEXTS = ["Den gamla bron renoverades.", "Den gamla bro renoverades.", "", "Jag bor på Sverige. " * 200]


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("tiny-model")
    raw = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    raw.train_from_iterator(TEXTS, trainers.WordLevelTrainer(special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]))
    raw.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tok = PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]"
    )
    config = ModernBertConfig(
        vocab_size=tok.vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        pad_token_id=0,
        cls_token_id=2,
        sep_token_id=3,
        num_labels=1,
    )
    AutoModelForSequenceClassification.from_config(config).save_pretrained(path)
    tok.save_pretrained(path)
    return path


def test_predict_cli_writes_one_score_per_id(tiny_model, tmp_path):
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    inp.write_text("".join(json.dumps({"id": f"x{i}", "text": t}, ensure_ascii=False) + "\n" for i, t in enumerate(TEXTS)))
    cmd = [
        sys.executable,
        "predict.py",
        "--input",
        str(inp),
        "--output",
        str(out),
        "--model",
        str(tiny_model),
        "--batch-size",
        "2",
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == [f"x{i}" for i in range(len(TEXTS))]
    assert all(0.0 <= r["score"] <= 1.0 for r in rows)


def test_scores_do_not_depend_on_batching(tiny_model):
    sys.path.insert(0, str(ROOT))
    from predict import load_model, score_texts

    tok, model = load_model(str(tiny_model))
    assert score_texts(TEXTS, tok, model, batch_size=1) == pytest.approx(score_texts(TEXTS, tok, model, batch_size=4), abs=1e-5)
