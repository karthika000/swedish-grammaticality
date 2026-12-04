"""Upload the trained model and the training data to the Hugging Face Hub.

Requires `huggingface-cli login` (or HF_TOKEN) first.

Example:
    python scripts/publish.py --user my-hf-name
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

MODEL_CARD = """---
language: sv
license: apache-2.0
base_model: {base}
datasets: [{dataset}]
pipeline_tag: text-classification
---
# Swedish grammaticality scorer

Fine-tuned from `{base}` to score the grammatical correctness of Swedish text.
`sigmoid(logits[0])` is a score in [0, 1]; higher means more grammatical.

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer
tok = AutoTokenizer.from_pretrained("{model}")
model = AutoModelForSequenceClassification.from_pretrained("{model}")
enc = tok(["Den gamla bro över älven renoverades förra sommaren."], return_tensors="pt")
print(model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits.sigmoid())
```

Training data: [{dataset}](https://huggingface.co/datasets/{dataset}). Code: {github}
"""

DATASET_CARD = """---
language: sv
license: cc-by-sa-4.0
task_categories: [text-classification]
configs:
  - config_name: default
    data_files:
      - split: train
        path: train.jsonl
      - split: validation
        path: validation.jsonl
---
# Swedish grammaticality training data

Each row has `text`, `score` (0-1, higher = more grammatical), `label` (good/poor),
`errors` (error types present), `source` and `group` (a clean text and its corrupted
copy share a group).

Sources:
- `wikipedia`: prose paragraphs from Swedish Wikipedia (CC BY-SA 4.0) and copies with
  1-8 synthetic errors from a rule-based generator.
- `dalaj`: DaLAJ-GED-SuperLim 2.0 (Volodina et al., CC BY 4.0) learner sentences, plus
  synthetic corruptions of its correct sentences.
- `starter`: the example data of the AI Sweden selection task (upsampled 3x).

Built with `scripts/build_dataset.py` in {github}.
"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--user", required=True, help="Hugging Face user or organisation")
    p.add_argument("--model-dir", default="models/scorer")
    p.add_argument("--data-dir", default="data/built")
    p.add_argument("--model-name", default="swedish-grammaticality-modernbert-base")
    p.add_argument("--dataset-name", default="swedish-grammaticality-data")
    p.add_argument("--base-model", default="AI-Sweden-Models/ModernBERT-base")
    p.add_argument("--github", default="https://github.com/YOUR_GITHUB/swedish-grammaticality")
    args = p.parse_args()

    api = HfApi()
    model_id, dataset_id = f"{args.user}/{args.model_name}", f"{args.user}/{args.dataset_name}"
    fmt = dict(base=args.base_model, model=model_id, dataset=dataset_id, github=args.github)

    api.create_repo(dataset_id, repo_type="dataset", exist_ok=True)
    (Path(args.data_dir) / "README.md").write_text(DATASET_CARD.format(**fmt), encoding="utf-8")
    api.upload_folder(repo_id=dataset_id, repo_type="dataset", folder_path=args.data_dir)

    api.create_repo(model_id, exist_ok=True)
    (Path(args.model_dir) / "README.md").write_text(MODEL_CARD.format(**fmt), encoding="utf-8")
    api.upload_folder(repo_id=model_id, folder_path=args.model_dir)

    print(f"Model:   https://huggingface.co/{model_id}\nDataset: https://huggingface.co/datasets/{dataset_id}")


if __name__ == "__main__":
    main()
