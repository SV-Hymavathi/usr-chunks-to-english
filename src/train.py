"""Fine-tune a small sequence-to-sequence model (default: google/flan-t5-base) to turn
USR-derived English chunks into a fluent sentence, then translate the test set.

Usage (in Colab, from the repository folder):
    python src/train.py --model google/flan-t5-base --epochs 8 --out outputs
"""
import argparse
import json
import os
import random
import sys

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from data import load_corpus, load_splits, make_input  # noqa: E402


def batches(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def generate(model, tok, rows, device, batch_size=32, max_len=128):
    model.eval()
    outs = []
    with torch.no_grad():
        for b in batches(rows, batch_size):
            enc = tok([make_input(r) for r in b], return_tensors="pt", padding=True,
                      truncation=True, max_length=256).to(device)
            gen = model.generate(**enc, max_new_tokens=max_len, num_beams=4)
            outs += tok.batch_decode(gen, skip_special_tokens=True)
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/flan-t5-base")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    splits = load_splits(load_corpus())
    print({k: len(v) for k, v in splits.items()})

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model).to(device)

    # Zero-shot output of the untrained model, for comparison.
    zero = generate(model, tok, splits["test"], device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    train = list(splits["train"])
    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train)
        total = 0.0
        for b in batches(train, args.batch_size):
            enc = tok([make_input(r) for r in b], return_tensors="pt", padding=True,
                      truncation=True, max_length=256).to(device)
            lab = tok([r["reference"] for r in b], return_tensors="pt", padding=True,
                      truncation=True, max_length=128).input_ids.to(device)
            lab[lab == tok.pad_token_id] = -100
            loss = model(**enc, labels=lab).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            total += loss.item()
        print(f"epoch {epoch}: mean loss {total / max(1, len(train) // args.batch_size):.3f}")

    tuned = generate(model, tok, splits["test"], device)
    with open(os.path.join(args.out, "test_outputs.jsonl"), "w", encoding="utf-8") as f:
        for r, z, t in zip(splits["test"], zero, tuned):
            f.write(json.dumps({"id": r["id"], "domain": r["domain"], "chunks": r["generator_chunks"],
                                "reference": r["reference"], "zero_shot": z, "fine_tuned": t},
                               ensure_ascii=False) + "\n")
    print("Wrote", os.path.join(args.out, "test_outputs.jsonl"))


if __name__ == "__main__":
    main()
