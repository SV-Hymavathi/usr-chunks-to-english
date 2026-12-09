"""Score the test outputs written by train.py and print a results table.

Usage: python src/report.py outputs/test_outputs.jsonl
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from data import strip_chunks  # noqa: E402
from evaluate import by_domain, corpus_scores, paired_bootstrap  # noqa: E402


def main(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    refs = [r["reference"] for r in rows]
    systems = {
        "Rule-only (chunks without brackets)": [strip_chunks(r["chunks"]) for r in rows],
        "Zero-shot model": [r["zero_shot"] for r in rows],
        "Fine-tuned model": [r["fine_tuned"] for r in rows],
    }
    print(f"Test set: {len(rows)} units\n")
    print(f"{'System':40s} {'chrF++':>7s} {'BLEU':>6s}")
    for name, hyps in systems.items():
        s = corpus_scores(hyps, refs)
        print(f"{name:40s} {s['chrF++']:7.1f} {s['BLEU']:6.1f}")
    print("\nchrF++ by domain (fine-tuned):")
    for d, s in by_domain([{"domain": r["domain"], "reference": r["reference"]} for r in rows],
                          systems["Fine-tuned model"]).items():
        print(f"  {d:10s} {s['chrF++']:5.1f}")
    diff, ci = paired_bootstrap(systems["Fine-tuned model"], systems["Rule-only (chunks without brackets)"], refs)
    print(f"\nFine-tuned minus rule-only: {diff:+.1f} chrF++, 95% CI [{ci[0]:+.1f}, {ci[1]:+.1f}]")
    print("\nFive examples:")
    for r in rows[:5]:
        print("  CHUNKS:", r["chunks"])
        print("  OUTPUT:", r["fine_tuned"])
        print("  REF   :", r["reference"], "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "outputs/test_outputs.jsonl")
