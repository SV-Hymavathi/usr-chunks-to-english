"""Score system outputs against the English references: chrF++ and BLEU (sacreBLEU),
overall and per domain, with a paired bootstrap test between two systems."""
import random
from collections import defaultdict

from sacrebleu.metrics import BLEU, CHRF

CHRFPP = CHRF(word_order=2)
BLEU_M = BLEU()


def corpus_scores(hyps, refs):
    return {"chrF++": round(CHRFPP.corpus_score(hyps, [refs]).score, 1),
            "BLEU": round(BLEU_M.corpus_score(hyps, [refs]).score, 1)}


def by_domain(rows, hyps):
    groups = defaultdict(lambda: ([], []))
    for r, h in zip(rows, hyps):
        groups[r["domain"]][0].append(h)
        groups[r["domain"]][1].append(r["reference"])
    return {d: corpus_scores(h, ref) for d, (h, ref) in sorted(groups.items())}


def paired_bootstrap(hyps_a, hyps_b, refs, n=1000, seed=1):
    """Difference A - B in corpus chrF++ with a 95% confidence interval (Koehn 2004)."""
    rng = random.Random(seed)
    idx = list(range(len(refs)))
    diffs = []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        a = CHRFPP.corpus_score([hyps_a[i] for i in s], [[refs[i] for i in s]]).score
        b = CHRFPP.corpus_score([hyps_b[i] for i in s], [[refs[i] for i in s]]).score
        diffs.append(a - b)
    diffs.sort()
    full = CHRFPP.corpus_score(hyps_a, [refs]).score - CHRFPP.corpus_score(hyps_b, [refs]).score
    return round(full, 1), (round(diffs[int(0.025 * n)], 1), round(diffs[int(0.975 * n) - 1], 1))
