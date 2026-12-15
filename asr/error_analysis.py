"""Word-level error analysis on the DEV set (UWB-ATCC *train* split subset, never the test split).

Prints the most frequent deletions / insertions / substitutions, empty-output rate and WER by duration bin,
to decide which TSA generator improvements matter most.

usage: python asr/error_analysis.py --model /content/runs/run2/best --n 1500 --lookahead 6
"""
import argparse
import collections
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

import numpy as np


def align(r, h):
    """Levenshtein alignment -> list of (op, ref_word, hyp_word), op in {'=', 'S', 'D', 'I'}."""
    n, m = len(r), len(h)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    i, j, out = n, m, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (r[i - 1] != h[j - 1]):
            out.append(('=' if r[i - 1] == h[j - 1] else 'S', r[i - 1], h[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            out.append(('D', r[i - 1], None))
            i -= 1
        else:
            out.append(('I', None, h[j - 1]))
            j -= 1
    return out[::-1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--n', type=int, default=1500)
    ap.add_argument('--lookahead', type=int, default=6)
    ap.add_argument('--seed', type=int, default=23)
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    import eval_asr as E
    import train_nemotron as TN
    from atc_norm import norm
    dev = TN.load_dev_uwb_train(a.n, seed=a.seed)
    model, proc = E.load_model(a.model)
    hyps = E.transcribe(model, proc, [d['audio'] for d in dev], a.lookahead, 'en-US', 32)
    dels, ins, subs, ref_cnt = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    tot = collections.Counter()
    by_dur = collections.defaultdict(lambda: [0, 0])
    empty = 0
    rows = []
    for d, h in zip(dev, hyps):
        r, hh = d['ref'].split(), norm(h).split()
        empty += not hh
        ref_cnt.update(r)
        al = align(r, hh)
        e = sum(op != '=' for op, _, _ in al)
        for op, rw, hw in al:
            tot[op] += 1
            if op == 'D':
                dels[rw] += 1
            elif op == 'I':
                ins[hw] += 1
            elif op == 'S':
                subs[(rw, hw)] += 1
        b = min(int(len(d['audio']) / 16000 // 2) * 2, 10)
        by_dur[b][0] += e
        by_dur[b][1] += len(r)
        rows.append({'ref': d['ref'], 'hyp': ' '.join(hh), 'err': e, 'dur': round(len(d['audio']) / 16000, 2)})
    n_ref = sum(ref_cnt.values())
    print(f'WER {100 * (tot["S"] + tot["D"] + tot["I"]) / n_ref:.2f} | S {tot["S"]} D {tot["D"]} I {tot["I"]} | ref words {n_ref} | empty hyps {empty}/{len(dev)}')
    print('WER by duration bin (s):', {k: round(100 * v[0] / max(1, v[1]), 1) for k, v in sorted(by_dur.items())})
    print('TOP DELETIONS (word, count, rate):', [(w, c, round(c / ref_cnt[w], 2)) for w, c in dels.most_common(30)])
    print('TOP INSERTIONS:', ins.most_common(25))
    print('TOP SUBSTITUTIONS:', subs.most_common(40))
    worst = sorted(ref_cnt, key=lambda w: -(dels[w] + sum(c for (rw, _), c in subs.items() if rw == w)) / (ref_cnt[w] + 5))[:30]
    print('HIGHEST-ERROR FREQUENT REF WORDS:', [(w, ref_cnt[w]) for w in worst])
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as f:
            for r in sorted(rows, key=lambda x: -x['err']):
                f.write(json.dumps(r) + '\n')


if __name__ == '__main__':
    main()
