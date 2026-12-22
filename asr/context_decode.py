"""Conversation context for the RNN-T beam search: bias each transmission toward what was just said on the frequency.

A pilot readback repeats the controller's callsign, levels, headings and frequencies. On UWB-ATCC, about half of the
pilot words belong to a word pair already spoken in the previous 30 s (about a tenth by chance), yet clips were decoded
one by one. Here every recording is decoded in time order and the model's OWN earlier hypotheses (never a reference,
never a speaker role) form a small cache language model for the next transmission.

Score added per token w after prefix h, with m = longest suffix of h (up to --ctx-order - 1 tokens) seen in the context:
    ctx_weight * log((1 - lam_m) + lam_m * P_cache(w | suffix) / P_lm(w | h))
The mixture is a proper distribution, so the penalty for leaving the context is bounded by log(1 - lam_m): a pilot who
reads back a wrong level can still be transcribed as spoken. Nothing is applied without a matching suffix of >= 1 token.

usage (dev = whole conversations drawn from the UWB-ATCC *train* split, never a test split):
  python asr/context_decode.py dev  --model runs/r/best --lm lm/tsa6.pkl --clips 800 --grid 0,0.1,0.2,0.3
  python asr/context_decode.py test --model runs/r/best --lm lm/tsa6.pkl --corpora atco2,uwb --ctx-weight 0.2
"""
import argparse
import json
import math
import os
import re
import sys
import time
from collections import defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _d in (_ROOT, os.path.join(_ROOT, 'tsa'), _HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np

import lm_decode as L

FLOOR_P = 1e-3          # P_lm stand-in when no n-gram LM is loaded


# ------------------------------------------------------------------------------------------- conversation structure
_UWB = re.compile(r'^(uwb-atcc_.+)_(\d+)_(\d+)_([A-Z]+)$')
_ATCO2 = re.compile(r'^(.+?)(?:-([A-Z]+))?__(\d+)-(\d+)$')


def parse_id(uid):
    """Corpus clip id -> (recording, start s, end s, role or ''). Unknown ids are their own recording."""
    m = _UWB.match(uid)
    if m:
        return m[1], int(m[2]) / 100, int(m[3]) / 100, m[4]
    m = _ATCO2.match(uid)
    if m:
        return m[1], int(m[3]) / 100, int(m[4]) / 100, ''
    return uid, 0.0, 0.0, ''


def conversations(ids):
    """List of recordings, each a list of clip indices in time order."""
    rec = defaultdict(list)
    for i, u in enumerate(ids):
        r, s, e, _ = parse_id(u)
        rec[r].append((s, e, i))
    return [[i for _, _, i in sorted(v)] for v in rec.values()]


def previous(ids, conv, pos, window, turns):
    """Indices of the last `turns` clips that ended at most `window` s before clip conv[pos] starts (causal)."""
    start = parse_id(ids[conv[pos]])[1]
    out = [j for j in conv[:pos] if -0.5 <= start - parse_id(ids[j])[2] <= window]
    return out[-turns:] if turns else []


# ------------------------------------------------------------------------------------------- cache LM
class ContextBias:
    """Cache n-gram over the token sequences of the previous transmissions; score() is a pure function."""

    def __init__(self, seqs, lm=None, weight=0.2, lam=0.5, order=5):
        self.lm, self.w, self.order = lm, weight, order
        # Longer matches are stronger evidence that a readback is being followed.
        self.lam = [0.0] + [lam * m / (m + 1.0) for m in range(1, order)]
        self.next = defaultdict(lambda: defaultdict(int))
        for s in seqs:
            s = tuple(s)
            for i, w in enumerate(s):
                for m in range(1, min(order - 1, i) + 1):
                    self.next[s[i - m:i]][w] += 1
        self.next = {h: (dict(c), sum(c.values())) for h, c in self.next.items()}
        self._memo = {}

    def score(self, prefix, w):
        m = min(len(prefix), self.order - 1)
        while m and prefix[-m:] not in self.next:
            m -= 1
        if not m:
            return 0.0
        counts, tot = self.next[prefix[-m:]]
        c = counts.get(w, 0)
        lam = self.lam[m]
        if not c:
            return self.w * math.log(1.0 - lam)
        if self.lm is None:
            p = FLOOR_P
        else:
            n = self.lm.n - 1
            hist = ((L.BOS,) * n + prefix)[-n:] if n else ()
            key = (hist, w)
            if key not in self._memo:
                self._memo[key] = math.exp(self.lm.logp(hist, w))
            p = max(self._memo[key], 1e-6)
        return self.w * math.log((1.0 - lam) + lam * (c / tot) / p)


def decode_conversations(model, sp, encs, ids, batch=32, window=30.0, turns=4, ctx_weight=0.2, ctx_lam=0.5,
                         ctx_order=5, **kw):
    """Hypotheses in input order. Turn k of every recording is decoded in one batch, after all turns k-1."""
    convs = conversations(ids)
    dec = L.BatchDecoder(model, **kw)
    toks = [None] * len(ids)
    if ctx_weight == 0:
        waves = [list(range(len(ids)))]
    else:
        waves = [[(c, k) for c in convs if k < len(c)] for k in range(max(map(len, convs), default=0))]
    for wave in waves:
        jobs = []
        for x in wave:
            if ctx_weight == 0:
                jobs.append((x, None))
                continue
            conv, k = x
            prev = [toks[j] for j in previous(ids, conv, k, window, turns) if toks[j]]
            jobs.append((conv[k], ContextBias(prev, kw.get('lm'), ctx_weight, ctx_lam, ctx_order) if prev else None))
        jobs.sort(key=lambda j: -len(encs[j[0]]))
        for i in range(0, len(jobs), batch):
            part = jobs[i:i + batch]
            got = L.oom_split(lambda p: dec.decode_batch([encs[j] for j, _ in p], [c for _, c in p]), part)
            for (j, _), t in zip(part, got):
                toks[j] = t
    return [sp.decode(t) for t in toks]


# ------------------------------------------------------------------------------------------- data and scoring
def load_dev(clips, seed=11):
    """Whole conversations (>= 2 clips) from the UWB-ATCC train split until `clips` clips are collected."""
    import io
    import pandas as pd
    import soundfile as sf
    import soxr
    from atc_norm import norm
    from huggingface_hub import hf_hub_download
    p = hf_hub_download('Jzuluaga/uwb_atcc', 'data/train-00000-of-00002-4a9602acfde9f517.parquet', repo_type='dataset')
    df = pd.read_parquet(p)
    ids = df['id'].astype(str).tolist()
    convs = [c for c in conversations(ids) if len(c) >= 2]
    np.random.default_rng(seed).shuffle(convs)
    keep = []
    for c in convs:
        if len(keep) >= clips:
            break
        keep.extend(c)
    items = []
    for i in keep:
        ref = norm(df['text'].iloc[i])
        if not ref:
            continue
        y, sr = sf.read(io.BytesIO(df['audio'].iloc[i]['bytes']), dtype='float32')
        if sr != 16000:
            y = soxr.resample(y, sr, 16000).astype(np.float32)
        items.append({'id': ids[i], 'audio': y, 'ref': ref})
    return items


def errors(items, hyps):
    """Per-clip (errors, reference words)."""
    from atc_norm import norm
    from tsa import metrics4 as M4
    return np.array([(M4.wer_counts(it['ref'].split(), norm(h).split())[0], len(it['ref'].split()))
                     for it, h in zip(items, hyps)], float)


def report(items, err, base=None, boot=1000):
    """WER overall and per role; with base errors, the paired difference and its 95 % interval over recordings."""
    ids = [it['id'] for it in items]
    roles = np.array([parse_id(u)[3] for u in ids])
    out = {'wer': round(100 * err[:, 0].sum() / err[:, 1].sum(), 2)}
    for r in sorted(set(roles) - {''}):
        m = roles == r
        out[f'wer_{r}'] = round(100 * err[m, 0].sum() / err[m, 1].sum(), 2)
    if base is not None:
        g = np.array([[(err[c, 0] - base[c, 0]).sum(), err[c, 1].sum()] for c in conversations(ids)])
        idx = np.random.default_rng(0).integers(0, len(g), (boot, len(g)))
        d = 100 * g[idx, 0].sum(1) / g[idx, 1].sum(1)
        out['delta'] = round(100 * g[:, 0].sum() / g[:, 1].sum(), 2)
        out['ci95'] = [round(float(x), 2) for x in np.percentile(d, [2.5, 97.5])]
    return out


def run(a, name, items, model, processor, sp, lm, weights, dump=None):
    ids = [it['id'] for it in items]
    wavs = L.pad_wavs([it['audio'] for it in items], a.pad_start, a.pad_end, a.pad_db)
    res = []
    for la in [int(x) for x in a.lookahead.split(',')]:
        encs = L.encode(model, processor, wavs, la)
        base = None
        for w in weights:
            for lam in ([a.ctx_lam] if w == 0 else [float(x) for x in str(a.lam_grid or a.ctx_lam).split(',')]):
                t0 = time.time()
                hyps = decode_conversations(model, sp, encs, ids, batch=a.batch, window=a.window, turns=a.turns, ctx_weight=w,
                                            ctx_lam=lam, ctx_order=a.ctx_order, lm=lm, lm_weight=a.lm_weight,
                                            len_bonus=a.len_bonus, beam=a.beam)
                err = errors(items, hyps)
                r = {'set': name, 'la': la, 'ctx_weight': w, 'lam': lam, **report(items, err, base), 'sec': round(time.time() - t0)}
                if w == 0:
                    base = err
                print(json.dumps(r), flush=True)
                res.append(r)
                if dump:
                    with open(dump, 'a', encoding='utf-8') as f:
                        for it, h in zip(items, hyps):
                            f.write(json.dumps({'set': name, 'la': la, 'w': w, 'lam': lam, 'id': it['id'], 'ref': it['ref'], 'hyp': h}) + '\n')
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['dev', 'test'])
    ap.add_argument('--model', required=True)
    ap.add_argument('--lm', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--dump', default=None)
    ap.add_argument('--clips', type=int, default=800)
    ap.add_argument('--dev-seed', type=int, default=11)
    ap.add_argument('--corpora', default='atco2,uwb')
    ap.add_argument('--lookahead', default='6')
    ap.add_argument('--grid', default='0,0.1,0.2,0.3', help='dev: context weights (0 = the clip-by-clip baseline)')
    ap.add_argument('--lam-grid', default='', help='dev: mixture weights to cross with --grid')
    ap.add_argument('--ctx-weight', type=float, default=0.2, help='test: context weight')
    ap.add_argument('--ctx-lam', type=float, default=0.5)
    ap.add_argument('--ctx-order', type=int, default=5, help='longest context n-gram, in tokens')
    ap.add_argument('--window', type=float, default=30.0, help='seconds of history')
    ap.add_argument('--turns', type=int, default=4, help='max previous transmissions')
    ap.add_argument('--lm-weight', type=float, default=0.15)
    ap.add_argument('--len-bonus', type=float, default=0.8)
    ap.add_argument('--beam', type=int, default=4)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--pad-start', type=float, default=0.5)
    ap.add_argument('--pad-end', type=float, default=0.3)
    ap.add_argument('--pad-db', type=float, default=-60.0)
    a = ap.parse_args(argv)
    model, processor, sp, lm = L._load(a)
    if a.mode == 'dev':
        weights = [float(x) for x in a.grid.split(',')]
        res = run(a, f'dev{a.dev_seed}', load_dev(a.clips, a.dev_seed), model, processor, sp, lm, weights, a.dump)
    else:
        import eval_asr as E
        res = []
        for c in a.corpora.split(','):
            res += run(a, c, E.load_corpus(c), model, processor, sp, lm, [0.0, a.ctx_weight], a.dump)
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()
