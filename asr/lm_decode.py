"""RNN-T beam search with shallow fusion of an ATC phraseology language model (100 % synthetic text).

The LM is an interpolated Kneser-Ney n-gram over the ASR model's own SentencePiece tokens, trained on TSA
phraseology only (no real transcripts). Decoding encodes each utterance once (same offline chunked-attention pass as
training), then runs a frame-synchronous beam search: on every encoder frame each hypothesis may emit up to
--max-sym tokens; candidates are ranked by  log P_asr + lm_weight * log P_lm + len_bonus * n_tokens,  and the
end-of-sentence LM score is added before picking the best hypothesis.

usage:
  python asr/lm_decode.py build --model runs/r1/best --out lm/tsa4.pkl --num 150000
  python asr/lm_decode.py dev   --model runs/r1/best --lm lm/tsa4.pkl --n 800 --lookahead 6 --grid
  python asr/lm_decode.py test  --model runs/r1/best --lm lm/tsa4.pkl --corpora atco2,uwb,atcosim --lm-weight 0.3
"""
import argparse
import json
import math
import time
import os
import pickle
import sys
from collections import defaultdict
from itertools import islice
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _d in (_ROOT, os.path.join(_ROOT, 'tsa'), _HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np

BOS, EOS = -1, -2


# ------------------------------------------------------------------------------------------- n-gram LM
class KNLM:
    """Interpolated Kneser-Ney (absolute discount D) over integer token ids; BOS/EOS are -1/-2."""

    def __init__(self, order=4, D=0.75):
        self.n, self.D = order, D

    def fit(self, sents):
        n = self.n
        cnt = [defaultdict(int) for _ in range(n + 1)]          # cnt[k][ngram of length k]
        for s in sents:
            s = [BOS] * (n - 1) + list(s) + [EOS]
            for i in range(n - 1, len(s)):
                for k in range(1, n + 1):
                    cnt[k][tuple(s[i - k + 1:i + 1])] += 1
        # KN: lower orders use continuation counts N1+(. w_k)
        cc = [None] + [defaultdict(int) for _ in range(n)]
        for k in range(2, n + 1):
            for g in cnt[k]:
                cc[k - 1][g[1:]] += 1
        cc[n] = cnt[n]
        self.c = cc                                          # count used at each order
        self.ctx_tot = [defaultdict(int) for _ in range(n + 1)]
        self.ctx_types = [defaultdict(int) for _ in range(n + 1)]
        for k in range(1, n + 1):
            for g, v in self.c[k].items():
                self.ctx_tot[k][g[:-1]] += v
                self.ctx_types[k][g[:-1]] += 1
        self.V = len(self.c[1]) + 1
        self.c = [dict(x) if x is not None else None for x in self.c]
        self.ctx_tot = [dict(x) for x in self.ctx_tot]
        self.ctx_types = [dict(x) for x in self.ctx_types]
        return self

    def logp(self, hist, w):
        """log P(w | last n-1 tokens of hist); hist is a tuple (BOS-padded by the caller or shorter)."""
        p = 1.0 / self.V
        for k in range(1, self.n + 1):
            h = tuple(hist[len(hist) - (k - 1):]) if k > 1 else ()
            if k > 1 and len(h) < k - 1:
                break
            tot = self.ctx_tot[k].get(h, 0)
            if tot == 0:
                continue
            c = self.c[k].get(h + (w,), 0)
            p = max(c - self.D, 0) / tot + self.D * self.ctx_types[k][h] / tot * p
        return math.log(max(p, 1e-12))


class _LMUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == 'KNLM':              # LMs built by running this file as a script were pickled as __main__.KNLM
            return KNLM
        return super().find_class(module, name)


def load_lm(path):
    with open(path, 'rb') as f:
        return _LMUnpickler(f).load()


def build(a):
    import sentencepiece as spm
    from atc_norm import norm
    from tsa import atc_text as T
    sp = spm.SentencePieceProcessor(model_file=os.path.join(a.model, 'tokenizer.model'))
    sents, i = [], 0
    while len(sents) < a.num:
        text, _, meta = T.sample(T.Gen(f'lm-{a.seed}-{i}'))
        i += 1
        t = norm(text)
        if meta['lang'] == 'en' and t:
            sents.append(sp.encode(t))
    lm = KNLM(a.order).fit(sents)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'wb') as f:
        pickle.dump(lm, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f'LM order {a.order} on {len(sents)} utterances, {sum(len(s) for s in sents)} tokens, '
          f'{len(lm.c[a.order])} {a.order}-grams -> {a.out}', flush=True)


# ------------------------------------------------------------------------------------------- decoding
def noise_floor(w, frame=320, q=10):
    """RMS of the quietest frames (q-th percentile of 20 ms frame RMS)."""
    n = len(w) // frame
    if n < 3:
        return float(np.sqrt(np.mean(np.square(w)) + 1e-12))
    rms = np.sqrt(np.mean(np.square(w[:n * frame].reshape(n, frame)), axis=1) + 1e-12)
    return float(np.percentile(rms, q))


def pad_wavs(wavs, start=0.0, end=0.0, level_db=-60.0, seed=0, auto=None):
    """Surround each clip with low-level noise. Corpus clips start on the first syllable, while a live stream
    always has audio before the push-to-talk: padding the start simulates that left context.
    auto = dB offset to the clip's own noise floor (None: fixed level_db dBFS)."""
    if start <= 0 and end <= 0:
        return wavs
    rng = np.random.default_rng(seed)
    out = []
    for w in wavs:
        w = np.asarray(w, np.float32)
        amp = noise_floor(w) * 10 ** (auto / 20) if auto is not None else 10 ** (level_db / 20)
        a = (rng.standard_normal(int(start * 16000)) * amp).astype(np.float32)
        b = (rng.standard_normal(int(end * 16000)) * amp).astype(np.float32)
        out.append(np.concatenate([a, w, b]))
    return out


def oom_split(fn, items, retries=3, wait=20.0):
    """fn(items) -> list, one result per item. On CUDA out-of-memory (e.g. a training job shares the GPU) the
    batch is split in halves and retried; a single item is retried after `wait` seconds, `retries` times."""
    import torch
    try:
        return fn(items)
    except torch.OutOfMemoryError:
        if len(items) <= 1 and retries <= 0:
            raise
    # Out of the except block: its traceback would keep the failed attempt's activations alive.
    torch.cuda.empty_cache()
    if len(items) > 1:
        h = len(items) // 2
        return oom_split(fn, items[:h], retries, wait) + oom_split(fn, items[h:], retries, wait)
    print(f'OOM on a single item, retrying in {wait:.0f} s', flush=True)
    time.sleep(wait)
    return oom_split(fn, items, retries - 1, wait)


def encode(model, processor, wavs, lookahead, batch_size=16):
    """Offline chunked-attention encoding (as in training) -> list of (T_i, D) float tensors on the model device."""
    import torch
    dev = next(model.parameters()).device
    out = [None] * len(wavs)
    order = np.argsort([-len(w) for w in wavs])

    def enc_batch(idx):
        inp = processor([np.asarray(wavs[j], np.float32) for j in idx], sampling_rate=16000, language='en-US',
                        return_tensors='pt')
        dt = next(model.parameters()).dtype
        with torch.inference_mode():                     # features cast to the model dtype, exactly as generate() is fed
            enc = model.get_audio_features(input_features=inp['input_features'].to(dev, dt),
                                           attention_mask=inp['attention_mask'].to(dev),
                                           num_lookahead_tokens=lookahead, prompt_ids=inp['prompt_ids'].to(dev),
                                           output_attention_mask=True)   # valid lengths exactly as generate()
        h = enc.pooler_output.to(next(model.parameters()).dtype)
        am = getattr(enc, 'attention_mask', None)
        if am is not None:
            lens = am.sum(-1).tolist()
        else:
            ratio = inp['attention_mask'].shape[1] / h.shape[1]
            lens = [min(h.shape[1], math.ceil(float(x) / ratio)) for x in inp['attention_mask'].sum(-1)]
        return [h[k, :int(lens[k])] for k in range(len(idx))]

    for i in range(0, len(order), batch_size):
        idx = list(order[i:i + batch_size])
        for j, e in zip(idx, oom_split(enc_batch, idx)):
            out[j] = e
    return out


class Decoder:
    def __init__(self, model, lm=None, lm_weight=0.0, len_bonus=0.0, beam=4, max_sym=10, topk=8, blank_bias=0.0,
                 ilm_weight=0.0):
        import torch
        self.torch = torch
        self.m, self.lm = model, lm
        self.lw, self.lb, self.beam, self.max_sym, self.topk = lm_weight, len_bonus, beam, max_sym, topk
        self.bb = blank_bias
        # ILME: the predictor + joint with a zero encoder frame estimate the transducer's internal LM; subtracting
        # it (weight ilm_weight) stops the external LM from double-counting the grammar prior.
        self.ilw = ilm_weight
        self.blank = model.config.blank_token_id
        self.lstm = model.decoder.lstm
        L, H = self.lstm.num_layers, self.lstm.hidden_size
        dev, dt = next(model.parameters()).device, next(model.parameters()).dtype
        with torch.inference_mode():
            z = (torch.zeros(L, 1, H, device=dev, dtype=dt), torch.zeros(L, 1, H, device=dev, dtype=dt))
            g0, st0 = self._step(torch.tensor([self.blank], device=dev), z)
        self.g0, self.st0 = g0[0], (st0[0][:, 0], st0[1][:, 0])

    def _step(self, toks, state):
        d = self.m.decoder
        e = d.embedding(toks)[:, None, :]
        o, (h, c) = self.lstm(e, state)
        return d.decoder_projector(o[:, 0]), (h, c)

    def _lm(self, hist, w):
        if self.lm is None or self.lw == 0:
            return 0.0
        return self.lm.logp(hist, w)

    def _initial(self):
        # tokens tuple -> ASR and LM scores, predictor output and recurrent state
        return {(): dict(asr=0.0, lm=0.0, ilm=0.0, bias=0.0, g=self.g0, st=self.st0)}

    def _score(self, k, x):
        return x['asr'] + self.lw * x['lm'] - self.ilw * x['ilm'] + x['bias'] + self.lb * len(k)

    def _joint_scores(self, predictors, frames, blank_only):
        torch = self.torch
        logits = self.m.joint(decoder_hidden_states=torch.stack(predictors), encoder_hidden_states=frames)
        lp = torch.log_softmax(logits.float(), -1)
        blanks = (lp[:, self.blank] + self.bb).tolist()
        if blank_only:
            return blanks, None, None, None
        lp[:, self.blank] = -1e9
        values, tokens = lp.topk(self.topk, dim=-1)
        ilm = None
        if self.ilw:
            l0 = self.m.joint(decoder_hidden_states=torch.stack(predictors),
                              encoder_hidden_states=torch.zeros_like(frames)).float()
            l0[:, self.blank] = -1e9                   # internal LM over non-blank tokens only
            ilm = torch.log_softmax(l0, -1).gather(1, tokens).tolist()
        return blanks, values.tolist(), tokens.tolist(), ilm

    def _advance(self, active, nxt, scores, offset=0, ctx=None):
        """Accumulate blank alignments and prune emissions within one utterance.
        ctx: optional per-utterance bias with score(prefix, token) -> log-domain bonus (asr/context_decode.py)."""
        blanks, values, tokens, ilm = scores
        cands = []
        n_lm = self.lm.n - 1 if self.lm is not None else 0
        for i, (k, x) in enumerate(active.items(), offset):
            # Leaving a frame always costs a blank, even after max_sym emissions.
            asr = x['asr'] + blanks[i]
            if k in nxt:
                asr = float(np.logaddexp(nxt[k]['asr'], asr))
            nxt[k] = dict(x, asr=asr)
            if values is not None:
                hist = ((BOS,) * n_lm + k)[-n_lm:] if n_lm else ()
                for j, (v, w) in enumerate(zip(values[i], tokens[i])):
                    cands.append((x['asr'] + v, x['lm'] + self._lm(hist, w), k, w, x['st'],
                                  x['ilm'] + (ilm[i][j] if ilm is not None else 0.0),
                                  x['bias'] + (ctx.score(k, w) if ctx is not None else 0.0)))
        if not cands:
            return []

        def rank(c):
            return c[0] + self.lw * c[1] - self.ilw * c[5] + c[6] + self.lb * (len(c[2]) + 1)

        cands.sort(key=rank, reverse=True)
        floor = sorted((self._score(k, v) for k, v in nxt.items()), reverse=True)
        cutoff = floor[self.beam - 1] if len(floor) >= self.beam else -1e18
        # >=: a tie with the blank path emits, like argmax in HF generate (the blank id is the last index).
        # The joint runs in bf16, so exact ties at the emit/blank boundary are frequent; '>' turned them into
        # deletions (33 extra empty outputs on 800 dev clips).
        return [c for c in cands[:self.beam] if rank(c) >= cutoff]

    def _predict(self, cands):
        """Return one (prefix, hypothesis) pair per surviving emission, in row order."""
        torch = self.torch
        toks = torch.tensor([c[3] for c in cands], device=self.g0.device)
        st = (torch.stack([c[4][0] for c in cands], 1), torch.stack([c[4][1] for c in cands], 1))
        g, (hh, cc) = self._step(toks, st)
        # Within a sub-step every child has a unique parent prefix and top-k token.
        # Alignments that emitted different numbers of tokens meet at the blank in _advance.
        return [(k + (w,), dict(asr=asr, lm=lm, ilm=il, bias=b, g=g[j], st=(hh[:, j], cc[:, j])))
                for j, (asr, lm, k, w, _, il, b) in enumerate(cands)]

    def _prune(self, nxt):
        return dict(sorted(nxt.items(), key=lambda kv: -self._score(*kv))[:self.beam])

    def _best(self, hyps):
        n_lm = self.lm.n - 1 if self.lm is not None else 0

        def final(kv):
            k, x = kv
            hist = ((BOS,) * n_lm + k)[-n_lm:] if n_lm else ()
            return self._score(k, x) + self.lw * self._lm(hist, EOS)

        return list(max(hyps.items(), key=final)[0])

    def decode(self, h, ctx=None):
        hyps = self._initial()
        with self.torch.inference_mode():
            for t in range(h.shape[0]):
                nxt = {}
                active = hyps
                for s in range(self.max_sym + 1):
                    scores = self._joint_scores([x['g'] for x in active.values()], h[t][None], s == self.max_sym)
                    cands = self._advance(active, nxt, scores, ctx=ctx)
                    if not cands:
                        break
                    active = dict(self._predict(cands))
                hyps = self._prune(nxt)
        return self._best(hyps)


class BatchDecoder(Decoder):
    """Batch neural calls while preserving each utterance's prefix order and stable pruning.

    Batch-dependent floating-point rounding near a cutoff or a backend's topk ordering
    for tied logits can still change a decision compared with single-utterance decoding.
    """

    def decode_batch(self, hs: list['Tensor'], ctxs=None) -> list[list[int]]:
        """Decode a list of (T_i, D) encoder tensors, returning token lists in input order.
        ctxs: optional list (one entry or None per utterance) of context biases, see _advance."""
        hyps = [self._initial() for _ in hs]
        with self.torch.inference_mode():
            for t in range(max((len(h) for h in hs), default=0)):
                active = {i: hyps[i] for i, h in enumerate(hs) if t < len(h)}
                nxt = {i: {} for i in active}
                for s in range(self.max_sym + 1):
                    # Contiguous rows per utterance, in the same order as Decoder.decode.
                    predictors, frames = [], []
                    for i, beam in active.items():
                        predictors.extend(x['g'] for x in beam.values())
                        frames.extend([hs[i][t]] * len(beam))
                    scores = self._joint_scores(predictors, self.torch.stack(frames), s == self.max_sym)

                    cands, spans = [], {}
                    offset = 0
                    for i, beam in active.items():
                        keep = self._advance(beam, nxt[i], scores, offset, ctxs[i] if ctxs else None)
                        offset += len(beam)
                        if keep:
                            start = len(cands)
                            cands.extend(keep)
                            spans[i] = slice(start, len(cands))
                    if not cands:
                        break
                    children = self._predict(cands)
                    active = {i: dict(children[span]) for i, span in spans.items()}

                # Include beams that stopped emitting before the last sub-step.
                for i, completed in nxt.items():
                    hyps[i] = self._prune(completed)
        return [self._best(beam) for beam in hyps]


def run_decode(model, sp, encs, batch=16, **kw):
    if batch <= 1:
        dec = Decoder(model, **kw)
        return [sp.decode(t) for h in encs for t in oom_split(lambda hs: [dec.decode(x) for x in hs], [h])]

    dec = BatchDecoder(model, **kw)
    results = []
    it = iter(encs)
    while chunk := list(islice(it, batch)):
        results.extend(sp.decode(tokens) for tokens in oom_split(dec.decode_batch, chunk))
    return results


def _load(a):
    import sentencepiece as spm
    import eval_asr as E
    model, processor = E.load_model(a.model)
    sp = spm.SentencePieceProcessor(model_file=os.path.join(a.model, 'tokenizer.model'))
    lm = None
    if a.lm:
        lm = load_lm(a.lm)
    return model, processor, sp, lm


def dev(a):
    import eval_asr as E
    import train_nemotron as TR
    model, processor, sp, lm = _load(a)
    items = TR.load_dev_uwb_train(a.n, seed=a.dev_seed)
    res, rows = [], {}
    for la in [int(x) for x in a.lookahead.split(',')]:
        encs = encode(model, processor, pad_wavs([it['audio'] for it in items], a.pad_start, a.pad_end, a.pad_db, auto=a.pad_auto), la)
        grid = [(0.0, 0.0, 1, 0.0)] if not a.grid else [(0.0, 0.0, 1, 0.0), (0.0, 0.0, a.beam, 0.0), (0.0, 0.5, a.beam, 0.0),
                                                         (0.0, 0.0, a.beam, -0.5)] + [
            (w, b, a.beam, 0.0) for w in (0.1, 0.2, 0.3, 0.45) for b in (0.5, 1.0, 1.5, 2.0)]
        grid = [g + (a.ilm_weight,) for g in grid]
        if a.lm_weight or a.len_bonus or a.blank_bias:
            grid = [(a.lm_weight, a.len_bonus, a.beam, a.blank_bias, a.ilm_weight)]
        if a.pairs:   # lm_weight:len_bonus[:ilm_weight]
            grid = []
            for p in a.pairs.split(','):
                v = [float(x) for x in p.split(':')]
                grid.append((v[0], v[1], a.beam, a.blank_bias, v[2] if len(v) > 2 else a.ilm_weight))
        for w, b, k, bb, il in grid:
            hyps = run_decode(model, sp, encs, batch=a.batch, lm=lm, lm_weight=w, len_bonus=b, beam=k,
                              max_sym=a.max_sym, blank_bias=bb, ilm_weight=il)
            s, _ = E.score(items, hyps)
            r = {'la': la, 'lm_weight': w, 'len_bonus': b, 'beam': k, 'blank_bias': bb, 'ilm_weight': il, 'wer': s['wer_pct'],
                 'callsign_f1': s.get('callsign_f1_pct'), 'empty': sum(not h.strip() for h in hyps)}
            print(json.dumps(r), flush=True)
            res.append(r)
            for it, h in zip(items, hyps):
                rows.setdefault(it['id'], {'id': it['id'], 'ref': it['ref']})[f'hyp{la}'] = h
        del encs
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(res, f, indent=1)
    if a.dump:
        with open(a.dump, 'w', encoding='utf-8') as f:
            for r in rows.values():
                f.write(json.dumps(r) + '\n')


def test(a):
    import eval_asr as E
    model, processor, sp, lm = _load(a)
    out = {}
    for corpus in a.corpora.split(','):
        items = E.load_corpus(corpus) if hasattr(E, 'load_corpus') else E.load_eval(corpus)
        for la in [int(x) for x in a.lookahead.split(',')]:
            encs = encode(model, processor, pad_wavs([it['audio'] for it in items], a.pad_start, a.pad_end, a.pad_db, auto=a.pad_auto), la)
            hyps = run_decode(model, sp, encs, batch=a.batch, lm=lm, lm_weight=a.lm_weight, len_bonus=a.len_bonus,
                              beam=a.beam, max_sym=a.max_sym, blank_bias=a.blank_bias, ilm_weight=a.ilm_weight)
            s, _ = E.score(items, hyps)
            out[f'{corpus}_la{la}'] = s
            del encs
            print(f'[{corpus} lookahead={la}] ' + json.dumps({k: s[k] for k in ('n', 'wer_pct') if k in s}), flush=True)
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(out, f, indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['build', 'dev', 'test'])
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--lm', default=None)
    ap.add_argument('--num', type=int, default=150000)
    ap.add_argument('--order', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n', type=int, default=800)
    ap.add_argument('--dev-seed', type=int, default=11)
    ap.add_argument('--lookahead', default='6')
    ap.add_argument('--corpora', default='atco2,uwb,atcosim')
    ap.add_argument('--grid', action='store_true')
    ap.add_argument('--lm-weight', type=float, default=0.0)
    ap.add_argument('--len-bonus', type=float, default=0.0)
    ap.add_argument('--beam', type=int, default=4)
    ap.add_argument('--batch', type=int, default=16, help='utterances per search batch (0 or 1 for single decoding)')
    ap.add_argument('--max-sym', type=int, default=10, help='max tokens per 80 ms frame: the streaming encoder emits in bursts at chunk ends, 2 dropped word pieces')
    ap.add_argument('--blank-bias', type=float, default=0.0)
    ap.add_argument('--ilm-weight', type=float, default=0.0, help='internal LM estimation (zero encoder frame) subtracted')
    ap.add_argument('--pairs', default='', help="dev: comma list of lm_weight:len_bonus decoded on one encoding")
    ap.add_argument('--pad-start', type=float, default=0.0, help='seconds of low-level noise before each clip')
    ap.add_argument('--pad-end', type=float, default=0.0, help='seconds of low-level noise after each clip')
    ap.add_argument('--pad-db', type=float, default=-60.0, help='padding noise level, dBFS')
    ap.add_argument('--pad-auto', type=float, default=None, help="padding at the clip's noise floor + this many dB (overrides --pad-db)")
    ap.add_argument('--dump', default='', help='dev: jsonl of id/ref/hyp<la> (last setting of each lookahead)')
    a = ap.parse_args(argv)
    {'build': build, 'dev': dev, 'test': test}[a.mode](a)


if __name__ == '__main__':
    main()
