"""Revoice clean synthetic ATC audio with short VoxPopuli speaker prompts.

OpenVoice V2 (MIT code and weights) separates reference tone colour from source
accent/style (myshell-ai/OpenVoice docs/QA.md). Its fixed-size speaker embedding
suits one 3-10 s prompt per speaker. The kNN-VC README recommends longer reference
sets for frame matching, and FreeVC needs a separate WavLM-Large checkpoint.
CosyVoice-300M (Apache-2.0) also supports VC but documents a Python 3.10 stack
with submodules. Check short callsigns and cross-gender prosody by ear as well as WER.

Colab, Python 3.13 with CUDA torch 2.x (>=2.4) already installed, from the repo root:
  pip install librosa soundfile soxr     # do NOT pin transformers/huggingface-hub: the trainer's env must stay as is
  pip install --no-deps git+https://github.com/myshell-ai/OpenVoice.git@74a1d147b17a8c3092dd5430504bd83ef6c7eb23
  python asr/vc_convert.py --in-manifest 'synth/*/manifest.jsonl' --prompts omni_prompts --out synth/vc --num 10000

Use the batched model behind openvoice/api.py directly. This avoids its TTS,
VAD and watermark dependencies and setup.py's Python 3.9-era numpy==1.22.0.
Resume with unchanged inputs and options. Sampling precedes resume filtering.
"""
import argparse
import glob
import hashlib
import heapq
import itertools
import json
import math
import random
import re
import time
from collections import defaultdict
from pathlib import Path


def lang_weights(value):
    weights = {}
    try:
        for item in value.split(','):
            lang, weight = item.strip().split(':')
            w = float(weight)
            if not lang.isidentifier() or not math.isfinite(w) or w < 0:
                raise ValueError
            weights[lang] = w
    except ValueError:
        raise argparse.ArgumentTypeError('expected nonnegative weights like cs:3,sk:2,pl:1.5') from None
    return weights


def gender(value):
    return {'f': 'female', 'female': 'female', 'm': 'male', 'male': 'male'}.get(str(value).strip().lower())


class Targets:
    def __init__(self, prompts, weights):
        self.weights = weights
        self.groups = defaultdict(lambda: defaultdict(list))
        self.clones = {}
        for p in prompts:
            lang, g = p['lang'], gender(p.get('gender'))
            self.clones[f"{lang}:{p['speaker']}"] = g
            if weights.get(lang, 1) > 0:
                self.groups[None][lang].append(p)
                if g:
                    self.groups[g][lang].append(p)
        if not self.groups[None]:
            raise ValueError('no prompts with positive language weight')

    def source_gender(self, src):
        g = gender(src.get('gender')) or gender(src.get('voice_gender'))
        if g:
            return g
        voice = src.get('voice') or ''
        if voice.startswith('design:'):
            return gender(voice[7:].split(',')[0])
        if voice.startswith(('clone:', 'chatterbox:')):
            return self.clones.get(':'.join(voice.split(':')[1:3]))
        # Kokoro blends can mix genders. Only infer unambiguous labels.
        codes = set(re.findall(r'(?:^|[:+])[a-z]([fm])_', voice))
        return gender(codes.pop()) if len(codes) == 1 else None

    def pick(self, src, rng, p_same):
        g = self.source_gender(src)
        if g and rng.random() >= p_same:
            g = 'female' if g == 'male' else 'male'
        pool = self.groups.get(g) or self.groups[None]
        # Without explicit language weighting, every eligible speaker is equiprobable.
        weights = [self.weights.get(k, 1) if self.weights else len(pool[k]) for k in pool]
        lang = rng.choices(list(pool), weights=weights)[0]
        return rng.choice(pool[lang])


def rows(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:      # torn line from an interrupted writer / sync: skip it
                    continue


def sources(pattern, seed):
    seen = set()
    paths = {Path(p) for pat in pattern.split(',') for p in glob.glob(pat.strip(), recursive=True)}   # comma-separated globs
    for path in sorted(paths):
        for src in rows(path):
            # make_synth writes several radio renders per Piper uid, with clean=null
            # unless --keep-clean was set. Other clean manifests may omit the field.
            clean = src.get('clean', src.get('audio_filepath'))
            if not clean or 'vc_target' in src:
                continue
            key = (src.get('engine', 'piper'), src['uid'])
            if key in seen:
                continue
            seen.add(key)
            uid = 'vc_' + hashlib.blake2b(json.dumps([seed, *key]).encode(), digest_size=12).hexdigest()
            yield uid, src, path.parent, Path(clean)


def manifest_row(src, uid, target, path, samples, qc_wer):
    return dict(src, uid=uid, src_uid=src['uid'], engine=src.get('engine', 'piper') + '+vc',
                vc_target=f"{target['lang']}/{target['speaker']}", audio_filepath=str(path), clean=str(path),
                always_fly=True, duration=round(samples / 16000, 3), qc_wer=qc_wer)


def load_converter(prompts):
    import librosa
    import torch
    from huggingface_hub import hf_hub_download
    from openvoice.mel_processing import spectrogram_torch
    from openvoice.models import SynthesizerTrn

    def fetch(name):
        return hf_hub_download('myshell-ai/OpenVoiceV2', 'converter/' + name,
                               revision='f36e7edfe1684461a8343844af60babc2efbb727')

    cfg = json.loads(Path(fetch('config.json')).read_text())
    d = cfg['data']
    sr = d['sampling_rate']
    model = SynthesizerTrn(0, d['filter_length'] // 2 + 1, n_speakers=d['n_speakers'], **cfg['model'])
    state = torch.load(fetch('checkpoint.pth'), map_location='cpu', weights_only=True)['model']
    missing, _ = model.load_state_dict(state, strict=False)
    if missing:
        raise ValueError(f'OpenVoice checkpoint missing parameters: {missing[:5]}')
    model.cuda().eval()
    cache = {}

    def spec(path):
        y, _ = librosa.load(str(path), sr=sr)
        return spectrogram_torch(torch.from_numpy(y).cuda()[None], d['filter_length'], sr,
                                 d['hop_length'], d['win_length'], center=False)[0].T

    def embedding(x):
        # ref_enc uses the final GRU state, so never pad a speaker reference.
        return model.ref_enc(x[None]).unsqueeze(-1)

    @torch.inference_mode()
    def convert(paths, targets):
        xs = [spec(path) for path in paths]
        src = torch.cat([embedding(x) for x in xs])
        tgt = []
        for p in targets:
            key = (p['lang'], p['speaker'])
            if key not in cache:
                cache[key] = embedding(spec(prompts / p['wav']))
            tgt.append(cache[key])
        lengths = torch.tensor([len(x) for x in xs], device='cuda')
        batch = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True).transpose(1, 2)
        wavs = model.voice_conversion(batch, lengths, sid_src=src, sid_tgt=torch.cat(tgt), tau=0.3)[0]
        return [y[:len(x) * d['hop_length']] for x, y in zip(xs, wavs[:, 0].cpu().numpy())]

    return convert, sr


def language(job):
    src = job[1]
    return src.get('target_lang') or ('fr-FR' if src.get('lang') == 'fr' else 'en-US')


def run(a, jobs, targets, manifest):
    import numpy as np
    import soundfile as sf
    import soxr
    import torch
    from kokoro_synth import trim
    import eval_asr as E
    from atc_norm import norm
    from tsa.metrics4 import wer_counts

    convert, sr = load_converter(a.prompts)
    qc = E.load_model(a.qc_model) if a.qc_model else None
    jobs.sort(key=lambda j: (language(j), j[1]['duration']))
    (a.out / 'audio').mkdir(parents=True, exist_ok=True)
    start, written = time.perf_counter(), 0
    with manifest.open('a', encoding='utf-8') as f:
        for lang, group in itertools.groupby(jobs, language):
            for batch in itertools.batched(group, a.batch_size):
                paths = [p if p.is_absolute() or p.exists() else root / p for _, _, root, p in batch]
                refs = [targets.pick(src, random.Random(uid), a.p_same_gender) for uid, src, _, _ in batch]
                # OpenVoice samples posterior noise. Seed each batch separately on resume.
                torch.manual_seed(random.Random(batch[0][0]).getrandbits(63))
                wavs = convert(paths, refs)
                ys = []
                for path, y in zip(paths, wavs, strict=True):
                    y = trim(soxr.resample(y, sr, 16000).astype(np.float32))
                    peak = np.abs(y).max(initial=0)
                    if not np.isfinite(peak) or peak == 0:
                        raise ValueError(f'Invalid converted audio for {path}')
                    ys.append(y / (peak + 1e-9) * 0.9)
                hyps = E.transcribe(*qc, ys, 13, lang, a.batch_size) if qc else [None] * len(ys)
                for (uid, src, _, _), target, y, hyp in zip(batch, refs, ys, hyps, strict=True):
                    wer = None
                    if hyp is not None:
                        errors, n = wer_counts(norm(src['text']).split(), norm(hyp).split())
                        wer = round(errors / n, 3)
                    path = a.out / 'audio' / f'{uid}.flac'
                    sf.write(path, y, 16000, subtype='PCM_16')
                    print(json.dumps(manifest_row(src, uid, target, path, len(y), wer)), file=f)
                    written += 1
                f.flush()
                elapsed = max(time.perf_counter() - start, 1e-6)
                print(f'{written}/{len(jobs)} new clips | {written / elapsed:.2f} clips/s | '
                      f'{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB peak allocated', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Convert clean synthetic clips to VoxPopuli speaker timbres.')
    ap.add_argument('--in-manifest', required=True, metavar='GLOB')
    ap.add_argument('--prompts', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--num', required=True, type=int)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--p-same-gender', type=float, default=0.8, help='same vs opposite when both available')
    ap.add_argument('--lang-weights', type=lang_weights, default={},
                    help='cs:3,sk:2,pl:1.5 (unlisted languages get 1, zero excludes)')
    ap.add_argument('--batch-size', type=int, default=16, help='batch size for both VC and QC')
    ap.add_argument('--qc-model', default='nvidia/nemotron-3.5-asr-streaming-0.6b', help="'' disables QC")
    a = ap.parse_args(argv)
    if min(a.num, a.batch_size) < 1 or not 0 <= a.p_same_gender <= 1:
        ap.error('num and batch-size must be positive and p-same-gender in [0,1]')

    manifest = a.out / 'manifest.jsonl'
    done = {r['uid'] for r in rows(manifest)} if manifest.exists() else set()
    # Seeded hashes give a uniform ordering independent of input order and --num.
    sample = heapq.nsmallest(a.num, sources(a.in_manifest, a.seed), key=lambda job: job[0])
    if not sample:
        ap.error('no clean source rows matched (Piper needs --keep-clean)')
    jobs = [job for job in sample if job[0] not in done]
    print(f'{len(sample)}/{a.num} sources sampled, {len(sample) - len(jobs)} already converted', flush=True)
    if jobs:
        targets = Targets(rows(a.prompts / 'prompts.jsonl'), a.lang_weights)
        run(a, jobs, targets, manifest)


if __name__ == '__main__':
    main()
