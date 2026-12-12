"""Synthetic ATC generator, v4: natural voices only, then the coherent radio channel (radio4).

What changed from v3 (after listening feedback: robotic/metallic, gibberish, choppy rate, noise not following
the voice):
- no WORLD vocoder, no low / x_low models, no character model, no foreign "donor" voices reading English or French
- each voice runs at its own recommended inference settings (libritts_r / vctk / mls want noise 0.333 and
  vctk a slower length scale): v3 ran them at up to 2.5x that noise, which garbles words
- speaking-rate changes limited to +-18 % around the voice's natural rate, most commas kept as pauses
- accents: real L2-ARCTIC speakers, or light phonological rules on a native voice of the spoken language
- French: + the 125-speaker MLS voice; phonemes a native voice knows are never remapped
"""
import os, json, glob, random, unicodedata, re
import numpy as np
import soxr

try:
    from . import paths as P
    from . import atc_text as T
    from . import voices as V
    from . import gen as G3
    from . import radio4 as R4
except ImportError:
    import paths as P
    import atc_text as T
    import voices as V
    import gen as G3
    import radio4 as R4

FS = 16000

FR_NATIVE = {'vits-piper-fr_FR-mls-medium': 5.0, 'vits-piper-fr_FR-upmc-medium': 1.5, 'vits-piper-fr_FR-siwis-medium': 1.0,
             'vits-piper-fr_FR-tom-medium': 1.0}
DROP = ('-low', '-x_low', 'coqui')
SPK_FILE = P.SPEAKERS_FILE
SPK_THR = {'en': (0.12, 3.0), 'fr': (0.2, 3.0)}   # screening: max word error rate (French homophones merged), min DNSMOS signal


def _inference_defaults(vo):
    cfg = glob.glob(os.path.join(vo.dir, '*.onnx.json'))
    if cfg:
        with open(cfg[0], encoding='utf-8') as f:
            inf = json.load(f).get('inference', {})
    else:
        inf = {}
    return float(inf.get('noise_scale', 0.667)), float(inf.get('length_scale', 1.0)), float(inf.get('noise_w', 0.8))


def ids_for(vo, parts):
    """parts: [(ipa, native)] -> Piper ids. Native segments keep every phoneme the model has; foreign or
    accent-modified segments are mapped into the phonemes the voice really learned (calibration inventory)."""
    inv = vo.inventory()
    m = vo.idmap
    out = []
    for k, (ipa, native) in enumerate(parts):
        if k and ' ' in m:
            out.append(' ')
        for ch in unicodedata.normalize('NFD', ipa):
            if (native and ch in m) or ch in inv:
                out.append(ch)
                continue
            for cand in V.FALLBACK.get(ch, []):
                if all(c in inv for c in cand):
                    out.extend(cand)
                    break
    ids = [m['^'], m['_']]
    for ch in out:
        ids += [m[ch], m['_']]
    ids.append(m['$'])
    return ids, len(out)


def _en_rules_for_english_voice(rules):
    """An English voice never learned a trilled, tapped or uvular r: mapped back into its inventory they become the
    American flap (runway -> 'dunway'). Keep the English r; the accent shows in the r-coloured vowels instead."""
    out = []
    for r in rules:
        if r[0] in ('r_trill', 'r_tap'):
            out.append(('r_full', 1))        # 'ɚ' -> full vowel + r, no flap
        elif r[0] == 'r_uvular':
            out.append(('r_drop', r[1]))     # non-rhotic, as French / German speakers often are
        elif r[0] in ('h_x', 'h_voiced', 'retroflex'):
            continue                         # nothing an English voice can render
        else:
            out.append(r)
    return out


def apply_en_rules(ipa, rules, s, rng):
    rules = _en_rules_for_english_voice(rules)
    for r in rules:
        if r[0] == 'r_full':
            if rng.random() < r[1] * s:
                ipa = ipa.replace('ɚ', 'ɛɹ' if rng.random() < .5 else 'əɹ').replace('ɜː', 'ɛɹ')
        elif r[0] == 'r_drop':
            if rng.random() < r[1] * s:
                ipa = ipa.replace('ɚ', 'ə').replace('ɜː', 'ɛː')
    return V.apply_rules(ipa, [r for r in rules if r[0] not in ('r_full', 'r_drop')], s, rng)


def ipa_parts(vo, segs, accent_l1, strength, rng, espeak=None):
    parts = []
    for lang, text in segs:
        if not text.strip():
            continue
        seg_l1 = V.l1_of(lang)
        if seg_l1 == vo.l1:
            ipa = V.phonemize(text, espeak or vo.espeak)
            if accent_l1:   # light accent on the voice's own language
                if seg_l1 == 'en' and accent_l1 in V.ACCENTS_EN:
                    ipa = apply_en_rules(ipa, V.ACCENTS_EN[accent_l1], strength, rng)
                    parts.append((ipa, False)); continue
                if seg_l1 == 'fr' and accent_l1 in V.ACCENTS_FR:
                    ipa = V.apply_fr_rules(ipa, V.ACCENTS_FR[accent_l1], strength, rng)
                    parts.append((ipa, False)); continue
            parts.append((ipa, True))
        else:           # code-switched word(s): said the way this speaker would say them
            ipa = V.phonemize(text, V.SEG_ESPEAK.get(lang, lang))
            parts.append((ipa, False))
    return parts


class Voices4:
    def __init__(self, models_dir):
        self.base = G3.VoicePool(models_dir)
        self.v = self.base.v
        self.native_en = [(k, w) for k, w in self.base.native_en if not any(s in k for s in DROP)]
        self.fr = [(k, w) for k, w in FR_NATIVE.items() if k in self.v]
        self.defaults = {k: _inference_defaults(vo) for k, vo in self.v.items()}
        self.spp = {}
        # speakers that passed the screening (screen_speakers.py), with their own speaking rate
        self.good, self.spk_spp = {}, {}
        if os.path.exists(SPK_FILE):
            with open(SPK_FILE, encoding='utf-8') as f:
                spk_data = json.load(f)
            for k, d in spk_data.items():
                if k not in self.v:
                    continue
                mw, ms = SPK_THR['fr' if self.v[k].l1 == 'fr' else 'en']
                ok = sorted(int(sid) for sid, r in d.items() if r.get('wer_n', r['wer']) <= mw and r['sig'] >= ms)
                self.good[k] = ok
                self.spk_spp.update({(k, int(sid)): r['spp'] for sid, r in d.items()})
            self.native_en = [(k, w) for k, w in self.native_en if self.good.get(k, [0])]
            self.fr = [(k, w) for k, w in self.fr if self.good.get(k, [0])]

    def _sid(self, k, rng, among=None):
        cands = self.good.get(k)
        if cands is None:
            cands = list(range(self.v[k].n_spk))
        if among is not None:
            cands = [c for c in cands if c in among] or list(among)
        return rng.choice(cands)

    def pick(self, lang, accent, rng):
        """-> voice, speaker id, accent rules L1 (or None), rule strength, label"""
        if lang == 'fr':
            k = rng.choices([a for a, _ in self.fr], weights=[b for _, b in self.fr])[0]
            vo = self.v[k]
            sid = self._sid(k, rng)
            if accent != 'fr' and accent in V.ACCENTS_FR:
                return vo, sid, accent, rng.uniform(0.25, 0.6), f'fr_rules_{accent}'
            return vo, sid, None, 0.0, 'fr_native'
        if accent.startswith('l2:') and self.base.l2.get(accent[3:]):
            k = 'vits-piper-en_US-l2arctic-medium'
            return self.v[k], self._sid(k, rng, among=self.base.l2[accent[3:]]), None, 0.0, f'en_l2_{accent[3:]}'
        k = rng.choices([a for a, _ in self.native_en], weights=[b for _, b in self.native_en])[0]
        vo = self.v[k]
        sid = self._sid(k, rng)
        if accent in ('native', 'en') or accent not in V.ACCENTS_EN:
            return vo, sid, None, 0.0, 'en_native'
        s = float(np.clip(rng.betavariate(2.0, 2.6), 0.15, 0.7))
        return vo, sid, accent, s, f'en_rules_{accent}'

    def sec_per_phone(self, vo):
        if vo.name not in self.spp:
            self.base.touch(vo)
            lang = 'fr' if vo.l1 == 'fr' else 'en'
            txt = {'fr': 'air france un deux trois, montez niveau cent vingt, contactez genève approche.',
                   'en': 'speedbird one two three, climb flight level one two zero, contact radar one two zero decimal five.'}[lang]
            ids, nph = ids_for(vo, ipa_parts(vo, [(lang, txt)], None, 0, random.Random(0)))
            ns0, ls0, nw0 = self.defaults[vo.name]
            durs = []
            for sid in sorted({0, vo.n_spk // 3, (2 * vo.n_spk) // 3}):
                y = G3.trim(vo.synth(ids, sid=sid, noise_scale=ns0, length_scale=ls0, noise_w=nw0), vo.sr)
                durs.append(len(y) / vo.sr)
            self.spp[vo.name] = float(np.median(durs)) / max(nph, 1)
        return self.spp[vo.name]


class Synth4:
    def __init__(self, models_dir, style_p=0.5, tilt=None):
        self.voices = Voices4(models_dir)
        self.channels = {s: R4.Channel(style=s, tilt=tilt) for s in ('atco2', 'uwb', 'wild')}
        self.style_p = style_p

    def tts(self, segments, lang, accent, rng, meta, force_speaker=None):
        if force_speaker is not None:
            model_name, sid = force_speaker[0], int(force_speaker[1])
            if model_name not in self.voices.v:
                raise KeyError(f'Forced speaker model not loaded in models_dir: {model_name}')
            vo = self.voices.v[model_name]
            if not (0 <= sid < vo.n_spk):
                raise ValueError(f'Forced speaker id {sid} out of range for {model_name} (n_spk={vo.n_spk})')
            acc_key = accent[3:] if isinstance(accent, str) and accent.startswith('l2:') else accent
            if lang == 'en' and 'l2arctic' not in model_name and acc_key not in ('native', 'en') and acc_key in V.ACCENTS_EN:
                acc_l1 = acc_key
                strength = float(np.clip(rng.betavariate(2.0, 2.6), 0.15, 0.7))
                label = f'en_rules_{acc_key}'
            elif lang == 'fr' and accent != 'fr' and accent in V.ACCENTS_FR:
                acc_l1 = accent
                strength = rng.uniform(0.25, 0.6)
                label = f'fr_rules_{accent}'
            else:
                acc_l1, strength = None, 0.0
                label = (f'en_{accent.replace(":", "_")}' if 'l2arctic' in model_name and isinstance(accent, str) and accent.startswith('l2:')
                         else ('en_l2_forced' if 'l2arctic' in model_name else ('fr_native' if lang == 'fr' else 'en_native')))
        else:
            vo, sid, acc_l1, strength, label = self.voices.pick(lang, accent, rng)
        self.voices.base.touch(vo)
        segs = [(l, re.sub(',', lambda m: ',' if rng.random() < 0.75 else '', t)) for l, t in V.tts_normalize(segments)]
        esp = None
        if lang == 'fr' and acc_l1 is None and meta.get('scenario', '').startswith('LS') and rng.random() < 0.6:
            esp = 'fr-ch'
        parts = ipa_parts(vo, segs, acc_l1, strength, rng, espeak=esp)
        ids, nph = ids_for(vo, parts)
        ns0, ls0, nw0 = self.voices.defaults[vo.name]
        spp = self.voices.spk_spp.get((vo.name, int(sid))) or self.voices.sec_per_phone(vo)
        n_words = max(1, len(meta['text'].split()))
        if lang == 'fr':
            target_wps = float(np.clip(rng.gauss(3.7 if meta['role'] == 'atco' else 3.5, 0.45), 2.8, 4.7))
            lo_ls = 0.76
        else:
            target_wps = float(np.clip(rng.gauss(3.7 if meta['role'] == 'atco' else 3.5, 0.45), 2.7, 4.6))
            lo_ls = 0.78
        ls = ls0 * (n_words / target_wps) / max(spp * nph, 0.05)
        ls = float(np.clip(ls, ls0 * lo_ls, ls0 * 1.18))
        ns = ns0 * rng.uniform(0.95, 1.3)
        nw = nw0 * rng.uniform(0.8, 1.2)
        y = vo.synth(ids, sid=sid, noise_scale=ns, length_scale=ls, noise_w=nw)
        if not np.isfinite(y).all() or np.abs(y).max() < 1e-4:
            raise RuntimeError('bad tts')
        y = G3.trim(y, vo.sr)
        # babbling / truncated output: duration far from what this speaker needs for these phonemes
        expect = nph * spp * ls / ls0
        dur = len(y) / vo.sr
        if not (0.55 * expect - 0.1 < dur < 1.6 * expect + 0.25):
            raise RuntimeError(f'duration off: {dur:.2f}s vs {expect:.2f}s expected')
        r = rng.uniform(0.97, 1.03)                                          # +-0.5 semitone timbre jitter
        y = soxr.resample(y, vo.sr * r, FS).astype(np.float32)
        info = dict(model=vo.name, voice=vo.name.replace('vits-piper-', ''), speaker=int(sid),
                    speaker_name=(vo.spk_names[sid][0] if vo.spk_names and sid < len(vo.spk_names) else ''),
                    accent=accent, accent_rules=acc_l1 or '', accent_strength=round(strength, 2), voice_label=label,
                    length_scale=round(ls, 3), noise_scale=round(ns, 3), noise_w=round(nw, 3), resample=round(r, 3),
                    espeak=esp or vo.espeak, speech_dur=round(len(y) / FS, 3), wps=round(n_words / (len(y) / FS), 2))
        return y, info

    def sample(self, idx, seed, style=None, want_clean=False, vseed=None):
        vs = seed if vseed is None else vseed
        rng = random.Random(f'voice-{vs}')
        nrng = np.random.default_rng([vs, 20261210])
        g = T.Gen(f'text-{seed}')
        text, segments, meta = T.sample(g)
        meta['text'] = text
        accent = G3.choose_accent(meta, meta.get('cs_home', 'eu'), rng)
        y, tinfo = self.tts(segments, meta['lang'], accent, rng, meta)
        st = style or ('atco2' if rng.random() < self.style_p else 'uwb')
        z, cinfo = self.channels[st](y, nrng, role=meta['role'])
        out = dict(id=f'tsa_{idx:06d}', text=text, text_ascii=G3.ascii_fold(text))
        out.update({k: v for k, v in meta.items() if k != 'text'})
        out.update(style=st, accent=accent, tts=tinfo, channel=cinfo, duration=round(len(z) / FS, 3), version='v4')
        return (z, out, y) if want_clean else (z, out)

    def synth_utterance(self, segments, meta, seed, style='atco2', force_speaker=None, want_clean=False, accent=None):
        """Synthesize a pre-planned utterance with an explicit speaker (enforces speaker-disjoint train/val)."""
        rng = random.Random(f'voice-{seed}')
        nrng = np.random.default_rng([seed, 20261210])
        acc = accent or meta.get('accent') or G3.choose_accent(meta, meta.get('cs_home', 'eu'), rng)
        y, tinfo = self.tts(segments, meta['lang'], acc, rng, meta, force_speaker=force_speaker)
        z, cinfo = self.channels[style](y, nrng, role=meta['role'])
        out = dict(meta)
        out.update(style=style, accent=acc, tts=tinfo, channel=cinfo, duration=round(len(z) / FS, 3))
        return (z, out, y) if want_clean else (z, out)
