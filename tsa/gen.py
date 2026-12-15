"""Synthetic ATC data generator: text -> accented multi-speaker TTS -> VHF AM channel -> 16 kHz FLAC."""
import os, io, json, glob, time, random, hashlib
import numpy as np
import soundfile as sf
import soxr

try:
    from . import atc_text as T
    from . import voices as V
except ImportError:
    import atc_text as T
    import voices as V

FS = 16000


# ----------------------------------------------------------------------------- voices
class VoicePool:
    def __init__(self, models_dir):
        self.v = {}
        for d in sorted(glob.glob(os.path.join(models_dir, 'vits-*'))):
            if not glob.glob(d + '/*.onnx'):
                continue
            vo = V.Voice(d)
            self.v[vo.name] = vo
        n = self.v
        self.native_en = [(k, w) for k, w in [
            ('vits-piper-en_US-libritts_r-medium', 44), ('vits-piper-en_GB-vctk-medium', 26), ('vits-piper-en_US-arctic-medium', 6),
            ('vits-piper-en_GB-aru-medium', 6), ('vits-piper-en_GB-semaine-medium', 1.5), ('vits-piper-en_GB-alba-medium', 1),
            ('vits-piper-en_GB-alan-medium', 1), ('vits-piper-en_GB-northern_english_male-medium', 1), ('vits-piper-en_GB-cori-medium', 1),
            ('vits-piper-en_GB-jenny_dioco-medium', 1), ('vits-piper-en_GB-southern_english_female-medium', 1), ('vits-piper-en_US-ryan-medium', 1),
            ('vits-piper-en_US-joe-medium', 1), ('vits-piper-en_US-kusal-medium', 1), ('vits-piper-en_US-hfc_male-medium', 1),
            ('vits-piper-en_US-hfc_female-medium', 1), ('vits-piper-en_US-norman-medium', 1), ('vits-piper-en_US-bryce-medium', 1),
            ('vits-piper-en_US-john-medium', 1), ('vits-piper-en_US-lessac-medium', 1)] if k in n]
        self.donors = {}
        for k, vo in n.items():
            if vo.l1 != 'en':
                self.donors.setdefault(vo.l1, []).append(k)
        l2 = n.get('vits-piper-en_US-l2arctic-medium')
        self.l2 = {}
        if l2:
            grp = {'ar': ['ABA', 'SKA', 'YBAA', 'ZHAA'], 'zh': ['BWC', 'LXC', 'NCC', 'TXHC'], 'hi': ['ASI', 'RRBI', 'SVBI', 'TNI'],
                   'ko': ['HJK', 'HKK', 'YDCK', 'YKWK'], 'es': ['EBVS', 'ERMS', 'MBMPS', 'NJS'], 'vi': ['HQTV', 'PNV', 'THV', 'TLV']}
            ids = dict(l2.spk_names)
            self.l2 = {g: [ids[s] for s in ss if s in ids] for g, ss in grp.items()}
        self.speed = {}
        from collections import OrderedDict
        self.loaded = OrderedDict()
        self.max_loaded = int(os.environ.get('TSA_MAX_VOICES') or os.environ.get('ATC_MAX_VOICES', '24'))

    def touch(self, vo):
        """LRU of loaded ONNX sessions (each voice costs ~100-200 MB of RAM)"""
        self.loaded[vo.name] = vo
        self.loaded.move_to_end(vo.name)
        while len(self.loaded) > self.max_loaded:
            _, old = self.loaded.popitem(last=False)
            old.unload()

    def _native(self, rng):
        k = rng.choices([a for a, _ in self.native_en], weights=[b for _, b in self.native_en])[0]
        vo = self.v[k]
        return vo, rng.randrange(vo.n_spk)

    def pick(self, lang, accent, rng):
        """returns voice, sid, accent_l1 (rules to apply), strength, label"""
        if lang == 'fr':
            if accent == 'fr':
                cands = [k for k in self.donors.get('fr', [])]
                w = [{'vits-piper-fr_FR-upmc-medium': 4, 'vits-piper-fr_FR-siwis-medium': 2.5, 'vits-piper-fr_FR-tom-medium': 2.5,
                      'vits-piper-fr_FR-gilles-low': 1.2, 'vits-coqui-fr-css10': 1.5}.get(k, 1) for k in cands]
                k = rng.choices(cands, weights=w)[0]
                vo = self.v[k]
                return vo, rng.randrange(vo.n_spk), None, 0.0, 'fr_native'
            # foreign speaker speaking French
            if accent == 'en':
                vo, sid = self._native(rng)
                return vo, sid, 'en', rng.uniform(.4, 1), 'fr_by_en'
            k = rng.choice(self.donors.get(accent, self.donors['de']))
            vo = self.v[k]
            return vo, rng.randrange(vo.n_spk), accent, rng.uniform(.4, 1), f'fr_by_{accent}'
        # ---------------- English
        if accent == 'native':
            vo, sid = self._native(rng)
            return vo, sid, None, 0.0, 'en_native'
        if accent.startswith('l2:'):
            g = accent[3:]
            vo = self.v['vits-piper-en_US-l2arctic-medium']
            return vo, rng.choice(self.l2[g]), None, 0.0, f'en_l2_{g}'
        s = float(np.clip(rng.betavariate(2.2, 1.6), 0.15, 1.0))
        u = rng.random()
        donors = [k for k in self.donors.get(accent, []) if self.v[k].kind == 'piper']
        if donors and u < 0.6:
            k = rng.choice(donors)
            vo = self.v[k]
            return vo, rng.randrange(vo.n_spk), accent, s, f'en_{accent}_donor'
        if u < 0.75:  # related L1 donor
            rel = {'cs': ['sk', 'pl'], 'sk': ['cs', 'pl'], 'pl': ['cs', 'sk', 'uk'], 'ru': ['uk', 'pl'], 'uk': ['ru', 'pl'],
                   'de': ['nl', 'da', 'sv'], 'nl': ['de', 'da'], 'fr': ['it', 'es'], 'it': ['es', 'ro', 'pt'], 'es': ['it', 'pt'],
                   'pt': ['es', 'it'], 'ro': ['it', 'es'], 'sv': ['da', 'nl'], 'da': ['sv', 'nl'], 'fi': ['hu', 'sv'],
                   'hu': ['fi', 'cs'], 'el': ['it', 'es'], 'tr': ['ar', 'el'], 'ar': ['tr', 'hi'], 'hi': ['ar', 'vi'], 'vi': ['hi']}
            for l1 in rel.get(accent, []):
                ds = [k for k in self.donors.get(l1, []) if self.v[k].kind == 'piper']
                if ds:
                    k = rng.choice(ds)
                    vo = self.v[k]
                    return vo, rng.randrange(vo.n_spk), accent, s, f'en_{accent}_reldonor_{l1}'
        # native English timbre with the accent's phonological rules
        vo, sid = self._native(rng)
        return vo, sid, accent, s, f'en_{accent}_rules'

    def sec_per_phone(self, vo, sid):
        key = vo.name
        self.touch(vo)
        if key not in self.speed:
            txt = {'fr': 'air france un deux trois, montez niveau cent vingt, contactez genève approche.',
                   'en': 'speedbird one two three, climb flight level one two zero, contact radar one two zero decimal five.'}
            lang = 'fr' if vo.l1 == 'fr' else 'en'
            if vo.kind == 'chars':
                ids = vo.chars_ids(txt[lang]); nph = len(txt[lang])
            else:
                ipa = V.segments_to_ipa(vo, [(lang, txt[lang])], None, 0, random.Random(0))
                ids = vo.to_ids(ipa); nph = len(ipa)
            y = vo.synth(ids, sid=min(sid, vo.n_spk - 1), length_scale=1.0)
            y = trim(y, vo.sr)
            self.speed[key] = len(y) / vo.sr / max(nph, 1)
        return self.speed[key]


def trim(y, sr, thr_db=-38):
    if len(y) == 0:
        return y
    fr = max(1, int(sr * 0.01))
    n = len(y) // fr
    if n < 3:
        return y
    e = 20 * np.log10(np.sqrt(np.mean(y[:n * fr].reshape(n, fr) ** 2, 1)) + 1e-9)
    ok = np.where(e > e.max() + thr_db)[0]
    if len(ok) == 0:
        return y
    a = max(0, ok[0] - 1) * fr
    b = min(len(y), (ok[-1] + 2) * fr)
    return y[a:b]


# ----------------------------------------------------------------------------- accents per context
EU_MIX = ['native', 'es', 'it', 'pl', 'hu', 'ro', 'pt', 'de', 'fr', 'cs', 'sk', 'el', 'uk', 'ru', 'l2:hi', 'l2:ar', 'l2:es', 'l2:vi',
          'nl', 'sv', 'da', 'fi', 'tr', 'l2:zh', 'l2:ko', 'hi', 'ar', 'vi']
EU_W = [10, 9, 8, 7, 4, 5, 4, 6, 5, 3, 2, 2, 2, 2, 2, 2, 2, 1, 2, 2, 1, 1, 2, 1, 1, 1, 1, 1]
HOME_ACC = {'fr': [('fr', 85), ('native', 15)], 'ch': [('fr', 45), ('de', 40), ('it', 5), ('native', 10)],
    'au': [('native', 90), ('l2:hi', 4), ('l2:zh', 3), ('it', 3)], 'nz': [('native', 95), ('l2:hi', 5)],
    'hk': [('native', 40), ('l2:zh', 60)], 'ru': [('ru', 85), ('native', 15)],
    'il': [('native', 50), ('ru', 25), ('fr', 25)], 'th': [('native', 40), ('vi', 30), ('l2:zh', 30)],
            'uk': [('native', 75)] + list(zip(EU_MIX[1:8], [4, 4, 4, 2, 2, 2, 3])), 'us': [('native', 95), ('es', 3), ('l2:es', 2)],
            'ca': [('native', 80), ('fr', 20)], 'ie': [('native', 100)], 'de': [('de', 85), ('native', 15)],
            'at': [('de', 90), ('native', 10)], 'cz': [('cs', 85), ('sk', 10), ('native', 5)], 'es': [('es', 80), ('l2:es', 15), ('native', 5)],
            'it': [('it', 90), ('native', 10)], 'pl': [('pl', 90), ('native', 10)], 'pt': [('pt', 90), ('native', 10)],
            'nl': [('nl', 85), ('native', 15)], 'be': [('fr', 45), ('nl', 45), ('native', 10)], 'lu': [('fr', 50), ('de', 50)],
            'se': [('sv', 85), ('native', 15)], 'no': [('sv', 50), ('da', 40), ('native', 10)], 'fi': [('fi', 90), ('native', 10)],
            'gr': [('el', 90), ('native', 10)], 'tr': [('tr', 85), ('native', 15)], 'ma': [('ar', 40), ('l2:ar', 20), ('fr', 40)],
            'dz': [('ar', 40), ('l2:ar', 20), ('fr', 40)], 'tn': [('ar', 40), ('l2:ar', 20), ('fr', 40)],
            'qa': [('ar', 25), ('l2:ar', 25), ('hi', 15), ('l2:hi', 15), ('native', 20)],
            'ae': [('ar', 20), ('l2:ar', 20), ('hi', 20), ('l2:hi', 15), ('native', 25)],
            'lv': [('ru', 50), ('uk', 30), ('native', 20)], 'by': [('ru', 90), ('uk', 10)],
            'ro': [('ro', 85), ('native', 15)], 'hr': [('cs', 35), ('sk', 25), ('it', 15), ('de', 15), ('native', 10)],
            'rs': [('ru', 35), ('cs', 35), ('ro', 15), ('native', 15)], 'is': [('sv', 45), ('da', 35), ('native', 20)],
            'sg': [('native', 55), ('l2:zh', 30), ('hi', 15)],
            # v1.8 en-route traffic mix
            'ua': [('uk', 60), ('ru', 30), ('native', 10)], 'md': [('ro', 60), ('ru', 30), ('native', 10)],
            'ge': [('ru', 70), ('native', 30)], 'am': [('ru', 70), ('native', 30)], 'az': [('ru', 50), ('tr', 40), ('native', 10)],
            'kz': [('ru', 85), ('native', 15)], 'uz': [('ru', 85), ('native', 15)], 'bg': [('ru', 40), ('cs', 30), ('ro', 20), ('native', 10)],
            'me': [('cs', 40), ('ru', 40), ('native', 20)], 'si': [('cs', 40), ('de', 30), ('it', 20), ('native', 10)],
            'sk': [('sk', 85), ('cs', 10), ('native', 5)], 'hu': [('hu', 90), ('native', 10)],
            'dk': [('da', 85), ('native', 15)], 'ee': [('fi', 40), ('ru', 40), ('native', 20)],
            'cn': [('l2:zh', 90), ('native', 10)], 'tw': [('l2:zh', 90), ('native', 10)], 'kr': [('l2:zh', 40), ('native', 60)],
            'vn': [('vi', 80), ('l2:zh', 10), ('native', 10)], 'my': [('native', 40), ('l2:zh', 30), ('hi', 30)],
            'pk': [('hi', 50), ('l2:hi', 40), ('native', 10)], 'om': [('ar', 30), ('l2:ar', 30), ('hi', 20), ('native', 20)],
            'bh': [('ar', 35), ('l2:ar', 35), ('native', 30)],
            # v1.9 telephony homes
            'sa': [('ar', 40), ('l2:ar', 30), ('native', 30)], 'eg': [('ar', 50), ('l2:ar', 30), ('native', 20)],
            'jo': [('ar', 50), ('l2:ar', 30), ('native', 20)], 'kw': [('ar', 40), ('l2:ar', 30), ('native', 30)],
            'ir': [('l2:ar', 50), ('native', 50)], 'et': [('native', 60), ('l2:ar', 20), ('fr', 20)],
            'ke': [('native', 100)], 'in': [('hi', 50), ('l2:hi', 40), ('native', 10)], 'jp': [('native', 60), ('l2:zh', 40)],
            'mt': [('native', 50), ('it', 50)], 'cy': [('el', 70), ('native', 30)]}
ATCO_ACC = {
    'LK': [('cs', 75), ('sk', 10), ('native', 10), ('pl', 5)],
    'LZ': [('sk', 70), ('cs', 15), ('hu', 5), ('native', 10)],
    'YS': [('native', 100)],
    'LSGG': [('fr', 65), ('de', 15), ('it', 5), ('native', 15)],
    'LSGS': [('fr', 70), ('de', 15), ('native', 15)],
    'LSZH': [('de', 70), ('fr', 10), ('it', 5), ('native', 15)],
    'LSZB': [('de', 65), ('fr', 20), ('native', 15)],
    'LSZA': [('it', 65), ('de', 15), ('fr', 10), ('native', 10)],
    'LFSB': [('fr', 55), ('de', 35), ('native', 10)],
    'LF': [('fr', 85), ('native', 15)],
    'EG': [('native', 90), ('fr', 5), ('de', 5)],
    'EI': [('native', 95), ('fr', 5)],
    'ED': [('de', 80), ('native', 20)],
    'LO': [('de', 85), ('native', 15)],
    'EH': [('nl', 80), ('native', 20)],
    'EB': [('fr', 45), ('nl', 45), ('native', 10)],
    'EL': [('fr', 45), ('de', 40), ('native', 15)],
    'LE': [('es', 85), ('native', 15)],
    'LI': [('it', 85), ('native', 15)],
    'LP': [('pt', 85), ('native', 15)],
    'EP': [('pl', 85), ('native', 15)],
    'EK': [('da', 80), ('native', 20)],
    'ES': [('sv', 80), ('native', 20)],
    'EF': [('fi', 80), ('native', 20)],
    'LG': [('el', 85), ('native', 15)],
    'LT': [('tr', 85), ('native', 15)],
}


def wchoice(rng, pairs):
    return rng.choices([a for a, _ in pairs], weights=[b for _, b in pairs])[0]


BALANCED_EN = [('native', 22), ('fr', 12), ('cs', 6), ('sk', 3), ('pl', 4), ('de', 8), ('nl', 2), ('it', 5), ('es', 5), ('pt', 2),
               ('ro', 2), ('l2:ar', 2), ('l2:hi', 2), ('l2:zh', 1.5), ('l2:ko', 1.5), ('l2:es', 1.5), ('l2:vi', 1.5), ('ru', 1.5), ('uk', 1.5),
               ('hu', 1.5), ('el', 1), ('tr', 1), ('sv', 1), ('da', 1), ('fi', 1), ('ar', 1), ('hi', 1), ('vi', 1)]


def choose_accent(meta, cs_home, rng):
    lang, role, sc = meta['lang'], meta['role'], meta['scenario']
    if lang == 'fr':
        if rng.random() < 0.88:
            return 'fr'
        return wchoice(rng, [('de', 45), ('it', 25), ('en', 20), ('es', 10)])
    if rng.random() < 0.65:  # balanced global mix of accents
        return wchoice(rng, BALANCED_EN)
    if role == 'atco':
        key = sc if sc in ATCO_ACC else (sc[:2] if sc[:2] in ATCO_ACC else 'LF')
        return wchoice(rng, ATCO_ACC[key])
    if cs_home == 'eu':
        return rng.choices(EU_MIX, weights=EU_W)[0]
    return wchoice(rng, HOME_ACC.get(cs_home, [('native', 50), ('es', 10), ('it', 10), ('de', 10), ('fr', 10), ('l2:hi', 5), ('l2:ar', 5)]))


def ascii_fold(s):
    import unicodedata
    s = s.replace('œ', 'oe').replace('æ', 'ae')
    return unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode()


def flac_bytes(y):
    buf = io.BytesIO()
    sf.write(buf, np.clip(y, -1, 1), FS, format='FLAC', subtype='PCM_16')
    return buf.getvalue()
