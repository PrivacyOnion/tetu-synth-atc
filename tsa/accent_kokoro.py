"""English Misaki 0.9.4 phonemes <-> the eSpeak IPA used by tsa.voices."""

from . import voices


# atc_text uses 'uk' for Britain and 'ua' for Ukraine. Choose one profile
# for multilingual homes and use the regional proxies from gen.HOME_ACC.
COUNTRY_L1 = {
    'cz': 'cs', 'sk': 'sk', 'pl': 'pl', 'hu': 'hu', 'ro': 'ro', 'md': 'ro', 'ua': 'uk',
    'de': 'de', 'at': 'de', 'ch_de': 'de', 'fr': 'fr', 'ch': 'fr', 'be': 'fr', 'lu': 'fr',
    'nl': 'nl', 'it': 'it', 'es': 'es', 'pt': 'pt', 'gr': 'el', 'cy': 'el', 'tr': 'tr',
    'se': 'sv', 'dk': 'da', 'fi': 'fi', 'no': 'sv', 'is': 'sv', 'ee': 'fi',
    'hr': 'cs', 'si': 'cs', 'me': 'cs', 'rs': 'ru', 'bg': 'ru',
    'ru': 'ru', 'by': 'ru', 'lv': 'ru', 'kz': 'ru', 'uz': 'ru', 'ge': 'ru', 'am': 'ru', 'az': 'ru',
    'in': 'hi', 'pk': 'hi', 'vn': 'vi',
    'ma': 'ar', 'dz': 'ar', 'tn': 'ar', 'qa': 'ar', 'ae': 'ar', 'om': 'ar', 'bh': 'ar',
    'sa': 'ar', 'eg': 'ar', 'jo': 'ar', 'kw': 'ar',
    # English-speaking, unspecified, or no corresponding profile.
    'uk': None, 'ie': None, 'us': None, 'ca': None, 'au': None, 'nz': None, 'sg': None,
    'ke': None, 'mt': None, 'eu': None, 'cn': None, 'tw': None, 'hk': None, 'kr': None,
    'jp': None, 'my': None, 'th': None, 'il': None, 'ir': None, 'et': None,
}

# Misaki EN_PHONES.md and en.G2P.__call__: the default G2P emits T for
# American flaps. Use the extra-short IPA mark to retain the distinction
# between T and literal ɾ, and between muted and ordinary schwas. Both
# base phones remain visible to the flap_t and schwa_full rules.
_PHONES = {
    'A': 'eɪ', 'I': 'aɪ', 'O': 'oʊ', 'Q': 'əʊ', 'W': 'aʊ', 'Y': 'ɔɪ',
    'ʤ': 'dʒ', 'ʧ': 'tʃ', 'ᵊ': 'ə̆', 'T': 'ɾ̆',
}
_EXPAND = str.maketrans(_PHONES)


def to_ipa(ps):
    """Keep English ɹ distinct from an accent's trilled r."""
    return ps.translate(_EXPAND).replace('əɹ', 'ɚ')


def from_ipa(ipa, vocab):
    """Pack English phones, keeping only symbols supported by this KModel."""
    for phone, expansion in _PHONES.items():
        if phone in vocab:
            ipa = ipa.replace(expansion, phone)
    # A rewritten short phone (e.g. ɾ̆ -> t̆) no longer needs its marker.
    ipa = ipa.replace('̆', '').replace('ɚ', 'əɹ')
    out = []
    for ch in ipa:
        if ch in vocab:
            out.append(ch)
        else:
            for candidate in voices.FALLBACK.get(ch, ()):
                if all(c in vocab for c in candidate):
                    out.append(candidate)
                    break
    return ''.join(out)


def accent(ps, l1, strength, rng, vocab):
    """Apply one English L1 profile without running G2P or loading a model."""
    if not strength or l1 not in voices.ACCENTS_EN:
        return ps
    ipa = voices.apply_rules(to_ipa(ps), voices.ACCENTS_EN[l1], strength, rng)
    return from_ipa(ipa, vocab)
