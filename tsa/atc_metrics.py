"""Aviation-domain ASR evaluation metrics for Tetu Synth ATC (TSA).

Goes beyond global WER to measure operationally critical ATC entities:
- Global Word Error Rate (WER) and Character Error Rate (CER)
- Digit / Number WER (isolated on EN/FR spoken numbers: flight levels, headings, frequencies, QNH, runways)
- Callsign Exact Match & Token F1 (airline telephony / GA registration + alphanumeric tail)
- Stratified reporting across corpora, roles, and languages
"""
import re

try:
    from . import atc_text as T
    from . import metrics4 as M
except ImportError:
    import atc_text as T
    import metrics4 as M

EN_NUMBER_WORDS = {
    'zero', 'oh', 'one', 'two', 'three', 'tree', 'four', 'five', 'fife', 'six', 'seven', 'eight', 'nine', 'niner',
    'ten', 'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen',
    'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety',
    'hundred', 'thousand', 'decimal', 'point', 'double', 'triple',
}

_FR_NUMBER_RAW = (
    'zero', 'un', 'une', 'deux', 'trois', 'quatre', 'cinq', 'six', 'sept', 'huit', 'neuf',
    'dix', 'onze', 'douze', 'treize', 'quatorze', 'quinze', 'seize',
    'vingt', 'vingts', 'trente', 'quarante', 'cinquante', 'soixante', 'septante', 'huitante', 'nonante',
    'cent', 'cents', 'mille', 'virgule', 'decimale', 'decimal',
)
FR_NUMBER_WORDS = set(_FR_NUMBER_RAW) | {w for raw in _FR_NUMBER_RAW for w in M.norm_words(raw, 'fr')}

NATO_WORDS = set(T.NATO.values()) | {'alpha', 'juliet', 'fox', 'xray'} | {w for v in T.NATO.values() for w in M.norm_words(v, 'fr')}

# Normalized airline telephony prefixes per language (longest first for greedy matching)
_AIRLINE_PHRASES_BY_LANG = {
    'en': sorted({tuple(M.norm_words(a, 'en')) for a, _, _ in T.AIRLINES if M.norm_words(a, 'en')}, key=lambda t: (-len(t), t)),
    'fr': sorted({tuple(M.norm_words(a, 'fr')) for a, _, _ in T.AIRLINES if M.norm_words(a, 'fr')}, key=lambda t: (-len(t), t)),
}


def _lev(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(b)]


def cer_counts(ref_text, hyp_text, lang='en'):
    """Character edit distance and reference character length on normalized transcripts."""
    r = ' '.join(M.norm_words(ref_text, lang))
    h = ' '.join(M.norm_words(hyp_text, lang))
    return _lev(list(r), list(h)), max(len(r), 1)


def extract_number_tokens(words, lang='en'):
    """Extract spoken number tokens from a normalized word list."""
    vocab = FR_NUMBER_WORDS if lang == 'fr' else EN_NUMBER_WORDS
    return [w for w in words if w in vocab]


def extract_callsign_tokens(words, lang='en'):
    """Heuristically extract the primary ATC callsign token span from a normalized utterance.

    Matches either:
    - Known airline telephony prefix + following 1-6 alphanumeric (number/NATO) tokens, OR
    - General aviation / helicopter callsign (2-5 consecutive NATO/heli tokens, e.g. 'fox golf alfa bravo charlie').
    """
    num_vocab = FR_NUMBER_WORDS if lang == 'fr' else EN_NUMBER_WORDS
    phrases = _AIRLINE_PHRASES_BY_LANG.get(lang, _AIRLINE_PHRASES_BY_LANG['en'])
    cs_tail = num_vocab | NATO_WORDS
    n = len(words)
    # 1. Airline telephony match
    for i in range(n):
        for phrase in phrases:
            pl = len(phrase)
            if i + pl <= n and tuple(words[i:i + pl]) == phrase:
                j = i + pl
                while j < n and (j - (i + pl)) < 6 and words[j] in cs_tail:
                    # Stop if a flight-level/runway/heading keyword leaked; cs_tail already excludes them
                    j += 1
                if j > i + pl:
                    return list(words[i:j])
    # 2. Helicopter / GA NATO sequence (3-5 NATO tokens, or 'heli' + 2 NATO tokens)
    for i in range(n):
        if words[i] in ('heli', 'helly') and i + 2 < n and words[i + 1] in NATO_WORDS:
            j = i + 1
            while j < n and (j - i) <= 4 and words[j] in NATO_WORDS:
                j += 1
            return list(words[i:j])
        if words[i] in NATO_WORDS:
            j = i
            while j < n and (j - i) < 5 and words[j] in NATO_WORDS:
                j += 1
            if j - i >= 3:
                return list(words[i:j])
    return []


def score_utterance(ref_text, hyp_text, lang='en'):
    """Compute WER, CER, Digit WER, and Callsign Exact/F1 metrics for a single utterance."""
    ref_w = M.norm_words(ref_text, lang)
    hyp_w = M.norm_words(hyp_text, lang)
    w_err, w_n = M.wer_counts(ref_w, hyp_w)
    c_err, c_n = cer_counts(ref_text, hyp_text, lang=lang)

    ref_num = extract_number_tokens(ref_w, lang=lang)
    hyp_num = extract_number_tokens(hyp_w, lang=lang)
    num_err = _lev(ref_num, hyp_num) if ref_num else (len(hyp_num) if hyp_num else 0)
    num_n = len(ref_num)

    ref_cs = extract_callsign_tokens(ref_w, lang=lang)
    hyp_cs = extract_callsign_tokens(hyp_w, lang=lang)
    cs_present = len(ref_cs) > 0
    if cs_present:
        cs_exact = (ref_cs == hyp_cs)
        # Bag-of-tokens F1 for callsign span
        r_counts, h_counts = {}, {}
        for tok in ref_cs:
            r_counts[tok] = r_counts.get(tok, 0) + 1
        for tok in hyp_cs:
            h_counts[tok] = h_counts.get(tok, 0) + 1
        overlap = sum(min(r_counts.get(t, 0), h_counts.get(t, 0)) for t in r_counts)
        prec = overlap / len(hyp_cs) if hyp_cs else 0.0
        rec = overlap / len(ref_cs)
        cs_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    else:
        cs_exact = None
        cs_f1 = None

    return {
        'w_err': int(w_err),
        'w_n': int(w_n),
        'wer': float(w_err / max(1, w_n)),
        'c_err': int(c_err),
        'c_n': int(c_n),
        'cer': float(c_err / max(1, c_n)),
        'num_err': int(num_err),
        'num_n': int(num_n),
        'cs_present': cs_present,
        'cs_exact': cs_exact,
        'cs_f1': cs_f1,
        'ref_cs': ' '.join(ref_cs),
        'hyp_cs': ' '.join(hyp_cs),
    }


def summarize_scores(scored_rows):
    """Aggregate utterance-level scores into corpus WER, CER, Digit WER, and Callsign Exact/F1."""
    if not scored_rows:
        return {'n': 0}
    tot_we = sum(r['w_err'] for r in scored_rows)
    tot_wn = sum(r['w_n'] for r in scored_rows)
    tot_ce = sum(r['c_err'] for r in scored_rows)
    tot_cn = sum(r['c_n'] for r in scored_rows)
    tot_ne = sum(r['num_err'] for r in scored_rows)
    tot_nn = sum(r['num_n'] for r in scored_rows)
    cs_rows = [r for r in scored_rows if r['cs_present']]
    wers = sorted(r['wer'] for r in scored_rows)
    very_hard = sum(w >= 0.8 for w in wers) / len(wers)

    out = {
        'n': len(scored_rows),
        'wer_pct': round(100.0 * tot_we / max(1, tot_wn), 2),
        'cer_pct': round(100.0 * tot_ce / max(1, tot_cn), 2),
        'digit_wer_pct': round(100.0 * tot_ne / tot_nn, 2) if tot_nn > 0 else None,
        'digit_tokens': int(tot_nn),
        'very_hard_pct': round(100.0 * very_hard, 2),
        'callsign_n': len(cs_rows),
        'callsign_exact_pct': round(100.0 * sum(bool(r['cs_exact']) for r in cs_rows) / len(cs_rows), 2) if cs_rows else None,
        'callsign_f1_pct': round(100.0 * sum(r['cs_f1'] for r in cs_rows) / len(cs_rows), 2) if cs_rows else None,
    }
    return out


def evaluate_predictions(pairs, lang='en', group_by=None):
    """Evaluate iterable of dicts {'ref', 'hyp', ...} and optionally stratify by a metadata key."""
    scored = []
    groups = {}
    for item in pairs:
        sc = score_utterance(item['ref'], item['hyp'], lang=item.get('lang', lang))
        scored.append(sc)
        if group_by and group_by in item:
            groups.setdefault(str(item[group_by]), []).append(sc)
    res = {'overall': summarize_scores(scored)}
    if groups:
        res[f'by_{group_by}'] = {k: summarize_scores(v) for k, v in sorted(groups.items())}
    return res
