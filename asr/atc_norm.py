"""ATC transcript normalisation shared by every ASR evaluation in this folder.

The same function is applied to references AND hypotheses, so a model that writes punctuated, cased
text with digits ("Lufthansa 4AB, climb FL350, QNH 1013.") is scored on the spoken ATC form used by the
ATCO2 / UWB-ATCC / TSA transcripts ("lufthansa four alfa bravo climb flight level three five zero qnh one
zero one three").

Rules for numbers written as digits (only ever produced by off-the-shelf models):
- thousands that are whole ("5,000", "10000") -> "five thousand", "one zero thousand"
- 3-digit whole hundreds ("100", "300") -> "one hundred", "three hundred"
- "2500" -> "two thousand five hundred"
- anything else is read digit by digit; decimals use "decimal" (majority form in ATCO2 and UWB).
"""
import re
import unicodedata

DIG = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine']

# Canonical spellings (applied to both sides). 'point' vs 'decimal' is deliberately NOT merged:
# both occur in the references and merging would flatter every model.
CANON = {
    'alpha': 'alfa', 'juliet': 'juliett', 'okay': 'ok', 'niner': 'nine', 'tree': 'three', 'fife': 'five',
    'whisky': 'whiskey', 'x-ray': 'xray',
}
# Unambiguous misspellings found in the UWB-ATCC *train* references (edit distance 1-2 to a frequent word,
# letter swaps / typos only; truncated words like 'descen' or 'contac' are NOT touched, they are what was heard).
# Applied symmetrically to references and hypotheses, and only for the secondary 'wer_fix' score; the primary
# WER keeps the official references untouched.
SPELLFIX = {
    'squak': 'squawk', 'squaking': 'squawking', 'conact': 'contact', 'conatact': 'contact', 'cotact': 'contact',
    'contatc': 'contact', 'reqeust': 'request', 'lufthasna': 'lufthansa', 'inboud': 'inbound', 'inboudn': 'inbound',
    'approching': 'approaching', 'internatinal': 'international', 'restrctions': 'restrictions',
    'avaliable': 'available', 'avialable': 'available', 'singapure': 'singapore', 'sinagapore': 'singapore',
    'singapoore': 'singapore', 'singapoor': 'singapore', 'chamrock': 'shamrock', 'maintaning': 'maintaining',
    'passinf': 'passing', 'cimbing': 'climbing', 'ligher': 'lighter', 'mintues': 'minutes', 'evning': 'evening',
    'corection': 'correction', 'afetrnoon': 'afternoon', 'iberaia': 'iberia', 'malaisian': 'malaysian',
    'turbolence': 'turbulence', 'comming': 'coming', 'izrael': 'israel',
}


def spellfix(s):
    return ' '.join(SPELLFIX.get(w, w) for w in s.split())


LETTER = {  # single capital letters spelled out by models ("OK-ABC", "runway 24L")
    'a': 'alfa', 'b': 'bravo', 'c': 'charlie', 'd': 'delta', 'e': 'echo', 'f': 'foxtrot', 'g': 'golf',
    'h': 'hotel', 'i': 'india', 'j': 'juliett', 'k': 'kilo', 'l': 'lima', 'm': 'mike', 'n': 'november',
    'o': 'oscar', 'p': 'papa', 'q': 'quebec', 'r': 'romeo', 's': 'sierra', 't': 'tango', 'u': 'uniform',
    'v': 'victor', 'w': 'whiskey', 'x': 'xray', 'y': 'yankee', 'z': 'zulu',
}


def _digits(s):
    return ' '.join(DIG[int(c)] for c in s)


def _int_words(s):
    n = int(s)
    if len(s) >= 4 and n % 1000 == 0 and s[0] != '0':
        return _digits(str(n // 1000)) + ' thousand'
    if len(s) == 4 and n % 100 == 0 and s[0] != '0':
        return f'{DIG[n // 1000]} thousand {DIG[(n // 100) % 10]} hundred'
    if len(s) == 3 and n % 100 == 0 and s[0] != '0':
        return f'{DIG[n // 100]} hundred'
    return _digits(s)


def _num(m):
    s = m.group(0).replace(',', '')
    if '.' in s:
        a, b = s.split('.', 1)
        return f' {_digits(a)} decimal {_digits(b)} '
    return f' {_int_words(s)} '


def norm(text):
    """Return the normalised, space-joined ATC word string."""
    t = str(text or '')
    t = re.sub(r'<[^>]*>|\[[^\]]*\]', ' ', t)                       # language tags, annotation tags
    t = unicodedata.normalize('NFKD', t).encode('ascii', 'ignore').decode()
    t = re.sub(r'\bx-?ray\b', 'xray', t, flags=re.I)
    t = re.sub(r'\bFL\s?(\d)', r'flight level \1', t, flags=re.I)
    spell = lambda s: ' '.join(LETTER[c.lower()] for c in s)
    t = re.sub(r'\b([A-Z]{1,2})-([A-Z]{3,4})\b', lambda m: spell(m.group(1) + m.group(2)), t)  # OK-ABC, D-EFGH
    t = re.sub(r'(?<=\d)([A-Z]{1,3})\b', lambda m: ' ' + spell(m.group(1)), t)                 # 4AB, 24L
    t = re.sub(r'(\d)(?=[A-Za-z])|(?<=[A-Za-z])(?=\d)', lambda m: (m.group(1) or '') + ' ', t)  # A320
    t = re.sub(r'\b([A-Z])\b', lambda m: LETTER[m.group(1).lower()], t)  # lone capitals -> NATO words
    t = re.sub(r'\d{1,3}(?:,\d{3})+(?!\d)|\d+(?:\.\d+)?', _num, t)
    t = t.lower().replace('x-ray', 'xray').replace("'", ' ').replace('-', ' ')
    words = re.sub(r'[^a-z ]', ' ', t).split()
    return ' '.join(CANON.get(w, w) for w in words)


if __name__ == '__main__':
    for s in ['Lufthansa 4AB, climb FL350, QNH 1013.', 'Contact Praha 118.7, bye!', 'Descend 5,000 feet',
              'runway 24L via Alpha, X-ray', 'flight level 100', 'squawk 7000', 'heading 300', 'OK-ABC <en-US>',
              'climb 2500 feet', 'okay niner']:
        print(f'{s!r:45} -> {norm(s)}')


# TSA <= v1.6 transcripts -> v1.7 conventions (training labels only, never applied to evaluation references)
_V17 = [(r'\bspeedbird\b', 'speed bird'), (r'\btopswiss\b', 'top swiss'), (r'\bcityhopper\b', 'city hopper'),
        (r'\bsunexpress\b', 'sun express'), (r'\beurotrans\b', 'euro trans'), (r'\bstand by\b', 'standby'),
        (r'\b(uh|er|um|ehm)\b', ' '),
        # UWB-ATCC writes English exonyms and leaves Czech courtesy words out of the transcript: the audio keeps
        # them, the label drops them (labelled ones taught 'ahoj' / 'dobry den' insertions)
        (r'\bwarszawa\b', 'warsaw'), (r'\bmunchen\b', 'munich'),
        (r'\b(dobry den|dobre rano|hezky den|hezky vecer|dobry vecer|na shledanou|nashledanou|shledanou|ahoj|hoy|diky|dekuji|cau)\b', ' ')]


def tsa_relabel(text):
    for a, b in _V17:
        text = re.sub(a, b, text)
    return ' '.join(text.split())
