"""Checks on N generated French messages: transcript alphabet, respelling leaks into transcripts, spelled acronyms,
and realism flags (GA at airline levels or speeds, handover to delivery, ground frequencies outside 121-122 MHz,
mixed fox/foxtrot in one callsign, leftover odd phrases). usage: audit_text_fr.py [N] [--strict]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../tsa")))
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import sys, re, collections, statistics
import fr_gen as F

args = [a for a in sys.argv[1:] if not a.startswith('-')]
STRICT = '--strict' in sys.argv[1:]
N = int(args[0]) if args else 3000
S = [F.sample(10000 + i) for i in range(N)]
allowed = re.compile(r"^[a-zàâäçéèêëîïôöùûüÿœæ' ]+$")
flags = collections.Counter()
ex = collections.defaultdict(list)


def flag(k, s):
    flags[k] += 1
    if len(ex[k]) < 2:
        ex[k].append(s['text'])


respell_vals = {v.lower() for v in F.TTS_RESPELL.values()}
for s in S:
    t, cs = s['text'], s['callsign']
    ga = s['cs_kind'] in ('ga', 'heli')
    if not allowed.match(t):
        flag('odd characters in transcript', s)
    if any(w in respell_vals and w not in F.TTS_RESPELL for w in t.split()):
        flag('respelling leaked into transcript', s)
    if re.search(r'\b(i l s|r n p|a t r|q n h)\b', t):
        flag('acronym spelled out in transcript', s)
    if ga and re.search(r'niveau (deux cent|trois cent)', t):
        flag('GA at FL200+', s)
    if ga and s['kind'] in ('speed', 'descend') and re.search(r'(deux|trois) cent[s]?(?: (?!degrés)\w+){0,4} nœuds', t):
        flag('GA speed 200+ kt', s)
    if re.search(r'\bun heures\b', t):
        flag('grammatical error (un heures)', s)
    if re.search(r'\b(niveau [\w ]+|cap [\w ]+) correction \1\b', t):
        flag('identical self-correction', s)
    if re.search(r'pour (london|geneva|frankfurt|algiers|basel|warsaw|vienna|moscow|athens|lisbon)\b', t):
        flag('untranslated English city name in FR transcript', s)
    if re.search(r'.+\b(station appelante répétez|deux stations en même temps)\b', t):
        flag('callsign prefixed on unknown-station blocked call', s)
    if re.search(r'contactez [\w ]*prévol', t):
        flag('handover to delivery', s)
    m = re.search(r'\b(sol|le sol) (cent( \w+){1,4})', t)
    if m and not m.group(2).startswith(('cent vingt et un', 'cent vingt deux')):
        flag('ground frequency outside 121-122', s)
    if 'foxtrot' in cs.split() and 'fox' in cs.split():
        flag('fox and foxtrot in one callsign', s)
    if 'prévoyez de rejoindre la sid' in t:
        flag('odd vectoring phrase', s)
    if s['tts'].count(',') > 2:
        flag('more than 2 commas (pauses) in TTS text', s)
for k, v in flags.most_common():
    print(f'{v:5d}  {k:40s} e.g. {ex[k][0]}')
print('total flagged kinds:', len(flags))
wl = [len(s['text'].split()) for s in S]
print('words/message: median', statistics.median(wl), 'mean', round(statistics.mean(wl), 1))
print('commas per TTS text: mean', round(statistics.mean(s['tts'].count(',') for s in S), 2))
if STRICT and flags:
    sys.exit(1)
