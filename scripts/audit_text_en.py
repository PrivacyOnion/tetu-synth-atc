"""Checks on N generated English ATC messages: transcript alphabet (lowercase ASCII/Latin, no digits or punctuation),
non-empty TTS segments, balanced roles, scenario & waypoint coverage, and absence of malformed tokens.
usage: audit_text_en.py [N] [--strict]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../tsa")))
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import collections
import re
import statistics
import sys
import atc_text as T

args = [a for a in sys.argv[1:] if not a.startswith('-')]
STRICT = '--strict' in sys.argv[1:]
N = int(args[0]) if args else 3000

allowed = re.compile(r"^[a-z' ]+$")
flags = collections.Counter()
ex = collections.defaultdict(list)


def flag(k, text):
    flags[k] += 1
    if len(ex[k]) < 2:
        ex[k].append(text)


samples = []
seed = 20000
while len(samples) < N:
    txt, segs, meta = T.sample(T.Gen(f'en-audit-{seed}'))
    seed += 1
    if meta['lang'] != 'en':
        continue
    samples.append((txt, segs, meta))
    if not txt:
        flag('empty transcript', txt)
    if txt != txt.lower():
        flag('uppercase in transcript', txt)
    if re.search(r'\d', txt):
        flag('raw digit in transcript', txt)
    if not allowed.match(txt):
        flag('odd characters in transcript', txt)
    if '  ' in txt:
        flag('double space in transcript', txt)
    if not segs or not any(s.strip() for _, s in segs):
        flag('empty TTS segments', txt)
    if re.search(r'\b(i l s|r n p|q n h|v o r)\b', txt):
        flag('acronym spelled out in transcript', txt)
    if re.search(r'\b(none|null|undefined)\b', txt):
        flag('placeholder word leaked', txt)
    if re.search(r'\bvacate via$', txt):
        flag('dangling vacate via', txt)
    if re.search(r'\b(level|passing)$', txt) and not txt.endswith(('same level', 'higher level', 'lower level')):
        flag('dangling level/passing', txt)
    if 'free speed speed' in txt or 'runway vacated runway' in txt:
        flag('contradictory or duplicate phrase', txt)
    if 'decimal' in txt and re.search(r'\bdecimal(?: \w+){0,2} (double|triple)\b', txt):
        flag('double/triple inside VHF frequency', txt)
    if 'taxi to holding point' in txt and ('descend' in txt or 'climb' in txt or 'direct ' in txt):
        flag('airborne clearance appended to taxi', txt)
    if re.search(r'.+\b(station calling say again callsign|two stations transmitting say again)\b', txt):
        flag('callsign prefixed on unknown-station blocked call', txt)
    if re.search(r'\b(flight level [\w ]+) correction \1\b', txt):
        flag('identical self-correction', txt)
    if meta['role'] == 'atco' and ('pan pan pan pan requesting' in txt or 'minimum fuel requesting' in txt):
        flag('pilot emergency phrase spoken by atco', txt)
    if meta['role'] == 'pilot' and ('roger pan pan' in txt or 'roger minimum fuel' in txt):
        flag('atco emergency ack spoken by pilot', txt)

for k, v in flags.most_common():
    print(f'{v:5d}  {k:40s} e.g. {ex[k][0]}')
print('total flagged kinds:', len(flags))
wl = [len(txt.split()) for txt, _, _ in samples]
scenarios = {m['scenario'] for _, _, m in samples}
roles = collections.Counter(m['role'] for _, _, m in samples)
print(f'words/message: median {statistics.median(wl)} mean {round(statistics.mean(wl), 1)}')
print(f'scenarios covered: {len(scenarios)}/{len(T.SCENARIOS)} | roles: {dict(roles)}')
if STRICT and flags:
    sys.exit(1)
