"""ATC phraseology generator (English / French, code-switching) in ATCO2 transcript style.

Every utterance is a list of tokens. A token = (word_for_transcript, tts_lang, tts_text).
Transcript: lowercase words, numbers spelled out, no punctuation (like ATCO2 / UWB-ATCC).
A token with word '' and tts ',' is a prosodic break (pause) that does not appear in the transcript.
"""
import random

# ------------------------------------------------------------------ alphabets / numbers
NATO = dict(a='alfa', b='bravo', c='charlie', d='delta', e='echo', f='foxtrot', g='golf', h='hotel', i='india',
            j='juliett', k='kilo', l='lima', m='mike', n='november', o='oscar', p='papa', q='quebec', r='romeo',
            s='sierra', t='tango', u='uniform', v='victor', w='whiskey', x='xray', y='yankee', z='zulu')
# what TTS should say for each NATO word (transcript keeps the ICAO spelling)
NATO_TTS = {'en': {'alfa': 'alpha', 'juliett': 'juliet', 'xray': 'x ray', 'quebec': 'kebeck'},
            'fr': {'alfa': 'alpha', 'juliett': 'juliette', 'xray': 'iks ré', 'whiskey': 'whisky', 'quebec': 'québec',
                   'uniform': 'uniforme', 'zulu': 'zoulou', 'charlie': 'charlie', 'november': 'novembeur',
                   'yankee': 'yanki', 'hotel': 'hôtel', 'india': 'inndia', 'mike': 'maïk', 'sierra': 'sierra'}}
EN_DIG = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine']
FR_DIG = ['zéro', 'un', 'deux', 'trois', 'quatre', 'cinq', 'six', 'sept', 'huit', 'neuf']
EN_TEENS = ['ten', 'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen']
EN_TENS = {2: 'twenty', 3: 'thirty', 4: 'forty', 5: 'fifty', 6: 'sixty', 7: 'seventy', 8: 'eighty', 9: 'ninety'}


def en_num(n):
    if n < 10:
        return EN_DIG[n]
    if n < 20:
        return EN_TEENS[n - 10]
    if n < 100:
        t, u = divmod(n, 10)
        return EN_TENS[t] + ('' if u == 0 else ' ' + EN_DIG[u])
    if n < 1000:
        h, r = divmod(n, 100)
        return EN_DIG[h] + ' hundred' + ('' if r == 0 else ' ' + en_num(r))
    th, r = divmod(n, 1000)
    return en_num(th) + ' thousand' + ('' if r == 0 else ' ' + en_num(r))


def fr_num(n, swiss=False):
    units = ['zéro', 'un', 'deux', 'trois', 'quatre', 'cinq', 'six', 'sept', 'huit', 'neuf', 'dix', 'onze', 'douze',
             'treize', 'quatorze', 'quinze', 'seize']
    tens = {20: 'vingt', 30: 'trente', 40: 'quarante', 50: 'cinquante', 60: 'soixante'}
    if swiss:
        tens.update({70: 'septante', 80: 'huitante', 90: 'nonante'})

    def b100(n):
        if n < 17:
            return units[n]
        if n < 20:
            return 'dix ' + units[n - 10]
        t, u = n // 10 * 10, n % 10
        if t in tens:
            if u == 0:
                return tens[t]
            return tens[t] + (' et un' if u == 1 else ' ' + units[u])
        if n < 80:
            return 'soixante et onze' if n == 71 else 'soixante ' + b100(n - 60)
        return 'quatre vingts' if n == 80 else 'quatre vingt ' + b100(n - 80)

    def b1000(n):
        if n < 100:
            return b100(n)
        h, r = divmod(n, 100)
        s = 'cent' if h == 1 else units[h] + (' cents' if r == 0 else ' cent')
        return s if r == 0 else s + ' ' + b100(r)

    if n < 1000:
        return b1000(n)
    th, r = divmod(n, 1000)
    s = 'mille' if th == 1 else b1000(th) + ' mille'
    return s if r == 0 else s + ' ' + b1000(r)


# ------------------------------------------------------------------ world data
AIRLINES = [  # (telephony as spoken, home, weight)  home: fr = French speaking crew possible
    ('air france', 'fr', 10), ('france soleil', 'fr', 3), ('air hop', 'fr', 3), ('twin jet', 'fr', 1.5),
    ('corsica', 'fr', 1.5), ('french bee', 'fr', 0.7), ('corsair', 'fr', 1), ('reunion', 'fr', 0.4),
    ('french west', 'fr', 0.4), ('swiss', 'ch', 6), ('topswiss', 'ch', 3), ('edelweiss', 'ch', 1.2),
    ('helvetic', 'ch', 1.2), ('alpine', 'eu', 3), ('easy', 'uk', 5), ('ryan air', 'eu', 5), ('wizz air', 'eu', 3),
    ('euro wings', 'de', 3), ('lufthansa', 'de', 4), ('speedbird', 'uk', 3), ('klm', 'nl', 3), ('austrian', 'at', 2),
    ('csa', 'cz', 2.5), ('sky travel', 'cz', 2), ('scandinavian', 'se', 1.5), ('iberia', 'es', 1.5),
    ('vueling', 'es', 2.5), ('volotea', 'es', 2), ('itarrow', 'it', 1.5), ('dolomiti', 'it', 1),
    ('air portugal', 'pt', 1.2), ('finnair', 'fi', 1), ('turkish', 'tr', 1.5), ('qatari', 'qa', 1),
    ('emirates', 'ae', 1), ('etihad', 'ae', 0.6), ('delta', 'us', 0.8), ('united', 'us', 0.8), ('air canada', 'ca', 0.8),
    ('transat', 'ca', 0.6), ('shamrock', 'ie', 0.8), ('air baltic', 'lv', 1), ('aegean', 'gr', 0.8), ('lot', 'pl', 1),
    ('beeline', 'be', 1.2), ('luxair', 'lu', 1), ('royal air maroc', 'ma', 0.8), ('air algerie', 'dz', 0.6),
    ('tunair', 'tn', 0.6), ('nor shuttle', 'no', 0.6), ('fedex', 'us', 0.5), ('world express', 'de', 0.5),
    ('eurotrans', 'de', 0.4), ('swift', 'es', 0.3), ('bel avia', 'by', 0.2), ('time air', 'cz', 0.3),
    ('netjets', 'pt', 0.4), ('smart lynx', 'lv', 0.4), ('condor', 'de', 0.8), ('channex', 'uk', 0.6),
]
REG_PREFIX = {'fr': ['f'], 'ch': ['h b'], 'cz': ['o k'], 'de': ['d'], 'uk': ['g'], 'be': ['o o'], 'it': ['i'],
              'at': ['o e'], 'pl': ['s p']}

SCENARIOS = [
    # name, country, fr_prob, swiss_numbers, facilities {key:(en, fr)}, runways, waypoints, places, weight
    dict(name='LSGG', country='ch', fr=0.55, swiss=True, w=12,
         fac={'twr': ('geneva tower', 'genève tour'), 'gnd': ('geneva ground', 'genève sol'), 'del': ('geneva delivery', 'genève prévol'),
              'app': ('geneva arrival', 'genève approche'), 'dep': ('geneva departure', 'genève départ'), 'ctl': ('geneva radar', 'genève radar')},
         rwy=['zero four', 'two two'], dest=['paris', 'nice', 'london', 'lyon', 'bordeaux', 'porto', 'lisbon', 'amsterdam'],
         wpt=['sosal', 'kines', 'belus', 'molus', 'lusar', 'akito', 'balsi', 'dipir', 'monti', 'vebit', 'boret', 'ritax',
              'pas', 'saint prex', 'passeiry', 'gotil', 'lanox', 'muron', 'odina', 'trosa', 'ulmes', 'gilio', 'bepis'],
         ),
    dict(name='LSGS', country='ch', fr=0.7, swiss=True, w=5,
         fac={'twr': ('sion tower', 'sion tour'), 'gnd': ('sion ground', 'sion sol'), 'app': ('sion approach', 'sion approche'), 'ctl': ('swiss radar', 'genève radar')},
         rwy=['zero seven', 'two five'], dest=['geneva', 'zurich', 'bern', 'lugano', 'annecy'],
         wpt=['sierra one', 'martigny', 'sion', 'bex', 'saxon', 'ardon', 'riddes', 'grône', 'sitex', 'mopod'],
         ),
    dict(name='LFPG', country='fr', fr=0.6, swiss=False, w=10,
         fac={'twr': ('de gaulle tower', 'de gaulle tour'), 'gnd': ('de gaulle ground', 'de gaulle sol'), 'del': ('de gaulle delivery', 'de gaulle prévol'),
              'app': ('paris approach', 'paris approche'), 'dep': ('de gaulle departure', 'de gaulle départ'), 'ctl': ('paris control', 'paris contrôle'),
              'apr': ('de gaulle apron', 'de gaulle trafic')},
         rwy=['zero eight left', 'zero eight right', 'two six left', 'two six right', 'zero nine left', 'zero nine right', 'two seven left', 'two seven right'],
         dest=['lyon', 'nice', 'toulouse', 'madrid', 'rome', 'frankfurt', 'geneva', 'marseille'],
         wpt=['mopar', 'lorni', 'banox', 'okipa', 'vebek', 'odilo', 'rapid', 'nurmo', 'ermul', 'denaz', 'pilul', 'ronby',
              'mobru', 'kepax', 'lagar', 'evx', 'pontoise', 'rambouillet', 'tirso', 'bubli', 'pekim', 'ladix', 'ubiso', 'ardeb'],
         ),
    dict(name='LFPO', country='fr', fr=0.65, swiss=False, w=5,
         fac={'twr': ('orly tower', 'orly tour'), 'gnd': ('orly ground', 'orly sol'), 'app': ('paris approach', 'paris approche'), 'ctl': ('paris control', 'paris contrôle')},
         rwy=['zero six', 'two four', 'zero seven', 'two five', 'zero two'], dest=['nice', 'toulouse', 'ajaccio', 'bastia', 'pointe a pitre'],
         wpt=['opale', 'lumav', 'xuvok', 'mebak', 'erako', 'olbia', 'ritap', 'dekod', 'melun', 'coulommiers', 'etampes'],
         ),
    dict(name='LFLL', country='fr', fr=0.65, swiss=False, w=5,
         fac={'twr': ('lyon tower', 'lyon tour'), 'gnd': ('lyon ground', 'lyon sol'), 'app': ('lyon approach', 'lyon approche'), 'ctl': ('marseille control', 'marseille contrôle')},
         rwy=['one seven left', 'one seven right', 'three five left', 'three five right'], dest=['paris', 'nantes', 'brest', 'casablanca', 'algiers'],
         wpt=['moral', 'vevol', 'lanza', 'romam', 'tebra', 'gonim', 'boj', 'montelimar', 'mende', 'ladox', 'riven', 'tonon'],
         ),
    dict(name='LFMN', country='fr', fr=0.6, swiss=False, w=5,
         fac={'twr': ('nice tower', 'nice tour'), 'gnd': ('nice ground', 'nice sol'), 'app': ('nice approach', 'nice approche'), 'ctl': ('marseille control', 'marseille contrôle')},
         rwy=['zero four left', 'zero four right', 'two two left', 'two two right'], dest=['paris', 'london', 'moscow', 'dubai', 'calvi'],
         wpt=['mernu', 'anisi', 'lerin', 'nikol', 'bebix', 'xilan', 'kosiv', 'ramat', 'saramo', 'antibes', 'cannes', 'menton'],
         ),
    dict(name='LFSB', country='fr', fr=0.45, swiss=False, w=4,
         fac={'twr': ('basel tower', 'bâle tour'), 'gnd': ('basel ground', 'bâle sol'), 'app': ('basel approach', 'bâle approche'), 'ctl': ('swiss radar', 'reims contrôle')},
         rwy=['one five', 'three three', 'zero eight'], dest=['berlin', 'porto', 'pristina', 'paris', 'marrakech'],
         wpt=['ronik', 'dilen', 'bln', 'mulhouse', 'habsheim', 'elbek', 'tokso', 'lasat', 'rapix'],
         ),
    dict(name='LFBO', country='fr', fr=0.7, swiss=False, w=4,
         fac={'twr': ('toulouse tower', 'toulouse tour'), 'gnd': ('toulouse ground', 'toulouse sol'), 'app': ('toulouse approach', 'toulouse approche'), 'ctl': ('bordeaux control', 'bordeaux contrôle')},
         rwy=['one four left', 'one four right', 'three two left', 'three two right'], dest=['paris', 'lille', 'strasbourg', 'hamburg'],
         wpt=['fista', 'lacou', 'mengo', 'nevaz', 'agen', 'gaillac', 'poulo', 'tou', 'bosik', 'vibal'],
         ),
    dict(name='LKPR', country='cz', fr=0.0, swiss=False, w=7,
         fac={'twr': ('ruzyne tower', ''), 'gnd': ('ruzyne ground', ''), 'del': ('ruzyne delivery', ''), 'app': ('praha arrival', ''), 'ctl': ('praha radar', '')},
         rwy=['zero six', 'two four', 'one two', 'three zero'], dest=['liege', 'frankfurt', 'paris', 'london', 'warsaw'],
         wpt=['baltu', 'lanux', 'vlasim', 'benesov', 'rapet', 'lomki', 'golop', 'bodal', 'ekrot', 'vozice', 'ritup', 'osbit', 'arsin', 'davot', 'nirgo'],
         ),
    dict(name='LKTB', country='cz', fr=0.0, swiss=False, w=3,
         fac={'twr': ('brno tower', ''), 'gnd': ('brno ground', ''), 'app': ('brno radar', ''), 'ctl': ('praha radar', '')},
         rwy=['two seven', 'zero nine'], dest=['london', 'milan', 'vienna'], wpt=['bukap', 'tango bravo four zero two', 'ritox', 'lanuk', 'vlasim', 'tebra', 'opeta'],
         ),
    dict(name='LSZH', country='ch_de', fr=0.0, swiss=False, w=4,
         fac={'twr': ('zurich tower', ''), 'gnd': ('zurich ground', ''), 'app': ('zurich arrival', ''), 'dep': ('zurich departure', ''), 'ctl': ('swiss radar', '')},
         rwy=['one four', 'three two', 'one six', 'three four', 'two eight'], dest=['london', 'new york', 'berlin', 'vienna', 'geneva'],
         wpt=['amiki', 'gipol', 'rilax', 'deges', 'kloten', 'trasadingen', 'hochwald', 'willisau', 'veltu', 'nestu', 'arbos'],
         ),
]

GREET = {  # local greeting tokens: (transcript, tts_lang, tts_text)
    'fr': [('bonjour', 'fr', 'bonjour'), ('bonsoir', 'fr', 'bonsoir'), ('salut', 'fr', 'salut')],
    'fr_bye': [('au revoir', 'fr', 'au revoir'), ('bonne journée', 'fr', 'bonne journée'), ('bonne soirée', 'fr', 'bonne soirée'),
               ('merci', 'fr', 'merci'), ('salut', 'fr', 'salut'), ('à plus', 'fr', 'à plus'), ('bon vol', 'fr', 'bon vol')],
    'cz': [('dobry den', 'cs', 'dobrý den'), ('ahoj', 'cs', 'ahoj'), ('hezky den', 'cs', 'hezký den')],
    'cz_bye': [('ahoj', 'cs', 'ahoj'), ('diky', 'cs', 'díky'), ('na shledanou', 'cs', 'na shledanou'), ('hezky vecer', 'cs', 'hezký večer')],
    'ch_de': [('gruezi', 'de', 'grüezi'), ('gruezi mitenand', 'de', 'grüezi mitenand'), ('hoi', 'de', 'hoi')],
    'ch_de_bye': [('adieu', 'de', 'adieu'), ('merci vielmal', 'de', 'merci vielmal'), ('tschuess', 'de', 'tschüss'), ('ciao', 'it', 'ciao')],
}


class Utt:
    def __init__(self, lang):
        self.lang = lang
        self.toks = []

    def w(self, words, lang=None, tts=None):
        """add one or more transcript words (string); tts text defaults to the same words."""
        if not words:
            return self
        self.toks.append((words, lang or self.lang, tts if tts is not None else words))
        return self

    def brk(self):
        if self.toks and self.toks[-1][0] != '':
            self.toks.append(('', self.lang, ','))
        return self

    def extend(self, toks):
        self.toks.extend(toks)
        return self

    def transcript(self):
        return ' '.join(t[0] for t in self.toks if t[0]).replace('-', ' ')

    def segments(self):
        """merge consecutive tokens with the same tts language -> [(lang, text)]"""
        segs = []
        for word, lang, tts in self.toks:
            if word == '' and tts == ',':
                if segs:
                    segs[-1][1] += ','
                continue
            if segs and segs[-1][0] == lang:
                segs[-1][1] += ' ' + tts
            else:
                segs.append([lang, tts])
        return [(l, t.strip(' ,') if i == len(segs) - 1 else t.strip()) for i, (l, t) in enumerate(segs)]


class Gen:
    def __init__(self, seed=None):
        self.r = random.Random(seed)
        self.sw = [s['w'] for s in SCENARIOS]
        self.aw = [a[2] for a in AIRLINES]

    # ----------------------------------------------------------- number helpers (return Utt token lists)
    def digits(self, s, lang, swiss=False, allow_group=True):
        """spell a digit string; in EN/FR mostly digit by digit"""
        r = self.r
        out = []
        if lang == 'fr':
            if allow_group and r.random() < 0.35 and len(s) <= 4 and s[0] != '0':
                n = int(s)
                if len(s) == 4 and r.random() < 0.6:  # 1234 -> douze trente quatre
                    a, b = int(s[:2]), int(s[2:])
                    txt = fr_num(a, swiss) + ' ' + (fr_num(b, swiss) if s[2] != '0' else 'zéro ' + fr_num(b, swiss))
                else:
                    txt = fr_num(n, swiss)
                return [(txt, 'fr', txt)]
            for ch in s:
                d = int(ch)
                out.append((FR_DIG[d], 'fr', FR_DIG[d]))
            return out
        # english
        if allow_group and r.random() < 0.1 and len(s) in (2, 3, 4) and s[0] != '0':
            if len(s) == 4:
                txt = en_num(int(s[:2])) + ' ' + (en_num(int(s[2:])) if s[2] != '0' else 'zero ' + en_num(int(s[3])))
            elif len(s) == 3:
                txt = EN_DIG[int(s[0])] + ' ' + (en_num(int(s[1:])) if s[1] != '0' else 'zero ' + EN_DIG[int(s[2])])
            else:
                txt = en_num(int(s))
            return [(txt, 'en', txt)]
        i = 0
        while i < len(s):
            d = int(s[i])
            run = 1
            while i + run < len(s) and s[i + run] == s[i]:
                run += 1
            word = EN_DIG[d]
            tts = {3: 'tree', 5: 'fife', 9: 'niner'}.get(d, word) if r.random() < (0.25 if d == 9 else 0.06) else word
            if run >= 2 and r.random() < 0.12:
                pre = 'double' if run == 2 else 'triple'
                out.append((pre + ' ' + word, 'en', pre + ' ' + tts))
                i += min(run, 3)
                continue
            out.append((word, 'en', tts))
            i += 1
        return out

    def letters(self, s, lang):
        out = []
        for ch in s.replace(' ', ''):
            word = NATO[ch]
            if lang == 'fr' and ch == 'f' and self.r.random() < 0.55:
                out.append(('fox', 'fr', 'fox'))
                continue
            out.append((word, lang, NATO_TTS.get(lang, {}).get(word, word)))
        return out

    # ----------------------------------------------------------- entities
    def callsign(self, sc, lang_pref):
        r = self.r
        if r.random() < 0.22:  # general aviation registration
            if lang_pref == 'fr':
                pref = r.choice(['f'] * 6 + ['h b'] * (3 if sc['country'] == 'ch' else 1))
            else:
                ctry = {'cz': 'cz', 'ch': 'ch', 'ch_de': 'ch', 'fr': 'fr'}.get(sc['country'], 'fr')
                pref = r.choice(REG_PREFIX[ctry] * 4 + sum(REG_PREFIX.values(), []))
            p = pref.replace(' ', '')
            body = ''.join(r.choice('abcdefghijklmnopqrstuvwxyz') for _ in range(5 - len(p)))
            if p == 'f':
                body = r.choice('gh') + body[1:]
            full = p + body
            abbreviated = r.random() < 0.3
            chars = (full[0] + full[-2:]) if abbreviated else full
            home = {'f': 'fr', 'hb': 'ch', 'ok': 'cz', 'd': 'de', 'g': 'uk', 'oo': 'be', 'i': 'it', 'oe': 'at', 'sp': 'pl'}.get(p, 'eu')
            if r.random() < 0.08 and sc['country'] in ('ch', 'fr'):  # helicopter
                tail = chars[-2:]
                return dict(kind='heli', home=home, text='heli' + tail,
                            toks=lambda lang, c=tail: [('heli', lang, 'héli' if lang == 'fr' else 'helly')] + self.letters(c, lang))
            return dict(kind='ga', home=home, toks=lambda lang, c=chars: self.letters(c, lang), text=chars)
        while True:
            tel, home, _ = r.choices(AIRLINES, weights=self.aw)[0]
            if lang_pref != 'fr' or home in ('fr', 'ch'):
                break
        n = r.choice([r.randint(1, 99), r.randint(100, 999), r.randint(1000, 9999), r.randint(100, 999)])
        num = str(n)
        suffix = ''
        if r.random() < 0.45:
            suffix = ''.join(r.choice('abcdefghjklmnpqrstuvwxyz') for _ in range(r.choice([1, 1, 2])))
            if len(num) > 3:
                num = num[:3]

        heavy = tel in ('emirates', 'qatari', 'etihad', 'delta', 'united', 'air canada', 'transat', 'fedex', 'french bee', 'corsair') and r.random() < 0.5

        def toks(lang, tel=tel, num=num, suffix=suffix, heavy=heavy):
            tts_lang = 'fr' if (lang == 'fr' and home in ('fr', 'ch')) or (lang == 'fr' and tel in ('swiss', 'air france')) else lang
            t = [(tel, tts_lang if home in ('fr', 'ch') or lang == 'en' else 'en', tel)]
            t += self.digits(num, lang, allow_group=True)
            if suffix:
                t += self.letters(suffix, lang)
            if heavy:
                t.append(('heavy', 'en', 'heavy'))
            return t
        return dict(kind='airline', home=home, tel=tel, toks=toks, text=f'{tel} {num}{suffix}' + (' heavy' if heavy else ''))

    def fl(self, lang, swiss, lo=40, hi=400):
        r = self.r
        v = r.randrange(lo, hi + 1, 10)
        s = f'{v:03d}' if v < 100 else str(v)
        if lang == 'fr':
            words = 'niveau'
            if v % 100 == 0 and r.random() < 0.6:
                return [('niveau', 'fr', 'niveau')] + [(fr_num(v, swiss), 'fr', fr_num(v, swiss))], v
            ds = s if v >= 100 else s.lstrip('0') if r.random() < 0.5 else s
            return [(words, 'fr', words)] + self.digits(ds, 'fr', swiss, allow_group=r.random() < 0.3), v
        if v % 100 == 0 and r.random() < 0.7:
            return [('flight level', 'en', 'flight level'), (en_num(v), 'en', en_num(v))], v
        ds = s if v >= 100 else s.lstrip('0') if r.random() < 0.6 else s
        return [('flight level', 'en', 'flight level')] + self.digits(ds, 'en', allow_group=False), v

    def altitude(self, lang, swiss):
        r = self.r
        v = r.choice([1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 2800, 3900])
        unit = r.random() < 0.8
        if lang == 'fr':
            t = fr_num(v, swiss)
            return [(t + (' pieds' if unit else ''), 'fr', t + (' pieds' if unit else ''))], v
        t = en_num(v)
        return [(t + (' feet' if unit else ''), 'en', t + (' feet' if unit else ''))], v

    def heading(self, lang):
        v = self.r.randrange(10, 361, 5)
        return self.digits(f'{v:03d}', lang, allow_group=False), v

    def speed(self, lang, swiss):
        r = self.r
        v = r.choice(range(140, 290, 10))
        if lang == 'fr':
            if r.random() < 0.5:
                return [(fr_num(v, swiss) + ' nœuds', 'fr', fr_num(v, swiss) + ' nœuds')]
            return self.digits(str(v), 'fr', allow_group=False) + [('nœuds', 'fr', 'nœuds')]
        return self.digits(str(v), 'en', allow_group=False) + [('knots', 'en', 'knots')]

    def freq(self, lang, swiss):
        r = self.r
        mhz = r.randint(118, 136)
        k = r.choice(['000', '050', '100', '125', '150', '175', '200', '250', '275', '300', '325', '350', '400', '450', '500',
                      '525', '550', '600', '625', '650', '700', '725', '750', '800', '805', '815', '825', '850', '900', '950', '975'])
        k2 = k.rstrip('0') if r.random() < 0.6 else k
        if not k2:
            k2 = '0'
        if lang == 'fr':
            dec = r.choice(['décimale', 'décimale', 'décimal', 'virgule'])
            if r.random() < 0.5:
                kk = int(k2) if len(k2) <= 2 else None
                left = fr_num(mhz, swiss)
                right = fr_num(int(k2), swiss) if kk is not None and not k2.startswith('0') else ' '.join(FR_DIG[int(c)] for c in k2)
                return [(f'{left} {dec} {right}', 'fr', f'{left} {dec} {right}')]
            return self.digits(str(mhz), 'fr', allow_group=False) + [(dec, 'fr', dec)] + self.digits(k2, 'fr', allow_group=False)
        dec = r.choices(['decimal', 'point', ''], weights=[60, 25, 15])[0]
        out = self.digits(str(mhz), 'en', allow_group=False)
        if dec:
            out.append((dec, 'en', dec))
        return out + self.digits(k2, 'en', allow_group=False)

    def qnh(self, lang, swiss):
        r = self.r
        v = r.randint(985, 1035)
        if lang == 'fr':
            if r.random() < 0.45:
                return [('qnh', 'fr', 'q n h'), (fr_num(v, swiss), 'fr', fr_num(v, swiss))]
            return [('qnh', 'fr', 'q n h')] + self.digits(str(v), 'fr', allow_group=False)
        return [('qnh', 'en', 'q n h')] + self.digits(str(v), 'en', allow_group=False)

    def squawk(self, lang):
        r = self.r
        code = r.choice(['7000', '1000', '2000'] + [''.join(str(r.randint(0, 7)) for _ in range(4)) for _ in range(6)])
        if lang == 'fr':
            word = r.choice(['affichez', 'transpondeur', 'affichez le code', 'squawk'])
            wl = 'en' if word == 'squawk' else 'fr'
            if code in ('7000', '1000', '2000') and r.random() < 0.6:
                n = fr_num(int(code))
                return [(word, wl, word), (n, 'fr', n)]
            return [(word, wl, word)] + self.digits(code, 'fr', allow_group=False)
        if code in ('7000', '1000', '2000') and r.random() < 0.6:
            return [('squawk', 'en', 'squawk'), (en_num(int(code)), 'en', en_num(int(code)))]
        return [('squawk', 'en', 'squawk')] + self.digits(code, 'en', allow_group=False)

    def wind(self, lang, swiss):
        r = self.r
        if r.random() < 0.08:
            return [('vent calme', 'fr', 'vent calme')] if lang == 'fr' else [('wind calm', 'en', 'wind calm')]
        d = r.randrange(10, 361, 10)
        k = r.randint(2, 28)
        if lang == 'fr':
            out = [('vent', 'fr', 'vent')] + self.digits(f'{d:03d}', 'fr', allow_group=False)
            out += [('degrés', 'fr', 'degrés')] if r.random() < 0.7 else []
            out += [(fr_num(k, swiss) + ' nœuds', 'fr', fr_num(k, swiss) + ' nœuds')]
            return out
        out = [('wind', 'en', 'wind')] + self.digits(f'{d:03d}', 'en', allow_group=False)
        out += [('degrees', 'en', 'degrees')] if r.random() < 0.7 else []
        out += [(en_num(k) if r.random() < 0.6 or k < 10 else ' '.join(EN_DIG[int(c)] for c in str(k)), 'en', None)]
        out[-1] = (out[-1][0], 'en', out[-1][0])
        out += [('knots', 'en', 'knots')]
        return out

    def rwy(self, sc, lang):
        rw = self.r.choice(sc['rwy'])
        if lang == 'fr':
            parts = rw.split()
            m = {'zero': 'zéro', 'one': 'un', 'two': 'deux', 'three': 'trois', 'four': 'quatre', 'five': 'cinq', 'six': 'six',
                 'seven': 'sept', 'eight': 'huit', 'nine': 'neuf', 'left': 'gauche', 'right': 'droite', 'center': 'centre'}
            rw = ' '.join(m.get(p, p) for p in parts)
            return [('piste', 'fr', 'piste'), (rw, 'fr', rw)]
        return [('runway', 'en', 'runway'), (rw, 'en', rw)]

    def wpt(self, sc):
        r = self.r
        if r.random() < 0.15:  # synthetic but pronounceable 5-letter waypoint
            C, V = 'bdfgklmnprstvxz', 'aeiou'
            name = r.choice(C) + r.choice(V) + r.choice(C) + r.choice(V) + r.choice('lnrsxkpt')
            return name
        return r.choice(sc['wpt'])

    def facility(self, sc, key, lang):
        fac = sc['fac'].get(key) or sc['fac'].get('twr')
        name = fac[1] if lang == 'fr' and fac[1] else fac[0]
        return [(name, lang, name)]

    # ----------------------------------------------------------- message builders
    def build(self):
        r = self.r
        # balanced: 50 % French / 50 % English, 50 % controller / 50 % pilot
        lang = 'fr' if r.random() < 0.5 else 'en'
        if lang == 'fr':
            sc = r.choices(SCENARIOS, weights=[s['w'] * s['fr'] for s in SCENARIOS])[0]
        else:
            sc = r.choices(SCENARIOS, weights=[s['w'] * max(1 - s['fr'], 0.35) for s in SCENARIOS])[0]
        swiss = sc['swiss'] and r.random() < 0.75
        cs = self.callsign(sc, 'fr' if lang == 'fr' else 'any')
        role = 'atco' if r.random() < 0.5 else 'pilot'
        u = Utt(lang)
        kind = self._compose(u, sc, cs, lang, role, swiss)
        # code switching / greetings / closings
        loc = {'fr': 'fr', 'ch': 'fr', 'cz': 'cz', 'ch_de': 'ch_de'}[sc['country']]
        txt_tokens = u.toks
        if lang == 'en' and r.random() < (0.10 if loc == 'fr' else 0.16):
            g = r.choice(GREET[loc + '_bye'])
            u.brk().w(g[0], g[1], g[2])
        meta = dict(scenario=sc['name'], lang=lang, role=role, kind=kind, callsign=cs['text'], cs_home=cs['home'], cs_kind=cs['kind'])
        langs = {t[1] for t in u.toks if t[0]}
        meta['code_switch'] = len(langs - {lang}) > 0
        return u, meta

    def _cs(self, u, cs, lang):
        u.extend(cs['toks'](lang))

    def _compose(self, u, sc, cs, lang, role, swiss):
        r = self.r
        fr = lang == 'fr'
        loc = {'fr': 'fr', 'ch': 'fr', 'cz': 'cz', 'ch_de': 'ch_de'}[sc['country']]
        opts = ['climb', 'descend', 'heading', 'direct', 'contact', 'land', 'takeoff', 'lineup', 'taxi', 'squawk',
                'approach', 'speed', 'initial', 'clearance', 'traffic', 'short', 'misc']
        if role == 'atco':
            kind = r.choices(opts, weights=[10, 10, 7, 7, 9, 6, 5, 4, 6, 3, 5, 4, 4, 3, 2, 6, 12])[0]
        else:
            kind = r.choices(['readback', 'initial', 'request', 'short', 'report', 'misc'], weights=[42, 14, 11, 16, 9, 8])[0]
        # greeting in local language at start (code switch) for EN
        def maybe_greet_first():
            if role == 'pilot' or r.random() < 0.5:
                if lang == 'en' and r.random() < 0.14:
                    g = r.choice(GREET[loc])
                    u.w(g[0], g[1], g[2])
                elif fr and r.random() < 0.3:
                    u.w(r.choice(['bonjour', 'bonsoir', 'rebonjour']))

        if kind == 'misc':
            self._cs(u, cs, lang); u.brk()
            self._misc(u, sc, lang, swiss, role)
            return kind
        if kind == 'short':
            if role == 'atco':
                self._cs(u, cs, lang); u.brk()
                choices_en = ['roger', 'go ahead', 'stand by', 'say again', 'identified', 'radar contact', 'correct',
                              'readback correct', 'affirm', 'negative', 'thank you', 'good bye', 'bye bye']
                choices_fr = ['reçu', 'parlez', 'attendez', 'répétez', 'identifié', 'contact radar', 'correct',
                              'collationnement correct', 'affirmatif', 'négatif', 'merci', 'au revoir', 'bonne journée']
                u.w(r.choice(choices_fr if fr else choices_en))
            else:
                choices_en = ['roger', 'wilco', 'roger thank you', 'ok thank you', 'say again', 'stand by', 'go ahead',
                              'sorry say again', 'affirm', 'negative', 'roger good bye', 'thank you bye bye', 'ok copy thank you']
                choices_fr = ['reçu', 'bien reçu', 'reçu merci', 'répétez', 'attendez', 'affirmatif', 'négatif',
                              'merci au revoir', 'ok merci', 'reçu bonne journée', 'parlez']
                u.w(r.choice(choices_fr if fr else choices_en))
                if r.random() < 0.6:
                    u.brk(); self._cs(u, cs, lang)
            return kind
        if kind == 'initial':  # first contact
            if role == 'pilot':
                key = r.choice(['twr', 'app', 'ctl', 'gnd'])
                u.extend(self.facility(sc, key, lang)); u.brk()
                maybe_greet_first()
                self._cs(u, cs, lang); u.brk()
                if fr:
                    if key == 'gnd':
                        u.w(r.choice(['au parking', 'au poste', 'prêt à rouler', 'demandons la mise en route'])).brk()
                        if r.random() < 0.5:
                            u.w('information').extend(self.letters(r.choice('abcdefghijklmnopqrs'), 'fr'))
                    else:
                        state = r.choice(['climb', 'descent', 'level'])
                        t, v = self.fl('fr', swiss, 60, 360)
                        if state == 'level':
                            u.w(r.choice(['stable', 'maintenons', 'en palier'])).extend(t)
                        else:
                            u.w('passant').extend(t)
                            lo, hi = (v + 20, 400) if state == 'climb' else (40, v - 20)
                            if lo <= hi:
                                t2, _ = self.fl('fr', swiss, lo, hi)
                                u.w('en montée' if state == 'climb' else 'en descente').w(r.choice(['vers', 'pour', ''])).extend(t2)
                        if r.random() < 0.5:
                            u.brk().w('direct').w(self.wpt(sc))
                else:
                    if key == 'gnd':
                        u.w(r.choice(['request taxi', 'request start up', 'ready for push back', 'request push and start'])).brk()
                        if r.random() < 0.5:
                            u.w('information').extend(self.letters(r.choice('abcdefghijklmnopqrs'), 'en'))
                    else:
                        state = r.choice(['climb', 'descent', 'level'])
                        t, v = self.fl('en', swiss, 60, 360)
                        if state == 'level':
                            u.w(r.choice(['level', 'maintaining', 'at'])).extend(t)
                        else:
                            u.w('passing').extend(t)
                            lo, hi = (v + 20, 400) if state == 'climb' else (40, v - 20)
                            if lo <= hi:
                                t2, _ = self.fl('en', swiss, lo, hi)
                                u.w('climbing' if state == 'climb' else 'descending').w(r.choice(['to', ''])).extend(t2)
                        if r.random() < 0.4:
                            u.brk().w(r.choice(['inbound', 'direct', 'proceeding to'])).w(self.wpt(sc))
                return kind
            # atco answering first contact
            self._cs(u, cs, lang); u.brk()
            maybe_greet_first()
            u.extend(self.facility(sc, r.choice(['twr', 'app', 'ctl']), lang)); u.brk()
            if fr:
                u.w(r.choice(['identifié', 'contact radar', 'bonjour', 'bonjour identifié']))
                if r.random() < 0.6:
                    u.brk().extend(self.qnh('fr', swiss) if r.random() < 0.5 else self.fl('fr', swiss)[0])
            else:
                u.w(r.choice(['identified', 'radar contact', 'good morning', 'good afternoon', 'good evening', 'hello']))
                if r.random() < 0.6:
                    u.brk().w(r.choice(['climb', 'descend', 'continue climb', 'continue descent'])).extend(self.fl('en', swiss)[0])
            return kind
        if kind == 'request':
            maybe_greet_first()
            self._cs(u, cs, lang); u.brk()
            if fr:
                c = r.choice(['dir', 'fl', 'rwy', 'shortcut', 'taxi'])
                if c == 'dir':
                    u.w(r.choice(['demandons direct', 'demande directe', 'on peut avoir direct'])).w(self.wpt(sc))
                elif c == 'fl':
                    u.w(r.choice(['demandons', 'demande', 'souhaitons'])).extend(self.fl('fr', swiss)[0])
                elif c == 'rwy':
                    u.w(r.choice(['demandons', "serait-il possible d'avoir"])).extend(self.rwy(sc, 'fr')).w(r.choice(['pour le départ', "pour l'atterrissage", '']))
                elif c == 'shortcut':
                    u.w('demandons un raccourci vers').w(self.wpt(sc)).w(r.choice(['si possible', '']))
                else:
                    u.w('prêt à rouler').brk().w('information').extend(self.letters(r.choice('abcdefghijk'), 'fr'))
            else:
                c = r.choice(['dir', 'fl', 'rwy', 'shortcut', 'taxi', 'weather'])
                if c == 'dir':
                    u.w(r.choice(['request direct', 'requesting direct', 'any chance of direct'])).w(self.wpt(sc))
                elif c == 'fl':
                    u.w(r.choice(['request', 'requesting', 'request higher level', 'request lower'])).extend(self.fl('en', swiss)[0])
                elif c == 'rwy':
                    u.w(r.choice(['request', 'do you think there is any chance to get'])).extend(self.rwy(sc, 'en')).w(r.choice(['for departure', 'for landing', '']))
                elif c == 'shortcut':
                    u.w('request shortcut to').w(self.wpt(sc)).w(r.choice(['if possible', '']))
                elif c == 'weather':
                    u.w(r.choice(['request weather deviation', 'request deviation left', 'request deviation right'])).w(r.choice(['of ten miles', 'due weather', '']))
                else:
                    u.w(r.choice(['ready to taxi', 'request taxi', 'ready for departure'])).brk().w('information').extend(self.letters(r.choice('abcdefghijk'), 'en'))
            return kind
        if kind == 'report':
            self._cs(u, cs, lang); u.brk()
            if fr:
                u.w(r.choice(['établi', 'établi ils', 'en finale', 'vent arrière', 'prêt au départ', 'piste dégagée',
                              'en vue de la piste', 'stable', 'remise de gaz']))
                if r.random() < 0.5:
                    u.extend(self.rwy(sc, 'fr'))
            else:
                u.w(r.choice(['established', 'established localizer', 'on final', 'downwind', 'ready for departure',
                              'runway vacated', 'field in sight', 'going around', 'level', 'passing']))
                if r.random() < 0.5:
                    u.extend(self.rwy(sc, 'en'))
            return kind
        if kind == 'readback':
            sub = r.choice(['climb', 'descend', 'heading', 'direct', 'contact', 'land', 'squawk', 'speed', 'qnh'])
            u2 = Utt(lang)
            self._instruction(u2, sub, sc, lang, swiss, readback=True)
            if r.random() < 0.85:
                u.extend(u2.toks).brk(); self._cs(u, cs, lang)
            else:
                self._cs(u, cs, lang); u.brk(); u.extend(u2.toks)
            if r.random() < 0.15:
                u.w(r.choice(['merci', 'au revoir']) if fr else r.choice(['thank you', 'bye', 'good bye']))
            return 'readback_' + sub
        # controller instruction
        self._cs(u, cs, lang); u.brk()
        maybe_greet_first()
        self._instruction(u, kind, sc, lang, swiss, readback=False)
        if r.random() < 0.25 and kind not in ('contact',):
            u.brk()
            self._instruction(u, r.choice(['squawk', 'qnh', 'speed', 'direct', 'heading']), sc, lang, swiss, readback=False)
        return kind

    def _misc(self, u, sc, lang, swiss, role):
        r = self.r
        fr = lang == 'fr'
        L = lambda: self.letters(r.choice('abcdefghjklmnpqrstuvwxyz'), lang)
        if role == 'pilot':
            if fr:
                c = r.choice(['trafic en vue', 'on cherche le trafic', 'confirmez autorisé atterrissage', 'impossible',
                              'répétez la fréquence', 'demandons un posé décollé', 'piste dégagée', 'prêt au départ',
                              'demandons à dégager à droite', 'on est numéro deux'])
                u.w(c)
                if c in ('prêt au départ', 'confirmez autorisé atterrissage', 'demandons un posé décollé') and r.random() < 0.7:
                    u.extend(self.rwy(sc, 'fr'))
            else:
                c = r.choice(['traffic in sight', 'looking out for traffic', 'confirm cleared to land', 'unable', 'say again the frequency',
                              'request touch and go', 'runway vacated', 'ready for departure', 'request vacate right', 'number two',
                              'with you', 'request frequency change', 'turbulence request higher level'])
                u.w(c)
                if c in ('ready for departure', 'confirm cleared to land', 'request touch and go') and r.random() < 0.7:
                    u.extend(self.rwy(sc, 'en'))
            return
        c = r.choice(['report', 'join', 'follow', 'behind', 'hold', 'cross', 'vacate', 'touchgo', 'goaround', 'freqchg',
                      'expect', 'startup', 'correction'])
        if fr:
            if c == 'report':
                u.w(r.choice(['rappelez en finale', 'rappelez vent arrière', 'rappelez établi', 'rappelez en position', 'rappelez en vue de la piste']))
                if r.random() < 0.5: u.extend(self.rwy(sc, 'fr'))
            elif c == 'join':
                u.w(r.choice(['rejoignez vent arrière main droite', 'rejoignez vent arrière main gauche', 'rejoignez la finale'])).extend(self.rwy(sc, 'fr'))
                if r.random() < 0.5: u.brk().w('rappelez vent arrière')
            elif c == 'follow':
                u.w(r.choice(['numéro deux', 'numéro trois', 'numéro un'])).brk().w(r.choice(['suivez le trafic en finale', 'trafic en courte finale', 'derrière un airbus en finale']))
            elif c == 'behind':
                u.w("derrière le trafic à l'atterrissage alignez-vous").extend(self.rwy(sc, 'fr')).w('derrière')
            elif c == 'hold':
                u.w(r.choice(['maintenez avant la piste', 'maintenez position', 'maintenez au point d\'arrêt']))
                if not u.toks[-1][0].endswith('position'): u.extend(self.rwy(sc, 'fr')[1:])
            elif c == 'cross':
                u.w('traversez la').extend(self.rwy(sc, 'fr'))
            elif c == 'vacate':
                u.w(r.choice(['dégagez à gauche', 'dégagez à droite', 'dégagez dès que possible', 'remontez la piste']))
                if r.random() < 0.6: u.w('via').extend(L())
            elif c == 'touchgo':
                u.w(r.choice(['posé décollé autorisé', 'autorisé posé décollé'])).extend(self.rwy(sc, 'fr'))
            elif c == 'goaround':
                u.w(r.choice(['remettez les gaz', 'remettez les gaz je répète remettez les gaz', 'remise de gaz']))
                if r.random() < 0.5: u.brk().w('montez').extend(self.altitude('fr', swiss)[0])
            elif c == 'freqchg':
                u.w(r.choice(['changement de fréquence approuvé', 'fin du service radar affichez sept mille changement de fréquence approuvé', 'vous pouvez quitter la fréquence']))
                u.w(r.choice(['au revoir', 'bon vol', '']))
            elif c == 'expect':
                u.w(r.choice(['prévoyez approche ils', 'prévoyez guidage radar pour approche ils', 'prévoyez approche rnp'])).extend(self.rwy(sc, 'fr'))
                u.toks = [(w, l, t.replace('ils', 'i l s').replace('rnp', 'r n p')) for (w, l, t) in u.toks]
            elif c == 'startup':
                u.w(r.choice(['mise en route approuvée', 'repoussage approuvé face au sud', 'repoussage approuvé face au nord', 'mise en route et repoussage approuvés']))
                if r.random() < 0.5: u.brk().extend(self.qnh('fr', swiss))
            else:
                u.w('montez').extend(self.fl('fr', swiss)[0]).w('correction').extend(self.fl('fr', swiss)[0])
            return
        if c == 'report':
            u.w(r.choice(['report final', 'report downwind', 'report established', 'report position', 'report field in sight', 'report on base']))
            if r.random() < 0.5: u.extend(self.rwy(sc, 'en'))
        elif c == 'join':
            u.w(r.choice(['join right hand downwind', 'join left hand downwind', 'join final', 'join base'])).extend(self.rwy(sc, 'en'))
            if r.random() < 0.5: u.brk().w('report downwind')
        elif c == 'follow':
            u.w(r.choice(['number two', 'number three', 'number one'])).brk().w(r.choice(['follow the traffic on final', 'traffic on short final', 'follow the airbus on final', 'looking out for number one']))
        elif c == 'behind':
            u.w('behind the landing traffic line up').extend(self.rwy(sc, 'en')).w('behind')
        elif c == 'hold':
            u.w(r.choice(['hold short of runway', 'hold position', 'hold short runway']))
            if not u.toks[-1][0].endswith('position'): u.extend(self.rwy(sc, 'en')[1:])
        elif c == 'cross':
            u.w('cross').extend(self.rwy(sc, 'en'))
        elif c == 'vacate':
            u.w(r.choice(['vacate left', 'vacate right', 'vacate when able', 'backtrack runway', 'vacate via']))
            if u.toks[-1][0].endswith('runway'):
                u.extend(self.rwy(sc, 'en')[1:])
            elif r.random() < 0.6:
                u.w('via' if not u.toks[-1][0].endswith('via') else '').extend(L())
        elif c == 'touchgo':
            u.w(r.choice(['touch and go approved', 'cleared touch and go'])).extend(self.rwy(sc, 'en'))
        elif c == 'goaround':
            u.w(r.choice(['go around', 'go around i say again go around', 'go around climb straight ahead']))
            if r.random() < 0.5: u.brk().w('climb').extend(self.altitude('en', swiss)[0])
        elif c == 'freqchg':
            u.w(r.choice(['frequency change approved', 'radar service terminated squawk seven thousand frequency change approved', 'you may leave the frequency']))
            u.w(r.choice(['bye bye', 'good bye', 'good day', '']))
        elif c == 'expect':
            u.w(r.choice(['expect ils approach', 'expect vectors for ils approach', 'expect rnp approach'])).extend(self.rwy(sc, 'en'))
            u.toks = [(w, l, t.replace('ils', 'I L S').replace('rnp', 'R N P')) for (w, l, t) in u.toks]
        elif c == 'startup':
            u.w(r.choice(['start up approved', 'push back approved facing south', 'push back approved facing north', 'push and start approved']))
            if r.random() < 0.5: u.brk().extend(self.qnh('en', swiss))
        else:
            u.w('climb').extend(self.fl('en', swiss)[0]).w('correction').extend(self.fl('en', swiss)[0])

    def _instruction(self, u, kind, sc, lang, swiss, readback):
        r = self.r
        fr = lang == 'fr'
        rb = readback
        if kind == 'climb':
            if fr:
                u.w(r.choice(['montons', 'on monte', 'montée']) if rb else r.choice(['montez', 'montez niveau', 'montez et maintenez', 'poursuivez la montée']))
                t, _ = self.fl('fr', swiss)
                if not rb and u.toks and u.toks[-1][0].endswith('niveau'):
                    t = t[1:]
                u.extend(t)
            else:
                u.w(r.choice(['climbing', 'climb', 'climb to']) if rb else r.choice(['climb', 'climb to', 'climb and maintain', 'continue climb']))
                u.extend(self.fl('en', swiss)[0] if r.random() < 0.8 else self.altitude('en', swiss)[0])
        elif kind == 'descend':
            if fr:
                u.w(r.choice(['descendons', 'on descend', 'descente']) if rb else r.choice(['descendez', 'descendez et maintenez', 'poursuivez la descente', 'descendez vers']))
                u.extend(self.fl('fr', swiss)[0] if r.random() < 0.7 else self.altitude('fr', swiss)[0])
                if not rb and r.random() < 0.2:
                    u.brk().w('vitesse libre')
            else:
                u.w(r.choice(['descending', 'descend', 'descend to']) if rb else r.choice(['descend', 'descend to', 'descend and maintain', 'continue descent', 'when ready descend']))
                u.extend(self.fl('en', swiss)[0] if r.random() < 0.7 else self.altitude('en', swiss)[0])
                if not rb and r.random() < 0.2:
                    u.brk().w(r.choice(['no speed restrictions', 'free speed', 'rate one thousand feet per minute or greater']))
        elif kind == 'heading':
            side = r.choice(['left', 'right', None])
            t, _ = self.heading(lang)
            if fr:
                if side:
                    u.w(('à gauche' if side == 'left' else 'à droite') if rb else ('virez à gauche' if side == 'left' else 'virez à droite'))
                u.w('cap').extend(t)
            else:
                if side:
                    u.w(side if rb else 'turn ' + side)
                u.w('heading').extend(t)
                if not rb and r.random() < 0.3:
                    u.w(r.choice(['vectoring for ils approach runway', 'due traffic', 'for spacing']))
                    if u.toks[-1][0].endswith('runway'):
                        u.toks[-1] = (u.toks[-1][0][:-7], 'en', u.toks[-1][0][:-7])
                        u.extend(self.rwy(sc, 'en'))
        elif kind == 'direct':
            w = self.wpt(sc)
            if fr:
                u.w(r.choice(['direct', 'procédez direct', 'directe', 'autorisé direct']) if not rb else r.choice(['direct', 'directe']))
            else:
                u.w(r.choice(['proceed direct', 'direct', 'route direct', 'cleared direct', 'turn left direct', 'turn right direct']) if not rb else 'direct')
            u.w(w)
            if not rb and r.random() < 0.3:
                u.brk()
                if fr:
                    u.w('après').w(self.wpt(sc)).w('descendez').extend(self.altitude('fr', swiss)[0])
                else:
                    u.w('after').w(self.wpt(sc)).w('descend to').extend(self.altitude('en', swiss)[0])
        elif kind == 'contact':
            key = r.choice(['twr', 'app', 'ctl', 'gnd', 'dep'])
            if fr:
                if not rb:
                    u.w(r.choice(['contactez', 'contactez', 'appelez', 'rappelez']))
                    u.extend(self.facility(sc, key, 'fr'))
                    u.w(r.choice(['sur', ''])).extend(self.freq('fr', swiss)).brk()
                    u.w(r.choice(['au revoir', 'bonne journée', 'bonne soirée', 'bon vol', '']))
                else:
                    u.extend(self.freq('fr', swiss)).w(r.choice(['au revoir', 'merci au revoir', 'bonne journée', '']))
            else:
                if not rb:
                    u.w('contact').extend(self.facility(sc, key, 'en')).extend(self.freq('en', swiss)).brk()
                    u.w(r.choice(['good bye', 'bye bye', 'bye', 'good day', '']))
                else:
                    u.extend(self.freq('en', swiss)).w(r.choice(['bye', 'good bye', 'bye bye', 'thank you', '']))
        elif kind == 'land':
            if fr:
                if not rb:
                    if r.random() < 0.5:
                        u.extend(self.wind('fr', swiss)).brk()
                    u.extend(self.rwy(sc, 'fr')).w(r.choice(['autorisé atterrissage', "autorisé à l'atterrissage"]))
                else:
                    u.w(r.choice(['autorisé atterrissage', "autorisé à l'atterrissage"])).extend(self.rwy(sc, 'fr'))
            else:
                if not rb:
                    if r.random() < 0.5:
                        u.extend(self.wind('en', swiss)).brk()
                    u.extend(self.rwy(sc, 'en')).w('cleared to land')
                else:
                    u.w('cleared to land').extend(self.rwy(sc, 'en'))
        elif kind == 'takeoff':
            if fr:
                if r.random() < 0.5 and not rb:
                    u.extend(self.wind('fr', swiss)).brk()
                u.extend(self.rwy(sc, 'fr')).w(r.choice(['autorisé décollage', 'autorisé au décollage']))
            else:
                if r.random() < 0.5 and not rb:
                    u.extend(self.wind('en', swiss)).brk()
                u.extend(self.rwy(sc, 'en')).w(r.choice(['cleared for take off', 'cleared for takeoff']))
        elif kind == 'lineup':
            if fr:
                u.w(r.choice(['alignez vous et attendez', 'alignement et attente'])).extend(self.rwy(sc, 'fr'))
            else:
                ph = r.choice(['line up and wait', 'line up runway', 'line up and wait runway'])
                rw = self.rwy(sc, 'en')
                u.w(ph).extend(rw[1:] if ph.endswith('runway') else rw)
        elif kind == 'taxi':
            hp = r.choice('abcdefghjklmnpqrstuvwxyz') + r.choice(['', '1', '2', '3', '4', '5', '6', '7'])
            via = r.choice('abcdefghjklmnpqrstuvwxyz')
            if fr:
                u.w(r.choice(['roulez', "roulez au point d'arrêt", "roulez point d'arrêt"]))
                u.extend(self.letters(hp[0], 'fr') + (self.digits(hp[1:], 'fr', allow_group=False) if len(hp) > 1 else []))
                u.extend(self.rwy(sc, 'fr'))
                if r.random() < 0.6:
                    u.w('via').extend(self.letters(via, 'fr'))
            else:
                u.w(r.choice(['taxi to holding point', 'taxi holding point', 'taxi to']))
                u.extend(self.letters(hp[0], 'en') + (self.digits(hp[1:], 'en', allow_group=False) if len(hp) > 1 else []))
                u.extend(self.rwy(sc, 'en'))
                if r.random() < 0.6:
                    u.w('via').extend(self.letters(via, 'en'))
                    if r.random() < 0.4:
                        u.extend(self.letters(r.choice('abcdefghjklmnpqrstuvwxyz'), 'en'))
        elif kind == 'squawk':
            u.extend(self.squawk(lang))
            if not rb and r.random() < 0.15:
                u.w('ident' if not fr else 'ident')
        elif kind == 'qnh':
            u.extend(self.qnh(lang, swiss))
        elif kind == 'speed':
            if fr:
                u.w(r.choice(['réduisez vitesse', 'vitesse', 'maintenez', 'réduisez']) if not rb else r.choice(['vitesse', 'réduisons']))
                u.extend(self.speed('fr', swiss))
                if not rb and r.random() < 0.3:
                    u.w(r.choice(["jusqu'à quatre nautiques", "jusqu'à l'établissement", 'ou plus']))
            else:
                u.w(r.choice(['reduce speed', 'speed', 'maintain', 'reduce to']) if not rb else r.choice(['speed', 'reducing']))
                u.extend(self.speed('en', swiss))
                if not rb and r.random() < 0.3:
                    u.w(r.choice(['until four miles final', 'or greater', 'until established', 'or less']))
        elif kind == 'approach':
            if fr:
                u.w(r.choice(['autorisé approche ils', 'autorisé approche rnp', 'rappelez établi', 'autorisé approche'])).extend(self.rwy(sc, 'fr'))
                u.toks = [(w, l, t.replace('ils', 'i l s').replace('rnp', 'r n p')) for (w, l, t) in u.toks]
            else:
                u.w(r.choice(['cleared ils approach', 'cleared for ils approach', 'cleared rnp approach', 'report established'])).extend(self.rwy(sc, 'en'))
                u.toks = [(w, l, t.replace('ils', 'I L S').replace('rnp', 'R N P')) for (w, l, t) in u.toks]
        elif kind == 'initial':
            if fr:
                u.w('identifié').brk().extend(self.qnh('fr', swiss))
            else:
                u.w('identified').brk().extend(self.qnh('en', swiss))
        elif kind == 'clearance':
            dest = r.choice(sc['dest'])
            w = self.wpt(sc)
            if fr:
                u.w('autorisé').w(dest).w('départ').w(w).extend(self.digits(str(r.randint(1, 9)), 'fr', allow_group=False)).extend(self.letters(r.choice('abcdegmnrswxyz'), 'fr')).brk()
                u.w('montée initiale').extend(self.altitude('fr', swiss)[0]).brk().extend(self.squawk('fr'))
            else:
                u.w(r.choice(['cleared to', 'cleared'])).w(dest).w('via' if r.random() < 0.5 else '').w(w).extend(self.digits(str(r.randint(1, 9)), 'en', allow_group=False)).extend(self.letters(r.choice('abcdegmnrswxyz'), 'en')).w('departure').brk()
                u.w('initial climb').extend(self.altitude('en', swiss)[0]).brk().w('and' if r.random() < 0.4 else '').extend(self.squawk('en'))
        elif kind == 'traffic':
            if fr:
                u.w('trafic').w(r.choice(['à onze heures', 'à une heure', 'à deux heures', 'à dix heures', 'à midi'])).w(r.choice(['cinq nautiques', 'trois nautiques', 'dix nautiques']))
                u.w(r.choice(['même niveau', 'mille pieds au dessus', 'mille pieds en dessous', 'en sens opposé']))
            else:
                u.w('traffic').w(r.choice(["eleven o'clock", "one o'clock", "two o'clock", "ten o'clock", "twelve o'clock"])).w(r.choice(['five miles', 'three miles', 'ten miles']))
                u.w(r.choice(['same level', 'one thousand feet above', 'one thousand feet below', 'opposite direction', 'crossing left to right']))
        elif kind == 'short':
            u.w('roger' if not fr else 'reçu')


def sample(gen):
    u, meta = gen.build()
    text = ' '.join(u.transcript().split())
    return text, u.segments(), meta


if __name__ == '__main__':
    g = Gen(1)
    for _ in range(40):
        t, s, m = sample(g)
        print(m['lang'], m['role'], m['kind'], '|', t)
        print('      ', s)


def tts_from_transcript(text, lang='en'):
    """real ATCO2/UWB transcript -> TTS text (pronunciation of NATO words, acronyms...)"""
    m = NATO_TTS.get(lang, {})
    extra = {'en': {'heli': 'helly', 'ok': 'okay', 'qnh': 'Q N H', 'ils': 'I L S', 'rnp': 'R N P', 'csa': 'C S A', 'klm': 'K L M',
                    'ups': 'U P S', 'vor': 'V O R', 'dme': 'D M E', 'atis': 'atis', 'ifr': 'I F R', 'vfr': 'V F R', 'tma': 'T M A',
                    'ctr': 'C T R', 'rnav': 'R nav', 'fl': 'flight level', 's': 's'}}.get(lang, {})
    out = []
    for w in text.split():
        out.append(extra.get(w, m.get(w, w)))
    return ' '.join(out)
