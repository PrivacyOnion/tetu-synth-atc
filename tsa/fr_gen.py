"""French ATC phraseology generator (v5), written from the French ATC training manual
("Manuel de phraséologie à l'usage de la circulation aérienne générale") and the French number rule
(SERA.14035 derogation: numbers are said as in everyday French or as a sequence of numbers:
45 = quarante-cinq, 210 = deux cent dix / deux dix, 1012 = mille douze, 1217 = douze / dix-sept,
5643 = cinquante-six / quarante-trois). Digit-by-digit is the English habit and stays a minority here.

sample(seed) -> dict(text=<transcript: lowercase words, no punctuation>, tts=<written French for the TTS,
with punctuation and pronunciation respellings>, lang='fr', role, kind, scenario, callsign, ...)
"""
import random, re
try:
    from . import atc_text as T
except ImportError:
    import atc_text as T

# ----------------------------------------------------------------------------------------------- numbers
UNITS = ['zéro', 'un', 'deux', 'trois', 'quatre', 'cinq', 'six', 'sept', 'huit', 'neuf', 'dix', 'onze', 'douze',
         'treize', 'quatorze', 'quinze', 'seize']


def num(n, swiss=False, huitante=False):
    """everyday French, words separated by spaces (transcript form)"""
    tens = {20: 'vingt', 30: 'trente', 40: 'quarante', 50: 'cinquante', 60: 'soixante'}
    if swiss:
        tens.update({70: 'septante', 90: 'nonante'})
        if huitante:
            tens[80] = 'huitante'

    def b100(n):
        if n < 17:
            return UNITS[n]
        if n < 20:
            return 'dix ' + UNITS[n - 10]
        t, u = n // 10 * 10, n % 10
        if t in tens:
            return tens[t] if u == 0 else tens[t] + (' et un' if u == 1 and t != 80 else ' ' + UNITS[u])
        if t in (70,):
            return 'soixante et onze' if n == 71 else 'soixante ' + b100(n - 60)
        if t == 80:
            return 'quatre vingts' if n == 80 else 'quatre vingt ' + UNITS[u]
        return 'quatre vingt ' + b100(n - 80)            # 90-99

    def b1000(n):
        if n < 100:
            return b100(n)
        h, r = divmod(n, 100)
        s = 'cent' if h == 1 else UNITS[h] + (' cents' if r == 0 else ' cent')
        return s if r == 0 else s + ' ' + b100(r)

    if n < 1000:
        return b1000(n)
    th, r = divmod(n, 1000)
    s = 'mille' if th == 1 else b1000(th) + ' mille'
    return s if r == 0 else s + ' ' + b1000(r)


def digits(s):
    return ' '.join(UNITS[int(c)] for c in s)


class Num:
    """how one speaker says numbers today (consistent inside a message)"""

    def __init__(self, r, swiss, huitante):
        self.r, self.sw, self.hu = r, swiss, huitante

    def n(self, v):
        return num(v, self.sw, self.hu)

    def pair(self, s):          # '3245' -> trente deux quarante cinq ; '1205' -> douze zéro cinq
        a, b = s[:2], s[2:]
        left = self.n(int(a)) if a[0] != '0' else 'zéro ' + self.n(int(a[1]))
        right = self.n(int(b)) if b[0] != '0' else 'zéro ' + self.n(int(b[1]))
        return left + ' ' + right

    def seq3(self, s):          # '427' -> quatre vingt sept ; '210' -> deux dix ; '305' -> trois zéro cinq
        if s[1] == '0':
            return self.n(int(s[0])) + ' zéro ' + self.n(int(s[2]))
        return self.n(int(s[0])) + ' ' + self.n(int(s[1:]))

    def callsign_number(self, s):
        r = self.r
        if len(s) <= 2:
            return self.n(int(s)) if r.random() < 0.9 else digits(s)
        if len(s) == 3:
            return r.choices([self.n(int(s)), self.seq3(s), digits(s)], weights=[45, 25, 30])[0]
        return r.choices([self.pair(s), digits(s)], weights=[60, 40])[0]

    def level(self, v):         # 120 -> niveau cent vingt
        return 'niveau ' + (self.n(v) if self.r.random() < 0.9 else digits(f'{v:03d}'))

    def heading(self, v):
        s = f'{v:03d}'
        r = self.r
        if v < 100:
            opts = ['zéro ' + self.n(v), digits(s)]
            return 'cap ' + r.choice(opts)
        return 'cap ' + r.choices([self.n(v), self.seq3(s), digits(s)], weights=[45, 25, 30])[0]

    def speed(self, v):
        s = str(v)
        return (self.n(v) if (len(s) < 3 or self.r.random() < 0.85) else self.seq3(s)) + ' nœuds'

    def altitude(self, v):
        return self.n(v) + ' pieds'

    def qnh(self, v):
        return 'qnh ' + (self.n(v) if self.r.random() < 0.75 else digits(str(v)))

    def squawk(self, code):
        if code in ('7000', '1000', '2000', '7700') and self.r.random() < 0.7:
            return self.n(int(code))
        return self.pair(code) if self.r.random() < 0.55 else digits(code)

    def freq(self, mhz, khz):
        """khz: '7', '35', '225', '05', '050' ..."""
        r = self.r
        sep = r.choices(['virgule', 'décimale', ''], weights=[60, 15, 25])[0]
        left = self.n(mhz)
        if len(khz) == 1:
            right = UNITS[int(khz)]
        elif len(khz) == 2:
            right = (self.n(int(khz)) if khz[0] != '0' else 'zéro ' + self.n(int(khz[1]))) if r.random() < 0.6 else digits(khz)
        else:
            right = (self.n(int(khz)) if khz[0] != '0' else 'zéro ' + self.n(int(khz[1:]))) if r.random() < 0.4 else digits(khz)
        return ' '.join(x for x in (left, sep, right) if x)

    def runway(self, rw):       # rw like '26L', '05', '33R'
        d, side = rw[:2], {'L': ' gauche', 'R': ' droite', 'C': ' centre'}.get(rw[2:], '')
        if d[0] == '0':
            return 'piste zéro ' + self.n(int(d[1])) + side
        return 'piste ' + (self.n(int(d)) if self.r.random() < 0.6 else digits(d)) + side

    def wind(self):
        r = self.r
        if r.random() < 0.08:
            return 'vent calme'
        d = r.randrange(10, 361, 10)
        k = r.randint(2, 26)
        s = f'{d:03d}'
        if d < 100:
            ds = 'zéro ' + self.n(d) if r.random() < 0.6 else digits(s)
        else:
            ds = r.choices([self.n(d), self.seq3(s), digits(s)], weights=[60, 20, 20])[0]
        out = f"vent {ds} degrés {self.n(k)} nœuds" if r.random() < 0.75 else f"vent {ds} {self.n(k)} nœuds"
        if k > 12 and r.random() < 0.3:
            out += ' rafales ' + self.n(k + r.randint(8, 15)) + ' nœuds'
        return out


# ----------------------------------------------------------------------------------------------- pronunciation for the TTS
TTS_RESPELL = {  # written forms a French TTS reads the way French controllers say them
    'swiss': 'Souisse', 'top swiss': 'Top Souisse', 'edelweiss': 'Édelvaïsse', 'helvetic': 'Helvétic', 'easy': 'Izi',
    'speed bird': 'Spidbeurd', 'ryan air': 'Raïane Air', 'wizz air': 'Ouize Air', 'euro wings': 'Euro Ouingse',
    'lufthansa': 'Loufthansa', 'twin jet': 'Touine Jet', 'french bee': 'Frentch Bi', 'alpine': 'Alpaïne',
    'vueling': 'Vouéling', 'volotea': 'Volotéa', 'iberia': 'Ibéria', 'turkish': 'Teurkiche', 'qatari': 'Katari',
    'emirates': 'Émirètse', 'etihad': 'Étihad', 'united': 'Iounaïtède', 'shamrock': 'Chamrok', 'aegean': 'Égéane',
    'beeline': 'Biline', 'nor shuttle': 'Nor Cheuteul', 'fedex': 'Fèdèxe', 'netjets': 'Nètjètse', 'austrian': 'Ostrian',
    'scandinavian': 'Scandinavian', 'world express': 'Oueurld Express', 'channex': 'Tchanex', 'smart lynx': 'Smart Linx',
    'klm': 'K L M', 'csa': 'C S A', 'sky travel': 'Skaï Travel', 'air hop': 'Air Hop', 'france soleil': 'France Soleil',
    'air france': 'Air France', 'reunion': 'Réunion', 'french west': 'Frentch Ouest', 'corsica': 'Corsica',
    'corsair': 'Corsair', 'air algerie': 'Air Algérie', 'royal air maroc': 'Royal Air Maroc',
    'city hopper': 'Siti Opeur', 'virgin': 'Veurdjine', 'american': 'Américanne', 'singapore': 'Singapour',
    'icelandair': 'Aïcelande Air', 'discover': 'Discoveur', 'sun express': 'Seune Express',
    'swift': 'Souift', 'time air': 'Taïme Air', 'itarrow': 'Itaro', 'pegasus': 'Pégazusse',
    'croatia': 'Croachia', 'logan': 'Logane', 'finnair': 'Finère', 'transat': 'Tranzate',
    'air baltic': 'Air Baltique', 'transavia': 'Tranzavia', 'condor': 'Kondor', 'luxair': 'Luxère',
    'dolomiti': 'Dolomiti', 'tarom': 'Tarome', 'bel avia': 'Bèl Avia', 'euro trans': 'Eurotrance',
    'chalair': 'Chalère', 'tunair': 'Tounère', 'air serbia': 'Air Serbie', 'lot': 'Lotte',
    # alphabet as French crews say it
    'alfa': 'Alpha', 'charlie': 'Charli', 'echo': 'Écho', 'hotel': 'Hôtel', 'juliett': 'Juliette', 'mike': 'Maïk',
    'november': 'Novembeur', 'quebec': 'Québec', 'romeo': 'Roméo', 'uniform': 'Uniforme', 'whiskey': 'Ouiski',
    'xray': 'Ixe-ré', 'yankee': 'Yanki', 'zulu': 'Zoulou', 'foxtrot': 'Foxtrotte',
    # acronyms and loan words
    'qnh': 'Q N H', 'ils': 'I L S', 'rnp': 'R N P', 'atr': 'A T R', 'vor': 'VOR', 'squawk': 'Skouok', 'ok': 'okay',
    'localizer': 'localaïzeur', 'standby': 'stèndbaï', 'piper': 'païpeur',
    'pushback': 'pouchebak', 'roger': 'rodjeur', 'cleared': 'klird', 'slot': 'slote', 'mach': 'mak',
}
DEST_FR = {
    'algiers': 'alger', 'athens': 'athènes', 'barcelona': 'barcelone', 'basel': 'bâle', 'bern': 'berne',
    'catania': 'catane', 'copenhagen': 'copenhague', 'dubai': 'dubaï', 'frankfurt': 'francfort', 'geneva': 'genève',
    'hamburg': 'hambourg', 'krakow': 'cracovie', 'liege': 'liège', 'lisbon': 'lisbonne', 'london': 'londres',
    'moscow': 'moscou', 'pointe a pitre': 'pointe à pitre', 'singapore': 'singapour', 'thessaloniki': 'thessalonique',
    'vienna': 'vienne', 'warsaw': 'varsovie',
}
NATO = T.NATO
CAPITALISE = set()


def letters(chars, r, fox=None):
    """fox: how this speaker says F (one habit per callsign: 'fox' or 'foxtrot')"""
    fox = fox or ('fox' if r.random() < 0.5 else 'foxtrot')
    return ' '.join(fox if ch == 'f' else NATO[ch] for ch in chars)


# ----------------------------------------------------------------------------------------------- world
FR_AIRLINES = [(a, h, w) for a, h, w in T.AIRLINES]
SC = [s for s in T.SCENARIOS if s['fr'] > 0]
TYPES = ['airbus', 'boeing sept cent trente sept', 'atr', 'embraer', 'cessna', 'pilatus', 'dash huit', 'piper',
         'bombardier', 'airbus a trois cent vingt', 'robin', 'hélicoptère']


def rwy_code(sc, r):
    words = r.choice(sc['rwy']).split()
    m = {'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5', 'six': '6', 'seven': '7',
         'eight': '8', 'nine': '9'}
    d = ''.join(m[w] for w in words if w in m)
    side = {'left': 'L', 'right': 'R', 'center': 'C'}.get(words[-1], '')
    return d + side


FREQ_K = [
    '0', '5', '7', '2', '35', '25', '45', '05', '75', '225', '275', '805', '125', '050', '375', '1', '3', '4', '6', '8', '9',
    # Mandatory European 8.33 kHz channel endings
    '005', '010', '015', '030', '035', '040', '055', '060', '080', '105', '115', '130', '155', '180', '205', '230',
    '255', '280', '305', '330', '405', '530', '605', '780', '880', '905',
]


def unit_freq(key, r):
    """(MHz, kHz digits) in the band each unit really uses"""
    k = r.choice(FREQ_K)
    if key == 'gnd':
        return (121, r.choice(['6', '65', '7', '75', '8', '85', '9', '95', '725', '805', '825'])) if r.random() < 0.8 else (122, r.choice(['1', '8', '15']))
    if key == 'del':
        return r.choices([121, 119, 126], weights=[60, 20, 20])[0], k
    if key == 'twr':
        return r.choices([118, 119, 120], weights=[45, 35, 20])[0], k
    if key == 'ctl':
        return r.randint(124, 136), k
    return r.randint(119, 135), k               # approach / departure


class Msg:
    """a message as a list of chunks; each chunk is a phrase (transcript words); chunks become commas in the TTS"""

    def __init__(self):
        self.chunks = []

    def add(self, *phrases):
        for p in phrases:
            p = ' '.join(str(p).split())
            if p:
                self.chunks.append(p)
        return self

    def transcript(self):
        t = ' '.join(self.chunks).lower().replace('-', ' ').replace("’", "'")
        return ' '.join(t.split())

    def tts(self, r=None, p_comma=1.0, max_commas=2):
        """p_comma: chance that a phrase join is written with a comma (the TTS pauses there)"""
        out = []
        for c in self.chunks:
            s = c
            for k in sorted(TTS_RESPELL, key=len, reverse=True):
                s = re.sub(rf'(?<![\w\'])({re.escape(k)})(?![\w])', TTS_RESPELL[k], s)
            out.append(s)
        txt = out[0] if out else ''
        commas = 0
        for s in out[1:]:
            use_comma = (r is None or r.random() < p_comma) and (max_commas is None or commas < max_commas)
            if use_comma:
                txt += ', ' + s
                commas += 1
            else:
                txt += ' ' + s
        txt = txt[0].upper() + txt[1:] if txt else txt
        return txt + '.'


# ----------------------------------------------------------------------------------------------- generator
class FrGen:
    def __init__(self, seed):
        self.r = random.Random(f'fr-{seed}')

    def callsign(self, sc, N):
        r = self.r
        if r.random() < 0.2:      # general aviation
            pref = r.choice(['f'] * 5 + (['h b'] * 3 if sc['country'] == 'ch' else ['h b']))
            p = pref.replace(' ', '')
            body = ''.join(r.choice('abcdefghijklmnopqrstuvwxyz') for _ in range(5 - len(p)))
            if p == 'f':
                body = r.choice('gh') + body[1:]
            full = p + body
            short = full[0] + full[-2:]
            fox = 'fox' if r.random() < 0.7 else 'foxtrot'      # French crews mostly say "Fox" for F-xxxx
            first = letters(full, r, fox)
            later = letters(short, r, fox) if r.random() < 0.5 else first
            if r.random() < 0.07 and sc['country'] in ('ch', 'fr'):
                tail = letters(full[-2:], r, fox)
                return dict(kind='heli', first='héli ' + tail, later='héli ' + tail, home='fr')
            return dict(kind='ga', first=first, later=later, home='fr' if p == 'f' else 'ch')
        while True:
            tel, home, _ = r.choices(FR_AIRLINES, weights=[a[2] for a in FR_AIRLINES])[0]
            if home in ('fr', 'ch') or r.random() < 0.35:
                break
        n = str(r.choice([r.randint(1, 99), r.randint(100, 999), r.randint(1000, 9999), r.randint(100, 999)]))
        suffix = ''
        if r.random() < 0.4:
            suffix = ''.join(r.choice('abcdefghjklmnpqrstuvwxyz') for _ in range(r.choice([1, 1, 2])))
            n = n[:3]
        spoken = tel + ' ' + N.callsign_number(n) + ((' ' + letters(suffix, r, 'foxtrot')) if suffix else '')
        return dict(kind='airline', first=spoken, later=spoken, home=home, tel=tel)

    def sample(self):
        r = self.r
        sc = r.choices(SC, weights=[s['w'] * s['fr'] for s in SC])[0]
        swiss = sc['country'] == 'ch' and r.random() < 0.75
        N = Num(r, swiss, huitante=(sc['name'] == 'LSGS' and r.random() < 0.5))
        cs = self.callsign(sc, N)
        role = 'atco' if r.random() < 0.5 else 'pilot'
        kind = r.choices(
            ['climb', 'descend', 'heading', 'direct', 'speed', 'contact', 'squawk', 'taxi', 'lineup', 'takeoff', 'land',
             'approach', 'traffic', 'goaround', 'vacate', 'initial', 'startup', 'hold', 'special', 'misc'],
            weights=[9, 10, 7, 6, 5, 9, 4, 6, 4, 6, 7, 5, 3, 1.5, 2, 6, 2, 1.5, 2.5, 5.5])[0]
        m = Msg()
        fac = lambda key: (sc['fac'].get(key) or sc['fac']['twr'])[1]
        c = cs['later']
        greet_bye = r.choice(['au revoir', 'bonne journée', 'bonne soirée', 'bon vol', 'à plus', 'merci au revoir'] if role == 'atco'
                             else ['au revoir', 'bonne journée', 'bonne soirée', 'à plus', 'merci au revoir', 'merci'])   # crews don't say "bon vol"
        ga = cs['kind'] in ('ga', 'heli')
        fl = r.choice([45, 55, 65, 75, 85, 95, 105, 115, 60, 70, 80, 90, 100]) if ga else r.randrange(70, 400, 10)
        fl_dn = fl if ga else r.randrange(60, 300, 10)      # descents end lower than cruise levels
        rw = rwy_code(sc, r)
        wpt = T.sample_wpt(sc, r, p_synth=0.18)
        A = lambda: N.altitude(r.choice([2000, 2500, 3000, 3500, 4000, 5000, 6000, 7000, 8000]))
        q = r.randint(990, 1032)

        if kind == 'climb':
            if role == 'atco':
                hes = 'euh ' if r.random() < 0.04 else ''
                m.add(c, hes + r.choice(['montez', 'montez', 'poursuivez la montée']) + ' ' + N.level(fl))
                if r.random() < 0.30:
                    m.add(r.choice([f'soyez stable avant {T.sample_wpt(sc, r, p_synth=0.18)}', 'expédiez la montée',
                                    'vitesse libre', 'taux deux mille pieds minute minimum']))
            else:
                m.add(r.choice(['je monte', 'on monte', 'montons', 'je monte et maintiens']) + ' ' + N.level(fl), c)
        elif kind == 'descend':
            alt = r.random() < (0.55 if ga else 0.3)
            tgt = (A() + ' ' + N.qnh(q)) if alt else N.level(fl_dn)
            if role == 'atco':
                m.add(c, r.choice(['descendez', 'descendez', 'poursuivez la descente', 'descente']) + ' ' + tgt)
                if r.random() < 0.25:
                    v_max = r.choice([100, 110, 120]) if ga else r.choice([250, 270, 280])
                    m.add(r.choice([f'vitesse {N.speed(v_max)} maximum', 'taux libre', 'vitesse libre']))
            else:
                m.add(r.choice(['je descends', 'on descend', 'descendons']) + ' ' + tgt, c)
        elif kind == 'heading':
            side = r.choice(['gauche', 'droite'])
            h = r.randrange(10, 361, 5)
            if role == 'atco':
                m.add(c, f'tournez à {side} {N.heading(h)}')
                if r.random() < 0.35:
                    m.add(r.choice(['cause trafic', 'pour séquencement', f'guidage ils {N.runway(rw)}', 'guidage radar', 'pour l\'espacement', f'guidage radar vers {wpt}']))
            else:
                m.add(r.choice([f'je tourne à {side}', f'à {side}', f'{side}']) + ' ' + N.heading(h), c)
        elif kind == 'direct':
            if role == 'atco':
                m.add(c, r.choice(['procédez direct', 'autorisé direct', 'direct']) + ' ' + wpt)
                if r.random() < 0.3:
                    m.add(f'rejoignez la star et descendez {A()}')
            else:
                if r.random() < 0.5:
                    m.add(c, r.choice([f'on peut avoir la directe {wpt}', f'demandons direct {wpt}', f'est ce qu\'on peut avoir direct {wpt}']))
                else:
                    m.add(r.choice(['direct', 'je procède direct', 'directe']) + ' ' + wpt, c)
        elif kind == 'speed':
            if (not ga) and r.random() < 0.14:
                md = r.choice(['sept quatre', 'sept six', 'sept huit', 'huit zéro', 'huit deux'])
                if role == 'atco':
                    m.add(c, f'maintenez mach zéro point {md}')
                else:
                    m.add(f'mach zéro point {md}', c)
            else:
                v = r.choice(range(80, 150, 10)) if ga else r.choice(range(160, 300, 10))
                if role == 'atco':
                    m.add(c, r.choice([f'réduisez vitesse {N.speed(v)}', f'maintenez {N.speed(v)}', f'vitesse {N.speed(v)}']))
                    if r.random() < 0.4:
                        m.add(r.choice(['pour séquencement', f"jusqu'à {N.n(r.choice([4, 5, 6, 8, 10]))} nautiques",
                                        "jusqu'à l'établissement", 'ou plus', 'ou moins']))
                else:
                    m.add(r.choice([f'je réduis {N.speed(v)}', f'{N.speed(v)}', f'on maintient {N.speed(v)}']), c)
        elif kind == 'contact':
            key = r.choices(['twr', 'app', 'ctl', 'gnd', 'dep'], weights=[25, 25, 25, 12, 13])[0]
            if key not in sc['fac']:
                key = 'app' if key == 'dep' and 'app' in sc['fac'] else 'twr'
            mhz, k = unit_freq(key, r)
            f = N.freq(mhz, k)
            if role == 'atco':
                m.add(c, f'contactez {fac(key)} {f}', greet_bye)
            else:
                m.add(r.choice([f, f'{fac(key)} {f}', f'{f} pour {fac(key)}']), greet_bye, c)
        elif kind == 'squawk':
            code = r.choice(['7000', '2000'] + [''.join(str(r.randint(0, 7)) for _ in range(4)) for _ in range(5)])
            word = r.choice(['transpondeur', 'affichez', 'squawk', 'transpondeur'])
            if role == 'atco':
                m.add(c, f'{word} {N.squawk(code)}')
                if r.random() < 0.2:
                    m.add('ident')
            else:
                m.add(r.choice([f'{N.squawk(code)}', f'transpondeur {N.squawk(code)}', f'on affiche {N.squawk(code)}']), c)
        elif kind == 'taxi':
            hp = r.choice('abcdeghjklmnpqrsuvwxyz') + r.choice(['', '1', '2', '3', '4', '5', '6', '7', '8'])
            hp_s = NATO[hp[0]] + ((' ' + N.n(int(hp[1:]))) if len(hp) > 1 else '')
            via = NATO[r.choice('abcdeghjklmnpqrsuvwxyz')]
            if role == 'atco':
                m.add(c, f'roulez point d\'attente {hp_s} {N.runway(rw)}' + (f' via {via}' if r.random() < 0.6 else ''))
                if r.random() < 0.2:
                    m.add('rappelez prêt')
            else:
                m.add(r.choice(['je roule', 'on roule', 'roulons']) + f' point d\'attente {hp_s} {N.runway(rw)}', c)
        elif kind == 'lineup':
            if role == 'atco':
                m.add(c, r.choice([f'alignez vous {N.runway(rw)} et attendez', f'alignez vous et attendez {N.runway(rw)}']))
                if r.random() < 0.2:
                    m.add(r.choice(['départ immédiat', 'un trafic en courte finale']))
            else:
                m.add(r.choice([f"je m'aligne et j'attends {N.runway(rw)}", f"on s'aligne {N.runway(rw)}", f"alignement et attente {N.runway(rw)}"]), c)
        elif kind == 'takeoff':
            if role == 'atco':
                m.add(c, N.runway(rw), r.choice(['autorisé décollage', 'autorisé décollage', 'autorisé décollage immédiat']), N.wind())
            else:
                m.add(r.choice([f'{N.runway(rw)} autorisé décollage', f'je décolle {N.runway(rw)}', f'{N.runway(rw)} on décolle']), c)
        elif kind == 'land':
            if role == 'atco':
                m.add(c, N.runway(rw), 'autorisé atterrissage', N.wind())
            else:
                m.add(r.choices([f'{N.runway(rw)} autorisé atterrissage', f"j'atterris {N.runway(rw)}", f'autorisé atterrissage {N.runway(rw)}'],
                                weights=[45, 15, 40])[0], c)
        elif kind == 'approach':
            app = r.choice(['ils', 'ils', 'rnp', 'vor', 'à vue'])
            if role == 'atco':
                if r.random() < 0.5:
                    m.add(c, f'autorisé approche {app} {N.runway(rw)}')
                    if r.random() < 0.4:
                        m.add('rappelez établi')
                else:
                    m.add(c, r.choice([f'interceptez le localizer {N.runway(rw)}', f'rappelez établi {app} {N.runway(rw)}'])
                          if app in ('ils', 'rnp') else r.choice([f'rappelez en finale {N.runway(rw)}', f'autorisé approche {app} {N.runway(rw)}']))
            else:
                m.add(c, r.choice([f'établi {app} {N.runway(rw)}' if app != 'à vue' else f'en finale {N.runway(rw)}',
                                   f'autorisé approche {app} {N.runway(rw)}', f'on est établi {N.runway(rw)}']))
        elif kind == 'traffic':
            h = r.choice([1, 2, 3, 9, 10, 11, 12])
            if role == 'atco':
                clock = 'midi' if h == 12 else ('une heure' if h == 1 else f'{N.n(h)} heures')
                m.add(c, f'trafic {clock}',
                      f"{N.n(r.choice([2, 3, 4, 5, 6, 8, 10]))} nautiques",
                      r.choice(['gauche vers droite', 'droite vers gauche', 'en sens opposé', 'même direction', 'en rapprochement']),
                      r.choice(TYPES), r.choice(['mille pieds plus haut', 'mille pieds plus bas', 'même niveau', 'altitude inconnue', 'cinq cents pieds plus bas']))
            else:
                m.add(r.choice(['je surveille', 'trafic en vue', 'pas en vue on surveille', 'on cherche']), c)
        elif kind == 'goaround':
            if role == 'atco':
                m.add(c, 'remettez les gaz', r.choice(['je répète remettez les gaz', '']), r.choice([f'montez {A()}', f'rappelez vent arrière main {r.choice(["droite", "gauche"])} {N.runway(rw)}', '']))
            else:
                m.add(r.choice(['je remets les gaz', 'on remet les gaz', 'remise de gaz']), c)
        elif kind == 'vacate':
            if role == 'atco':
                m.add(c, f"dégagez {r.choice(['première', 'deuxième', 'en bout de piste'])} {r.choice(['à droite', 'à gauche', ''])}",
                      r.choice([f"contactez le sol {N.freq(*unit_freq('gnd', r))}", 'restez sur cette fréquence', '']))
            else:
                m.add(c, r.choice(['piste dégagée', 'on a dégagé', 'piste dégagée on roule vers le parking']))
        elif kind == 'initial':
            if role == 'pilot':
                key = r.choice(['app', 'ctl', 'twr', 'dep'])
                if key not in sc['fac']:
                    key = 'app' if key == 'dep' else 'twr'
                if key == 'twr':                   # what a crew tells a tower on first call
                    where = r.choice([f'établi ils {N.runway(rw)}', f'en finale {N.runway(rw)}', f'au point d\'attente {N.runway(rw)}',
                                      f'prêt au départ {N.runway(rw)}', f'{N.n(r.choice([4, 5, 6, 8, 10]))} nautiques en finale {N.runway(rw)}'])
                elif key == 'dep':
                    where = r.choice([f'en montée {N.level(fl)}', f'passant {A()} en montée {N.level(fl)}', f'passant {A()}'])
                elif key == 'app':
                    where = r.choice([f'en descente {N.level(fl_dn)}', f'en descente vers {N.level(fl_dn)}', f'stable {N.level(fl_dn)}',
                                      f'passant {A()}', N.level(fl_dn)])
                else:
                    where = r.choice([N.level(fl), f'stable {N.level(fl)}', f'en montée {N.level(fl)}', f'en descente {N.level(fl_dn)}'])
                m.add(fac(key), cs['first'], r.choice(['bonjour', 'bonjour', 'bonsoir', 'rebonjour']), where)
                if r.random() < 0.3:
                    m.add(f'information {NATO[r.choice("abcdefghijklmnopqrstuvwxyz")]}')
            else:
                key = r.choice(['app', 'ctl', 'twr'])
                if key == 'twr':                  # a tower does not identify or give levels
                    m.add(cs['first'], fac('twr'), r.choice(['bonjour', 'bonjour', 'bonsoir']))
                    m.add(r.choice([N.qnh(q), f'rappelez en finale {N.runway(rw)}', f'numéro deux {N.runway(rw)}',
                                    f'poursuivez {N.runway(rw)}', '']))
                else:
                    m.add(cs['first'], fac(key), r.choice(['bonjour', 'bonjour', 'bonsoir']), r.choice(['identifié', 'contact radar', '']))
                    fl_u = fl if (key == 'ctl' or ga) else r.randrange(70, 200, 10)       # approach works the lower levels
                    m.add(r.choice([N.qnh(q), f'descendez {N.level(fl_dn if key == "ctl" else min(fl_dn, 150))}', f'montez {N.level(fl_u)}',
                                    f'procédez direct {wpt}', '']))
        elif kind == 'startup':
            if role == 'pilot':
                dest_raw = r.choice(sc['dest'])
                dest_fr = DEST_FR.get(dest_raw, dest_raw)
                m.add(fac('del') if 'del' in sc['fac'] else fac('gnd'), cs['first'], 'bonjour',
                      f"au parking {NATO[r.choice('abcdefgk')]} {N.n(r.randint(1, 40))}",
                      f"demande mise en route pour {dest_fr}",
                      f"information {NATO[r.choice('abcdefghijklmnopqrstuvwxyz')]}")
            else:
                m.add(c, 'mise en route approuvée', N.qnh(q) if r.random() < 0.5 else '',
                      r.choice(['rappelez prêt à rouler', f'départ {wpt} {N.n(r.randint(1, 9))} {NATO[r.choice("abdegmnrswxyz")]}', '']))
        elif kind == 'hold':
            if role == 'atco':
                m.add(c, f'attendez à {wpt}', r.choice([f'prévoyez {N.n(r.choice([5, 10, 15, 20]))} minutes d\'attente', 'circuit d\'attente publié', '']))
            else:
                m.add(f'on attend à {wpt}', c)
        elif kind == 'special':  # realistic edge cases: self-corrections, blocked calls, priority/urgency
            if role == 'atco':
                fl_opts = [v for v in ([60, 80, 100, 120] if ga else range(90, 360, 10)) if v != fl]
                fl_alt = r.choice(fl_opts)
                h_a = r.randrange(10, 361, 10)
                h_b = r.choice([v for v in range(10, 361, 10) if v != h_a])
                msg_choice = r.choice([
                    f'montez {N.level(fl)} correction {N.level(fl_alt)}',
                    f'tournez à droite {N.heading(h_a)} correction {N.heading(h_b)}',
                    'station appelante répétez votre indicatif',
                    'deux stations en même temps répétez',
                    f'reçu pan pan priorité approche {N.runway(rw)}',
                    'reçu minimum carburant pas de retard prévu',
                ])
                if msg_choice.startswith(('station appelante', 'deux stations')):
                    m.add(msg_choice)
                else:
                    m.add(c, msg_choice)
            else:
                fl_opts = [v for v in ([50, 70, 90, 110] if ga else range(80, 340, 10)) if v != fl]
                fl_alt = r.choice(fl_opts)
                m.add(r.choice([
                    f'je monte {N.level(fl)} correction {N.level(fl_alt)}',
                    'répétez votre dernier message',
                    'pan pan pan pan problème technique demandons retour terrain',
                    'minimum carburant demandons approche directe',
                    'demande priorité approche',
                ]), c)
        else:  # misc short exchanges (includes realistic 1-3 word callsign-less turns & aviation franglais)
            if role == 'atco':
                if r.random() < 0.25:
                    m.add(r.choice(['reçu', 'répétez', 'attendez', 'standby', 'roger', 'pushback approuvé']))
                else:
                    m.add(c, r.choice(['confirmez niveau', 'rappelez prêt', 'répétez', 'restez à l\'écoute', 'attendez', 'reçu',
                                       'confirmez votre cap', 'vous êtes numéro deux', 'rappelez en finale', 'vous êtes numéro un',
                                       f'{N.qnh(q)}', 'service radar terminé', 'pas de retard prévu', 'pushback approuvé',
                                       'slot respecté']))
            else:
                if r.random() < 0.30:
                    m.add(r.choice(['reçu', 'bien reçu', 'affirm', 'négatif', 'standby', 'roger', 'merci au revoir', 'piste dégagée']))
                else:
                    m.add(r.choice(['reçu', 'bien reçu', 'affirm', 'négatif', 'prêt au départ', 'prêt', 'on rappelle en finale',
                                    'je rappelle prêt', 'en vent arrière', 'en finale', 'standby', 'merci au revoir', 'je répète',
                                    'prêt pushback', 'roger merci']), c)
        text = m.transcript()
        tts = m.tts(r, p_comma=0.5)
        en_loans = {'standby', 'pushback', 'roger', 'cleared', 'slot', 'squawk', 'localizer', 'mach'}
        has_cs = bool(set(text.split()) & en_loans)
        return dict(text=text, tts=tts, lang='fr', role=role, kind=kind, scenario=sc['name'], callsign=cs['first'],
                    cs_kind=cs['kind'], cs_home=cs['home'], swiss_numbers=swiss, code_switch=has_cs)


def sample(seed):
    return FrGen(seed).sample()


def sample_exchange(seed):
    """Generate a coherent paired (atco, pilot_readback) French ATC exchange on the same callsign & clearance."""
    g = FrGen(f'exch-{seed}')
    r = g.r
    sc = r.choices(SC, weights=[s['w'] * s['fr'] for s in SC])[0]
    swiss = sc['country'] == 'ch' and r.random() < 0.75
    N = Num(r, swiss, huitante=(sc['name'] == 'LSGS' and r.random() < 0.5))
    cs = g.callsign(sc, N)
    c = cs['later']
    ga = cs['kind'] in ('ga', 'heli')
    kind = r.choice(['climb', 'descend', 'heading', 'direct', 'qnh', 'squawk', 'contact'])
    m_a, m_p = Msg(), Msg()
    if kind == 'climb':
        fl = r.choice([60, 80, 100]) if ga else r.randrange(90, 380, 10)
        m_a.add(c, f'montez {N.level(fl)}')
        m_p.add(f'je monte {N.level(fl)}', c)
    elif kind == 'descend':
        fl = r.choice([50, 70, 90]) if ga else r.randrange(60, 260, 10)
        m_a.add(c, f'descendez {N.level(fl)}')
        m_p.add(f'je descends {N.level(fl)}', c)
    elif kind == 'heading':
        side = r.choice(['gauche', 'droite'])
        h = r.randrange(10, 361, 5)
        m_a.add(c, f'tournez à {side} {N.heading(h)}')
        m_p.add(f'à {side} {N.heading(h)}', c)
    elif kind == 'direct':
        w = T.sample_wpt(sc, r, p_synth=0.18)
        m_a.add(c, f'procédez direct {w}')
        m_p.add(f'direct {w}', c)
    elif kind == 'qnh':
        q = r.randint(990, 1032)
        m_a.add(c, N.qnh(q))
        m_p.add(N.qnh(q), c)
    elif kind == 'squawk':
        code = ''.join(str(r.randint(0, 7)) for _ in range(4))
        m_a.add(c, f'transpondeur {N.squawk(code)}')
        m_p.add(f'transpondeur {N.squawk(code)}', c)
    else:
        key = r.choice([k for k in ('twr', 'app', 'ctl', 'gnd') if k in sc['fac']])
        f = N.freq(*unit_freq(key, r))
        fac_name = sc['fac'][key][1]
        m_a.add(c, f'contactez {fac_name} {f}')
        m_p.add(f'{fac_name} {f}', c)
    shared = dict(lang='fr', kind=kind, scenario=sc['name'], callsign=cs['first'],
                  cs_kind=cs['kind'], cs_home=cs['home'], swiss_numbers=swiss)
    return (
        dict(shared, role='atco', text=m_a.transcript(), tts=m_a.tts(r, p_comma=0.5)),
        dict(shared, role='pilot', text=m_p.transcript(), tts=m_p.tts(r, p_comma=0.5)),
    )


if __name__ == '__main__':
    for i in range(25):
        s = sample(i)
        print(f"{s['role']:5} {s['kind']:9} | {s['text']}\n                  TTS: {s['tts']}")
