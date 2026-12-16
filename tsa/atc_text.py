"""ATC phraseology generator (English / French, code-switching) in ATCO2 transcript style.

Every utterance is a list of tokens. A token = (word_for_transcript, tts_lang, tts_text).
Transcript: lowercase words, numbers spelled out, no punctuation (like ATCO2 / UWB-ATCC).
A token with word '' and tts ',' is a prosodic break (pause) that does not appear in the transcript.
"""
import os
import random
import re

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
    ('french west', 'fr', 0.4), ('swiss', 'ch', 6), ('top swiss', 'ch', 3), ('edelweiss', 'ch', 1.2),
    ('helvetic', 'ch', 1.2), ('alpine', 'eu', 3), ('easy', 'uk', 5), ('ryan air', 'eu', 5), ('wizz air', 'eu', 3),
    ('euro wings', 'de', 3), ('lufthansa', 'de', 4), ('speed bird', 'uk', 3), ('klm', 'nl', 3), ('austrian', 'at', 2),
    ('csa', 'cz', 2.5), ('sky travel', 'cz', 2), ('scandinavian', 'se', 1.5), ('iberia', 'es', 1.5),
    ('vueling', 'es', 2.5), ('volotea', 'es', 2), ('itarrow', 'it', 1.5), ('dolomiti', 'it', 1),
    ('air portugal', 'pt', 1.2), ('finnair', 'fi', 1), ('turkish', 'tr', 1.5), ('qatari', 'qa', 1),
    ('emirates', 'ae', 1), ('etihad', 'ae', 0.6), ('delta', 'us', 0.8), ('united', 'us', 0.8), ('air canada', 'ca', 0.8),
    ('transat', 'ca', 0.6), ('shamrock', 'ie', 0.8), ('air baltic', 'lv', 1), ('aegean', 'gr', 0.8), ('lot', 'pl', 1),
    ('beeline', 'be', 1.2), ('luxair', 'lu', 1), ('royal air maroc', 'ma', 0.8), ('air algerie', 'dz', 0.6),
    ('tunair', 'tn', 0.6), ('nor shuttle', 'no', 0.6), ('fedex', 'us', 0.5), ('world express', 'de', 0.5),
    ('euro trans', 'de', 0.4), ('swift', 'es', 0.3), ('bel avia', 'by', 0.2), ('time air', 'cz', 0.3),
    ('netjets', 'pt', 0.4), ('smart lynx', 'lv', 0.4), ('condor', 'de', 0.8), ('channex', 'uk', 0.6),
    ('transavia', 'nl', 1.4), ('city hopper', 'nl', 1.2), ('chalair', 'fr', 0.8), ('amelia', 'fr', 0.6),
    ('europa', 'es', 1.2), ('pegasus', 'tr', 1.1), ('croatia', 'hr', 0.7), ('tarom', 'ro', 0.6),
    ('air serbia', 'rs', 0.6), ('virgin', 'uk', 0.7), ('american', 'us', 0.9), ('singapore', 'sg', 0.6),
    ('icelandair', 'is', 0.5), ('discover', 'de', 0.7), ('logan', 'uk', 0.6), ('sun express', 'tr', 0.8),
    # home-airport-only carriers (weight 0 globally, drawn via the scenario's own `airlines` list)
    ('qantas', 'au', 0), ('jetstar', 'au', 0), ('velocity', 'au', 0), ('rex', 'au', 0), ('qlink', 'au', 0),
    ('air new zealand', 'nz', 0), ('cathay', 'hk', 0),
    ('aero flot', 'ru', 1.0), ('air berlin', 'de', 0.8), ('german wings', 'de', 0.8), ('thai', 'th', 0.4),
    ('el al', 'il', 0.5), ('smart wings', 'cz', 1.0), ('travel service', 'cz', 0.6), ('israir', 'il', 0.2),
    # v1.8 central-European en-route traffic mix (weight 0 globally, drawn via LKAA's `airlines`)
    ('ukraine international', 'ua', 0), ('germania', 'de', 0), ('cimber', 'dk', 0), ('jobair', 'cz', 0),
    ('dynasty', 'tw', 0), ('ups', 'us', 0), ('thomson', 'uk', 0), ('siberia', 'ru', 0), ('oman', 'om', 0),
    ('malev', 'hu', 0), ('malaysian', 'my', 0), ('vietnam airlines', 'vn', 0), ('air bridge cargo', 'ru', 0),
    ('pakistan', 'pk', 0), ('martinair', 'nl', 0), ('ascot', 'uk', 0), ('gulf air', 'bh', 0), ('alitalia', 'it', 0),
    ('aerosvit', 'ua', 0), ('air moldova', 'md', 0), ('asiana', 'kr', 0), ('canforce', 'ca', 0), ('reach', 'us', 0),
    ('niki', 'at', 0), ('rossiya', 'ru', 0), ('donavia', 'ru', 0), ('air china', 'cn', 0), ('china cargo', 'cn', 0),
    ('lufthansa cargo', 'de', 0), ('jade cargo', 'cn', 0), ('singapore cargo', 'sg', 0), ('midland', 'uk', 0),
    ('turkish air force', 'tr', 0), ('czech air force', 'cz', 0), ('belavia', 'by', 0), ('air astana', 'kz', 0),
    ('uzbek', 'uz', 0), ('azerbaijan', 'az', 0), ('georgian', 'ge', 0), ('armenia', 'am', 0), ('bulgaria', 'bg', 0),
    ('adria', 'si', 0), ('montenegro', 'me', 0), ('nordic', 'ee', 0), ('estonian', 'ee', 0),
    ('enter', 'pl', 0), ('air explore', 'sk', 0), ('silver arrows', 'cz', 0), ('blue bird', 'cz', 0),
    # v1.9 more telephony heard in European airspace (small global weight) + names seen in UWB-ATCC train refs
    ('contract', 'be', 0.4), ('fraction', 'pt', 0.3), ('tom jet', 'uk', 0.3), ('cargolux', 'lu', 0.3),
    ('giant', 'us', 0.15), ('connie', 'us', 0.1), ('saudia', 'sa', 0.3), ('egyptair', 'eg', 0.3),
    ('jordanian', 'jo', 0.2), ('ethiopian', 'et', 0.2), ('kenya', 'ke', 0.1), ('air india', 'in', 0.2),
    ('japan air', 'jp', 0.1), ('all nippon', 'jp', 0.1), ('korean air', 'kr', 0.15), ('china eastern', 'cn', 0.15),
    ('china southern', 'cn', 0.15), ('hainan', 'cn', 0.1), ('eva', 'tw', 0.1), ('air malta', 'mt', 0.2),
    ('cyprus', 'cy', 0.1), ('wind rose', 'ua', 0.1), ('arabia', 'ae', 0.15), ('sky dubai', 'ae', 0.2),
    ('kuwaiti', 'kw', 0.1), ('iran air', 'ir', 0.1), ('nouvelair', 'tn', 0.2), ('air nostrum', 'es', 0.15),
    ('beair', 'ch', 0.2), ('viking', 'dk', 0.15), ('quality', 'eu', 0), ('navigator', 'eu', 0),
    ('bluefin', 'eu', 0), ('majestic', 'uk', 0), ('black sea', 'ua', 0), ('opera', 'eu', 0),
]
TEL_TTS = {'ups': 'U P S', 'csa': 'C S A', 'klm': 'K L M', 'eva': 'E V A', 'beair': 'bee air'}   # telephony spelled out by the speaker
REG_PREFIX = {
    'fr': ['f'], 'ch': ['h b'], 'cz': ['o k'], 'de': ['d'], 'uk': ['g'], 'be': ['o o'], 'it': ['i'],
    'at': ['o e'], 'pl': ['s p'], 'nl': ['p h'], 'es': ['e c'], 'lu': ['l x'], 'se': ['s e'], 'dk': ['o y'],
    'ie': ['e i'], 'pt': ['c s'], 'gr': ['s x'], 'tr': ['t c'], 'sk': ['o m'], 'au': ['v h'],
}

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
         wpt=['sierra one', 'martigny', 'sion', 'bex', 'saxon', 'ardon', 'riddes', 'grone', 'sitex', 'mopod'],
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
    dict(name='LKAA', country='cz', fr=0.0, swiss=False, w=14, acc=True,   # Praha ACC en-route sectors
         fac={'twr': ('praha radar', ''), 'app': ('praha radar', ''), 'ctl': ('praha radar', ''), 'gnd': ('praha radar', '')},
         # English sector names dominate the UWB-ATCC references (warsaw, munich, vienna); local forms kept rarer
         # hand-off mix from the dev coverage audit: ~40 % to another Praha sector, then rhein, warsaw, bratislava
         nxt=['praha radar'] * 9 + ['rhein radar'] * 4 + ['warsaw radar'] * 3 + ['bratislava control'] * 2 + [
              'bratislava radar', 'wien radar', 'vienna radar', 'munich radar', 'munich radar', 'praha arrival',
              'langen radar', 'bremen radar', 'vienna control', 'warsaw control', 'praha information', 'brno radar',
              'ruzyne tower'],
         rwy=['zero six', 'two four', 'one two', 'three zero'],
         dest=['frankfurt', 'vienna', 'warsaw', 'munich', 'moscow', 'istanbul', 'kiev', 'budapest', 'berlin', 'prague'],
         wpt=['kolad', 'abrax', 'varik', 'letko', 'kemad', 'odnem', 'lagar', 'tomti', 'marem', 'vemut', 'padka', 'makal',
              'omelo', 'norku', 'deget', 'agnav', 'bepas', 'romis', 'elmek', 'ditis', 'sopav', 'rodux', 'bavok', 'tusin',
              'kilnu', 'pisam', 'ledva', 'landu', 'pitok', 'liksa', 'ratev', 'dibet', 'mavor', 'budex', 'lales', 'narka',
              'pepik', 'baltu', 'lanux', 'rapet', 'lomki', 'golop', 'bodal', 'ekrot', 'ritup', 'osbit', 'arsin', 'davot',
              'nirgo', 'mikov', 'erkir', 'bekvi', 'venox', 'evemi', 'tipru', 'reklu', 'nidro', 'lonla', 'gosek', 'arveg',
              'doben', 'kuvix', 'sutap', 'uplav', 'xolta', 'cheb', 'vlasim', 'praha', 'brno', 'ostrava', 'karlovy vary'],
         airlines=[('csa', 5), ('smart wings', 4), ('travel service', 3), ('lufthansa', 5), ('ryan air', 4), ('wizz air', 4),
                   ('easy', 3), ('aero flot', 3), ('air berlin', 3), ('german wings', 2), ('austrian', 3), ('lot', 3),
                   ('klm', 2), ('turkish', 2), ('emirates', 1.5), ('qatari', 1.5), ('speed bird', 1.5), ('swiss', 1.5),
                   ('ukraine international', 1.5), ('germania', 1), ('cimber', 0.8), ('jobair', 0.8), ('dynasty', 0.5),
                   ('ups', 0.8), ('thomson', 0.8), ('siberia', 0.8), ('oman', 0.4), ('malev', 0.8), ('malaysian', 0.4),
                   ('vietnam airlines', 0.4), ('air bridge cargo', 0.6), ('pakistan', 0.4), ('martinair', 0.5),
                   ('ascot', 0.3), ('gulf air', 0.3), ('alitalia', 0.6), ('aerosvit', 0.6), ('air moldova', 0.4),
                   ('asiana', 0.4), ('canforce', 0.2), ('reach', 0.6), ('niki', 0.6), ('rossiya', 0.6), ('donavia', 0.4),
                   ('air china', 0.5), ('china cargo', 0.4), ('lufthansa cargo', 0.6), ('jade cargo', 0.3),
                   ('singapore cargo', 0.3), ('midland', 0.3), ('turkish air force', 0.2), ('czech air force', 0.3),
                   ('belavia', 0.5), ('air astana', 0.3), ('uzbek', 0.3), ('azerbaijan', 0.3), ('georgian', 0.2),
                   ('armenia', 0.2), ('bulgaria', 0.3), ('air serbia', 0.4), ('adria', 0.3), ('montenegro', 0.2),
                   ('nordic', 0.2), ('estonian', 0.2), ('enter', 0.3), ('air explore', 0.3), ('silver arrows', 0.2),
                   ('blue bird', 0.2), ('el al', 1), ('thai', 0.6), ('finnair', 0.8), ('scandinavian', 1), ('sun express', 0.6),
                   ('condor', 0.8), ('euro wings', 1), ('air baltic', 1), ('tarom', 0.5), ('croatia', 0.4), ('israir', 0.3),
                   ('singapore', 0.4), ('fedex', 0.6), ('delta', 0.4), ('united', 0.4), ('etihad', 0.5), ('aegean', 0.4),
                   ('contract', 0.8), ('fraction', 0.5), ('tom jet', 0.4), ('cargolux', 0.4), ('saudia', 0.3),
                   ('egyptair', 0.3), ('sky dubai', 0.4), ('beair', 0.5), ('viking', 0.3), ('quality', 0.5),
                   ('navigator', 0.2), ('bluefin', 0.2), ('majestic', 0.2), ('black sea', 0.2), ('opera', 0.2),
                   ('connie', 0.2), ('giant', 0.2), ('korean air', 0.2), ('china eastern', 0.2), ('air india', 0.2)],
         ),
    dict(name='LZIB', country='sk', fr=0.0, swiss=False, w=4,
         fac={'twr': ('stefanik tower', ''), 'gnd': ('stefanik ground', ''), 'app': ('bratislava approach', ''), 'ctl': ('bratislava control', '')},
         rwy=['two two', 'zero four', 'three one', 'one three'], dest=['london', 'dublin', 'milan', 'kosice', 'prague'],
         wpt=['nitra', 'rakov', 'ludeb', 'mikov', 'obeki', 'srnek', 'kopas', 'ebeso', 'tobov', 'piestany', 'malacky'],
         airlines=[('ryan air', 6), ('wizz air', 4), ('sky travel', 2), ('csa', 1), ('austrian', 1), ('lot', 1)],
         ),
    dict(name='YSSY', country='au', fr=0.0, swiss=False, w=4,
         fac={'twr': ('sydney tower', ''), 'gnd': ('sydney ground', ''), 'del': ('sydney delivery', ''), 'app': ('sydney approach', ''),
              'dep': ('sydney departures', ''), 'ctl': ('brisbane centre', '')},
         rwy=['three four left', 'three four right', 'one six left', 'one six right', 'zero seven', 'two five'],
         dest=['melbourne', 'brisbane', 'perth', 'adelaide', 'auckland', 'canberra'],
         wpt=['marub', 'rikab', 'boree', 'bobbo', 'tesat', 'odale', 'kambi', 'wollongong', 'richmond', 'katoomba', 'nasho'],
         airlines=[('qantas', 8), ('jetstar', 6), ('velocity', 5), ('rex', 2), ('qlink', 2), ('air new zealand', 1), ('cathay', 1),
                   ('emirates', 1), ('singapore', 1)],
         ),
    dict(name='LSZH', country='ch_de', fr=0.0, swiss=False, w=4,
         fac={'twr': ('zurich tower', ''), 'gnd': ('zurich ground', ''), 'app': ('zurich arrival', ''), 'dep': ('zurich departure', ''), 'ctl': ('swiss radar', '')},
         rwy=['one four', 'three two', 'one six', 'three four', 'two eight'], dest=['london', 'new york', 'berlin', 'vienna', 'geneva'],
         wpt=['amiki', 'gipol', 'rilax', 'deges', 'kloten', 'trasadingen', 'hochwald', 'willisau', 'veltu', 'nestu', 'arbos'],
         ),
    # ---- Additional French & Francophone airports (FR / CH / BE / LU)
    dict(name='LFML', country='fr', fr=0.65, swiss=False, w=5,
         fac={'twr': ('marseille tower', 'marseille tour'), 'gnd': ('marseille ground', 'marseille sol'), 'del': ('marseille delivery', 'marseille prévol'),
              'app': ('provence approach', 'provence approche'), 'ctl': ('marseille control', 'marseille contrôle')},
         rwy=['one three left', 'one three right', 'three one left', 'three one right'], dest=['paris', 'algiers', 'tunis', 'ajaccio', 'lyon', 'london'],
         wpt=['martigues', 'salin', 'avignon', 'calan', 'silon', 'omard', 'berre', 'istres', 'marig', 'pomep', 'lorgu', 'fisto'],
         ),
    dict(name='LFBD', country='fr', fr=0.65, swiss=False, w=4,
         fac={'twr': ('bordeaux tower', 'bordeaux tour'), 'gnd': ('bordeaux ground', 'bordeaux sol'),
              'app': ('aquitaine approach', 'aquitaine approche'), 'ctl': ('bordeaux control', 'bordeaux contrôle')},
         rwy=['zero five', 'two three', 'one one', 'two nine'], dest=['paris', 'lyon', 'madrid', 'lisbon', 'casablanca', 'nantes'],
         wpt=['sauveterre', 'cognac', 'royan', 'mimizan', 'dirax', 'elbox', 'velin', 'lormo', 'bisca', 'cazaux', 'seche', 'lunas'],
         ),
    dict(name='LFRS', country='fr', fr=0.65, swiss=False, w=4,
         fac={'twr': ('nantes tower', 'nantes tour'), 'gnd': ('nantes ground', 'nantes sol'),
              'app': ('nantes approach', 'nantes approche'), 'ctl': ('brest control', 'brest contrôle')},
         rwy=['zero three', 'two one'], dest=['paris', 'lyon', 'toulouse', 'marseille', 'london', 'barcelona'],
         wpt=['angers', 'cholet', 'pornic', 'noirmoutier', 'lucon', 'leron', 'bavet', 'nantes', 'reze', 'desam', 'tilak'],
         ),
    dict(name='LFQQ', country='fr', fr=0.65, swiss=False, w=3,
         fac={'twr': ('lille tower', 'lille tour'), 'gnd': ('lille ground', 'lille sol'),
              'app': ('lille approach', 'lille approche'), 'ctl': ('paris control', 'paris contrôle')},
         rwy=['zero eight', 'two six', 'zero one', 'one nine'], dest=['toulouse', 'nice', 'marseille', 'bordeaux', 'geneva'],
         wpt=['cambrai', 'arras', 'bethune', 'douai', 'beldi', 'korek', 'somen', 'valen', 'roubaix', 'calais'],
         ),
    dict(name='LFST', country='fr', fr=0.6, swiss=False, w=3,
         fac={'twr': ('strasbourg tower', 'strasbourg tour'), 'gnd': ('strasbourg ground', 'strasbourg sol'),
              'app': ('strasbourg approach', 'strasbourg approche'), 'ctl': ('reims control', 'reims contrôle')},
         rwy=['zero five', 'two three'], dest=['paris', 'lyon', 'toulouse', 'nice', 'amsterdam', 'madrid'],
         wpt=['saverne', 'colmar', 'selestat', 'haguenau', 'epinal', 'luxeuil', 'grosb', 'rokan', 'lumen', 'otmin'],
         ),
    dict(name='LFMT', country='fr', fr=0.65, swiss=False, w=3,
         fac={'twr': ('montpellier tower', 'montpellier tour'), 'gnd': ('montpellier ground', 'montpellier sol'),
              'app': ('montpellier approach', 'montpellier approche'), 'ctl': ('marseille control', 'marseille contrôle')},
         rwy=['one two left', 'one two right', 'three zero left', 'three zero right'], dest=['paris', 'nantes', 'basel', 'london', 'amsterdam'],
         wpt=['sete', 'beziers', 'nimes', 'lunel', 'fregu', 'mende', 'alzon', 'carmo', 'palav', 'badet'],
         ),
    dict(name='LFRB', country='fr', fr=0.7, swiss=False, w=3,
         fac={'twr': ('brest tower', 'brest tour'), 'gnd': ('brest ground', 'brest sol'),
              'app': ('iroise approach', 'iroise approche'), 'ctl': ('brest control', 'brest contrôle')},
         rwy=['zero seven right', 'two five left', 'zero seven left', 'two five right'], dest=['paris', 'lyon', 'toulouse', 'marseille', 'bordeaux'],
         wpt=['quimper', 'morlaix', 'landivisiau', 'ouessant', 'lannion', 'rosko', 'armin', 'kerga', 'ploug', 'benod'],
         ),
    dict(name='LFRN', country='fr', fr=0.7, swiss=False, w=2.5,
         fac={'twr': ('rennes tower', 'rennes tour'), 'gnd': ('rennes ground', 'rennes sol'),
              'app': ('rennes approach', 'rennes approche'), 'ctl': ('brest control', 'brest contrôle')},
         rwy=['one zero', 'two eight', 'one four', 'three two'], dest=['paris', 'lyon', 'toulouse', 'amsterdam', 'london'],
         wpt=['dinard', 'laval', 'vannes', 'fougeres', 'redon', 'bains', 'malo', 'guich', 'corme', 'tilon'],
         ),
    dict(name='LFKJ', country='fr', fr=0.7, swiss=False, w=3,
         fac={'twr': ('ajaccio tower', 'ajaccio tour'), 'gnd': ('ajaccio ground', 'ajaccio sol'),
              'app': ('ajaccio approach', 'ajaccio approche'), 'ctl': ('marseille control', 'marseille contrôle')},
         rwy=['zero two', 'two zero'], dest=['paris', 'marseille', 'nice', 'lyon', 'toulouse'],
         wpt=['sanguinaires', 'propriano', 'corte', 'cargese', 'calvi', 'figari', 'lones', 'merlu', 'solen', 'varen'],
         ),
    dict(name='LFKB', country='fr', fr=0.7, swiss=False, w=2.5,
         fac={'twr': ('bastia tower', 'bastia tour'), 'gnd': ('bastia ground', 'bastia sol'),
              'app': ('bastia approach', 'bastia approche'), 'ctl': ('marseille control', 'marseille contrôle')},
         rwy=['one six', 'three four'], dest=['paris', 'marseille', 'nice', 'lyon', 'geneva'],
         wpt=['cap corse', 'calvi', 'aleria', 'poretta', 'elba', 'solen', 'mokor', 'luria', 'basti', 'vence'],
         ),
    dict(name='LFPB', country='fr', fr=0.6, swiss=False, w=3,
         fac={'twr': ('le bourget tower', 'le bourget tour'), 'gnd': ('le bourget ground', 'le bourget sol'), 'del': ('le bourget delivery', 'le bourget prévol'),
              'app': ('paris approach', 'paris approche'), 'ctl': ('paris control', 'paris contrôle')},
         rwy=['zero seven', 'two five', 'zero nine', 'two seven', 'zero three', 'two one'], dest=['geneva', 'nice', 'london', 'milan', 'zurich'],
         wpt=['pontoise', 'meaux', 'creil', 'chantilly', 'senlis', 'lorni', 'mopar', 'okipa', 'vebek', 'buxon'],
         ),
    dict(name='LFLB', country='fr', fr=0.65, swiss=False, w=2.5,
         fac={'twr': ('chambery tower', 'chambéry tour'), 'gnd': ('chambery ground', 'chambéry sol'),
              'app': ('chambery approach', 'chambéry approche'), 'ctl': ('marseille control', 'marseille contrôle')},
         rwy=['one eight', 'three six'], dest=['london', 'paris', 'amsterdam', 'rotterdam', 'manchester'],
         wpt=['annecy', 'grenoble', 'voiron', 'albertville', 'belley', 'bourget', 'romam', 'gex', 'sosal', 'alpin'],
         ),
    dict(name='LFOB', country='fr', fr=0.55, swiss=False, w=2.5,
         fac={'twr': ('beauvais tower', 'beauvais tour'), 'gnd': ('beauvais ground', 'beauvais sol'),
              'app': ('beauvais approach', 'beauvais approche'), 'ctl': ('paris control', 'paris contrôle')},
         rwy=['one two', 'three zero'], dest=['dublin', 'milan', 'madrid', 'porto', 'rome', 'warsaw'],
         wpt=['amiens', 'compiegne', 'rouen', 'gisors', 'abbeville', 'nurmo', 'opale', 'bavox', 'tille', 'meru'],
         ),
    dict(name='LFBP', country='fr', fr=0.7, swiss=False, w=2,
         fac={'twr': ('pau tower', 'pau tour'), 'gnd': ('pau ground', 'pau sol'),
              'app': ('pyrenees approach', 'pyrénées approche'), 'ctl': ('bordeaux control', 'bordeaux contrôle')},
         rwy=['one three', 'three one'], dest=['paris', 'lyon', 'marseille', 'marrakech'],
         wpt=['tarbes', 'biarritz', 'dax', 'oloron', 'lourdes', 'agen', 'gaillac', 'pau', 'soumu', 'orhez'],
         ),
    dict(name='LSZB', country='ch', fr=0.45, swiss=True, w=2.5,
         fac={'twr': ('bern tower', 'berne tour'), 'gnd': ('bern ground', 'berne sol'),
              'app': ('bern approach', 'berne approche'), 'ctl': ('swiss radar', 'genève radar')},
         rwy=['one four', 'three two'], dest=['palma', 'london', 'munich', 'geneva', 'zurich'],
         wpt=['fribourg', 'thun', 'neuchatel', 'biel', 'willisau', 'moteg', 'belp', 'soren', 'grenchen', 'vebit'],
         ),
    dict(name='LSZA', country='ch', fr=0.25, swiss=True, w=2,
         fac={'twr': ('lugano tower', 'lugano tour'), 'gnd': ('lugano ground', 'lugano sol'),
              'app': ('lugano approach', 'lugano approche'), 'ctl': ('swiss radar', 'genève radar')},
         rwy=['zero one', 'one nine'], dest=['geneva', 'zurich', 'olbia', 'rome'],
         wpt=['locarno', 'bellinzona', 'chiasso', 'como', 'saronno', 'canne', 'luga', 'monte ceneri', 'pinto'],
         ),
    dict(name='EBBR', country='be', fr=0.35, swiss=False, w=5,
         fac={'twr': ('brussels tower', 'bruxelles tour'), 'gnd': ('brussels ground', 'bruxelles sol'), 'del': ('brussels delivery', 'bruxelles prévol'),
              'app': ('brussels approach', 'bruxelles approche'), 'dep': ('brussels departure', 'bruxelles départ'), 'ctl': ('brussels control', 'bruxelles contrôle')},
         rwy=['zero seven left', 'zero seven right', 'two five left', 'two five right', 'zero one', 'one nine'],
         dest=['paris', 'london', 'madrid', 'frankfurt', 'rome', 'geneva', 'new york'],
         wpt=['affligem', 'bruno', 'flora', 'huldenberg', 'nicky', 'spiro', 'civ', 'bulex', 'koksy', 'lerno', 'olno', 'pites'],
         ),
    dict(name='EBCI', country='be', fr=0.45, swiss=False, w=3,
         fac={'twr': ('charleroi tower', 'charleroi tour'), 'gnd': ('charleroi ground', 'charleroi sol'),
              'app': ('brussels approach', 'bruxelles approche'), 'ctl': ('brussels control', 'bruxelles contrôle')},
         rwy=['zero six', 'two four'], dest=['milan', 'madrid', 'dublin', 'marseille', 'toulouse', 'warsaw'],
         wpt=['namur', 'mons', 'nivelles', 'florennes', 'spiro', 'civ', 'gosel', 'bulex', 'roban', 'soign'],
         ),
    dict(name='ELLX', country='lu', fr=0.35, swiss=False, w=3.5,
         fac={'twr': ('luxembourg tower', 'luxembourg tour'), 'gnd': ('luxembourg ground', 'luxembourg sol'), 'del': ('luxembourg delivery', 'luxembourg prévol'),
              'app': ('luxembourg approach', 'luxembourg approche'), 'ctl': ('brussels control', 'reims contrôle')},
         rwy=['zero six', 'two four'], dest=['paris', 'london', 'frankfurt', 'munich', 'milan', 'porto', 'geneva'],
         wpt=['diekirch', 'bettembourg', 'arlon', 'thionville', 'remich', 'lux', 'pites', 'olno', 'ruden', 'bitbu', 'koren'],
         ),
    # ---- Major European & UK hubs (English international ATC)
    dict(name='EGLL', country='uk', fr=0.0, swiss=False, w=6,
         fac={'twr': ('heathrow tower', ''), 'gnd': ('heathrow ground', ''), 'del': ('heathrow delivery', ''),
              'app': ('heathrow director', ''), 'dep': ('london control', ''), 'ctl': ('london control', '')},
         rwy=['zero nine left', 'zero nine right', 'two seven left', 'two seven right'],
         dest=['new york', 'paris', 'frankfurt', 'dubai', 'dublin', 'amsterdam', 'singapore'],
         wpt=['bovingdon', 'lambourne', 'biggin', 'ockham', 'detling', 'compton', 'midhurst', 'mayfield', 'wobun', 'brookmans', 'burnham', 'woodley'],
         ),
    dict(name='EGKK', country='uk', fr=0.0, swiss=False, w=4,
         fac={'twr': ('gatwick tower', ''), 'gnd': ('gatwick ground', ''), 'del': ('gatwick delivery', ''),
              'app': ('gatwick director', ''), 'ctl': ('london control', '')},
         rwy=['zero eight right', 'two six left'], dest=['barcelona', 'malaga', 'geneva', 'nice', 'dublin', 'orlando'],
         wpt=['willow', 'timba', 'mayfield', 'midhurst', 'bogna', 'seaford', 'sfd', 'dvr', 'biggin', 'imvif', 'kunal'],
         ),
    dict(name='EDDF', country='de', fr=0.0, swiss=False, w=6,
         fac={'twr': ('frankfurt tower', ''), 'gnd': ('frankfurt ground', ''), 'del': ('frankfurt delivery', ''),
              'app': ('langen radar', ''), 'dep': ('langen radar', ''), 'ctl': ('rhein radar', '')},
         rwy=['zero seven left', 'zero seven center', 'zero seven right', 'two five left', 'two five center', 'two five right', 'one eight'],
         dest=['london', 'paris', 'new york', 'zurich', 'vienna', 'munich', 'tokyo'],
         wpt=['gedern', 'metro', 'spessart', 'taunus', 'charlie', 'osmax', 'kerax', 'unoko', 'empaq', 'rolis', 'marun', 'tobix', 'bibti'],
         ),
    dict(name='EDDM', country='de', fr=0.0, swiss=False, w=4,
         fac={'twr': ('munich tower', ''), 'gnd': ('munich ground', ''), 'del': ('munich delivery', ''),
              'app': ('munich radar', ''), 'ctl': ('munich radar', '')},
         rwy=['zero eight left', 'zero eight right', 'two six left', 'two six right'],
         dest=['frankfurt', 'london', 'paris', 'rome', 'zurich', 'vienna', 'istanbul'],
         wpt=['landshut', 'roding', 'napsu', 'betos', 'rokil', 'anket', 'merog', 'tulsi', 'kirun', 'egg', 'wld', 'moosburg'],
         ),
    dict(name='EHAM', country='nl', fr=0.0, swiss=False, w=5,
         fac={'twr': ('schiphol tower', ''), 'gnd': ('schiphol ground', ''), 'del': ('schiphol delivery', ''),
              'app': ('schiphol approach', ''), 'dep': ('schiphol departure', ''), 'ctl': ('amsterdam radar', '')},
         rwy=['one eight right', 'three six left', 'one eight center', 'three six center', 'zero six', 'two four', 'zero nine', 'two seven'],
         dest=['london', 'paris', 'new york', 'madrid', 'barcelona', 'copenhagen', 'zurich'],
         wpt=['sugol', 'river', 'artip', 'pampus', 'spijkerboor', 'andik', 'bergi', 'arnem', 'leko', 'valko', 'kudek', 'nyker'],
         ),
    dict(name='LEMD', country='es', fr=0.0, swiss=False, w=5,
         fac={'twr': ('madrid tower', ''), 'gnd': ('madrid ground', ''), 'del': ('madrid delivery', ''),
              'app': ('madrid approach', ''), 'dep': ('madrid departure', ''), 'ctl': ('madrid control', '')},
         rwy=['one eight left', 'one eight right', 'three six left', 'three six right', 'one four left', 'one four right', 'three two left', 'three two right'],
         dest=['barcelona', 'paris', 'london', 'lisbon', 'rome', 'bogota', 'buenos aires'],
         wpt=['somosierra', 'barahona', 'toledo', 'perales', 'rbo', 'pinar', 'tld', 'navas', 'marug', 'bardi', 'nanos', 'zamor', 'terto'],
         ),
    dict(name='LEBL', country='es', fr=0.0, swiss=False, w=4,
         fac={'twr': ('barcelona tower', ''), 'gnd': ('barcelona ground', ''), 'del': ('barcelona delivery', ''),
              'app': ('barcelona approach', ''), 'ctl': ('barcelona control', '')},
         rwy=['zero six left', 'zero six right', 'two four left', 'two four right', 'zero two', 'two zero'],
         dest=['madrid', 'paris', 'london', 'milan', 'palma', 'amsterdam', 'lisbon'],
         wpt=['sabadell', 'calella', 'reus', 'vilanova', 'matar', 'bisba', 'pumax', 'dalin', 'lotee', 'nepix', 'vibok', 'graus'],
         ),
    dict(name='LIRF', country='it', fr=0.0, swiss=False, w=4.5,
         fac={'twr': ('roma tower', ''), 'gnd': ('roma ground', ''), 'del': ('roma delivery', ''),
              'app': ('roma approach', ''), 'ctl': ('roma radar', '')},
         rwy=['one six left', 'one six right', 'three four left', 'three four right', 'zero seven', 'two five'],
         dest=['milan', 'paris', 'london', 'madrid', 'athens', 'new york', 'catania'],
         wpt=['ostia', 'campagnano', 'bolsena', 'latina', 'civitavecchia', 'rieti', 'taq', 'gilox', 'elban', 'xibil', 'mokal', 'valma'],
         ),
    dict(name='LIMC', country='it', fr=0.0, swiss=False, w=4,
         fac={'twr': ('malpensa tower', ''), 'gnd': ('malpensa ground', ''), 'del': ('malpensa delivery', ''),
              'app': ('milano approach', ''), 'ctl': ('milano radar', '')},
         rwy=['one seven left', 'one seven right', 'three five left', 'three five right'],
         dest=['paris', 'london', 'madrid', 'frankfurt', 'dubai', 'new york', 'rome'],
         wpt=['saronno', 'novara', 'voghera', 'biella', 'codogno', 'farbo', 'nedar', 'lulex', 'dixor', 'top', 'malpe', 'oskor'],
         ),
    dict(name='LOWW', country='at', fr=0.0, swiss=False, w=4,
         fac={'twr': ('wien tower', ''), 'gnd': ('wien ground', ''), 'del': ('wien delivery', ''),
              'app': ('wien radar', ''), 'ctl': ('wien radar', '')},
         rwy=['one one', 'two nine', 'one six', 'three four'],
         dest=['frankfurt', 'zurich', 'london', 'paris', 'istanbul', 'athens', 'warsaw'],
         wpt=['stockerau', 'fischamend', 'sollenau', 'balad', 'mabes', 'nerdu', 'pesat', 'venen', 'wagram', 'mikovi', 'sitni', 'arnik'],
         ),
    dict(name='LPPT', country='pt', fr=0.0, swiss=False, w=3.5,
         fac={'twr': ('lisboa tower', ''), 'gnd': ('lisboa ground', ''), 'del': ('lisboa delivery', ''),
              'app': ('lisboa approach', ''), 'ctl': ('lisboa control', '')},
         rwy=['zero two', 'two zero'], dest=['madrid', 'paris', 'london', 'porto', 'funchal', 'sao paulo'],
         wpt=['fatima', 'cascais', 'espichel', 'setubal', 'santarem', 'bavox', 'ganso', 'inbob', 'manik', 'narta', 'troia', 'xeres'],
         ),
    dict(name='EPWA', country='pl', fr=0.0, swiss=False, w=3.5,
         fac={'twr': ('warsaw tower', ''), 'gnd': ('warsaw ground', ''), 'del': ('warsaw delivery', ''),
              'app': ('warsaw approach', ''), 'ctl': ('warsaw radar', '')},
         rwy=['one one', 'two nine', 'one five', 'three three'],
         dest=['london', 'frankfurt', 'paris', 'amsterdam', 'vienna', 'krakow', 'chicago'],
         wpt=['linin', 'modlin', 'radom', 'siedlce', 'bimus', 'agava', 'epok', 'keles', 'logda', 'sorix', 'war', 'xolba'],
         ),
    dict(name='EKCH', country='dk', fr=0.0, swiss=False, w=3.5,
         fac={'twr': ('kastrup tower', ''), 'gnd': ('kastrup ground', ''), 'del': ('kastrup delivery', ''),
              'app': ('copenhagen approach', ''), 'ctl': ('copenhagen control', '')},
         rwy=['zero four left', 'zero four right', 'two two left', 'two two right', 'one two', 'three zero'],
         dest=['stockholm', 'oslo', 'london', 'amsterdam', 'frankfurt', 'paris'],
         wpt=['kas', 'mon', 'tidlo', 'ernov', 'sival', 'bavta', 'roski', 'codan', 'elkim', 'nerpa', 'vebor'],
         ),
    dict(name='ESSA', country='se', fr=0.0, swiss=False, w=3.5,
         fac={'twr': ('arlanda tower', ''), 'gnd': ('arlanda ground', ''), 'del': ('arlanda delivery', ''),
              'app': ('stockholm control', ''), 'ctl': ('sweden control', '')},
         rwy=['zero one left', 'zero one right', 'one nine left', 'one nine right', 'zero eight', 'two six'],
         dest=['copenhagen', 'oslo', 'helsinki', 'london', 'frankfurt', 'paris'],
         wpt=['tebby', 'eltek', 'hammar', 'nilug', 'xilam', 'arlan', 'dunker', 'resna', 'nosli', 'valla', 'pento'],
         ),
    dict(name='EIDW', country='ie', fr=0.0, swiss=False, w=3.5,
         fac={'twr': ('dublin tower', ''), 'gnd': ('dublin ground', ''), 'del': ('dublin delivery', ''),
              'app': ('dublin approach', ''), 'ctl': ('dublin control', '')},
         rwy=['one zero right', 'two eight left', 'one zero left', 'two eight right', 'one six', 'three four'],
         dest=['london', 'paris', 'amsterdam', 'madrid', 'new york', 'manchester'],
         wpt=['swords', 'baldonnel', 'liptos', 'bambo', 'bagso', 'vatry', 'sutto', 'osgar', 'nimat', 'kineg', 'rolex'],
         ),
    dict(name='LGAV', country='gr', fr=0.0, swiss=False, w=3,
         fac={'twr': ('athens tower', ''), 'gnd': ('athens ground', ''), 'del': ('athens delivery', ''),
              'app': ('athens approach', ''), 'ctl': ('athens control', '')},
         rwy=['zero three left', 'zero three right', 'two one left', 'two one right'],
         dest=['thessaloniki', 'rome', 'london', 'paris', 'frankfurt', 'istanbul', 'larnaca'],
         wpt=['korinthos', 'kea', 'sounio', 'mil', 'varim', 'alimo', 'dider', 'kepid', 'nemes', 'skiro', 'tinos'],
         ),
    dict(name='LTFM', country='tr', fr=0.0, swiss=False, w=3.5,
         fac={'twr': ('istanbul tower', ''), 'gnd': ('istanbul ground', ''), 'del': ('istanbul delivery', ''),
              'app': ('yesilkoy approach', ''), 'ctl': ('istanbul control', '')},
         rwy=['one six left', 'one six right', 'three four left', 'three four right', 'one seven left', 'three five right', 'one eight', 'three six'],
         dest=['london', 'paris', 'frankfurt', 'dubai', 'ankara', 'izmir', 'athens'],
         wpt=['tekirdag', 'yalova', 'biga', 'ekol', 'dramo', 'inbet', 'kudit', 'makol', 'oskan', 'rilex', 'tugba'],
         ),
]

# probability of a minimal / short turn in English (raise it to build a short-clip corpus)
P_SHORT = float(os.environ.get('TSA_P_SHORT', '0.10'))
# probability of a paired two-speaker English ACC exchange (ATCO + pilot readback, or check-in + reply)
P_EXCH = float(os.environ.get('TSA_P_EXCH', '0.06'))
# Share of pilot turns (default 0.5). Real-radio errors are mostly on pilots (dev: 29 % WER vs 9 % for controllers),
# so pilot-heavy corpora can be generated with e.g. TSA_P_PILOT=0.75.
P_PILOT = float(os.environ.get('TSA_P_PILOT', '0.5'))
# optional per-scenario weight multipliers for English generation, e.g. TSA_SCEN_BOOST="LKAA:4,LKPR:2"
SCEN_BOOST = {k: float(v) for k, v in (x.split(':') for x in os.environ.get('TSA_SCEN_BOOST', '').split(',') if ':' in x)}

# Full ICAO 8.33 kHz / 25 kHz 3-digit channel decimal space (160 valid endings per MHz)
_CHAN_833 = [f'{h}{s:02d}' for h in range(10)
             for s in (0, 5, 10, 15, 25, 30, 35, 40, 50, 55, 60, 65, 75, 80, 85, 90)]
# Common European 3-letter VOR/DME navaids (spelled out in NATO phonetics on ACC sectors)
_VOR_3 = ['okg', 'okf', 'rak', 'vlm', 'hdo', 'tbv', 'ldz', 'ktc', 'cze', 'bln', 'dvr', 'sfd',
          'bvo', 'wld', 'egg', 'top', 'taq', 'kas', 'mon', 'war', 'lux', 'civ', 'pas', 'tou', 'evx']
_FAC_SUFFIX = (' radar', ' control', ' approach', ' center', ' centre')


def _short_fac(name):
    """Strip trailing 'radar'/'control'/'approach' from an ACC sector name ('praha radar' -> 'praha')."""
    for suf in _FAC_SUFFIX:
        if name.endswith(suf) and len(name) > len(suf):
            return name[:-len(suf)]
    return name


def sample_wpt(sc, r, p_synth=0.18):
    """Return an authentic airport waypoint or (with prob p_synth) a pronounceable 5-letter ICAO fix."""
    if r.random() < p_synth:
        C, V = 'bdfgklmnprstvxz', 'aeiou'
        return r.choice(C) + r.choice(V) + r.choice(C) + r.choice(V) + r.choice('lnrsxkpt')
    return r.choice(sc['wpt']).lower()


GREET = {  # local greeting tokens: (transcript, tts_lang, tts_text)
    'fr': [('bonjour', 'fr', 'bonjour'), ('bonsoir', 'fr', 'bonsoir'), ('salut', 'fr', 'salut')],
    'fr_bye': [('au revoir', 'fr', 'au revoir'), ('bonne journee', 'fr', 'bonne journée'), ('bonne soiree', 'fr', 'bonne soirée'),
               ('merci', 'fr', 'merci'), ('salut', 'fr', 'salut'), ('a plus', 'fr', 'à plus'), ('bon vol', 'fr', 'bon vol')],
    # Czech courtesy words are spoken but not transcribed (UWB-ATCC convention): empty transcript
    'cz': [('', 'cs', 'dobrý den'), ('', 'cs', 'ahoj'), ('', 'cs', 'hezký den')],
    'cz_bye': [('', 'cs', 'ahoj'), ('', 'cs', 'díky'), ('', 'cs', 'na shledanou'), ('', 'cs', 'hezký večer')],
    'ch_de': [('gruezi', 'de', 'grüezi'), ('gruezi mitenand', 'de', 'grüezi mitenand'), ('hoi', 'de', 'hoi')],
    'ch_de_bye': [('adieu', 'de', 'adieu'), ('merci vielmal', 'de', 'merci vielmal'), ('tschuess', 'de', 'tschüss'), ('ciao', 'it', 'ciao')],
    'de': [('guten tag', 'de', 'guten tag'), ('hallo', 'de', 'hallo'), ('servus', 'de', 'servus')],
    'de_bye': [('tschuess', 'de', 'tschüss'), ('danke', 'de', 'danke'), ('auf wiedersehen', 'de', 'auf wiedersehen'), ('servus', 'de', 'servus')],
    'es': [('hola', 'es', 'hola'), ('buenos dias', 'es', 'buenos días'), ('buenas tardes', 'es', 'buenas tardes')],
    'es_bye': [('gracias', 'es', 'gracias'), ('hasta luego', 'es', 'hasta luego'), ('adios', 'es', 'adiós')],
    'it': [('buongiorno', 'it', 'buongiorno'), ('buonasera', 'it', 'buonasera'), ('ciao', 'it', 'ciao')],
    'it_bye': [('grazie', 'it', 'grazie'), ('ciao', 'it', 'ciao'), ('arrivederci', 'it', 'arrivederci')],
    'en': [('good morning', 'en', 'good morning'), ('good day', 'en', 'good day'), ('hello', 'en', 'hello')],
    'en_bye': [('good day', 'en', 'good day'), ('thank you', 'en', 'thank you'), ('bye bye', 'en', 'bye bye'), ('see you', 'en', 'see you')],
}
# local-language greeting rate inside English messages. Czech greetings are audible on UWB-ATCC but absent from
# its transcripts, so they are generated spoken-only, often enough that the model learns to stay silent on them
GREET_RATE = {'cz': 0.12}
_LOC_GREET = {'fr': 'fr', 'ch': 'fr', 'be': 'fr', 'lu': 'fr', 'cz': 'cz', 'sk': 'cz', 'ch_de': 'ch_de',
              'de': 'de', 'at': 'de', 'es': 'es', 'it': 'it'}


LOCAL_TTS = {  # transcript word -> (tts language, tts text) when said inside English phraseology
    'praha': ('cs', 'praha'), 'ruzyne': ('cs', 'ruzyně'), 'brno': ('cs', 'brno'), 'stefanik': ('sk', 'štefánik'),
}


class Utt:
    def __init__(self, lang):
        self.lang = lang
        self.toks = []

    def w(self, words, lang=None, tts=None):
        """add one or more transcript words (string); tts text defaults to the same words.
        words='' with tts given: spoken by the TTS but left out of the label (e.g. Czech courtesy words)."""
        if not words:
            if tts:
                self.toks.append(('', lang or self.lang, tts))
            return self
        L = lang or self.lang
        if L == 'en' and tts is None and any(x in LOCAL_TTS for x in words.split()):
            buf = []
            for x in words.split():           # local place names get their own local-language TTS segment
                if x in LOCAL_TTS:
                    if buf:
                        self.toks.append((' '.join(buf), L, ' '.join(buf)))
                        buf = []
                    self.toks.append((x, LOCAL_TTS[x][0], LOCAL_TTS[x][1]))
                else:
                    buf.append(x)
            if buf:
                self.toks.append((' '.join(buf), L, ' '.join(buf)))
            return self
        self.toks.append((words, L, tts if tts is not None else words))
        return self

    def hes(self, sound):
        """hesitation: spoken by the TTS, absent from the ASR label (corpora tag and drop them)."""
        self.toks.append(('', self.lang, sound))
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
    def digits(self, s, lang, swiss=False, allow_group=True, allow_double=True):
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
            if allow_double and run >= 2 and r.random() < 0.12:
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
                ctry = sc['country'] if sc['country'] in REG_PREFIX else ('ch' if sc['country'] == 'ch_de' else 'fr')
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
        local = sc.get('airlines')
        if local and lang_pref != 'fr' and r.random() < 0.85:   # home-base traffic mix of the airport
            tel = r.choices([a for a, _ in local], weights=[w for _, w in local])[0]
            home = next(h for a, h, _ in AIRLINES if a == tel)
        else:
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
            t = [(tel, tts_lang if home in ('fr', 'ch') or lang == 'en' else 'en', TEL_TTS.get(tel, tel) if lang == 'en' else tel)]
            t += self.digits(num, lang, allow_group=True)
            if suffix:
                t += self.letters(suffix, lang)
            if heavy:
                t.append(('heavy', 'en', 'heavy'))
            return t

        def short_toks(lang, num=num, suffix=suffix):
            t = self.digits(num, lang, allow_group=False)
            if suffix:
                t += self.letters(suffix, lang)
            return t
        return dict(kind='airline', home=home, tel=tel, toks=toks, short_toks=short_toks,
                    text=f'{tel} {num}{suffix}' + (' heavy' if heavy else ''))

    def fl(self, lang, swiss, lo=40, hi=400, allow_bare_level=False, passing=False):
        r = self.r
        if passing and lang == 'en' and r.random() < 0.4:
            v = r.randint(lo, hi)                               # real passing readout (e.g. FL 252, 261, 372)
        else:
            v = r.randrange(lo, hi + 1, 10)
        s = f'{v:03d}' if v < 100 else str(v)
        if lang == 'fr':
            words = 'niveau'
            if v % 100 == 0 and r.random() < 0.6:
                return [('niveau', 'fr', 'niveau')] + [(fr_num(v, swiss), 'fr', fr_num(v, swiss))], v
            ds = s if v >= 100 else s.lstrip('0') if r.random() < 0.5 else s
            return [(words, 'fr', words)] + self.digits(ds, 'fr', swiss, allow_group=r.random() < 0.3), v
        pre = 'level' if (allow_bare_level and r.random() < 0.30) else 'flight level'
        if v % 100 == 0 and r.random() < 0.7:
            return [(pre, 'en', pre), (en_num(v), 'en', en_num(v))], v
        ds = s if v >= 100 else s.lstrip('0') if r.random() < 0.6 else s
        return [(pre, 'en', pre)] + self.digits(ds, 'en', allow_group=False), v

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
        if lang == 'en' and r.random() < 0.14:
            m = r.choice(['74', '76', '78', '80', '82'])
            return [('mach', 'en', 'mach'), ('point', 'en', 'point')] + self.digits(m, 'en', allow_group=False, allow_double=False)
        v = r.choice(range(140, 290, 10))
        if lang == 'fr':
            if r.random() < 0.5:
                return [(fr_num(v, swiss) + ' nœuds', 'fr', fr_num(v, swiss) + ' nœuds')]
            return self.digits(str(v), 'fr', allow_group=False) + [('nœuds', 'fr', 'nœuds')]
        return self.digits(str(v), 'en', allow_group=False) + [('knots', 'en', 'knots')]

    def freq(self, lang, swiss, unit=None, readback=False):
        r = self.r
        if unit == 'gnd':
            mhz = 121 if r.random() < 0.8 else 122
        elif unit == 'twr':
            mhz = r.choices([118, 119, 120], weights=[45, 35, 20])[0]
        elif unit == 'ctl':
            mhz = r.randint(124, 136)
        elif unit in ('app', 'dep'):
            mhz = r.randint(119, 135)
        else:
            mhz = r.randint(118, 136)
        # Full European 8.33 kHz / 25 kHz channel space; ACC ('ctl') almost always keeps all 3 decimal digits
        k = r.choice(_CHAN_833)
        if unit == 'ctl' and lang == 'en':
            k2 = k if r.random() < 0.92 else (k.rstrip('0') or '0')
        elif k.endswith('0') and r.random() < 0.45:
            k2 = k.rstrip('0') or '0'
        else:
            k2 = k
        if lang == 'fr':
            dec = r.choice(['décimale', 'décimale', 'décimal', 'virgule'])
            if r.random() < 0.5:
                kk = int(k2) if len(k2) <= 2 else None
                left = fr_num(mhz, swiss)
                right = fr_num(int(k2), swiss) if kk is not None and not k2.startswith('0') else ' '.join(FR_DIG[int(c)] for c in k2)
                return [(f'{left} {dec} {right}', 'fr', f'{left} {dec} {right}')]
            return self.digits(str(mhz), 'fr', allow_group=False) + [(dec, 'fr', dec)] + self.digits(k2, 'fr', allow_group=False)
        if readback:
            dec = r.choices(['', 'decimal', 'point'], weights=[75, 20, 5])[0]
        else:
            dec = r.choices(['decimal', '', 'point'], weights=[68, 25, 7])[0]
        # Pilots frequently drop the leading '1' on European VHF readbacks (e.g. 'three three three nine zero')
        mhz_s = str(mhz)[1:] if (readback and len(k2) == 3 and r.random() < (0.34 if not dec else 0.08)) else str(mhz)
        out = self.digits(mhz_s, 'en', allow_group=False, allow_double=False)
        if dec:
            out.append((dec, 'en', dec))
        return out + self.digits(k2, 'en', allow_group=False, allow_double=False)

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
        if k > 12 and r.random() < 0.25:
            g = k + r.randint(8, 15)
            gs = en_num(g) if r.random() < 0.6 else ' '.join(EN_DIG[int(c)] for c in str(g))
            out += [('gusting', 'en', 'gusting'), (gs, 'en', gs), ('knots', 'en', 'knots')]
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
        return sample_wpt(sc, self.r, p_synth=0.18)

    def wpt_toks(self, sc, lang='en', p_vor=0.14):
        """Return waypoint tokens; in English occasionally a 3-letter NATO-spelled VOR/navaid fix."""
        r = self.r
        if lang == 'en' and r.random() < p_vor:
            code = r.choice(_VOR_3) if r.random() < 0.7 else ''.join(r.choice('abcdefghjklmnopqrstuvwxyz') for _ in range(3))
            return self.letters(code, 'en')
        w = self.wpt(sc)
        return [(w, lang, w)]

    def rate_toks(self, climb=None, compact=False):
        """Return spoken vertical-rate tokens (e.g. 'fifteen hundred or more', 'rate of climb one thousand or more')."""
        r = self.r
        val = r.choice(['one thousand', 'one thousand five hundred', 'fifteen hundred', 'two thousand', 'five hundred', 'two thousand five hundred'])
        cmp = r.choice(['or more', 'or greater'])
        if compact:
            c = r.choice(['bare', 'bare_fpm', 'min', 'rate_of', 'at_rate'])
        else:
            c = r.choice(['bare', 'rate_of', 'rate_fpm', 'min', 'at_rate', 'keep', 'given'])
        if c == 'bare':
            txt = f'{val} {cmp}'
        elif c == 'bare_fpm':
            txt = f'{val} feet per minute {cmp}'
        elif c == 'min':
            txt = r.choice([f'minimum rate {val}', f'rate {val} minimum', f'{val} minimum'])
        elif c == 'at_rate':
            fpm = ' feet per minute' if r.random() < 0.35 else ''
            txt = f'at rate {val}{fpm} {cmp}'
        elif c == 'given':
            txt = 'given rate'
        else:
            kind = 'climb' if climb is True else ('descent' if climb is False else r.choice(['climb', 'descent']))
            if c == 'keep':
                txt = f'keep rate of {kind} {val} {cmp}'
            elif c == 'rate_of':
                fpm = ' feet per minute' if r.random() < 0.3 else ''
                txt = f'rate of {kind} {val}{fpm} {cmp}'
            else:
                txt = f'rate {val} feet per minute {cmp}'
        return [(txt, 'en', txt)]

    def facility(self, sc, key, lang):
        fac = sc['fac'].get(key) or sc['fac'].get('twr')
        name = fac[1] if lang == 'fr' and fac[1] else fac[0]
        if lang == 'en':
            u = Utt('en').w(name)                 # splits local place names into local-language TTS segments
            return u.toks
        return [(name, lang, name)]

    # ----------------------------------------------------------- message builders
    def build(self):
        r = self.r
        # balanced: 50 % French / 50 % English, 50 % controller / 50 % pilot
        lang = 'fr' if r.random() < 0.5 else 'en'
        if lang == 'fr':
            sc = r.choices(SCENARIOS, weights=[s['w'] * s['fr'] for s in SCENARIOS])[0]
        else:
            sc = r.choices(SCENARIOS, weights=[s['w'] * max(1 - s['fr'], 0.35) * SCEN_BOOST.get(s['name'], 1.0) for s in SCENARIOS])[0]
        swiss = sc['swiss'] and r.random() < 0.75
        cs = self.callsign(sc, 'fr' if lang == 'fr' else 'any')
        role = 'atco' if r.random() < 1.0 - P_PILOT else 'pilot'
        u = Utt(lang)
        kind = self._compose(u, sc, cs, lang, role, swiss)
        # code switching / greetings / closings
        loc = _LOC_GREET.get(sc['country'], 'en')
        txt_tokens = u.toks
        _BYE_MARKERS = ('bye', 'good day', 'thank you', 'au revoir', 'merci', 'bon vol', 'tschuess', 'danke', 'gracias', 'grazie', 'ciao', 'adios', 'arrivederci', 'shledanou', 'wiedersehen', 'luego')
        if lang == 'en' and r.random() < GREET_RATE.get(loc, 0.16) * (0.625 if loc == 'fr' else 1.0):
            cur_txt = u.transcript()
            if not any(m in cur_txt for m in _BYE_MARKERS):
                g = r.choice(GREET[loc + '_bye'])
                u.brk().w(g[0], g[1], g[2])
        meta = dict(scenario=sc['name'], lang=lang, role=role, kind=kind, callsign=cs['text'], cs_home=cs['home'], cs_kind=cs['kind'])
        langs = {t[1] for t in u.toks if t[0]}
        meta['code_switch'] = len(langs - {lang}) > 0
        return u, meta

    def _cs(self, u, cs, lang, allow_abbrev=False):
        if allow_abbrev and lang == 'en' and cs.get('short_toks'):
            u.extend(cs['short_toks'](lang))
        else:
            u.extend(cs['toks'](lang))

    def _compose(self, u, sc, cs, lang, role, swiss):
        r = self.r
        fr = lang == 'fr'
        loc = _LOC_GREET.get(sc['country'], 'en')
        if lang == 'en' and r.random() < P_SHORT:
            return self._minimal(u, sc, cs, role)
        if lang == 'en' and r.random() < P_EXCH:
            return self._enroute_exchange(u, sc, cs)
        if lang == 'en' and r.random() < (0.82 if sc.get('acc') else 0.18):
            return self._enroute(u, sc, cs, role)
        opts = ['climb', 'descend', 'heading', 'direct', 'contact', 'land', 'takeoff', 'lineup', 'taxi', 'squawk',
                'approach', 'speed', 'initial', 'clearance', 'traffic', 'short', 'misc']
        if role == 'atco':
            kind = r.choices(opts, weights=[10, 10, 7, 7, 9, 6, 5, 4, 6, 3, 5, 4, 4, 3, 2, 6, 12])[0]
        else:
            kind = r.choices(['readback', 'initial', 'request', 'short', 'report', 'misc'], weights=[42, 14, 11, 16, 9, 8])[0]
        # greeting in local language at start (code switch) for EN
        def maybe_greet_first():
            if role == 'pilot' or r.random() < 0.5:
                if lang == 'en' and r.random() < GREET_RATE.get(loc, 0.14):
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
                choices_en = ['roger', 'go ahead', 'standby', 'say again', 'identified', 'radar contact', 'correct',
                              'readback correct', 'affirm', 'negative', 'thank you', 'good bye', 'bye bye']
                choices_fr = ['reçu', 'parlez', 'attendez', 'répétez', 'identifié', 'contact radar', 'correct',
                              'collationnement correct', 'affirmatif', 'négatif', 'merci', 'au revoir', 'bonne journée']
                u.w(r.choice(choices_fr if fr else choices_en))
            else:
                choices_en = ['roger', 'wilco', 'roger thank you', 'ok thank you', 'say again', 'standby', 'go ahead',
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
                rep = r.choice(['établi', 'établi ils', 'en finale', 'vent arrière', 'prêt au départ', 'piste dégagée',
                                'en vue de la piste', 'stable', 'remise de gaz'])
                u.w(rep)
                if rep == 'stable':
                    u.extend(self.fl('fr', swiss)[0])
                elif rep in ('établi', 'établi ils', 'en finale', 'vent arrière', 'prêt au départ') and r.random() < 0.6:
                    u.extend(self.rwy(sc, 'fr'))
            else:
                rep = r.choice(['established', 'established localizer', 'on final', 'downwind', 'ready for departure',
                                'runway vacated', 'field in sight', 'going around', 'level', 'passing'])
                u.w(rep)
                if rep in ('level', 'passing'):
                    u.extend(self.fl('en', swiss)[0])
                elif rep in ('established', 'established localizer', 'on final', 'downwind', 'ready for departure') and r.random() < 0.6:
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
        if r.random() < 0.25 and kind in ('climb', 'descend', 'heading', 'direct', 'speed', 'approach', 'initial'):
            extra_kinds = [k for k in ('squawk', 'qnh', 'speed', 'direct', 'heading') if k != kind]
            if 'speed' in u.transcript() or 'vitesse' in u.transcript():
                extra_kinds = [k for k in extra_kinds if k != 'speed']
            if extra_kinds:
                u.brk()
                self._instruction(u, r.choice(extra_kinds), sc, lang, swiss, readback=False)
        return kind

    # ------------------------------------------------------------ minimal turns (0.5-2 s), English only
    def _minimal(self, u, sc, cs, role):
        """Short 1-5 word transmissions: callsign-only, bare acks/greetings, bare freq/level/route fragments."""
        r = self.r
        C = lambda abbrev=False: self._cs(u, cs, 'en', allow_abbrev=abbrev)
        P = lambda *o: r.choice(o)
        fac = sc['fac'].get('ctl', sc['fac']['twr'])[0]
        sfac = _short_fac(fac) if r.random() < 0.7 else fac
        if role == 'atco':
            c = P('cs', 'cs_ack', 'cs_q', 'fac', 'bare_ack', 'bare_inst', 'fac_rc')
            if c == 'cs':
                C(abbrev=r.random() < 0.15)
            elif c == 'cs_ack':
                C(abbrev=r.random() < 0.1); u.brk().w(P('roger', 'correct', 'go ahead', 'radar contact', 'identified',
                                                        'thank you', 'bye bye', 'good day', 'standby', 'roger standby',
                                                        'affirm', 'negative', 'check', 'thanks', 'approved'))
            elif c == 'cs_q':
                C(); u.brk().w(P('say again', 'say again callsign', 'confirm', 'how do you read', 'radio check', 'request'))
            elif c == 'fac':
                C(); u.brk().extend(Utt('en').w(sfac).toks)
            elif c == 'bare_ack':
                u.w(P('roger', 'correct', 'standby', 'go ahead', 'welcome', 'approved', 'roger standby', 'affirm bye bye',
                      'thank you', 'call you shortly', 'negative', 'good day'))
            elif c == 'fac_rc':
                if r.random() < 0.6:
                    u.extend(Utt('en').w(_short_fac(fac)).toks).w(P('roger', 'radar contact', 'hello radar contact'))
                else:
                    u.w(P('good morning', 'good afternoon', 'good evening')).w('radar contact')
            else:
                k = P('fl', 'dir', 'sq', 'freq', 'req')
                if k == 'fl':
                    u.w(P('confirm', 'negative cleared', 'climb', 'descend')).extend(self.fl('en', False, 100, 400, allow_bare_level=True)[0])
                elif k == 'dir':
                    u.w(P('and proceed direct', 'proceed', 'direct')).extend(self.wpt_toks(sc, 'en'))
                    if r.random() < 0.3:
                        u.w('then').w(self.wpt(sc))
                elif k == 'sq':
                    u.extend(self.squawk('en'))
                elif k == 'freq':
                    u.w(P('confirm', 'negative', '')).extend(self.freq('en', False, 'ctl', readback=r.random() < 0.4))
                    if r.random() < 0.35:
                        u.w(P('bye bye', 'good bye'))
                else:
                    u.w(P('and report requested flight level', 'confirm requested descent', 'confirm requested level'))
            return 'minimal_atco'
        c = P('cs', 'ack_cs', 'fac_cs', 'cs_ack', 'bare_ack', 'bare_freq', 'bare_rb', 'fac_only')
        if c == 'cs':
            C(abbrev=r.random() < 0.35)
            if r.random() < 0.35:
                u.w(P('bye bye', 'good bye', 'good day', 'thank you'))
        elif c == 'ack_cs':
            u.w(P('roger', 'wilco', 'roger thank you', 'thank you', 'thanks', 'copied', 'affirm', 'negative', 'standby',
                  'good day', 'bye bye', 'will do', 'with you', 'say again')).brk(); C(abbrev=r.random() < 0.3)
        elif c == 'fac_cs':
            u.extend(Utt('en').w(sfac).toks).w(P('', 'hello', 'good morning', 'good evening', 'good afternoon', 'good day')).brk()
            C(abbrev=r.random() < 0.15)
        elif c == 'cs_ack':
            C(abbrev=r.random() < 0.25); u.brk().w(P('roger', 'wilco', 'with you', 'standing by', 'ready', 'go ahead', 'bye bye', 'good bye'))
        elif c == 'bare_ack':
            u.w(P('roger', 'wilco', 'thank you', 'thanks', 'ok', 'affirm', 'negative', 'standby', 'bye bye', 'good bye', 'correction'))
        elif c == 'bare_freq':
            u.extend(self.freq('en', False, 'ctl', readback=True))
            if r.random() < 0.55:
                u.w(P('bye bye', 'good bye', 'bye', 'thank you', 'good day'))
        elif c == 'fac_only':
            u.extend(Utt('en').w(sfac).toks).w(P('', 'hello', 'good morning', 'good evening', 'good afternoon', 'good day'))
        else:
            k = P('dir', 'fl', 'sq', 'inb')
            if k == 'dir':
                u.w(P('direct', 'direct to', 'proceed to')).extend(self.wpt_toks(sc, 'en'))
            elif k == 'inb':
                u.w('inbound').extend(self.wpt_toks(sc, 'en'))
            elif k == 'sq':
                u.extend(self.squawk('en')[1:])
            else:
                u.w(P('climbing', 'descending', '')).extend(self.fl('en', False, 100, 400, allow_bare_level=True)[0])
        return 'minimal_pilot'

    # ------------------------------------------------------------ en-route (ACC) radiotelephony, English only
    def _enroute(self, u, sc, cs, role):
        """Area-control exchanges as heard on a busy European radar sector: bare sector names, radar contact,
        level & rate constraints, 5-/6-digit frequency readbacks, NATO VORs, and informal courtesy talk."""
        r = self.r
        C = lambda abbrev=False: self._cs(u, cs, 'en', allow_abbrev=abbrev)

        def F(lo=60, hi=410, passing=False, bare_prob=0.18):
            t, v = self.fl('en', False, lo, hi, allow_bare_level=True, passing=passing)
            return (t[1:] if r.random() < bare_prob else t), v

        W = lambda: self.wpt(sc)
        WT = lambda p_vor=0.14: self.wpt_toks(sc, 'en', p_vor=p_vor)
        P = lambda *opts: r.choice(opts)
        own = sc['fac'].get('ctl', sc['fac']['twr'])[0]
        nxt = sc.get('nxt') or [sc['fac'].get(k, sc['fac']['twr'])[0] for k in ('app', 'ctl', 'twr')]
        S = lambda name, p_bare=0.72: _short_fac(name) if r.random() < p_bare else name
        own_call = lambda p_bare=0.72: ('prague' if (sc['country'] == 'cz' and r.random() < 0.08) else S(own, p_bare))
        n_min = lambda: P('two', 'three', 'five', 'ten', 'one', 'four', 'fifteen', 'a few')
        tod = P('good morning', 'good afternoon', 'good evening', 'hello', 'good day')
        bye = lambda: P('good bye', 'bye bye', 'bye', 'good day', 'have a nice flight', 'have a nice day', 'see you',
                        'thank you good bye', 'thanks bye', 'nice flight', 'cheers')

        def fac_freq(name, readback=False, p_bare=0.75):
            u.extend(Utt('en').w(S(name, p_bare)).toks)
            if r.random() < 0.9:
                if r.random() < 0.15:
                    u.w('on')
                u.extend(self.freq('en', False, 'ctl', readback=readback))

        def level_clause(climb, passing=False):
            t, v = F(80, 300, passing=passing, bare_prob=0.28) if climb else F(150, 410, passing=passing, bare_prob=0.28)
            lo, hi = (min(v + 10, 410), 410) if climb else (60, max(v - 10, 60))
            lo = (lo // 10) * 10
            hi = (hi // 10) * 10
            t2, v2 = F(lo, hi, bare_prob=0.35) if lo <= hi else (t, v)
            return t, t2

        if role == 'atco':
            sub = r.choices(['level', 'reach', 'route', 'handoff', 'ident', 'expect', 'reqlvl', 'speed', 'traffic',
                             'ride', 'courtesy', 'check'], weights=[15, 9, 13, 18, 18, 6, 5, 4, 4, 2, 4, 7])[0]
            # Occasional greeting before callsign on ident, or callsign-less follow-up on short clearances
            if sub == 'ident' and r.random() < 0.14:
                u.w(P('good morning', 'good afternoon', 'good evening', 'hello')).brk()
                C(); u.brk()
            elif sub in ('level', 'route', 'handoff') and r.random() < 0.10:
                if r.random() < 0.4:
                    u.w(P('roger', 'and'))
            elif sub == 'check' and r.random() < 0.12:
                pass
            else:
                C(abbrev=r.random() < 0.05); u.brk()

            if sub == 'ident':
                f_mode = r.choices(['fac_greet_rc', 'fac_rc', 'greet_fac_rc', 'greet_rc', 'fac_only'],
                                   weights=[38, 32, 12, 14, 4])[0]
                if f_mode == 'fac_greet_rc':
                    u.extend(Utt('en').w(S(own, 0.78)).toks).w(P('hello', 'good morning', 'good afternoon', 'good evening', 'good day', 'morning')).w('radar contact')
                elif f_mode == 'fac_rc':
                    u.extend(Utt('en').w(_short_fac(own)).toks).w(P('radar contact', 'radar contact', 'identified'))
                elif f_mode == 'greet_fac_rc':
                    u.w(P('hello', 'good morning', 'good evening', 'good afternoon')).extend(Utt('en').w(_short_fac(own)).toks).w('radar contact')
                elif f_mode == 'greet_rc':
                    u.w(P('hello', 'good morning', 'good afternoon', 'good evening')).w('radar contact')
                else:
                    id_w = P('identified', 'radar identified', 'go ahead', 'standby')
                    u.extend(Utt('en').w(_short_fac(own) if id_w.startswith('radar') else S(own, 0.7)).toks).w(id_w)
                act = r.choices(['none', 'lvl', 'dir', 'sq', 'sq_lvl', 'standby', 'turn', 'after'],
                                weights=[16, 36, 16, 10, 8, 7, 4, 3])[0]
                if act in ('sq', 'sq_lvl'):
                    u.brk().w(P('', '', 'new')).extend(self.squawk('en'))
                if act in ('lvl', 'sq_lvl'):
                    climb = r.random() < 0.55
                    u.brk().w(P('climb', 'climb to', 'continue climb') if climb else P('descend', 'descend to', 'continue descent')).extend(F()[0])
                    ex = r.random()
                    if ex < 0.15:
                        u.brk().w(P('level by', 'reach level by', 'to be level by')).w(W())
                    elif ex < 0.28:
                        u.brk().extend(self.rate_toks(climb=climb))
                    elif ex < 0.40:
                        u.brk().w(P('and confirm requested cruising level', 'and confirm requested flight level', 'and report requested level'))
                    elif ex < 0.50:
                        u.brk().w(P('proceed direct', 'direct')).extend(WT())
                elif act == 'dir':
                    u.brk().w(P('proceed direct', 'proceed direct to', 'proceed to', 'cleared direct', 'direct', 'direct to')).extend(WT())
                elif act == 'standby':
                    u.brk().w(P('standby for climb', 'standby for further climb', 'standby for descent',
                                'call you for higher shortly standby', "i'll call you back", "i'll call you shortly"))
                elif act == 'turn':
                    deg = P('one zero', 'one five', 'two zero', 'ten', 'fifteen', 'twenty')
                    u.brk().w(P('turn left', 'turn right')).w(deg).w('degrees').w(P('for spacing', 'due traffic', ''))
                elif act == 'after':
                    u.brk().w('after').extend(WT()).w(P('proceed direct', 'direct')).w(W())
                return 'enroute_ident'
            if sub in ('level', 'reach'):
                climb = r.random() < 0.5
                t, _ = F(200, 410) if climb else F(70, 340)
                if sub == 'reach':
                    rm = P('when_ready', 'before_pass', 'level_by', 'cross_at', 'wpt_at')
                    if rm == 'when_ready':
                        u.w('when ready').w(P('descend', 'descend to')).extend(t).brk().w(P('reach level by', 'to be level by', 'level by')).w(W())
                    elif rm == 'before_pass':
                        u.w(P('reach', 'descend to reach', 'climb to reach')).extend(t).w(P('before passing', 'by', 'before', 'abeam')).w(W())
                    elif rm == 'cross_at':
                        u.w('cross').w(W()).w('at').extend(t).w(P('', 'or above', 'or below'))
                    elif rm == 'wpt_at':
                        u.w(P('descend', 'descend to') if not climb else P('climb', 'climb to')).extend(t).brk().w(W()).w('at level')
                    else:
                        u.w(P('climb', 'climb to') if climb else P('descend', 'descend to')).extend(t).brk()
                        rw = P('to reach', 'reach', 'to be level', 'level by', 'to be level at')
                        u.w(rw)
                        if rw in ('to reach', 'reach', 'to be level'):
                            if r.random() < 0.4:
                                u.extend(t[1:] if rw == 'to be level' else t)
                            u.w(P('by', 'before', 'at', 'abeam'))
                        u.w(W()).w(P('', '', 'or above', 'or below', 'at the latest'))
                    return 'enroute_reach'
                u.w(P('climb', 'climb to', 'continue climb', 'climb now') if climb else
                    P('descend', 'descend to', 'continue descent', 'descend now'))
                u.extend(t)
                ex = r.random()
                if ex < 0.30:
                    u.brk().extend(self.rate_toks(climb=climb))
                elif ex < 0.44:
                    u.brk().w(P('expedite', 'when ready', 'now', 'no rate restriction', 'at your discretion',
                                'level change at pilots discretion', 'initially', 'due traffic', 'for separation',
                                'stop climb at' if climb else 'stop descent at'))
                    if u.toks[-1][0].startswith('stop'):
                        u.extend(F()[0])
                elif ex < 0.56:
                    u.brk().w('and contact'); fac_freq(r.choice(nxt))
                    if r.random() < 0.5:
                        u.brk().w(bye())
                elif ex < 0.64:
                    u.brk().extend(self.squawk('en'))
                elif ex < 0.72:
                    u.brk().w(P('direct', 'proceed direct', 'proceed to')).extend(WT())
                elif ex < 0.78 and not climb:
                    u.brk().w('speed').extend(self.speed('en', False))
                elif ex < 0.86:
                    u.brk().w('report').w(P('reaching', 'passing', 'leaving', 'approaching')).extend(F()[0])
                return 'enroute_level'
            if sub == 'route':
                c = P('direct', 'proceed_to', 'after', 'present', 'own', 'turn', 'resume', 'track', 'direct_handoff')
                if c == 'direct':
                    u.w(P('proceed direct', 'proceed direct to', 'cleared direct', 'direct', 'direct to', 'route direct', 'continue direct',
                          'when able direct', 'fly direct')).extend(WT())
                    if r.random() < 0.28:
                        u.w(P('then', 'and then', 'after that')).w(W())
                    elif r.random() < 0.08:
                        w = W()
                        if w.isalpha() and len(w) == 5:
                            u.brk().w(w).extend(self.letters(w, 'en'))
                elif c == 'proceed_to':
                    u.w(P('proceed to', 'proceed to', 'proceed')).extend(WT(p_vor=0.25))
                    if r.random() < 0.25:
                        u.w('then').w(W())
                elif c == 'direct_handoff':
                    u.w(P('proceed direct', 'direct', 'proceed to')).extend(WT()).brk()
                    u.w(P('contact', 'and contact')); fac_freq(r.choice(nxt))
                    if r.random() < 0.5:
                        u.brk().w(bye())
                elif c == 'after':
                    u.w(P('after', 'after passing')).extend(WT()).w(P('direct', 'proceed direct', 'proceed to', 'route direct')).w(W())
                elif c == 'present':
                    u.w(P('continue present heading', 'fly present heading', 'maintain present heading', 'continue on present course',
                          'continue present course', 'report heading', 'report your heading'))
                    if r.random() < 0.25:
                        u.w(P('due traffic', 'for spacing'))
                elif c == 'own':
                    ow = P('resume own navigation', 'own navigation', 'resume own navigation direct', 'resume navigation direct')
                    u.w(ow)
                    if ow.endswith('direct'):
                        u.extend(WT())
                elif c == 'turn':
                    u.w(P('turn left', 'turn right'))
                    if r.random() < 0.55:
                        if r.random() < 0.45:
                            u.w('by')
                        u.w(P('ten', 'twenty', 'fifteen', 'thirty', 'five', 'one zero', 'one five', 'two zero')).w('degrees')
                    else:
                        u.w(P('heading', 'radar heading')).extend(self.heading('en')[0])
                    tv = P('', 'due traffic', 'for spacing', 'for separation', 'vectoring for', '')
                    if tv:
                        u.w(tv)
                    if tv == 'vectoring for':
                        u.w(P('ils approach runway', 'separation')).w(P('two four', 'zero six', ''))
                elif c == 'resume':
                    u.w('when able').w(P('direct', 'proceed direct', 'proceed to', 'resume own navigation direct')).extend(WT())
                else:
                    u.w(P('fly heading', 'continue heading', 'radar heading')).extend(self.heading('en')[0]).w(P('', 'and report', 'until advised'))
                return 'enroute_route'
            if sub == 'handoff':
                pre = r.random()
                if pre < 0.14:
                    u.w(P('when passing', 'leaving', 'reaching')).extend(F()[0])
                elif pre < 0.24:
                    u.w(P('for higher level', 'for further climb', 'for further descent', 'for descent'))
                    if r.random() < 0.5:
                        fac_freq(r.choice(nxt))
                        if r.random() < 0.6:
                            u.brk().w(bye())
                        return 'enroute_handoff'
                hm = r.random()
                if hm < 0.08:
                    u.w('call me on').extend(self.freq('en', False, 'ctl'))
                elif hm < 0.14:
                    u.w('check it with'); fac_freq(r.choice(nxt))
                elif hm < 0.22:
                    fac_freq(r.choice(nxt))                             # bare '<fac> <freq>' without 'contact'
                else:
                    u.w(P('contact', 'contact', 'contact', 'call', 'now contact', 'monitor'))
                    fac_freq(r.choice(nxt))
                if r.random() < 0.65:
                    u.brk().w(bye())
                return 'enroute_handoff'
            if sub == 'expect':
                em = r.random()
                if em < 0.22:
                    u.extend(F(250, 410)[0]).w(P('is not available due to traffic', 'is not available due to slower traffic in front',
                                                 'is occupied due to opposite traffic', 'with delay because of crossing traffic'))
                elif em < 0.40:
                    u.w(P('next climb in', 'expect higher in', 'further climb in')).w(n_min()).w('minutes')
                elif em < 0.55:
                    u.w("i'll send you in").w(P('one or two', 'two or three', 'a few')).w('minutes to').extend(Utt('en').w(S(r.choice(nxt), 0.85)).toks).w(P('and you will be released', ''))
                elif em < 0.68:
                    u.w('you may expect').extend(self.rwy(sc, 'en'))
                else:
                    u.w(P('maintain', 'maintain', 'continue at', 'stay at')).extend(F()[0]).brk()
                    ew = P('in', 'in about', 'after', 'in approximately')
                    u.w(P('expect higher', 'expect lower', 'expect higher level', 'expect descent', 'expect climb', 'higher level',
                          'further climb', 'further descent')).w(ew)
                    if ew == 'after':
                        u.w(W())
                    else:
                        u.w(n_min()).w('minutes')
                    if r.random() < 0.35:
                        u.w(P('due traffic', 'due crossing traffic', 'because of traffic', 'i will call you back', "i'll call you back", 'call you shortly'))
                return 'enroute_expect'
            if sub == 'reqlvl':
                rq = P('say requested level', 'what is your requested level', 'what is your requested cruising level',
                       'confirm requested cruising level', 'confirm requested flight level', 'say your requested flight level',
                       'is flight level', 'confirm requested level', 'what is your final level', 'say cruising level',
                       'report requested flight level', 'request your cruising level')
                if rq == 'is flight level':
                    u.w('is').extend(F(200, 410, bare_prob=0.0)[0]).w(P('acceptable', 'available for you', 'ok for you'))
                else:
                    u.w(rq)
                return 'enroute_reqlvl'
            if sub == 'speed':
                if r.random() < 0.25:
                    u.extend(self.rate_toks(climb=None))
                    return 'enroute_speed'
                u.w(P('maintain', 'keep', 'reduce', 'increase', 'speed')).extend(self.speed('en', False))
                u.w(P('or greater', 'or more', 'or less', 'or above', '', 'until further advised'))
                if r.random() < 0.35:
                    u.brk().w(P('high speed approved', 'no speed restriction', 'speed your discretion', 'resume normal speed',
                                'maintain maximum speed', 'reduce minimum clean speed'))
                return 'enroute_speed'
            if sub == 'traffic':
                u.w(P('traffic information', 'traffic', 'for your information traffic', 'traffic is')).w(
                    P('one', 'two', 'ten', 'eleven', 'twelve', 'three', 'nine')).w("o'clock").w(
                    P('ten', 'five', 'fifteen', 'twenty', 'eight')).w(P('miles', 'nautical miles')).w(
                    P('opposite direction', 'crossing left to right', 'crossing right to left', 'same direction', 'converging'))
                u.w(P('one thousand feet above', 'one thousand feet below', 'climbing', 'descending', '')).brk()
                if r.random() < 0.5:
                    u.w(P('a boeing seven three seven', 'an airbus three twenty', 'a heavy', 'an embraer', 'a light aircraft',
                          'a boeing seven seven seven', 'an airbus three thirty'))
                u.w(P('report in sight', 'report traffic in sight', '', 'no reported traffic', 'not a factor'))
                return 'enroute_traffic'
            if sub == 'ride':
                u.w(P('how is the ride', 'report ride quality', 'any turbulence', 'how is the ride at your level',
                      'previous traffic reported moderate turbulence', 'expect light turbulence', 'how is the ride quality',
                      'any problems with the weather', 'deviation approved', 'deviation left approved report back on track',
                      'deviation right approved', 'report clear of weather'))
                if r.random() < 0.3:
                    u.extend(F()[0])
                return 'enroute_ride'
            if sub == 'courtesy':
                u.w(P('thank you very much', "you're welcome", 'welcome', 'no problem', 'thank you for your cooperation',
                      'sorry for the delay', 'sorry about that', 'thanks for your help', "that's correct", "it's correct",
                      'yes', 'yes sir', 'ok', 'roger that', 'yeah', "that's fine", 'no change', 'no news',
                      'unfortunately not', 'not yet', 'maybe later', 'later', 'approved'))
                if r.random() < 0.3:
                    u.brk().w(bye())
                return 'enroute_courtesy'
            # check / short ATC replies
            ch = P('check', 'roger', 'roger standby', 'copied', 'thank you', 'standby', 'standby for climb', 'stand by for higher',
                   'call you back', "i'll call you back", 'call you shortly', 'say again', 'say again your callsign',
                   'check your radio please', 'confirm it was', 'correction', 'disregard', 'affirm', 'negative',
                   'unable due traffic', 'unable at the moment', 'no higher level available', 'squawk ident', 'new squawk',
                   'recycle squawk', 'check squawk', 'confirm squawk', 'say heading', 'say speed', 'say present level',
                   'confirm level', 'radio check', 'read you five', 'loud and clear', 'say again please', 'go ahead', 'pass your message')
            if ch in ('recycle squawk', 'confirm squawk', 'new squawk') or (ch == 'check squawk' and r.random() < 0.5):
                if ch == 'new squawk':
                    u.w('new')
                u.extend(self.squawk('en'))
            elif ch == 'confirm it was':
                u.toks.clear(); u.w('confirm it was'); C()
            else:
                u.w(ch)
            return 'enroute_check'

        # ---------------------------------------------------------------- pilot side
        # check-ins are ~1 in 4 pilot turns on a busy sector (dev coverage audit: 10 % of all turns open with 'praha')
        sub = r.choices(['initial', 'reach', 'readback', 'request', 'reply', 'report', 'bye', 'ride'],
                        weights=[30, 6, 32, 11, 9, 9, 9, 4])[0]
        if sub == 'initial':
            gm = r.choices(['fac_greet_cs', 'fac_cs_greet', 'greet_fac_cs', 'fac_cs', 'cs_only'],
                           weights=[52, 12, 10, 18, 8])[0]
            fac_s = own_call(0.70) if r.random() < 0.85 else S(r.choice(nxt), 0.70)
            if gm == 'fac_greet_cs':
                u.extend(Utt('en').w(fac_s).toks).w(P('good morning', 'good afternoon', 'good evening', 'good day', 'hello', 'hello')).brk(); C(); u.brk()
            elif gm == 'fac_cs_greet':
                u.extend(Utt('en').w(fac_s).toks); C(); u.w(P('good morning', 'good evening', 'good afternoon', 'good day')).brk()
            elif gm == 'greet_fac_cs':
                u.w(P('hello', 'good morning', 'good evening', 'good afternoon')).extend(Utt('en').w(fac_s).toks).brk(); C(); u.brk()
            elif gm == 'fac_cs':
                u.extend(Utt('en').w(fac_s).toks).brk(); C(); u.brk()
            else:
                C(); u.brk()
            st = P('level', 'climb', 'descent', 'passing', 'out_of', 'approaching', 'checking_in')
            if st == 'checking_in':
                u.w('checking in')
                if r.random() < 0.45:
                    u.extend(F(100, 410, bare_prob=0.15)[0])
            elif st == 'level':
                lw = P('', 'maintaining', 'is', 'cruising', 'cruising level', 'at', 'we are at', "we're at", 'with you at', 'we are maintaining')
                if lw:
                    u.w(lw)
                u.extend(F(100, 410, bare_prob=(1.0 if lw.endswith('level') else 0.12))[0])
            elif st == 'out_of':
                t, t2 = level_clause(r.random() < 0.65, passing=True)
                u.w('out of').extend(t).w(P('climbing', 'descending', 'for', '')).extend(t2)
            elif st == 'approaching':
                if r.random() < 0.55:
                    u.w('approaching').w(W()).extend(F(100, 410, bare_prob=0.15)[0])
                else:
                    t, _ = F(100, 410, bare_prob=0.2)
                    u.w('approaching').extend(t)
            else:
                if st in ('climb', 'descent'):
                    u.w(P('climbing', 'climbing to', 'climbing up to', 'passing') if st == 'climb' else P('descending', 'descending to', 'passing'))
                else:
                    u.w(st)
                t, t2 = level_clause(st != 'descent' and r.random() < 0.6, passing=(st == 'passing'))
                u.extend(t)
                if st in ('passing', 'climb', 'descent') and r.random() < 0.65:
                    u.w(P('for', 'to', 'climbing', 'descending')).extend(t2)
            if r.random() < 0.55:
                u.brk().w(P('inbound', 'inbound', 'direct', 'proceeding direct', 'on course', 'on course to',
                            'approaching', 'to', 'routing direct', 'heading to')).extend(WT())
            if r.random() < 0.14:
                u.brk().w('squawking').extend(self.squawk('en')[1:])
            if r.random() < 0.16:
                rq_w = P('requesting', 'request', 'requested level', 'looking for', "and we're requesting")
                u.brk().w(rq_w).extend(F(250, 410, bare_prob=(1.0 if rq_w.endswith('level') else 0.3))[0])
                if rq_w == 'looking for' and r.random() < 0.4:
                    u.w('final')
            return 'enroute_initial'
        if sub == 'reach':
            rm = P('reach_by', 'level_by', 'to_be_at', 'cross_at', 'on_wpt')
            if rm == 'level_by':
                u.extend(F(100, 400, bare_prob=0.25)[0]).w(P('level by', 'to be level by')).w(W())
            elif rm == 'to_be_at':
                u.w(P('descending', 'climbing', 'descend', 'climb')).extend(F(100, 400, bare_prob=0.2)[0]).w(P('to be level at', 'to be level by', 'level by')).w(W())
            elif rm == 'cross_at':
                u.w('cross').w(W()).w('at').extend(F(100, 400, bare_prob=0.2)[0])
            elif rm == 'on_wpt':
                u.w(P('descending', 'descend')).extend(F(100, 400, bare_prob=0.15)[0]).w(P('on', '')).w(W()).w('at level')
            else:
                u.w(P('climb to reach', 'descend to reach', 'climbing to reach', 'descending to reach', 'to reach', 'reach'))
                u.extend(F(100, 400, bare_prob=0.2)[0]).w(P('by', 'by', 'before', 'before passing')).w(W())
            if r.random() < 0.8:
                u.brk(); C(abbrev=r.random() < 0.25)
            if r.random() < 0.15:
                u.w(P('wilco', 'will do', 'we will try'))
            return 'enroute_reach_rb'
        if sub == 'readback':
            c = r.choices(['freq_bare', 'contact', 'lvl', 'rate', 'dir', 'sq', 'own', 'present', 'turn', 'expect'],
                          weights=[26, 8, 24, 6, 13, 5, 4, 4, 5, 5])[0]
            if c == 'freq_bare':
                # Real ACC pilot readback: bare 5- or 6-digit frequency, optional bye/thank-you before OR after callsign
                if r.random() < 0.14:
                    u.w(P('roger', 'over', 'down', 'ok'))
                if r.random() < 0.20:
                    u.extend(Utt('en').w(S(r.choice(nxt), 0.85)).toks)
                u.extend(self.freq('en', False, 'ctl', readback=True))
                if r.random() < 0.12:
                    u.extend(Utt('en').w(S(r.choice(nxt), 0.85)).toks)
                bye_before = r.random() < 0.28
                if bye_before:
                    u.w(P('good bye', 'bye bye', 'good day', 'thank you', 'thanks', 'servus'))
                if r.random() < 0.82:
                    u.brk(); C(abbrev=r.random() < 0.22)
                if not bye_before and r.random() < 0.55:
                    u.w(P('good bye', 'bye bye', 'bye', 'good day', 'thank you', 'thank you bye'))
                return 'enroute_readback'
            front = r.random() < 0.20
            if front:
                C(abbrev=r.random() < 0.15); u.brk()
            if c == 'lvl':
                u.w(P('climb', 'climbing', 'climb to', 'descend', 'descending', 'descend to', 'descending to', 'maintain', 'maintaining',
                      'stop climb at', 'stop descent at', 'leaving', 'down to', 'up to', '')).extend(F(100, 410, bare_prob=0.32)[0])
                ex = r.random()
                if ex < 0.22:
                    u.extend(self.rate_toks(compact=True))
                elif ex < 0.34:
                    u.w(P('now', 'expedite', 'when ready', 'at our discretion', 'and keeping higher speed'))
                elif ex < 0.44:
                    u.w('and request').extend(F(250, 410, bare_prob=0.25)[0]).w(P('', 'please'))
                elif ex < 0.52:
                    u.w('and').extend(Utt('en').w(S(r.choice(nxt), 0.85)).toks).extend(self.freq('en', False, 'ctl', readback=True))
                elif ex < 0.58:
                    u.w('and').extend(self.squawk('en'))
            elif c == 'rate':
                if r.random() < 0.35:
                    u.w(P('roger', 'yes', 'affirm'))
                u.extend(self.rate_toks(compact=True))
            elif c == 'dir':
                dw = P('direct', 'direct to', 'proceeding direct', 'proceed direct', 'proceed to', 'proceed', 'proceeding', 'cleared direct', 'after')
                u.w(dw).extend(WT(p_vor=0.22))
                if dw == 'after' or r.random() < 0.20:
                    u.w(P('direct', 'then', 'then direct')).w(W())
            elif c == 'sq':
                u.w(P('squawk', 'recycle squawk', '')).extend(self.squawk('en')[1:])
            elif c == 'contact':
                u.w(P('contact', '', 'over to', 'switching to', 'going to')); fac_freq(r.choice(nxt), readback=True)
                if r.random() < 0.5:
                    u.brk().w(bye())
            elif c == 'own':
                u.w(P('resume own navigation', 'own navigation', 'resuming own navigation direct', 'own navigation to'))
                if r.random() < 0.6:
                    u.extend(WT())
            elif c == 'present':
                u.w(P('continue present heading', 'present heading', 'maintaining present heading', 'present course', 'continue on present course'))
            elif c == 'turn':
                tw = P('left', 'right', 'turning left', 'turning right', 'radar heading')
                u.w(tw)
                if tw == 'radar heading':
                    u.extend(self.heading('en')[0])
                elif r.random() < 0.45:
                    u.w(P('one zero', 'one five', 'two zero', 'ten', 'fifteen', 'twenty', 'by ten', 'by twenty')).w('degrees')
                else:
                    u.w('heading').extend(self.heading('en')[0])
            else:
                u.w(P('maintaining', 'maintain', 'stay at')).extend(F()[0]).w(P('expect higher', 'expect lower', 'and expect descent', 'copied', ''))
            if not front and r.random() < 0.85:
                u.brk(); C(abbrev=r.random() < 0.22)
            if r.random() < 0.16:
                u.w(P('thank you', 'thanks', 'thanks a lot', 'thank you sir', 'good bye', 'bye bye'))
            return 'enroute_readback'
        if sub == 'request':
            front = r.random() < 0.45
            if front:
                C(abbrev=r.random() < 0.1); u.brk()
            c = P('lvl', 'looking', 'desc', 'dir', 'wx', 'stay', 'freq')
            if c == 'looking':
                u.w(P('looking for', "we're looking for", 'we are looking for')).extend(F(250, 410, bare_prob=0.35)[0])
                u.w(P('final', 'at the moment', 'when able', ''))
            elif c == 'lvl':
                lw = P('request', 'requesting', 'request to climb', "we're requesting", 'we are requesting', 'we would like', "we'd like",
                       'request climb to', 'could we get', 'is it possible to get', 'requesting higher', 'request higher',
                       'when able request', 'our requested level is', 'requested level is')
                u.w(lw).extend(F(250, 410, bare_prob=(0.6 if 'level' in lw else 0.25))[0])
                if r.random() < 0.35:
                    u.w(P('when able', 'if possible', 'if available', 'due to turbulence', 'due turbulence', 'please', 'for performance'))
            elif c == 'desc':
                u.w(P('request descent', 'ready for descent', 'commencing descent', 'we are ready for descent', "we're ready for descent",
                      'request lower', 'requesting lower', 'request descent when able', 'request lower due to turbulence'))
            elif c == 'dir':
                if r.random() < 0.2:
                    u.w(P('any direct route', 'any shortcut available'))
                else:
                    u.w(P('request direct', 'requesting direct', 'could we get direct', 'any chance of direct', 'any chance direct',
                          'is it possible to go direct', 'request direct to')).extend(WT()).w(P('', 'please', 'if possible', 'for our flight plan'))
            elif c == 'wx':
                u.w(P('request', 'requesting')).w(P('ten', 'twenty', 'fifteen', 'one zero', 'two zero')).w('degrees').w(P('left', 'right')).w(
                    P('due weather', 'due to weather', 'to avoid weather', 'for weather'))
            elif c == 'stay':
                u.w(P('we would like to stay at', "we'd like to stay at", 'we prefer to stay at', 'request to maintain')).extend(F(200, 410)[0])
            else:
                u.w(P('request frequency change', 'request to leave the frequency for a minute', 'request to switch to company for a minute',
                      'can we change frequency'))
            if not front and r.random() < 0.85:
                u.brk(); C(abbrev=r.random() < 0.2)
            return 'enroute_request'
        if sub == 'reply':
            last = P('yes', 'yes sir', 'yeah', 'affirm', 'affirmative', 'negative', 'no', 'no sir', "that's correct", "that's right", 'correct',
                     'we are', "we're", 'i am', "i'm", 'it is', "it's", 'not yet', 'sorry', 'sorry say again', 'please say again', 'say again please',
                     'sorry we missed that', 'sorry can you repeat', 'understood', 'copied', 'copied that', 'copy that', 'roger that', 'ok')
            u.w(last)
            if last in ('we are', "we're", 'i am', "i'm", 'it is', "it's") or r.random() < 0.3:
                c = P('lvl', 'hdg', 'dir', 'spd', 'req')
                if c == 'lvl':
                    lw = P('at', 'maintaining', 'climbing', 'descending', 'passing', '')
                    if lw:
                        u.w(lw)
                    u.extend(F()[0])
                elif c == 'hdg':
                    u.w(P('on heading', 'heading', 'radar heading', 'flying heading')).extend(self.heading('en')[0])
                elif c == 'dir':
                    u.w(P('direct', 'direct to', 'proceeding direct', 'on course to', 'inbound')).extend(WT())
                elif c == 'spd':
                    u.extend(self.speed('en', False))
                else:
                    rw = P('requested level', 'our requested level is', 'final level', 'looking for')
                    u.w(rw).extend(F(250, 410, bare_prob=(1.0 if rw.endswith('level') else 0.35))[0])
            if r.random() < 0.85:
                u.brk(); C(abbrev=r.random() < 0.2)
            return 'enroute_reply'
        if sub == 'report':
            if r.random() < 0.65:
                C(abbrev=r.random() < 0.15); u.brk()
            rw = P('approaching', 'reaching', 'leaving', 'passing', 'maintaining', 'now at', 'we are level', 'we are now at', '')
            if rw:
                u.w(rw)
            u.extend(F(100, 410, passing=(rw in ('passing', 'leaving')), bare_prob=(1.0 if rw.endswith('level') else 0.2))[0])
            if r.random() < 0.35:
                u.w(P('for', 'climbing', 'descending')).extend(F(100, 410, bare_prob=0.3)[0])
            if r.random() < 0.30:
                u.brk().w(P('direct', 'inbound', 'approaching', 'on course', 'abeam', 'overhead')).extend(WT())
            return 'enroute_report'
        if sub == 'ride':
            if r.random() < 0.5:
                C(); u.brk()
            u.w(P('ride is smooth', "it's smooth", 'smooth ride', 'light turbulence', 'light to moderate turbulence', 'occasional light chop',
                  "it's a bit bumpy", 'moderate turbulence', 'due to light turbulence up here', 'experiencing turbulence request lower',
                  'some light chop', 'no turbulence', 'quite smooth here', 'the ride is good', 'ride quality is good', 'continuous light turbulence'))
            if r.random() < 0.3:
                u.w(P('at', 'here at')).extend(F()[0])
            if r.random() < 0.5:
                u.brk(); C(abbrev=r.random() < 0.2)
            return 'enroute_ride'
        # bye / courtesy
        u.w(P('thank you very much', 'thanks a lot', 'thank you', 'thanks', 'many thanks', 'thank you for your help', 'thanks for the shortcut',
              'thanks for the direct', 'ok', 'roger', 'copied', 'wilco', 'will do', "we'll call you back", 'we will call you',
              'we will report', 'standing by', 'looking', 'traffic in sight', 'negative contact', 'looking out'))
        if r.random() < 0.6:
            u.brk().w(bye())
        if r.random() < 0.85:
            u.brk(); C(abbrev=r.random() < 0.25)
        return 'enroute_bye'

    # ------------------------------------------------------------ paired two-speaker ACC exchange, English only
    def _enroute_exchange(self, u, sc, cs):
        """Back-to-back ATCO + pilot (or pilot + ATCO) ACC exchange within one transmission window (PIAT)."""
        r = self.r
        C = lambda abbrev=False: self._cs(u, cs, 'en', allow_abbrev=abbrev)
        F = lambda lo=100, hi=410, bp=0.2: (lambda t: (t[1:] if r.random() < bp else t))(self.fl('en', False, lo, hi, allow_bare_level=True)[0])
        P = lambda *opts: r.choice(opts)
        own_full = sc['fac'].get('ctl', sc['fac']['twr'])[0]
        own_bare = _short_fac(own_full)
        nxt_list = sc.get('nxt') or [sc['fac'].get(k, sc['fac']['twr'])[0] for k in ('app', 'ctl', 'twr')]
        nxt_fac = _short_fac(r.choice(nxt_list)) if r.random() < 0.8 else r.choice(nxt_list)
        tod = P('good morning', 'good afternoon', 'good evening', 'hello')
        mode = r.choices(['ident_climb', 'handoff_rb', 'checkin_ident', 'req_reply', 'climb_rb', 'squawk_rb', 'direct_rb', 'reqlvl_qa'],
                         weights=[22, 18, 14, 14, 12, 8, 7, 5])[0]
        if mode == 'ident_climb':
            fl_t = self.fl('en', False, 200, 400, allow_bare_level=False)[0]
            fl_rb = fl_t[1:] if r.random() < 0.35 else ([('level', 'en', 'level')] + fl_t[1:] if r.random() < 0.35 else fl_t)
            act = P('climb', 'descend')
            g = P('', tod)
            fac_id = (own_full if r.random() < 0.2 else own_bare) if g else own_bare
            C(); u.brk().extend(Utt('en').w(fac_id).toks).w(g).w('radar contact').w(act).extend(fl_t).brk()
            rb_v = P(act, act + 'ing', '')
            if rb_v:
                u.w(rb_v)
            u.extend(fl_rb)
            if r.random() < 0.25:
                u.w('looking for').extend(F(320, 410, bp=0.5)).w(P('final', ''))
            else:
                u.brk(); C(abbrev=r.random() < 0.25)
        elif mode == 'handoff_rb':
            fq_at = self.freq('en', False, 'ctl', readback=False)
            dig_toks = [t for t in fq_at if t[0] not in ('decimal', 'point')]
            if len(dig_toks) == 6 and r.random() < 0.30:
                fq_rb = dig_toks[1:]
            elif r.random() < 0.75:
                fq_rb = dig_toks
            else:
                fq_rb = fq_at
            C(); u.brk().w('contact').extend(Utt('en').w(nxt_fac).toks).extend(fq_at).w(P('good bye', 'good day', 'bye bye', '')).brk()
            u.extend(fq_rb).brk(); C(abbrev=r.random() < 0.25)
        elif mode == 'checkin_ident':
            fl1 = F(200, 380, bp=0.25)
            u.extend(Utt('en').w(own_bare if r.random() < 0.8 else own_full).toks).w(P(tod, '')).brk(); C(); u.brk()
            u.w(P('climbing', 'descending', '')).extend(fl1).brk()
            g2 = P('hello', tod, '')
            C(); u.brk().extend(Utt('en').w(own_bare if not g2 else (own_full if r.random() < 0.2 else own_bare)).toks).w(g2).w('radar contact')
            if r.random() < 0.55:
                u.w(P('climb', 'climb to', 'descend', 'descend to')).extend(F(220, 400, bp=0.05))
        elif mode == 'req_reply':
            fl_req = self.fl('en', False, 280, 410, allow_bare_level=True)[0]
            front = r.random() < 0.45
            if front:
                C(); u.brk()
            u.w(P('request', 'requesting', 'looking for', "we're looking for")).extend(fl_req).w(P('if available', 'at the moment', 'please', ''))
            if not front and r.random() < 0.7:
                u.brk(); C(abbrev=r.random() < 0.2)
            u.brk()
            rep = P('affirm', 'standby', 'roger')
            if rep == 'affirm':
                u.w('affirm').w(P('climb', 'descend')).extend(fl_req)
            elif rep == 'standby':
                u.w(P('roger standby', 'standby'))
            else:
                u.w('roger')
        elif mode == 'climb_rb':
            fl_t = self.fl('en', False, 200, 400, allow_bare_level=False)[0]
            fl_rb = fl_t[1:] if r.random() < 0.35 else ([('level', 'en', 'level')] + fl_t[1:] if r.random() < 0.35 else fl_t)
            act = P('climb', 'descend')
            C(); u.brk().w(act).extend(fl_t).brk()
            if r.random() < 0.45:
                C(abbrev=r.random() < 0.25); u.w(P('thank you', '')).w(P(act, act + 'ing')).extend(fl_rb)
            else:
                u.w(P(act, act + 'ing')).extend(fl_rb).brk(); C(abbrev=r.random() < 0.25)
        elif mode == 'squawk_rb':
            sq = self.squawk('en')
            C(); u.brk().w(P('hello', '')).w('radar contact').extend(sq).brk()
            u.extend(sq[1:]).brk(); C(abbrev=r.random() < 0.2)
        elif mode == 'direct_rb':
            wt = self.wpt_toks(sc, 'en', p_vor=0.35)
            C(); u.brk().w(P('proceed direct', 'proceed to', 'direct to')).extend(wt).brk()
            u.w(P('direct', 'direct to')).extend(wt).brk(); C(abbrev=r.random() < 0.25)
            if r.random() < 0.3:
                u.w('thank you')
        else:
            C(); u.brk().w(P('what is your requested cruising level', 'confirm requested cruising level')).brk()
            C(); u.w('request').extend(F(300, 410, bp=0.5))
        return 'enroute_exchange'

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
                c = r.choice(['traffic in sight', 'looking out for traffic', 'looking out for number one',
                              'confirm cleared to land', 'unable', 'say again the frequency',
                              'request touch and go', 'runway vacated', 'ready for departure', 'request vacate right',
                              'number two', 'with you', 'request frequency change', 'turbulence request higher level',
                              'pan pan pan pan requesting priority approach', 'minimum fuel requesting direct approach'])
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
                if u.toks[-1][0].endswith('piste'):
                    u.extend(self.rwy(sc, 'fr')[1:])
                elif not u.toks[-1][0].endswith('position'):
                    u.extend(self.rwy(sc, 'fr'))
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
                u.toks = [(w, l, re.sub(r'\bils\b', 'i l s', re.sub(r'\brnp\b', 'r n p', t))) for (w, l, t) in u.toks]
            elif c == 'startup':
                u.w(r.choice(['mise en route approuvée', 'repoussage approuvé face au sud', 'repoussage approuvé face au nord', 'mise en route et repoussage approuvés']))
                if r.random() < 0.5: u.brk().extend(self.qnh('fr', swiss))
            else:
                f1, v1 = self.fl('fr', swiss)
                f2, v2 = self.fl('fr', swiss)
                while v2 == v1:
                    f2, v2 = self.fl('fr', swiss)
                u.w('montez').extend(f1).w('correction').extend(f2)
            return
        if c == 'report':
            u.w(r.choice(['report final', 'report downwind', 'report established', 'report position', 'report field in sight', 'report on base']))
            if r.random() < 0.5: u.extend(self.rwy(sc, 'en'))
        elif c == 'join':
            u.w(r.choice(['join right hand downwind', 'join left hand downwind', 'join final', 'join base'])).extend(self.rwy(sc, 'en'))
            if r.random() < 0.5: u.brk().w('report downwind')
        elif c == 'follow':
            u.w(r.choice(['number two', 'number three'])).brk().w(r.choice(['follow the traffic on final', 'traffic on short final', 'follow the airbus on final']))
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
            elif u.toks[-1][0].endswith('via') or r.random() < 0.6:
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
            u.toks = [(w, l, re.sub(r'\bils\b', 'I L S', re.sub(r'\brnp\b', 'R N P', t))) for (w, l, t) in u.toks]
        elif c == 'startup':
            u.w(r.choice(['start up approved', 'push back approved facing south', 'push back approved facing north', 'push and start approved']))
            if r.random() < 0.5: u.brk().extend(self.qnh('en', swiss))
        else:
            mode = r.choice(['corr', 'corr', 'blocked', 'pan', 'fuel'])
            if mode == 'corr':
                f1, v1 = self.fl('en', swiss)
                f2, v2 = self.fl('en', swiss)
                while v2 == v1:
                    f2, v2 = self.fl('en', swiss)
                sep = r.choice(['correction', 'correction', 'disregard maintain'])
                u.w('climb').extend(f1).w(sep).extend(f2)
            elif mode == 'blocked':
                u.toks.clear()
                u.w(r.choice(['blocked say again', 'two stations transmitting say again', 'station calling say again callsign']))
            elif mode == 'pan':
                u.w(r.choice(['roger pan pan cleared direct final', 'roger pan pan priority approach approved']))
            else:
                u.w(r.choice(['roger minimum fuel no delay expected', 'roger minimum fuel cleared direct final']))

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
                if not rb and r.random() < 0.04:
                    u.hes(r.choice(['uh', 'er']))
                u.extend(self.fl('en', swiss, allow_bare_level=True)[0] if r.random() < 0.8 else self.altitude('en', swiss)[0])
                if not rb and r.random() < 0.15:
                    u.brk().extend(self.rate_toks(climb=True) if r.random() < 0.7 else [('expedite climb', 'en', 'expedite climb')])
        elif kind == 'descend':
            if fr:
                u.w(r.choice(['descendons', 'on descend', 'descente']) if rb else r.choice(['descendez', 'descendez et maintenez', 'poursuivez la descente', 'descendez vers']))
                u.extend(self.fl('fr', swiss)[0] if r.random() < 0.7 else self.altitude('fr', swiss)[0])
                if not rb and r.random() < 0.2:
                    u.brk().w('vitesse libre')
            else:
                u.w(r.choice(['descending', 'descend', 'descend to']) if rb else r.choice(['descend', 'descend to', 'descend and maintain', 'continue descent', 'when ready descend']))
                u.extend(self.fl('en', swiss, allow_bare_level=True)[0] if r.random() < 0.7 else self.altitude('en', swiss)[0])
                if not rb and r.random() < 0.2:
                    u.brk().extend(self.rate_toks(climb=False) if r.random() < 0.45 else (lambda x: [(x, 'en', x)])(r.choice(['no speed restrictions', 'free speed'])))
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
                    u.w(r.choice(['sur', ''])).extend(self.freq('fr', swiss, unit=key)).brk()
                    u.w(r.choice(['au revoir', 'bonne journée', 'bonne soirée', 'bon vol', '']))
                else:
                    u.extend(self.freq('fr', swiss, unit=key)).w(r.choice(['au revoir', 'merci au revoir', 'bonne journée', '']))
            else:
                if not rb:
                    u.w('contact').extend(self.facility(sc, key, 'en')).extend(self.freq('en', swiss, unit=key)).brk()
                    u.w(r.choice(['good bye', 'bye bye', 'bye', 'good day', '']))
                else:
                    u.extend(self.freq('en', swiss, unit=key, readback=True)).w(r.choice(['bye', 'good bye', 'bye bye', 'thank you', '']))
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
                u.toks = [(w, l, re.sub(r'\bils\b', 'i l s', re.sub(r'\brnp\b', 'r n p', t))) for (w, l, t) in u.toks]
            else:
                u.w(r.choice(['cleared ils approach', 'cleared for ils approach', 'cleared rnp approach', 'report established'])).extend(self.rwy(sc, 'en'))
                u.toks = [(w, l, re.sub(r'\bils\b', 'I L S', re.sub(r'\brnp\b', 'R N P', t))) for (w, l, t) in u.toks]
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


# Spontaneous-speech layer (TSA_P_DISFL = share of English utterances affected). Real controllers and pilots hesitate,
# restart words and correct themselves; read-speech TTS never does. UWB-ATCC references drop fillers (0 'uh'/'eh'
# in 5.6k train transcripts) but keep repeated words ('radar radar contact') and 'correction': fillers are spoken
# only (empty label), repeats and corrections are spoken AND labelled.
P_DISFL = float(os.environ.get('TSA_P_DISFL', '0'))
FILLERS = ['uh', 'uh', 'um', 'er', 'eh', 'uhm']
_DIG = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine']


def disfluent(u, r):
    """In-place: fillers before a number / after the opening words, a restarted word, a self-correction."""
    toks = u.toks
    if len(toks) < 3:
        return u
    if r.random() < 0.7:                              # 1-2 fillers (spoken, not labelled)
        for _ in range(1 if r.random() < 0.7 else 2):
            cand = [i for i in range(1, len(toks)) if toks[i][0] in _DIG and toks[i - 1][0] not in _DIG]
            i = r.choice(cand) if cand and r.random() < 0.6 else r.randrange(1, len(toks))
            comma = r.random() < 0.5 and i < len(toks) and toks[i][2] != ','
            toks.insert(i, ('', u.lang, r.choice(FILLERS) + (',' if comma else '')))
    if r.random() < 0.35:                             # restart: first word of a phrase said twice (labelled)
        cand = [i for i, t in enumerate(toks) if t[0] and t[0] == t[2] and t[0] not in _DIG]
        if cand:
            i = r.choice(cand)
            w0 = toks[i][0].split()[0]
            toks.insert(i, (w0, toks[i][1], w0 + (',' if r.random() < 0.3 else '')))
    if r.random() < 0.12:                             # self-correction of a number group (labelled)
        runs, j = [], 0
        while j < len(toks):
            k = j
            while k < len(toks) and toks[k][0] in _DIG:
                k += 1
            if k - j >= 2:
                runs.append((j, k))
            j = max(k, j + 1)
        if runs:
            j, k = r.choice(runs)
            wrong = list(toks[j:k])
            m = r.randrange(len(wrong))
            d = r.choice([x for x in _DIG if x != wrong[m][0]])
            wrong[m] = (d, wrong[m][1], d)
            toks[j:j] = wrong + [('', u.lang, ','), ('correction', u.lang, 'correction')]
    return u


def sample(gen):
    u, meta = gen.build()
    if P_DISFL > 0 and u.lang == 'en' and gen.r.random() < P_DISFL:
        disfluent(u, gen.r)
        meta['disfl'] = True
    text = ' '.join(u.transcript().split())
    return text, u.segments(), meta


def sample_exchange(seed):
    """Generate a coherent paired (atco, pilot_readback) English ATC exchange on the same callsign & clearance."""
    g = Gen(f'exch-{seed}')
    r = g.r
    sc = r.choices(SCENARIOS, weights=[s['w'] * max(1 - s['fr'], 0.35) for s in SCENARIOS])[0]
    cs = g.callsign(sc, 'any')
    swiss = sc['swiss'] and r.random() < 0.75
    kind = r.choice(['climb', 'descend', 'heading', 'direct', 'speed', 'qnh', 'squawk', 'contact'])
    u_atco, u_pilot = Utt('en'), Utt('en')
    g._cs(u_atco, cs, 'en'); u_atco.brk()
    if kind == 'climb':
        fl_toks, _ = g.fl('en', swiss)
        u_atco.w('climb and maintain').extend(fl_toks)
        u_pilot.w('climbing').extend(fl_toks).brk(); g._cs(u_pilot, cs, 'en')
    elif kind == 'descend':
        fl_toks, _ = g.fl('en', swiss)
        u_atco.w('descend').extend(fl_toks)
        u_pilot.w('descending').extend(fl_toks).brk(); g._cs(u_pilot, cs, 'en')
    elif kind == 'heading':
        side = r.choice(['left', 'right'])
        hdg, _ = g.heading('en')
        u_atco.w(f'turn {side} heading').extend(hdg)
        u_pilot.w(f'{side} heading').extend(hdg).brk(); g._cs(u_pilot, cs, 'en')
    elif kind == 'direct':
        w = g.wpt(sc)
        u_atco.w('proceed direct').w(w)
        u_pilot.w('direct').w(w).brk(); g._cs(u_pilot, cs, 'en')
    elif kind == 'speed':
        sp = g.speed('en', swiss)
        u_atco.w('maintain').extend(sp)
        u_pilot.w('maintaining').extend(sp).brk(); g._cs(u_pilot, cs, 'en')
    elif kind == 'qnh':
        qt = g.qnh('en', swiss)
        u_atco.extend(qt)
        u_pilot.extend(qt).brk(); g._cs(u_pilot, cs, 'en')
    elif kind == 'squawk':
        sq = g.squawk('en')
        u_atco.extend(sq)
        u_pilot.extend(sq).brk(); g._cs(u_pilot, cs, 'en')
    else:
        key = r.choice(['twr', 'app', 'ctl', 'gnd'])
        fq = g.freq('en', swiss, unit=key)
        u_atco.w('contact').extend(g.facility(sc, key, 'en')).extend(fq)
        u_pilot.extend(fq).brk(); g._cs(u_pilot, cs, 'en')
    shared = dict(scenario=sc['name'], lang='en', kind=kind, callsign=cs['text'], cs_home=cs['home'], cs_kind=cs['kind'])
    return (
        (' '.join(u_atco.transcript().split()), u_atco.segments(), dict(shared, role='atco')),
        (' '.join(u_pilot.transcript().split()), u_pilot.segments(), dict(shared, role='pilot')),
    )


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
