"""Multi-speaker / multi-accent TTS on top of Piper (VITS) ONNX voices.

Accents are produced by phonological transfer: the text is phonemized in the language that is spoken
(English, French, Czech greeting...), then the phonemes are rewritten the way a speaker whose mother tongue
is L1 would realise them (rules below) and finally constrained to the phoneme inventory that the L1 voice
was trained on. A French voice reading English phonemes therefore sounds like a French pilot speaking English.
"""
import logging
import os, re, json, glob, random, unicodedata
import numpy as np

logging.getLogger('phonemizer').setLevel(logging.ERROR)

SEG_ESPEAK = {
    'en': 'en-us', 'fr': 'fr-fr', 'cs': 'cs', 'de': 'de', 'it': 'it', 'es': 'es',
    'nl': 'nl', 'pt': 'pt', 'pl': 'pl', 'sv': 'sv', 'da': 'da', 'el': 'el', 'tr': 'tr',
}
_backends = {}
_SEP = None
_ESPEAK_BACKEND_CLS = None
_SUPPORTED = None


def _ensure_espeak():
    global _ESPEAK_BACKEND_CLS, _SEP
    if _ESPEAK_BACKEND_CLS is None:
        import espeakng_loader
        os.environ.setdefault('ESPEAK_DATA_PATH', espeakng_loader.get_data_path())
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        from phonemizer.backend import EspeakBackend
        from phonemizer.separator import Separator
        _ESPEAK_BACKEND_CLS = EspeakBackend
        _SEP = Separator(phone='', word=' ')
    return _ESPEAK_BACKEND_CLS, _SEP


def espeak_code(code):
    global _SUPPORTED
    EspeakBackend, _ = _ensure_espeak()
    code = code.lower()
    if _SUPPORTED is None:
        _SUPPORTED = set(EspeakBackend.supported_languages())
    if code in _SUPPORTED:
        return code
    pref = {'en': 'en-us', 'fr': 'fr-fr', 'pt': 'pt', 'es': 'es', 'vi': 'vi'}
    base = code.split('-')[0]
    for c in (pref.get(code), code + '-' + code, base, pref.get(base), base + '-' + base):
        if c and c in _SUPPORTED:
            return c
    for c in sorted(_SUPPORTED):
        if c.startswith(base + '-'):
            return c
    raise ValueError(code)


def phonemize(text, code):
    EspeakBackend, sep = _ensure_espeak()
    code = espeak_code(code)
    be = _backends.get(code)
    if be is None:
        be = EspeakBackend(code, preserve_punctuation=True, with_stress=True, language_switch='remove-flags',
                           punctuation_marks=';:,.!?', logger=logging.getLogger('phonemizer'))
        _backends[code] = be
    out = be.phonemize([text], separator=sep, strip=True, njobs=1)[0]
    return unicodedata.normalize('NFD', out)


CALIB = {
    'en': "The quick brown fox jumps over the lazy dog. She sells sea shells by the sea shore. Thank you very much, I think the weather is nice in June; measure the pleasure, judge the church. Hello, how are you? Water, butter, button, little, bird, world, car, boy, now, go, day, my, fair, sure, idea. Roger, cleared to land runway two seven, climb flight level three five zero, squawk four five two one, wind calm, thousand, niner, zero, eight.",
    'fr': "Le vif renard brun saute par-dessus le chien paresseux. Bonjour, comment allez-vous ? Un bon vin blanc, trois grands pains, une huître, le jeune homme heureux. Montez niveau cent vingt, contactez Genève approche, autorisé à l'atterrissage piste deux deux. Il y a des oiseaux sur la plage, j'ai mangé un gâteau. Ça va bien, merci beaucoup, au revoir. Juin, lundi, brun, parfum, oignon, agneau, champagne, parking, whisky, zéro, huit, neuf, nœuds.",
    'cs': "Příliš žluťoučký kůň úpěl ďábelské ódy. Dobrý den, jak se máte? Děkuji, na shledanou. Řeřicha, chléb, ještě, čtyři, hodně, ahoj, večer, banka, angličtina. Stoupejte na hladinu sto dvacet, kontaktujte Praha radar. Dítě, něco, ťukat, ňadra, hrad, kniha, ucho, auto, pouze, euro.",
    'de': "Zwölf Boxkämpfer jagen Viktor quer über den großen Sylter Deich. Guten Tag, wie geht es Ihnen? Ich möchte ein Brötchen und Käse. Steigen Sie auf Flugfläche hundertzwanzig. Schön, Bücher, fünf, Häuser, Leute, Pfeffer, Zahl, ich, ach, Bach, Strand, singen, Würstchen, Garage, Journal, Zeit, Dschungel.",
    'it': "Ma la volpe col suo balzo ha raggiunto il quieto Fido. Buongiorno, come sta? Grazie mille, arrivederci. Gli gnocchi, la pizza, ciao, sciare, figlio, aereo, zero, cinque, tre, quattro, sette, otto, nove, giorno, chiesa, ghiaccio, uomo, pane, perché, però.",
    'es': "El veloz murciélago hindú comía feliz cardillo y kiwi. Buenos días, ¿cómo está usted? Gracias, hasta luego. Llamar, niño, guerra, zapato, cielo, jamón, hierro, uno, dos, tres, cuatro, cinco, seis, siete, ocho, nueve, agua, dedo, chico, rey, hoy.",
    'pl': "Pchnąć w tę łódź jeża lub ośm skrzyń fig. Dzień dobry, jak się masz? Dziękuję, do widzenia. Szczęście, rzeka, chrząszcz, źle, ćma, żaba, jeden, dwa, trzy, cztery, pięć, sześć, siedem, osiem, dziewięć, dżem, hotel.",
    'sk': "Kŕdeľ šťastných ďatľov učí pri ústí Váhu mĺkveho koňa obhrýzať kôru a žrať čerstvé mäso. Dobrý deň, ďakujem, dovidenia. Jeden, dva, tri, štyri, päť, šesť, sedem, osem, deväť, hotel, auto, džem, chlieb, dzvon.",
    'ru': "Съешь же ещё этих мягких французских булок, да выпей чаю. Здравствуйте, как дела? Спасибо, до свидания. Один, два, три, четыре, пять, шесть, семь, восемь, девять, ноль, хорошо, щука, жизнь, цирк, юг, ёлка.",
    'uk': "Чуєш їх, доцю, га? Кумедна ж ти, прощайся без ґольфів! Добрий день, дякую, до побачення. Один, два, три, чотири, п'ять, шість, сім, вісім, дев'ять, нуль, хліб, щастя, юнак, жовтий, цукор.",
    'hu': "Árvíztűrő tükörfúrógép. Jó napot kívánok, köszönöm, viszontlátásra. Egy, kettő, három, négy, öt, hat, hét, nyolc, kilenc, tíz, gyerek, tyúk, ház, csak, szép, zsák, lyuk, dzsungel.",
    'ro': "Înjurând pițigăiat, zoofobul comandă vexat whisky și tequila. Bună ziua, mulțumesc, la revedere. Unu, doi, trei, patru, cinci, șase, șapte, opt, nouă, zece, chibrit, ghid, gheață, cer, ger.",
    'tr': "Pijamalı hasta yağız şoföre çabucak güvendi. Merhaba, nasılsınız? Teşekkür ederim, güle güle. Bir, iki, üç, dört, beş, altı, yedi, sekiz, dokuz, on, jandarma, ağaç, çiçek, göz, kız.",
    'ar': "صِفْ خَلْقَ خَوْدٍ كَمِثْلِ الشَّمْسِ إِذْ بَزَغَتْ. مرحبا، كيف حالك؟ شكرا جزيلا، مع السلامة. واحد، اثنان، ثلاثة، أربعة، خمسة، ستة، سبعة، ثمانية، تسعة، عشرة، ذهب، ظهر، غداً، قلب، ضوء.",
    'nl': "Pa's wijze lynx bezag vroom het fikse aquaduct. Goedendag, hoe gaat het? Dank u wel, tot ziens. Een, twee, drie, vier, vijf, zes, zeven, acht, negen, tien, huis, ui, goed, sch, garage, jas.",
    'pt': "Luís argüia à Júlia que brações, fé, chá, óxido, pôr e zângão eram palavras do português. Bom dia, como vai? Obrigado, até logo. Um, dois, três, quatro, cinco, seis, sete, oito, nove, dez, filho, ninho, carro, rato, pão, mãe.",
    'sv': "Flygande bäckasiner söka hwila på mjuka tuvor. God dag, hur mår du? Tack så mycket, hej då. Ett, två, tre, fyra, fem, sex, sju, åtta, nio, tio, sjuksköterska, kjol, göra, ljus, rätt.",
    'da': "Høj bly gom vandt fræk sexquiz på wc. Goddag, hvordan har du det? Tak, farvel. En, to, tre, fire, fem, seks, syv, otte, ni, ti, rød grød med fløde, mad, hus, bog.",
    'fi': "Törkylempijävongahdus. Hyvää päivää, kiitos, näkemiin. Yksi, kaksi, kolme, neljä, viisi, kuusi, seitsemän, kahdeksan, yhdeksän, kymmenen, hyvä, öljy, Suomi, sauna, rengas.",
    'el': "Ξεσκεπάζω την ψυχοφθόρα βδελυγμία. Καλημέρα, τι κάνετε; Ευχαριστώ, αντίο. Ένα, δύο, τρία, τέσσερα, πέντε, έξι, επτά, οκτώ, εννέα, δέκα, γάλα, δάσος, θάλασσα, χέρι, μπάλα.",
    'vi': "Tiếng Việt có nhiều dấu thanh. Xin chào, bạn có khỏe không? Cảm ơn, tạm biệt. Một, hai, ba, bốn, năm, sáu, bảy, tám, chín, mười, người, nhà, trời, đường, nghĩ.",
    'hi': "नमस्ते, आप कैसे हैं? धन्यवाद, फिर मिलेंगे। एक, दो, तीन, चार, पाँच, छह, सात, आठ, नौ, दस। ऋषि ने क्षमा माँगी, ठंडा पानी, घर, झंडा, ढोल, फल, ज़मीन।",
}

# fallback candidates for a codepoint the L1 voice has never seen (first fully-known candidate wins)
FALLBACK = {
    'θ': ['t', 's', 'f'], 'ð': ['d', 'z', 'v'], 'ɹ': ['r', 'ʁ', 'ɾ', 'ʀ', 'ɻ', 'l'], 'ɾ': ['r', 't', 'd', 'ɹ'],
    'ɻ': ['ɹ', 'r', 'ʁ'], 'r': ['ɾ', 'ʁ', 'ɹ', 'ʀ'], 'ʁ': ['ʀ', 'r', 'ɹ', 'ɾ', 'x', 'h'], 'ʀ': ['ʁ', 'r'],
    'æ': ['ɛ', 'a', 'e'], 'ʌ': ['ɐ', 'a', 'ə', 'ɔ', 'o'], 'ɪ': ['i', 'e'], 'ʊ': ['u', 'o'],
    'ɜ': ['ø', 'œ', 'ə', 'ɛ', 'e'], 'ɚ': ['ər', 'ɛr', 'œʁ', 'ɐ', 'ə', 'ɛ', 'e', 'a'], 'ə': ['ɐ', 'ɛ', 'e', 'a'],
    'ɐ': ['a', 'ə', 'ʌ', 'ɛ'], 'ᵻ': ['ɪ', 'i', 'ə', 'e'], 'ɑ': ['a', 'ɐ', 'ɒ'], 'ɒ': ['ɔ', 'o', 'a'],
    'ɔ': ['o', 'ɒ', 'ʌ'], 'ɛ': ['e', 'æ', 'a'], 'e': ['ɛ', 'ɪ', 'i'], 'o': ['ɔ', 'ʊ', 'u'], 'u': ['ʊ', 'o'],
    'i': ['ɪ', 'e'], 'a': ['ɑ', 'æ', 'ɐ', 'ʌ'], 'y': ['ʏ', 'u', 'i'], 'ʏ': ['y', 'ʊ', 'u'], 'ø': ['œ', 'ɜ', 'ə', 'e', 'ɛ'],
    'œ': ['ø', 'ɜ', 'ə', 'ɛ', 'e'], 'ɨ': ['ɪ', 'i', 'ə'], 'ɯ': ['u', 'ɨ'], 'ɤ': ['ə', 'o'],
    'w': ['ʋ', 'v', 'u'], 'ʋ': ['v', 'w'], 'h': ['ɦ', 'x', 'χ', ''], 'ɦ': ['h', 'x', ''], 'x': ['χ', 'h', 'k'],
    'χ': ['x', 'h', 'ʁ'], 'ç': ['h', 'ʃ', 'x'], 'ŋ': ['n'], 'ʔ': ['t', ''], 'ʒ': ['ʐ', 'ʃ', 'z', 'dʒ'],
    'ʃ': ['ʂ', 'ɕ', 's'], 'ʂ': ['ʃ', 's'], 'ʐ': ['ʒ', 'z'], 'ɕ': ['ʃ', 's'], 'ʑ': ['ʒ', 'z'], 'ɥ': ['j', 'w'],
    'ɲ': ['nj', 'n'], 'ʎ': ['lj', 'l', 'j'], 'ɫ': ['l'], 'l': ['ɫ'], 'v': ['ʋ', 'w', 'f', 'b'], 'z': ['s'],
    'c': ['k', 'tʃ'], 'ɟ': ['ɡ', 'dʒ'], 'ɡ': ['g', 'k'], 'g': ['ɡ', 'k'], 'b': ['p'], 'd': ['t'], 'p': ['b'],
    'ʈ': ['t'], 'ɖ': ['d'], 'ɳ': ['n'], 'ɭ': ['l'], 'q': ['k'], 'ħ': ['h', 'x'], 'ʕ': ['', 'ʔ'], 'ɣ': ['ɡ', 'x', 'ʁ'],
    'β': ['b', 'v'], 'ɸ': ['f'], 'j': ['i'], 'ʝ': ['j'], 'ɰ': ['ɣ', 'w'], 'ʍ': ['w'], 'ɱ': ['m'],
    'ː': [''], 'ˑ': [''], 'ʰ': [''], 'ʲ': ['j', ''], 'ʷ': [''], 'ˤ': [''], '̃': ['n', 'ŋ', ''], '̩': [''],
    '̪': [''], '̝': [''], '̞': [''], '̯': [''], '̥': [''], '̬': [''], '̚': [''], '͡': [''], '̆': [''], '̊': [''],
}
VOICED2VL = {'b': 'p', 'd': 't', 'ɡ': 'k', 'v': 'f', 'z': 's', 'ʒ': 'ʃ', 'ð': 'θ'}
VOWELS = set('aeiouyæɐɑɒɔəɘɛɜɞɤɨɪɯɵøœʉʊʌʏᵻ')


def _syllable_word(w, rng, mode):
    """move stress mark of a phonemized word: mode first/last/drop"""
    core = w.replace('ˈ', '').replace('ˌ', '')
    if mode == 'drop':
        return core
    idx = [i for i, ch in enumerate(core) if ch in VOWELS]
    if len(idx) < 2:
        return w
    # syllable nucleus starts: first vowel of each vowel run
    starts = [idx[0]] + [b for a, b in zip(idx, idx[1:]) if b != a + 1]
    if mode == 'first':
        pos = starts[0]
    else:
        pos = starts[-1]
    # put the stress mark before the consonant cluster onset (one consonant)
    on = pos - 1 if pos > 0 and core[pos - 1] not in VOWELS else pos
    return core[:on] + 'ˈ' + core[on:]


def _sub_words(ipa, fn):
    return ' '.join(fn(w) for w in ipa.split(' '))


# accent profiles for ENGLISH speech by L1 speakers: list of (rule, prob)
ACCENTS_EN = {
    'fr': [('h_drop', .8), ('th', .9, {'θ': ['s', 's', 't', 'f'], 'ð': ['z', 'z', 'd']}), ('r_uvular', 1), ('tenselax', .8),
           ('ae', .8, ['a', 'ɛ']), ('uh', .7, ['œ', 'a']), ('diph', .6), ('stress_last', .5), ('flap_t', 1), ('len', .6),
           ('ng_n', .2)],
    'cs': [('w_v', .5), ('th', .9, {'θ': ['t', 's', 'f'], 'ð': ['d', 'd', 'z']}), ('devoice', .7), ('stress_first', .6),
           ('r_trill', 1), ('ae', .8, ['ɛ']), ('schwa_full', .5, ['ɛ', 'a']), ('flap_t', 1), ('h_voiced', .6), ('uh', .6, ['a'])],
    'sk': [('w_v', .5), ('th', .9, {'θ': ['t', 's'], 'ð': ['d', 'z']}), ('devoice', .7), ('stress_first', .6),
           ('r_trill', 1), ('ae', .8, ['ɛ']), ('schwa_full', .5, ['ɛ', 'a']), ('flap_t', 1), ('uh', .6, ['a'])],
    'pl': [('w_v', .6), ('th', .9, {'θ': ['t', 'f', 's'], 'ð': ['d', 'v', 'z']}), ('devoice', .8), ('r_trill', 1),
           ('ae', .8, ['ɛ']), ('schwa_full', .5, ['ɛ', 'a']), ('flap_t', 1), ('h_x', .7), ('uh', .6, ['a'])],
    'ru': [('w_v', .6), ('th', .9, {'θ': ['s', 't', 'f'], 'ð': ['z', 'd']}), ('devoice', .8), ('r_trill', 1), ('h_x', .8),
           ('ae', .8, ['ɛ', 'e']), ('tenselax', .7), ('flap_t', 1), ('uh', .6, ['a'])],
    'uk': [('w_v', .6), ('th', .9, {'θ': ['s', 't', 'f'], 'ð': ['z', 'd']}), ('devoice', .5), ('r_trill', 1), ('h_x', .5),
           ('ae', .8, ['ɛ', 'e']), ('tenselax', .7), ('flap_t', 1)],
    'de': [('w_v', .7), ('th', .9, {'θ': ['s', 's', 't'], 'ð': ['z', 'd']}), ('devoice', .8), ('r_uvular', .8),
           ('ae', .8, ['ɛ']), ('uh', .5, ['a']), ('flap_t', 1), ('dj_tj', .3)],
    'nl': [('th', .9, {'θ': ['t', 's'], 'ð': ['d']}), ('devoice', .8), ('w_v', .4), ('r_trill', .7), ('ae', .7, ['ɛ']),
           ('flap_t', 1)],
    'it': [('h_drop', .9), ('th', .9, {'θ': ['t', 't', 'f'], 'ð': ['d']}), ('tenselax', .9), ('ae', .8, ['ɛ', 'a']),
           ('uh', .8, ['a']), ('schwa_full', .7, ['a', 'e', 'o']), ('r_trill', 1), ('epenthesis', .25, 'ə'), ('flap_t', 1),
           ('ng_ng', .5)],
    'es': [('v_b', .7), ('z_s', .9), ('sh_ch', .3), ('h_x', .8), ('tenselax', .9), ('ae', .8, ['a', 'e']), ('uh', .8, ['a']),
           ('schwa_full', .7, ['a', 'e']), ('flap_t', .6), ('r_tap', 1), ('s_e', .5), ('th', .6, {'θ': ['t', 's'], 'ð': ['d']})],
    'pt': [('th', .9, {'θ': ['t', 'f'], 'ð': ['d']}), ('h_x', .7), ('tenselax', .8), ('ae', .8, ['ɛ']), ('r_uvular', .6),
           ('epenthesis', .35, 'i'), ('flap_t', 1)],
    'ro': [('th', .9, {'θ': ['t', 's'], 'ð': ['d', 'z']}), ('w_v', .3), ('ae', .8, ['ɛ', 'e']), ('r_trill', 1),
           ('tenselax', .7), ('flap_t', 1)],
    'hu': [('w_v', .7), ('th', .9, {'θ': ['t', 's', 'f'], 'ð': ['d', 'z']}), ('stress_first', .8), ('r_trill', 1),
           ('ae', .8, ['ɛ']), ('flap_t', 1), ('uh', .6, ['a'])],
    'tr': [('w_v', .7), ('th', .9, {'θ': ['t'], 'ð': ['d']}), ('devoice', .6), ('ae', .8, ['ɛ']), ('flap_t', 1),
           ('r_tap', 1), ('tenselax', .6)],
    'ar': [('p_b', .6), ('v_f', .5), ('r_trill', 1), ('tenselax', .7), ('ae', .6, ['a', 'ɛ']), ('ng_ng', .6), ('ch_sh', .4),
           ('flap_t', 1)],
    'sv': [('z_s', .8), ('j_dj', .6), ('zh_sh', .8), ('w_v', .4), ('th', .5, {'θ': ['t', 'f'], 'ð': ['d']}), ('flap_t', 1)],
    'da': [('z_s', .8), ('j_dj', .5), ('zh_sh', .8), ('th', .5, {'θ': ['t', 'f'], 'ð': ['d']}), ('r_uvular', .6), ('flap_t', 1)],
    'fi': [('z_s', .9), ('b_p', .6), ('g_k', .6), ('sh_s', .6), ('th', .9, {'θ': ['t', 's'], 'ð': ['d']}), ('w_v', .7),
           ('stress_first', .9), ('r_trill', 1), ('flap_t', 1)],
    'el': [('tenselax', .9), ('ae', .8, ['ɛ', 'a']), ('uh', .8, ['a']), ('sh_s', .7), ('ch_ts', .7), ('h_x', .8),
           ('flap_t', 1), ('r_tap', 1)],
    'vi': [('final_drop', .4), ('sh_s', .7), ('th', .9, {'θ': ['t'], 'ð': ['z', 'd']}), ('zh_z', .8), ('r_z', .4),
           ('tenselax', .7), ('flap_t', 1)],
    'hi': [('retroflex', .7), ('th', .9, {'θ': ['t', 't'], 'ð': ['d']}), ('w_v', .8), ('flap_t', 1), ('r_tap', 1), ('ae', .7, ['ɛ']),
           ('uh', .7, ['ə']), ('z_j', .2)],
}


def apply_rules(ipa, rules, s, rng):
    """apply accent rules (each with probability p*s per occurrence)"""
    def P(p):
        return rng.random() < p * s

    for rule in rules:
        name, p = rule[0], rule[1]
        arg = rule[2] if len(rule) > 2 else None
        if name == 'h_drop':
            ipa = re.sub(r'(^|[\sˈˌ])h', lambda m: m.group(1) if P(p) else m.group(0), ipa)
        elif name == 'h_x':
            ipa = re.sub(r'h', lambda m: 'x' if P(p) else 'h', ipa)
        elif name == 'h_voiced':
            ipa = re.sub(r'h', lambda m: 'ɦ' if P(p) else 'h', ipa)
        elif name == 'th':
            ipa = re.sub(r'[θð]', lambda m: rng.choice(arg[m.group(0)]) if P(p) else m.group(0), ipa)
        elif name == 'w_v':
            ipa = re.sub(r'w', lambda m: 'v' if P(p) else 'w', ipa)
        elif name == 'v_b':
            ipa = re.sub(r'v', lambda m: 'b' if P(p) else 'v', ipa)
        elif name == 'v_f':
            ipa = re.sub(r'v', lambda m: 'f' if P(p) else 'v', ipa)
        elif name == 'p_b':
            ipa = re.sub(r'p', lambda m: 'b' if P(p) else 'p', ipa)
        elif name == 'b_p':
            ipa = re.sub(r'b', lambda m: 'p' if P(p) else 'b', ipa)
        elif name == 'g_k':
            ipa = re.sub(r'ɡ', lambda m: 'k' if P(p) else 'ɡ', ipa)
        elif name == 'z_s':
            ipa = re.sub(r'z', lambda m: 's' if P(p) else 'z', ipa)
        elif name == 'z_j':
            ipa = re.sub(r'z', lambda m: 'dʒ' if P(p) else 'z', ipa)
        elif name == 'zh_sh':
            ipa = re.sub(r'(?<!d)ʒ', lambda m: 'ʃ' if P(p) else 'ʒ', ipa)
        elif name == 'zh_z':
            ipa = re.sub(r'(?<!d)ʒ', lambda m: 'z' if P(p) else 'ʒ', ipa)
        elif name == 'sh_s':
            ipa = re.sub(r'(?<!t)ʃ', lambda m: 's' if P(p) else 'ʃ', ipa)
        elif name == 'sh_ch':
            ipa = re.sub(r'(?<!t)ʃ', lambda m: 'tʃ' if P(p) else 'ʃ', ipa)
        elif name == 'ch_sh':
            ipa = re.sub(r'tʃ', lambda m: 'ʃ' if P(p) else 'tʃ', ipa)
        elif name == 'ch_ts':
            ipa = re.sub(r'tʃ', lambda m: 'ts' if P(p) else 'tʃ', ipa)
            ipa = re.sub(r'dʒ', lambda m: 'dz' if P(p) else 'dʒ', ipa)
        elif name == 'j_dj':
            ipa = re.sub(r'dʒ', lambda m: 'j' if P(p) else 'dʒ', ipa)
        elif name == 'dj_tj':
            ipa = re.sub(r'dʒ', lambda m: 'tʃ' if P(p) else 'dʒ', ipa)
        elif name == 'devoice':
            ipa = re.sub(r'([bdɡvzʒð])(?=$|[\s,.!?])', lambda m: VOICED2VL[m.group(1)] if P(p) else m.group(1), ipa)
        elif name == 'r_trill':
            if P(p):
                ipa = ipa.replace('ɚ', 'ər' if rng.random() < .5 else 'ɛr').replace('ɜː', 'ɛr').replace('ɹ', 'r')
        elif name == 'r_uvular':
            if P(p):
                ipa = ipa.replace('ɚ', 'œʁ' if rng.random() < .5 else 'ɛʁ').replace('ɜː', 'œʁ').replace('ɹ', 'ʁ')
        elif name == 'r_tap':
            if P(p):
                ipa = ipa.replace('ɚ', 'eɾ' if rng.random() < .5 else 'aɾ').replace('ɜː', 'eɾ').replace('ɹ', 'ɾ')
        elif name == 'r_z':
            ipa = re.sub(r'ɹ', lambda m: 'z' if P(p) else 'ɹ', ipa)
        elif name == 'tenselax':
            if P(p):
                ipa = ipa.replace('ɪ', 'i').replace('ʊ', 'u').replace('iː', 'i').replace('uː', 'u').replace('ᵻ', 'i')
        elif name == 'ae':
            ipa = re.sub(r'æ', lambda m: rng.choice(arg) if P(p) else 'æ', ipa)
        elif name == 'uh':
            ipa = re.sub(r'ʌ', lambda m: rng.choice(arg) if P(p) else 'ʌ', ipa)
        elif name == 'schwa_full':
            ipa = re.sub(r'[əɐ]', lambda m: rng.choice(arg) if P(p) else m.group(0), ipa)
        elif name == 'diph':
            if P(p):
                ipa = ipa.replace('oʊ', 'o').replace('eɪ', 'e').replace('əʊ', 'o')
        elif name == 'len':
            if P(p):
                ipa = ipa.replace('ː', '')
        elif name == 'flap_t':
            ipa = re.sub(r'ɾ', lambda m: 't' if P(p) else 'ɾ', ipa)
        elif name == 'ng_n':
            ipa = re.sub(r'ŋ', lambda m: 'n' if P(p) else 'ŋ', ipa)
        elif name == 'ng_ng':
            ipa = re.sub(r'ŋ(?![ɡk])', lambda m: 'ŋɡ' if P(p) else 'ŋ', ipa)
        elif name == 'retroflex':
            ipa = re.sub(r'(?<![θð])([td])(?![ʃʒ])', lambda m: {'t': 'ʈ', 'd': 'ɖ'}[m.group(1)] if P(p) else m.group(1), ipa)
        elif name == 's_e':
            ipa = re.sub(r'(^|\s)(ˈ?)s(?=[ptkmnlw])', lambda m: m.group(1) + m.group(2) + 'ɛs' if P(p) else m.group(0), ipa)
        elif name == 'epenthesis':
            ipa = re.sub(r'([bdɡptkvzflmnsʃ])(?=$|[\s,.!?])', lambda m: m.group(1) + arg if P(p) else m.group(1), ipa)
        elif name == 'final_drop':
            ipa = re.sub(r'([ptkdbɡsz])(?=$|[\s,.!?])', lambda m: '' if P(p) else m.group(1), ipa)
        elif name in ('stress_first', 'stress_last'):
            if P(p):
                mode = 'first' if name == 'stress_first' else 'last'
                ipa = _sub_words(ipa, lambda w: _syllable_word(w, rng, mode) if len(w) > 3 else w)
    return ipa


# rules for FRENCH speech produced by non-French speakers (on top of inventory fallback)
ACCENTS_FR = {
    'en': [('fr_r_en', 1), ('fr_y', .7), ('fr_stress_en', .5)],
    'de': [('devoice', .8), ('zh_sh', .6), ('fr_stress_en', .5)],
    'it': [('fr_r_trill', 1), ('fr_y', .6)],
    'es': [('fr_r_trill', 1), ('fr_y', .8), ('z_s', .8), ('v_b', .6), ('zh_sh', .6)],
}


def apply_fr_rules(ipa, rules, s, rng):
    for rule in rules:
        name, p = rule[0], rule[1]
        if name == 'fr_r_en':
            if rng.random() < p * s:
                ipa = ipa.replace('ʁ', 'ɹ')
        elif name == 'fr_r_trill':
            if rng.random() < p * s:
                ipa = ipa.replace('ʁ', 'r')
        elif name == 'fr_y':
            ipa = re.sub(r'y', lambda m: 'u' if rng.random() < p * s else 'y', ipa)
        elif name == 'fr_stress_en':
            if rng.random() < p * s:
                ipa = _sub_words(ipa, lambda w: _syllable_word(w, rng, 'first') if len(w) > 3 else w)
        elif name in ('z_s', 'v_b', 'zh_sh', 'devoice'):
            ipa = apply_rules(ipa, [rule], s, rng)
    return ipa


def l1_of(code):
    code = code.lower()
    if code.startswith('en'):
        return 'en'
    if code.startswith('fr'):
        return 'fr'
    if code.startswith('pt'):
        return 'pt'
    return code.split('-')[0]


class Voice:
    """one ONNX model (possibly multi-speaker)"""

    def __init__(self, d):
        self.dir = d
        self.name = os.path.basename(d)
        self.onnx = (glob.glob(d + '/*.onnx') + [None])[0]
        cfgs = glob.glob(d + '/*.onnx.json')
        self.session = None
        if cfgs:
            with open(cfgs[0], encoding='utf-8') as f:
                cfg = json.load(f)
            self.kind = 'piper'
            self.espeak = cfg['espeak']['voice']
            self.idmap = {k: v[0] for k, v in cfg['phoneme_id_map'].items()}
            self.n_spk = int(cfg.get('num_speakers', 1))
            self.spk_names = sorted(cfg.get('speaker_id_map', {}).items(), key=lambda kv: kv[1])
            self.sr = cfg['audio']['sample_rate']
            self.quality = cfg['audio'].get('quality', 'medium')
        else:  # coqui character model (css10)
            self.kind = 'chars'
            self.espeak = 'fr-fr'
            self.idmap = {}
            tok_path = os.path.join(d, 'tokens.txt')
            with open(tok_path, encoding='utf-8') as f:
                lines = f.readlines()
            for line in lines:
                line = line.rstrip('\n')
                if not line:
                    continue
                tok, i = line.rsplit(' ', 1) if line.count(' ') >= 1 else (line, None)
                if tok == '' and line.startswith(' '):
                    tok = ' '
                self.idmap[tok] = int(i)
            if ' ' not in self.idmap:
                for line in lines:
                    if line.startswith('  '):
                        self.idmap[' '] = int(line.split()[-1])
            self.n_spk = 1
            self.spk_names = []
            self.sr = 22050
            self.quality = 'medium'
        self.l1 = l1_of(self.espeak)
        self.inv = None

    def load(self):
        if self.session is None:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(self.onnx, so, providers=['CPUExecutionProvider'])
            self.inputs = {i.name for i in self.session.get_inputs()}
        return self

    def unload(self):
        self.session = None

    def inventory(self):
        if self.inv is None:
            if self.kind != 'piper':
                self.inv = set()
                return self.inv
            txt = CALIB.get(self.l1, CALIB['en'])
            ph = phonemize(txt, self.espeak)
            self.inv = {c for c in ph if c in self.idmap}
            # punctuation and spacing are always fine
            self.inv |= {c for c in ' ,.!?;:ˈˌ' if c in self.idmap}
        return self.inv

    # ------------------------------------------------------------------
    def to_ids(self, ipa):
        inv = self.inventory()
        out = []
        for ch in unicodedata.normalize('NFD', ipa):
            if ch in inv:
                out.append(ch)
                continue
            for cand in FALLBACK.get(ch, []):
                if all(c in inv for c in cand):
                    out.extend(cand)
                    break
        m = self.idmap
        ids = [m['^'], m['_']]
        for ch in out:
            ids += [m[ch], m['_']]
        ids.append(m['$'])
        return ids

    def chars_ids(self, text):
        m = self.idmap
        blank = 3
        ids = []
        for ch in text.lower():
            if ch in m:
                ids += [m[ch], blank]
        return [blank] + ids

    def synth(self, ids, sid=0, noise_scale=.667, length_scale=1.0, noise_w=.8):
        self.load()
        x = np.array([ids], dtype=np.int64)
        feed = {'input': x, 'input_lengths': np.array([x.shape[1]], dtype=np.int64),
                'scales': np.array([noise_scale, length_scale, noise_w], dtype=np.float32)}
        if 'sid' in self.inputs:
            feed['sid'] = np.array([sid], dtype=np.int64)
        if 'langid' in self.inputs:
            feed['langid'] = np.array([0], dtype=np.int64)
        y = self.session.run(None, feed)[0].reshape(-1)
        return y.astype(np.float32)


def segments_to_ipa(voice, segments, accent_l1, strength, rng):
    """segments: [(lang, text)] -> IPA string for this voice (with accent rules when lang != voice L1)."""
    parts = []
    for lang, text in segments:
        if not text.strip():
            continue
        if voice.kind == 'chars':
            parts.append(text)
            continue
        seg_l1 = l1_of(lang)
        if seg_l1 == voice.l1:
            ipa = phonemize(text, voice.espeak)
            if accent_l1:
                if seg_l1 == 'en' and accent_l1 in ACCENTS_EN:
                    ipa = apply_rules(ipa, ACCENTS_EN[accent_l1], strength, rng)
                elif seg_l1 == 'fr' and accent_l1 in ACCENTS_FR:
                    ipa = apply_fr_rules(ipa, ACCENTS_FR[accent_l1], strength, rng)
        else:
            ipa = phonemize(text, SEG_ESPEAK.get(lang, lang))
            if seg_l1 == 'en' and accent_l1 in ACCENTS_EN:
                ipa = apply_rules(ipa, ACCENTS_EN[accent_l1], strength, rng)
            elif seg_l1 == 'fr' and accent_l1 in ACCENTS_FR:
                ipa = apply_fr_rules(ipa, ACCENTS_FR[accent_l1], strength, rng)
            elif seg_l1 == 'en':
                ipa = re.sub('ɾ', 't', ipa)
        parts.append(ipa)
    return ' '.join(parts)


TTS_LEX = {
    'en': {r'\bqnh\b': 'Q N H', r'\bils\b': 'I L S', r'\brnp\b': 'R N P', r'\bcsa\b': 'C S A', r'\bklm\b': 'K L M',
           r'\bifr\b': 'I F R', r'\bvfr\b': 'V F R', r'\bok\b': 'okay', r'\bdme\b': 'D M E', r'\bvor\b': 'V O R',
           r'\bfedex\b': 'fed ex', r'\blot\b': 'lot'},
    'fr': {r'\bqnh\b': 'q n h', r'\bils\b': 'i l s', r'\brnp\b': 'r n p', r'\bcsa\b': 'c s a', r'\bklm\b': 'k l m',
           r'\bifr\b': 'i f r', r'\bvfr\b': 'v f r', r'\bok\b': 'oké', r'\bdme\b': 'd m e', r'\bvor\b': 'v o r'},
}


def tts_normalize(segments):
    out = []
    for lang, text in segments:
        for pat, rep in TTS_LEX.get(lang, {}).items():
            text = re.sub(pat, rep, text)
        out.append((lang, text))
    return out
