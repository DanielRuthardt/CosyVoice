"""tts_text.py - prepare text for Fun-CosyVoice3, per language (stdlib only).

The LLM reads digits itself, in context and in the text's language, and the frontend leaves
them to it (local patch in cosyvoice/cli/frontend.py). prepare() covers what it still got
wrong in Whisper-checked tests (LOCAL_SETUP.md, "Numbers"). German text (tts_client.language())
gets the German rules, any other text the English ones, Chinese text none:
- 5+ digits without separators ("12345", "50777"; garbled, and otherwise spelled out in English
  by the frontend): German words "zwölftausend dreihundertfünfundvierzig" (also for "12.345")
  / grouped "12,345" - read right every time
- "24/24" (read as two numbers): "24 von 24" / "24 of 24"
- "s", "ms", "min", "h" after a number (read as letters): written out, "15 Sekunden"
- German decimal point ("2.5" came out as "2005", "2.3 GB" as "2003 GB"): decimal comma, except
  for versions after words like Python or Version, dates ("am 2.5.") and 1.444 (thousands)
- German clock times ("14:30 Uhr", "9:05 Uhr"; mostly garbled): "14 Uhr 30", "9 Uhr 5"
- German "1" before a noun ("eins Datei", "ein Warnung"): "ein"/"eine", after a dative
  preposition "einem"/"einer" - gender guessed from the noun's ending
"""
import re

import tts_client

_CHINESE = re.compile(r'[一-鿿]')
_START = r'(?<![\w.,])'  # a number starts here: not inside a word, decimal or grouped number

# 24/24 -> 24 von 24 (not dates or paths: 16/12/2026, src/2024/x)
_FRACTION = re.compile(_START + r'(?<!/)(\d+)/(\d+)(?![\w/]|[.,]\d)')
_OF = {'de': 'von', 'en': 'of'}

# German "2.5" -> "2,5" ("2.5" came out as "2005", "2.3 GB" as "2003 GB"); not versions after
# these words ("Python 3.10", "Node 18.2" are read right), dates ("am 2.5."), 1.444 (thousands)
_DE_DECIMAL_POINT = re.compile(_START + r'(\d+)\.(\d+)(?!\d|[.,]\d)')
_VERSION_WORDS = frozenset(
    'version versionen release python node java kernel ubuntu debian fedora linux windows macos ios'
    ' android cuda pytorch torch tls http usb'.split())
_DATE_WORDS = frozenset('am vom zum bis ab seit den dem stand'.split())

# 15 s -> 15 Sekunden / 15 seconds
_UNIT = re.compile(_START + r'(\d+(?:[.,]\d+)?)(\s?)(ms|min|s|h)(?!\w)')
_UNIT_WORDS = {
    'de': {'s': ('Sekunde', 'Sekunden'), 'ms': ('Millisekunde', 'Millisekunden'),
           'min': ('Minute', 'Minuten'), 'h': ('Stunde', 'Stunden')},
    'en': {'s': ('second', 'seconds'), 'ms': ('millisecond', 'milliseconds'),
           'min': ('minute', 'minutes'), 'h': ('hour', 'hours')},
}

# German 14:30 Uhr -> 14 Uhr 30 (not 12:30:45, nor 16:9)
_DE_CLOCK = re.compile(r'(?<![\w.,:])([01]?\d|2[0-3]):([0-5]\d)(?![\w:]|[.,]\d)(?:\s*Uhr(?!\w))?')

# 12345 -> "zwölftausend dreihundertfünfundvierzig" / "12,345" (not with a leading zero: IDs,
# phone numbers); German also 12.345 (grouped digits: 18 of 22 takes right, German words 40 of 40)
_LONG = re.compile(_START + r'[1-9]\d{4,}(?![\w]|[.,]\d)')
_DE_GROUPED = re.compile(_START + r'[1-9]\d{0,2}(?:\.\d{3})+(?![\w]|[.,]\d)')
_DE_ONES = ('', 'ein', 'zwei', 'drei', 'vier', 'fünf', 'sechs', 'sieben', 'acht', 'neun', 'zehn', 'elf', 'zwölf',
            'dreizehn', 'vierzehn', 'fünfzehn', 'sechzehn', 'siebzehn', 'achtzehn', 'neunzehn')
_DE_TENS = ('', '', 'zwanzig', 'dreißig', 'vierzig', 'fünfzig', 'sechzig', 'siebzig', 'achtzig', 'neunzig')
_DE_SCALES = ((10 ** 12, 'Billion', 'Billionen'), (10 ** 9, 'Milliarde', 'Milliarden'), (10 ** 6, 'Million', 'Millionen'))

# German "1 Datei" -> "eine Datei": 1 before a capitalised word (a noun, also E-Mail; not all-caps
# abbreviations like GB or API, whose gender the ending does not tell)
_DE_ONE = re.compile(_START + r'1(?=\s+([A-ZÄÖÜ][\w-]*[a-zäöüß][\w-]*))')
_DATIVE = frozenset('mit nach von aus bei seit zu vor in'.split())
_FEMININE_ENDINGS = (
    'e', 'ung', 'heit', 'keit', 'schaft', 'ion', 'tät', 'ik', 'ei', 'ie', 'ur', 'enz', 'anz',
    'zeit', 'antwort', 'nachricht', 'bank', 'zahl', 'welt', 'arbeit', 'hand', 'stadt', 'nacht', 'sicht',
    'pflicht', 'schicht', 'fahrt', 'kraft', 'schrift', 'wahl', 'nummer', 'regel', 'maus',
    'app', 'mail', 'map', 'query', 'library', 'domain', 'config', 'form')
_NOT_FEMININE_ENDINGS = (  # masculine/neuter despite a feminine-looking ending
    'name', 'käse', 'experte', 'kollege', 'gedanke', 'buchstabe', 'wille', 'glaube', 'interesse',
    'gebäude', 'wochenende', 'byte', 'code', 'update', 'release', 'feature', 'package', 'cache',
    'service', 'template', 'interface', 'device', 'sample', 'issue', 'value', 'image', 'bundle',
    'node', 'case', 'file', 'merge', 'rebase', 'store', 'state', 'core', 'score')
_NOT_FEMININE_WORDS = frozenset('ende auge erbe junge kunde knie genie'.split())  # exact: Legende, Sekunde


def _de_below_1000(n, final=False, lead=True):
    """1..999 as one German word: 'ein' in compounds (hunderteintausend), 'eins' at the end;
    'einhundert' unless it leads the number (zehntausend einhundert, not "zehntausend hundert")."""
    hundreds, rest = divmod(n, 100)
    word = ((_DE_ONES[hundreds] if hundreds > 1 or not lead else '') + 'hundert') if hundreds else ''
    if rest == 1 and final:
        return word + 'eins'
    if rest < 20:
        return word + _DE_ONES[rest]
    tens, ones = divmod(rest, 10)
    return word + (_DE_ONES[ones] + 'und' if ones else '') + _DE_TENS[tens]


def de_number(n):
    """German words for 0 < n < 10**15, a space after each thousands group (12345 ->
    'zwölftausend dreihundertfünfundvierzig') - the model read that right every time."""
    parts = []
    for scale, one, many in _DE_SCALES:
        count, n = divmod(n, scale)
        if count:
            parts.append(f'eine {one}' if count == 1 else f'{_de_below_1000(count, lead=not parts)} {many}')
    thousands, n = divmod(n, 1000)
    if thousands:
        parts.append((_de_below_1000(thousands, lead=not parts) if thousands > 1 or parts else '') + 'tausend')
    if n:
        parts.append(_de_below_1000(n, final=True, lead=not parts))
    return ' '.join(parts)


def _previous_word(m):
    found = re.search(r'(\w+)\W*$', m.string[:m.start()])
    return found.group(1).lower() if found else ''


def _feminine(noun):
    """Guess: is this German noun feminine? By its ending (of the last part of a compound)."""
    word = noun.split('-')[-1].lower()
    if word in _NOT_FEMININE_WORDS or word.endswith(_NOT_FEMININE_ENDINGS):
        return False
    return word.endswith(_FEMININE_ENDINGS)


def _de_one(m):
    noun = m.group(1)
    if noun == 'Uhr':  # "um ein Uhr"
        return 'ein'
    dative = _previous_word(m) in _DATIVE
    if _feminine(noun):
        return 'einer' if dative else 'eine'
    return 'einem' if dative else 'ein'


def prepare(text, lang=None):
    """`text` as the model should get it; lang 'de' or 'en' (default: tts_client.language(text))."""
    if _CHINESE.search(text):
        return text
    lang = 'de' if (lang or tts_client.language(text)) == 'de' else 'en'
    de = lang == 'de'

    def fraction(m):
        a, b = int(m.group(1)), int(m.group(2))
        return f'{m.group(1)} {_OF[lang]} {m.group(2)}' if 0 < b and a <= b else m.group()

    def unit(m):
        number, space, abbr = m.groups()
        if not de and abbr == 's' and not space and number.isdigit() and len(number) > 1 and number.endswith('0'):
            return m.group()  # "the 1990s", "in his 20s"
        singular, plural = _UNIT_WORDS[lang][abbr]
        return f'{number} {singular if number == "1" else plural}'

    def de_decimal_point(m):
        whole, frac = m.groups()
        prev = _previous_word(m)
        if (len(frac) == 3 and whole != '0'  # thousands separator: 1.444 Bytes
                or prev in _VERSION_WORDS
                or prev in _DATE_WORDS and m.string[m.end():m.end() + 1] == '.' and 0 < int(whole) <= 31 and 0 < int(frac) <= 12):
            return m.group()
        return f'{whole},{frac}'

    def de_clock(m):
        hours, minutes = int(m.group(1)), int(m.group(2))
        return f'{hours} Uhr' + (f' {minutes}' if minutes else '')

    text = _FRACTION.sub(fraction, text)
    if de:
        text = _DE_DECIMAL_POINT.sub(de_decimal_point, text)
    text = _UNIT.sub(unit, text)
    if de:
        text = _DE_CLOCK.sub(de_clock, text)
    if de:
        def de_words(m):
            digits = m.group().replace('.', '')
            return de_number(int(digits)) if 5 <= len(digits) <= 15 else m.group()

        text = _DE_GROUPED.sub(de_words, text)
        text = _LONG.sub(de_words, text)
        text = _DE_ONE.sub(_de_one, text)
    else:
        text = _LONG.sub(lambda m: f'{int(m.group()):,}', text)
    return text
