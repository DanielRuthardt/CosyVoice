"""Tests for tts_text.prepare(). Run from the repo root:
    .venv/bin/python -m unittest discover -v tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tts_text  # noqa: E402

SAME = None  # expected: unchanged

GERMAN = [
    ('Der Build hat 3 Fehler und 24 Warnungen.', SAME),
    # x/y
    ('24/24 Checks sind bestanden.', '24 von 24 Checks sind bestanden.'),
    ('Release am 16/12/2026, Pfad src/2024/x, 24/7 erreichbar', SAME),
    # decimal point
    ('Die erste Audioausgabe kam nach 0.7 s.', 'Die erste Audioausgabe kam nach 0,7 Sekunden.'),
    ('Der Speicher liegt bei 2.3 GB, das sind 2.5% weniger.', 'Der Speicher liegt bei 2,3 GB, das sind 2,5% weniger.'),
    ('Nach 0.123 s, 1.5 Millionen Tokens', 'Nach 0,123 Sekunden, 1,5 Millionen Tokens'),
    ('Der Faktor ist 2.5, der Echtzeitfaktor 0.22. Am Ende 3.7.', 'Der Faktor ist 2,5, der Echtzeitfaktor 0,22. Am Ende 3,7.'),
    ('Die Datei hat 1.444 Bytes.', SAME),  # thousands separator
    ('Wir verwenden Python 3.10, Node 18.2, Ubuntu 24.04 und mcp in Version 2.3, IP 192.168.1.1', SAME),
    ('Das Update kommt am 2.5. und das nächste am 16.12.2026, Stand 1.12.', SAME),  # dates
    # units
    ('Der Daemon startet in 15 s, das dauerte 250ms.', 'Der Daemon startet in 15 Sekunden, das dauerte 250 Millisekunden.'),
    ('Die Antwort kam nach 3 min, also 0,05 h.', 'Die Antwort kam nach 3 Minuten, also 0,05 Stunden.'),
    ('Es hat 1 s gedauert, nach 1 min war es fertig.', 'Es hat eine Sekunde gedauert, nach einer Minute war es fertig.'),
    # clock times
    ('Um 14:30 Uhr beginnt das Meeting, um 9:05 Uhr der Build.', 'Um 14 Uhr 30 beginnt das Meeting, um 9 Uhr 5 der Build.'),
    ('Ab 14:00 läuft der Build, um 1:30 Uhr der nächste.', 'Ab 14 Uhr läuft der Build, um ein Uhr 30 der nächste.'),
    ('Um 14:30 Uhr: Deploy. Danach 15:45 Uhr.', 'Um 14 Uhr 30: Deploy. Danach 15 Uhr 45.'),
    ('Log von 12:30:45, Format 16:9', SAME),
    # long numbers
    ('Das Training hatte 12345 Schritte, der Port ist 50777.',
     'Das Training hatte zwölftausend dreihundertfünfundvierzig Schritte, der Port ist fünfzigtausend siebenhundertsiebenundsiebzig.'),
    ('Die Abtastrate ist 24000 Hertz, die Datei 216.775 Bytes groß.',
     'Die Abtastrate ist vierundzwanzigtausend Hertz, die Datei zweihundertsechzehntausend siebenhundertfünfundsiebzig Bytes groß.'),
    ('Es waren 15000 ms und 1.234.567 Tokens.', 'Es waren fünfzehntausend Millisekunden und eine Million zweihundertvierunddreißigtausend fünfhundertsiebenundsechzig Tokens.'),
    ('Seit 2019 sind es 7 Jahre; ID 00042, Commit 2d8edda, 12345abc, 1234567890123456', SAME),
    # 1 before a noun
    ('Ich habe 1 Datei geändert und 1 Test hinzugefügt.', 'Ich habe eine Datei geändert und ein Test hinzugefügt.'),
    ('Es gibt 1 Warnung und 1 Problem, mit 1 Fehler in 1 Datei.',
     'Es gibt eine Warnung und ein Problem, mit einem Fehler in einer Datei.'),
    ('1 E-Mail, 1 Docker-Image, 1 Gigabyte, 1 Update, 1 Datenbank',
     'eine E-Mail, ein Docker-Image, ein Gigabyte, ein Update, eine Datenbank'),
    ('1 Legende, 1 Wochenende, 1 Sekunde, 1 Kunde', 'eine Legende, ein Wochenende, eine Sekunde, ein Kunde'),
    ('Um 1 Uhr: 1 GB, 1 von 3 Tests, Version 1, 21 Dateien', 'Um ein Uhr: 1 GB, 1 von 3 Tests, Version 1, 21 Dateien'),
]

ENGLISH = [
    ('The build has 3 errors and 24 warnings.', SAME),
    ('24/24 checks passed.', '24 of 24 checks passed.'),
    ('The first audio was ready after 0.7 s.', 'The first audio was ready after 0.7 seconds.'),
    ('It took 1 s, then 250ms, then 2 h and 3 min.', 'It took 1 second, then 250 milliseconds, then 2 hours and 3 minutes.'),
    ('Music of the 1990s and the 80s', SAME),
    ('Training took 12345 steps on port 50777.', 'Training took 12,345 steps on port 50,777.'),
    ('The file has 216,775 bytes; Python 3.10, mcp 2.3.0, 14:30, the 21st run, $5, €60, 1 file', SAME),
]


class PrepareTest(unittest.TestCase):
    def check(self, cases, lang):
        for text, want in cases:
            with self.subTest(text=text):
                self.assertEqual(tts_text.prepare(text, lang), text if want is SAME else want)

    def test_german(self):
        self.check(GERMAN, 'de')

    def test_english(self):
        self.check(ENGLISH, 'en')

    def test_de_number(self):
        for n, words in ((10000, 'zehntausend'), (10100, 'zehntausend einhundert'), (21001, 'einundzwanzigtausend eins'),
                         (100000, 'hunderttausend'), (101001, 'hunderteintausend eins'), (1000001, 'eine Million eins'),
                         (1001000, 'eine Million eintausend'), (17016070, 'siebzehn Millionen sechzehntausend siebzig'),
                         (330000000000, 'dreihundertdreißig Milliarden')):
            self.assertEqual(tts_text.de_number(n), words)

    def test_language_detected(self):
        self.assertEqual(tts_text.prepare('Der Build hat 24/24 Checks bestanden.'),
                         'Der Build hat 24 von 24 Checks bestanden.')
        self.assertEqual(tts_text.prepare('All 24/24 checks passed.'), 'All 24 of 24 checks passed.')

    def test_chinese_untouched(self):
        text = '完成了24/24个测试，用时15 s，共12345步。'
        self.assertEqual(tts_text.prepare(text), text)


class FrontendTest(unittest.TestCase):
    """Prepared text passes the patched upstream frontend intact (needs .venv: inflect, regex)."""

    def test_numbers_survive_frontend(self):
        import inflect

        from cosyvoice.utils.frontend_utils import spell_out_number, split_paragraph
        parser = inflect.engine()
        for text, want in GERMAN + ENGLISH:
            if '00042' in text:
                continue  # leading zero / inside a word: left to the frontend's English fallback
            prepared = text if want is SAME else want
            with self.subTest(text=prepared):
                # no 5+ digit run left for the English fallback
                self.assertEqual(spell_out_number(prepared, parser, min_digits=5), prepared)
                # forced split at every punctuation mark: no segment starts inside a number
                segments = split_paragraph(prepared, str.split, 'en', token_max_n=1, token_min_n=0, merge_len=0)
                self.assertEqual(''.join(segments).rstrip('.'), prepared.rstrip('.'))
                for before, after in zip(segments, segments[1:]):
                    self.assertFalse(before[-2:-1].isdigit() and after[:1].isdigit(), (before, after))


if __name__ == '__main__':
    unittest.main()
