"""Unit tests for tts_speaker.py: nicknames, projects, when to announce. Run from the repo root:
    .venv/bin/python -m unittest discover -v tests"""
import hashlib
import json
import os
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tts_speaker  # noqa: E402
from tts_speaker import ANNOUNCE_AFTER, FORGET_AFTER, NAME_HELD, NAMES, Speakers  # noqa: E402

T = int(time.time())  # "now"; files written by the tests have about this modification time


def start_index(key):
    return int(hashlib.sha1(key.encode()).hexdigest(), 16) % len(NAMES)


class ProjectTest(unittest.TestCase):
    def test_spoken_project_names(self):
        with tempfile.TemporaryDirectory() as home:
            def project(*parts, git=None):
                path = os.path.join(home, *parts)
                os.makedirs(path, exist_ok=True)
                if git:
                    os.makedirs(os.path.join(home, git, '.git'), exist_ok=True)
                return tts_speaker.project_name(path, home=home)

            self.assertEqual(project('Repositories', 'office-pi'), 'office pi')
            self.assertEqual(project('MagicMirror'), 'Magic Mirror')
            self.assertEqual(project('my_tool.v2'), 'my tool v2')
            self.assertEqual(project('HTTPServer'), 'HTTPServer')  # no lower-upper boundary: one word
            # a subdirectory of a Git checkout belongs to the checkout
            self.assertEqual(project('CosyVoice', 'cosyvoice', 'cli', git='CosyVoice'), 'Cosy Voice')
            self.assertEqual(tts_speaker.project_name(home, home=home), '')  # home: no project
            self.assertEqual(tts_speaker.project_name('/', home=home), '')

    def test_announcement(self):
        self.assertEqual(tts_speaker.announcement('Otto', 'Cosy Voice', 'en'), 'Hey, Otto here, working on Cosy Voice.')
        self.assertEqual(tts_speaker.announcement('Otto', '', 'en'), 'Hey, Otto here.')
        self.assertEqual(tts_speaker.announcement('Ida', 'office pi', 'de'), 'Hallo, hier ist Ida, ich arbeite an office pi.')
        self.assertEqual(tts_speaker.announcement('Ida', '', 'de'), 'Hallo, hier ist Ida.')
        # a session back after a break
        self.assertEqual(tts_speaker.announcement('Otto', 'Cosy Voice', 'en', again=True),
                         'Hey, Otto here again, working on Cosy Voice.')
        self.assertEqual(tts_speaker.announcement('Otto', '', 'en', again=True), 'Hey, Otto here again.')
        self.assertEqual(tts_speaker.announcement('Ida', 'office pi', 'de', again=True),
                         'Hallo, hier ist wieder Ida, ich arbeite an office pi.')

    def test_names_and_keys(self):
        for good in ('Ida', 'Anna-Lena', "O'Neil", 'Jean Luc', 'Jürgen', 'Zoë'):
            self.assertTrue(tts_speaker.valid_name(good), good)
        for bad in ('', 'R2D2', 'a  b', '-x', 'x-', 'x' * 25, 'Ida\n', '../etc'):
            self.assertFalse(tts_speaker.valid_name(bad), bad)
        self.assertEqual(tts_speaker.speaker_key('ses_d81efed2cffe2PaXpKD4VS6fwt'), 'ses_d81efed2cffe2PaXpKD4VS6fwt')
        for unusable in (None, '', '../x', 'a/b', 42):  # missing, or not a safe file name: this process
            self.assertEqual(tts_speaker.speaker_key(unusable), f'pid-{os.getpid()}')


class SpeakersTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.speakers = Speakers(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def test_a_name_per_speaker(self):
        a = self.speakers.name('ses_a', now=T)
        self.assertIn(a, NAMES)
        self.assertEqual(self.speakers.name('ses_a', now=T + 5), a)  # stays
        # two speakers whose hashes pick the same name still get different ones
        twin = next(k for k in (f'ses_{i}' for i in range(1000)) if k != 'ses_a' and start_index(k) == start_index('ses_a'))
        b = self.speakers.name(twin, now=T + 10)
        self.assertNotEqual(a, b)
        self.assertEqual(b, NAMES[(start_index('ses_a') + 1) % len(NAMES)])

    def test_names_are_held_then_released_then_forgotten(self):
        a = self.speakers.name('ses_a', now=T)
        twin = next(k for k in (f'ses_{i}' for i in range(1000)) if start_index(k) == start_index('ses_a'))
        self.assertEqual(self.speakers.name(twin, now=T + NAME_HELD + 1), a)  # 'ses_a' was quiet too long
        self.speakers.name('ses_old', now=T)
        self.speakers.name('ses_new', now=T + FORGET_AFTER + 1)
        with open(self.speakers.path) as f:
            names = json.load(f)['names']
        self.assertNotIn('ses_old', names)
        self.assertIn('ses_new', names)

    def test_chosen_names_win_and_are_taken(self):
        os.makedirs(self.speakers.chosen_dir)
        auto = NAMES[start_index('ses_b')]
        with open(os.path.join(self.speakers.chosen_dir, 'ses_a'), 'w') as f:
            f.write(auto + '\n')
        self.assertEqual(self.speakers.name('ses_a', now=T), auto)
        self.assertNotEqual(self.speakers.name('ses_b', now=T), auto)  # chosen elsewhere: not given out
        with open(os.path.join(self.speakers.chosen_dir, 'ses_c'), 'w') as f:
            f.write('R2D2')  # not a name: ignored
        self.assertIn(self.speakers.name('ses_c', now=T), NAMES)

    def test_dropping_a_chosen_name_brings_the_automatic_one_back(self):
        auto = self.speakers.name('ses_a', now=T)
        os.makedirs(self.speakers.chosen_dir)
        chosen = os.path.join(self.speakers.chosen_dir, 'ses_a')
        with open(chosen, 'w') as f:
            f.write('Zoe')
        self.assertEqual(self.speakers.name('ses_a', now=T + 1), 'Zoe')
        os.remove(chosen)
        self.assertEqual(self.speakers.name('ses_a', now=T + 2), auto)

    def test_when_to_announce(self):
        s = self.speakers
        self.assertTrue(s.due('ses_a', now=T))  # nobody spoke yet
        s.spoke('ses_a', now=T)
        self.assertFalse(s.due('ses_a', now=T + 30))
        self.assertTrue(s.due('ses_b', now=T + 30))  # a change of speaker
        self.assertTrue(s.due('ses_a', now=T + ANNOUNCE_AFTER + 1))  # a long silence
        self.assertTrue(s.due('ses_a', 'always', now=T + 30))
        self.assertFalse(s.due('ses_b', 'off', now=T + 30))
        s.spoke('ses_a', 'Otto', now=T + 40)
        self.assertFalse(s.due('ses_a', name='Otto', now=T + 50))
        self.assertTrue(s.due('ses_a', name='Zoe', now=T + 50))  # renamed: announce the new name

    def test_damaged_state_and_forget(self):
        with open(self.speakers.path, 'w') as f:
            f.write('{"names": [')
        self.assertIn(self.speakers.name('ses_a', now=T), NAMES)  # starts afresh
        self.speakers.spoke('ses_a', now=T)
        os.makedirs(self.speakers.chosen_dir, exist_ok=True)
        open(os.path.join(self.speakers.chosen_dir, 'ses_a'), 'w').close()
        self.speakers.forget('ses_a')
        self.assertTrue(self.speakers.due('ses_a', now=T + 1))
        self.assertFalse(os.path.exists(os.path.join(self.speakers.chosen_dir, 'ses_a')))
        with open(self.speakers.path) as f:
            self.assertEqual(json.load(f)['names'], {})


if __name__ == '__main__':
    unittest.main()
