"""Unit tests for the daemon's streaming decision (no model is loaded). Run from the repo root:
    .venv/bin/python -m unittest discover -v tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tts_daemon  # noqa: E402  (imports torch and FastAPI; the model loads only when the app starts)


class StreamingTest(unittest.TestCase):
    def tearDown(self):
        tts_daemon.STREAM_MODE = 'auto'

    def test_speed_after_the_first_chunk(self):
        # first chunk at t=0 (paid the warm-up); 2 s of audio followed within 0.5 s
        self.assertAlmostEqual(tts_daemon.stream_rtf([0.0, 0.2, 0.5], [24000, 24000, 24000], 24000), 0.25)
        self.assertIsNone(tts_daemon.stream_rtf([0.0], [24000], 24000))  # one chunk: unknown
        self.assertIsNone(tts_daemon.stream_rtf([], [], 24000))

    def test_decision(self):
        cases = {  # (mode, rtf, on a GPU - CUDA or Vulkan): stream?
            ('auto', 0.24, True): True, ('auto', 0.8, True): True, ('auto', 0.81, True): False,
            ('auto', 6.2, True): False, ('auto', None, True): False, ('auto', 0.24, False): False,
            ('on', 6.2, True): True, ('on', None, True): True, ('on', 0.24, False): False,
            ('off', 0.24, True): False,
        }
        for (mode, rtf, gpu), want in cases.items():
            with self.subTest(mode=mode, rtf=rtf, gpu=gpu):
                tts_daemon.STREAM_MODE = mode
                self.assertEqual(tts_daemon.streaming_on(rtf, gpu), want)


if __name__ == '__main__':
    unittest.main()
