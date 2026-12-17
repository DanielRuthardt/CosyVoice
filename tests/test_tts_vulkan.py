"""Unit tests for tts_vulkan's choices (no GPU needed, no model loaded). Run from the repo root:
    .venv/bin/python -m unittest discover -v tests"""
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tts_vulkan  # noqa: E402

RX_6800 = ('AMD Radeon RX 6800 (RADV NAVI21)', 'discrete', 0x1002)
RX_6600_XT = ('AMD Radeon RX 6600 XT (RADV NAVI23)', 'discrete', 0x1002)
IGPU = ('Intel(R) Graphics (ARL)', 'integrated', 0x8086)
LLVMPIPE = ('llvmpipe (LLVM 22.1.2, 256 bits)', 'CPU', 0x10005)


class AdapterTest(unittest.TestCase):
    def test_numbered_like_dawn(self):
        # Dawn, high-performance preference: discrete GPUs first, in Vulkan's order, then integrated, then CPU
        order = tts_vulkan._dawn_order([LLVMPIPE, IGPU, RX_6800, RX_6600_XT])
        self.assertEqual([a[1] for a in order], [RX_6800[0], RX_6600_XT[0], IGPU[0], LLVMPIPE[0]])
        self.assertEqual([a[0] for a in order], [0, 1, 2, 3])

    def test_choice(self):
        cases = {  # (Vulkan devices, TTS_VULKAN_ADAPTER): name of the chosen GPU, or None
            ((IGPU, RX_6800, LLVMPIPE), ''): RX_6800[0],  # the integrated GPU is not chosen on its own...
            ((IGPU, RX_6800, LLVMPIPE), '1'): IGPU[0],  # ...only on request
            ((IGPU, LLVMPIPE), ''): None,
            ((IGPU, RX_6800), '5'): None,  # no such adapter
            ((), ''): None,  # no Vulkan loader or driver
        }
        for (devices, wanted), name in cases.items():
            with self.subTest(devices=[d[0] for d in devices], wanted=wanted), \
                    mock.patch.object(tts_vulkan, 'adapters', return_value=tts_vulkan._dawn_order(devices)), \
                    mock.patch.dict(os.environ, {'TTS_VULKAN_ADAPTER': wanted}):
                chosen = tts_vulkan.choose_adapter()
                self.assertEqual(chosen and chosen[1], name)


class LoadModelTest(unittest.TestCase):
    def test_unknown_backend(self):
        with self.assertRaises(ValueError):
            tts_vulkan.load_model(tts_vulkan.DEFAULT_MODEL, 'rocm')

    def test_missing_model_is_not_downloaded(self):
        # CosyVoice's AutoModel would take the path for a ModelScope model id and ask ModelScope for it
        with tempfile.TemporaryDirectory() as empty, self.assertRaises(FileNotFoundError):
            tts_vulkan._auto_model(os.path.join(empty, 'Fun-CosyVoice3-0.5B'), fp16=False)


if __name__ == '__main__':
    unittest.main()
