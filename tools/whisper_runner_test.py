# Copyright 2026 JPChen2000 and the Feather contributors.
# SPDX-License-Identifier: Apache-2.0
"""Behavioral CLI and synthetic full-pipeline tests for native Whisper."""
import os
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
DEMO = Path(os.environ.get('FEATHER_WHISPER_DEMO', ROOT / 'build_new/bin/whisper_demo'))


class WhisperCliTest(unittest.TestCase):
    def run_demo(self, *args):
        self.assertTrue(DEMO.is_file(), 'native whisper_demo has not been implemented')
        return subprocess.run([str(DEMO), *args], text=True, capture_output=True)

    def test_help_describes_native_audio_input(self):
        result = self.run_demo('--help')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--model-dir', result.stdout)
        self.assertIn('--audio', result.stdout)

    def test_invalid_numbers_and_unknown_flags_are_errors(self):
        for args in (('--max-new-tokens', 'oops'), ('--max-new-tokens', '0'),
                     ('--max-new-tokens', '99999999999999999'), ('--backend', 'typo'),
                     ('--unknown', 'value'), ('--audio',)):
            with self.subTest(args=args):
                result = self.run_demo(*args)
                self.assertNotEqual(result.returncode, 0)
                self.assertTrue(result.stderr)

    def test_missing_model_has_actionable_error(self):
        result = self.run_demo('--model-dir', '/no/whisper/model', '--audio', '/no/audio.wav')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('whisper', result.stderr.lower())


if __name__ == '__main__':
    unittest.main()
