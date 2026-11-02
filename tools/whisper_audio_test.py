#!/usr/bin/env python3
# Copyright 2026 JPChen2000 and the Feather contributors.
# SPDX-License-Identifier: Apache-2.0
"""Compare the native frontend with independent Transformers and PyTorch.

Run with FEATHER_WHISPER_PROBE=/path/to/whisper_probe python tools/whisper_audio_test.py.
The probe accepts --audio-features --input WAV --output RAW --mel-bins N.
"""
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import numpy as np
from transformers import WhisperFeatureExtractor


PROBE = Path(os.environ.get("FEATHER_WHISPER_PROBE", "build_new/bin/whisper_probe")).resolve()


def write_float_wav(path, samples):
    data = np.asarray(samples, dtype="<f4").tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, 16000, 64000, 4, 32)
    body = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)


class WhisperAudioReferenceTest(unittest.TestCase):
    def test_native_features_match_independent_reference(self):
        """Catch wrong padding, FFT scale/window, Mel filters, layout or clipping."""
        self.assertTrue(PROBE.is_file(), f"missing probe: {PROBE}")
        rng = np.random.default_rng(731)
        t = np.arange(16037, dtype=np.float64) / 16000
        fixtures = {
            "silence": np.zeros(1, dtype=np.float32),
            "one_sample": np.array([0.25], dtype=np.float32),
            "short": np.array([0.5, -0.3, 0.1, 0.0, -0.2], dtype=np.float32),
            "normal": (0.25 * np.sin(2 * np.pi * 440 * t) + 0.1 * np.cos(2 * np.pi * 3127 * t)
                       + 0.01 * rng.standard_normal(t.size)).astype(np.float32),
            "full": (0.025 * rng.standard_normal(480000)).astype(np.float32),
        }
        with tempfile.TemporaryDirectory(prefix="whisper_audio_reference_") as tmp:
            tmp = Path(tmp)
            for bins in (80, 128):
                reference = WhisperFeatureExtractor(feature_size=bins)
                for name, samples in fixtures.items():
                    with self.subTest(bins=bins, fixture=name):
                        write_float_wav(tmp / "input.wav", samples)
                        completed = subprocess.run([str(PROBE), "--audio-features", "--input", str(tmp / "input.wav"),
                                                    "--output", str(tmp / "out.raw"), "--mel-bins", str(bins)],
                                                   text=True, capture_output=True)
                        self.assertEqual(completed.returncode, 0, completed.stderr)
                        actual = np.fromfile(tmp / "out.raw", dtype="<f4").reshape(bins, 3000)
                        expected = reference(samples, sampling_rate=16000, return_tensors="np").input_features[0]
                        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-5)
                        print(f"{bins} Mel {name}: max abs error {np.max(np.abs(actual - expected)):.3g}")
                        # Separately check PyTorch's FP32 STFT against the same native output.
                        import torch
                        padded = np.pad(samples, (0, 480000 - len(samples)))
                        spec = torch.stft(torch.from_numpy(padded), 400, 160, window=torch.hann_window(400),
                                          return_complex=True).abs().square()[:, :-1]
                        mel = torch.from_numpy(reference.mel_filters.T.astype(np.float32)) @ spec
                        log = torch.clamp(mel, min=1e-10).log10()
                        expected_torch = ((torch.maximum(log, log.max() - 8) + 4) / 4).numpy()
                        np.testing.assert_allclose(actual, expected_torch, rtol=0, atol=3e-5)


if __name__ == "__main__":
    unittest.main()
