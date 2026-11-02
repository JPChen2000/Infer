# Copyright 2026 JPChen2000 and the Feather contributors.
# SPDX-License-Identifier: Apache-2.0

"""Resource export tests: no network, checkpoint, or Transformers dependency."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

from whisper_resources import export_resources, write_resources


def config():
    return dict(num_mel_bins=80, max_source_positions=4, d_model=8,
                decoder_layers=2, decoder_attention_heads=2, vocab_size=12,
                max_target_positions=16, decoder_start_token_id=7, eos_token_id=8,
                transcribe_token_id=9, no_timestamps_token_id=10, no_speech_token_id=11,
                is_multilingual=True, suppress_tokens=[11], begin_suppress_tokens=[0])


class ResourcesTest(unittest.TestCase):
    def test_writes_exact_ids_raw_bytes_and_special_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            pieces = [b' hello', b'\xe4', b'\xbd\xa0', b'\xe5\xa5\xbd', b'!', b' ', b''] + [b''] * 5
            write_resources(Path(tmp), config(), pieces, range(6, 12), {'zh': 6})
            data = (Path(tmp) / 'whisper.resources').read_bytes()
            self.assertEqual(data[:8], b'FWHSP001')
            self.assertEqual(struct.unpack_from('<7I', data, 8), (80, 4, 8, 2, 2, 12, 16))
            self.assertEqual(struct.unpack_from('<5q', data, 36), (7, 8, 9, 10, 11))
            self.assertIn(b'\x00\x02\x00\x00\x00\xbd\xa0', data)

    def test_export_decodes_bytelevel_and_generation_overrides(self):
        # GPT-2/Whisper byte alphabet: U+0120 is space and U+0142 is 0xa0.
        vocab = {'Ġhello': 0, 'ä': 1, '½ł': 2, 'å¥½': 3, '!': 4, 'Ġ': 5,
                 '<|zh|>': 6, '<|startoftranscript|>': 7, '<|endoftext|>': 8,
                 '<|transcribe|>': 9, '<|notimestamps|>': 10, '<|nospeech|>': 11}
        with tempfile.TemporaryDirectory() as source, tempfile.TemporaryDirectory() as output:
            root = Path(source)
            (root / 'tokenizer.json').write_text(json.dumps(dict(model=dict(type='BPE', vocab=vocab),
                added_tokens=[dict(id=i, content=t, special=True) for t, i in vocab.items() if i >= 6])))
            (root / 'generation_config.json').write_text(json.dumps(dict(is_multilingual=True,
                suppress_tokens=[4, 11], begin_suppress_tokens=[5], lang_to_id={'<|zh|>': 6},
                task_to_id={'transcribe': 9}, no_timestamps_token_id=10)))
            export_resources(root, Path(output), config())
            expected = Path(output) / 'whisper.resources'
            data = expected.read_bytes()
            write_resources(Path(output), {**config(), 'suppress_tokens': [4, 11],
                'begin_suppress_tokens': [5]}, [b' hello', b'\xe4', b'\xbd\xa0', b'\xe5\xa5\xbd', b'!', b' '] +
                [t.encode() for t, i in vocab.items() if i >= 6], range(6, 12), {'zh': 6})
            self.assertEqual(data, expected.read_bytes())
            tokenizer = json.loads((root / 'tokenizer.json').read_text())
            tokenizer['decoder'] = {'type': 'Metaspace'}
            (root / 'tokenizer.json').write_text(json.dumps(tokenizer))
            with self.assertRaises(ValueError):
                export_resources(root, Path(output), config())

    def test_rejects_bad_config_without_replacing_resource(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'whisper.resources').write_bytes(b'previous')
            for change in ({'d_model': 7}, {'eos_token_id': 99}, {'num_mel_bins': True},
                           {'suppress_tokens': [1, 1]}, {'is_multilingual': 'true'}):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    write_resources(root, {**config(), **change}, [b'a'] * 12, range(6, 12), {'zh': 6})
                self.assertEqual((root / 'whisper.resources').read_bytes(), b'previous')

    def test_export_rejects_duplicate_ids_and_duplicate_json_fields(self):
        with tempfile.TemporaryDirectory() as source, tempfile.TemporaryDirectory() as output:
            path = Path(source) / 'tokenizer.json'
            for text in ('{"model":{"vocab":{"a":0,"b":0}}}',
                         '{"model":{"vocab":{"a":0,"a":1}}}'):
                path.write_text(text)
                with self.subTest(text=text), self.assertRaises(ValueError):
                    export_resources(Path(source), Path(output), config())

    def test_export_rejects_malformed_tokenizer_objects(self):
        with tempfile.TemporaryDirectory() as source, tempfile.TemporaryDirectory() as output:
            path = Path(source) / 'tokenizer.json'
            for text in ('{"model":[]}', '{"model":{"vocab":[]}}',
                         '{"model":{"vocab":{"a":0}},"added_tokens":[{"id":[]}]}'):
                path.write_text(text)
                with self.subTest(text=text), self.assertRaises(ValueError):
                    export_resources(Path(source), Path(output), config())

    def test_english_only_allows_no_language_and_absent_no_speech(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_resources(Path(tmp), {**config(), 'is_multilingual': False,
                'no_speech_token_id': -1}, [b'a'] * 12, range(7, 11))
            data = (Path(tmp) / 'whisper.resources').read_bytes()
            self.assertEqual(data[76], 0)
            self.assertEqual(struct.unpack_from('<q', data, 68)[0], -1)


if __name__ == '__main__':
    unittest.main()
