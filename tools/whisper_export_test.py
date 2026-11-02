# Copyright 2026 JPChen2000 and the Feather contributors.
# SPDX-License-Identifier: Apache-2.0
"""Independent Transformers references for the native FP32 Whisper graphs.

Run after building flux2_component_probe and whisper_probe. CUDA is exercised by
default; set FEATHER_TEST_CUDA=0 only on systems without the CUDA backend.
"""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import WhisperConfig, WhisperForConditionalGeneration

from flux2_graph import FP32, INT64, TensorStore


ROOT = Path(__file__).resolve().parents[1]


def fixture(mel_bins=4):
    torch.manual_seed(617)
    config = WhisperConfig(
        d_model=16, encoder_layers=2, decoder_layers=2,
        encoder_attention_heads=2, decoder_attention_heads=4,
        encoder_ffn_dim=28, decoder_ffn_dim=32, vocab_size=37,
        num_mel_bins=mel_bins, max_source_positions=6, max_target_positions=8,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=1,
        dropout=0.0, attention_dropout=0.0, activation_dropout=0.0,
    )
    model = WhisperForConditionalGeneration(config).eval()
    # Exercise nontrivial affine normalization and attention biases.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if 'layer_norm' in name:
                parameter.uniform_(0.6, 1.4) if name.endswith('weight') else parameter.uniform_(-0.2, 0.2)
    features = torch.randn(1, mel_bins, 12)
    return model, features, TensorStore(model.state_dict()), config.to_dict()


def backends():
    return ('common',) if os.environ.get('FEATHER_TEST_CUDA', '1') == '0' else ('common', 'cuda')


class WhisperExportTest(unittest.TestCase):
    def test_reference_total_sequence_budget_and_language_tie(self):
        from whisper_reference_test import generation_budget, select_language
        self.assertEqual(generation_budget(8, 4, 128), 4)
        self.assertEqual(generation_budget(8, 8, 128), 0)
        self.assertEqual(generation_budget(8, 4, 2), 2)
        # Dictionary order must not override the lowest-ID argmax tie rule.
        logits = torch.zeros(10)
        logits[7] = logits[3] = 5
        self.assertEqual(select_language(logits, {'<|zh|>': 7, '<|en|>': 3}), 'en')

    def test_reference_requires_native_metadata_for_success(self):
        from whisper_reference_test import native_matches_reference
        reference = {'text': 'hello', 'language': 'en', 'tokens': [4, 7]}
        normal = subprocess.CompletedProcess([], 0, 'hello\n', 'language=en tokens=2 total_ms=1.5\n')
        self.assertTrue(native_matches_reference(normal, reference)['matches_reference'])
        for result in (subprocess.CompletedProcess([], 0, 'hello\n', ''),
                       subprocess.CompletedProcess([], 0, 'hello\n', 'language=zh tokens=2 total_ms=1.5\n'),
                       subprocess.CompletedProcess([], 0, 'hello\n', 'language=en tokens=3 total_ms=1.5\n'),
                       subprocess.CompletedProcess([], 1, 'hello\n', 'language=en tokens=2 total_ms=1.5\n')):
            self.assertFalse(native_matches_reference(result, reference)['matches_reference'])

    def test_full_tiny_and_base_architecture_shapes(self):
        from export_whisper_model import build_encoder, build_decoder
        for width, layers, heads in ((384, 4, 6), (512, 6, 8)):
            config = WhisperConfig(d_model=width, encoder_layers=layers, decoder_layers=layers,
                                   encoder_attention_heads=heads, decoder_attention_heads=heads,
                                   encoder_ffn_dim=width * 4, decoder_ffn_dim=width * 4)
            with torch.device('meta'):
                model = WhisperForConditionalGeneration(config)
            store = TensorStore(model.state_dict())
            with self.subTest(width=width):
                enc = build_encoder(store, config.to_dict())
                dec = build_decoder(store, config.to_dict())
                self.assertEqual(enc.value_info['input_features'][0], [1, 80, 3000])
                self.assertEqual(enc.value_info['encoder_hidden_states'][0], [1, 1500, width])
                self.assertEqual(dec.value_info['logits'][0], [1, 1, 51865])

    def test_reject_integer_checkpoint_weights(self):
        from export_whisper_model import build_encoder
        model, _, _, config = fixture()
        weights = dict(model.state_dict())
        weights['model.encoder.conv1.weight'] = weights['model.encoder.conv1.weight'].long()
        with self.assertRaisesRegex(ValueError, 'floating|dtype'):
            build_encoder(TensorStore(weights), config)

    def test_nonfinite_checkpoint_cannot_be_written(self):
        from export_whisper_model import build_encoder
        model, _, _, config = fixture()
        weights = dict(model.state_dict())
        weights['model.encoder.conv1.weight'][0, 0, 0] = float('nan')
        graph = build_encoder(TensorStore(weights), config)
        with tempfile.TemporaryDirectory() as temp, self.assertRaisesRegex(ValueError, 'finite'):
            graph.write(Path(temp) / 'encoder.fth', 'whisper_encoder')

    def test_cli_exports_complete_resources_and_failure_preserves_destination(self):
        from export_whisper_model import export_model
        model, _, _, config = fixture(mel_bins=80)
        config['is_multilingual'] = False
        config['suppress_tokens'] = []
        config['begin_suppress_tokens'] = []
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, target = root / 'source', root / 'target'
            source.mkdir()
            (source / 'config.json').write_text(json.dumps(config))
            save_file({key: value.clone().contiguous() for key, value in model.state_dict().items()}, source / 'model.safetensors')
            # Resource failure follows graph writing but must not publish either graph.
            target.mkdir()
            with self.assertRaises((ValueError, FileNotFoundError)):
                export_model(source, target)
            self.assertEqual(list(target.iterdir()), [])
            self.assertEqual(list(root.glob('.target-*')), [])
            special = {1: '<|startoftranscript|>', 2: '<|endoftext|>',
                       3: '<|transcribe|>', 4: '<|notimestamps|>'}
            vocab = {special.get(i, chr(65 + i)): i for i in range(37)}
            (source / 'vocab.json').write_text(json.dumps(vocab))
            export_model(source, target)
            self.assertEqual({p.name for p in target.iterdir()},
                             {'encoder.fth', 'decoder.fth', 'whisper.resources', 'export_info.json'})
            info = json.loads((target / 'export_info.json').read_text())
            self.assertEqual(len(info['source_sha256']['model.safetensors']), 64)
            self.assertEqual(set(info['artifacts_sha256']), {'encoder.fth', 'decoder.fth', 'whisper.resources'})
            with self.assertRaisesRegex(ValueError, 'empty'):
                export_model(source, target)

    def test_graph_contract(self):
        from export_whisper_model import build_encoder, build_decoder
        _, _, store, config = fixture()
        enc, dec = build_encoder(store, config), build_decoder(store, config)
        self.assertEqual(enc.inputs, ['input_features'])
        self.assertEqual(enc.outputs, ['encoder_hidden_states', 'cross_k.0', 'cross_v.0', 'cross_k.1', 'cross_v.1'])
        self.assertEqual(enc.value_info['input_features'], ([1, 4, 12], FP32))
        self.assertEqual(enc.value_info['encoder_hidden_states'], ([1, 6, 16], FP32))
        self.assertEqual(dec.value_info['input_ids'], ([1, 1], INT64))
        self.assertEqual(dec.value_info['position'], ([1], INT64))
        self.assertEqual(dec.outputs, ['logits'])
        self.assertEqual(dec.value_info['logits'], ([1, 1, 37], FP32))
        for i in range(2):
            self.assertEqual(enc.value_info[f'cross_k.{i}'], ([1, 4, 6, 4], FP32))
            self.assertEqual(dec.value_info[f'cache_v.{i}'], ([1, 4, 8, 4], FP32))
        for graph, component in ((enc, 'encoder'), (dec, 'decoder')):
            self.assertEqual(graph.metadata['whisper.schema'], 1)
            self.assertEqual(graph.metadata['whisper.component'], component)
            self.assertEqual(graph.metadata['whisper.max_target_positions'], 8)

    def test_reject_invalid_dimensions_and_unsupported_architecture(self):
        from export_whisper_model import build_encoder
        _, _, store, config = fixture()
        for changes in ({'d_model': 15}, {'decoder_layers': 0}, {'num_mel_bins': True},
                        {'max_source_positions': -1}, {'activation_function': 'relu'},
                        {'scale_embedding': True}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                build_encoder(store, {**config, **changes})

    def test_reject_missing_and_incorrect_checkpoint_shapes(self):
        from export_whisper_model import build_encoder, build_decoder
        model, _, _, config = fixture()
        for key, shape, builder in (
            ('model.encoder.conv1.weight', (16, 5, 3), build_encoder),
            ('model.decoder.layers.1.encoder_attn.k_proj.weight', (16, 17), build_encoder),
            ('model.decoder.layers.0.fc1.bias', (31,), build_decoder),
            ('proj_out.weight', (38, 16), build_decoder),
        ):
            weights = dict(model.state_dict())
            weights[key] = torch.zeros(shape)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key.replace('.', r'\.')):
                builder(TensorStore(weights), config)
        weights = dict(model.state_dict())
        del weights['model.encoder.layer_norm.bias']
        with self.assertRaisesRegex(ValueError, 'layer_norm.bias'):
            build_encoder(TensorStore(weights), config)

    def test_reject_checkpoint_layer_count_mismatch_and_output_bias(self):
        from export_whisper_model import build_encoder, build_decoder
        model, _, store, config = fixture()
        for key in ('encoder_layers', 'decoder_layers'):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'layers'):
                build_encoder(store, {**config, key: 1})
        weights = dict(model.state_dict())
        weights['proj_out.bias'] = torch.zeros(config['vocab_size'])
        with self.assertRaisesRegex(ValueError, 'proj_out.bias'):
            build_decoder(TensorStore(weights), config)

    def test_tied_projection_can_be_absent(self):
        from export_whisper_model import build_decoder
        model, _, _, config = fixture()
        weights = dict(model.state_dict())
        del weights['proj_out.weight']
        graph = build_decoder(TensorStore(weights), config)
        self.assertEqual(graph.value_info['logits'][0], [1, 1, 37])

    def test_encoder_native_matches_transformers_and_cross_projections(self):
        from export_whisper_model import build_encoder
        model, features, store, config = fixture()
        with torch.no_grad():
            hidden = model.model.encoder(features).last_hidden_state
            expected = {'encoder_hidden_states': hidden.numpy()}
            for i, layer in enumerate(model.model.decoder.layers):
                for short, projection in (('k', layer.encoder_attn.k_proj), ('v', layer.encoder_attn.v_proj)):
                    expected[f'cross_{short}.{i}'] = projection(hidden).reshape(1, 6, 4, 4).transpose(1, 2).numpy()
        probe = Path(os.environ.get('FEATHER_FLUX2_PROBE', ROOT / 'build_new/bin/flux2_component_probe'))
        self.assertTrue(probe.is_file(), 'build flux2_component_probe first')
        with tempfile.TemporaryDirectory(prefix='whisper-encoder-') as temp:
            root = Path(temp)
            build_encoder(store, config).write(root / 'encoder.fth', 'whisper_encoder')
            features.numpy().tofile(root / 'features.bin')
            for backend in backends():
                with self.subTest(backend=backend):
                    result = subprocess.run([str(probe), str(root / 'encoder.fth'), str(root / backend), backend,
                                             'input_features=' + str(root / 'features.bin')], capture_output=True, text=True, timeout=90)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    for name, reference in expected.items():
                        actual = np.fromfile(root / backend / (name + '.bin'), np.float32).reshape(reference.shape)
                        np.testing.assert_allclose(actual, reference, atol=2e-5, rtol=3e-4, err_msg=name)

    def test_multistep_native_decoder_matches_recomputed_transformers_prefix(self):
        from export_whisper_model import build_decoder
        model, features, store, config = fixture()
        tokens = [1, 13, 7, 29, 4, 18, 3, 11]
        with torch.no_grad():
            hidden = model.model.encoder(features).last_hidden_state
            expected = []
            for n in range(1, len(tokens) + 1):
                decoded = model.model.decoder(torch.tensor([tokens[:n]]), encoder_hidden_states=hidden, use_cache=True)
                expected.append(model.proj_out(decoded.last_hidden_state[:, -1:]).numpy())
            final_cache = decoded.past_key_values
            cross = {}
            for i, layer in enumerate(model.model.decoder.layers):
                for short, projection in (('k', layer.encoder_attn.k_proj), ('v', layer.encoder_attn.v_proj)):
                    cross[f'cross_{short}.{i}'] = projection(hidden).reshape(1, 6, 4, 4).transpose(1, 2).contiguous().numpy()
        probe = Path(os.environ.get('FEATHER_WHISPER_PROBE', ROOT / 'build_new/bin/whisper_probe'))
        self.assertTrue(probe.is_file(), 'build whisper_probe first')
        with tempfile.TemporaryDirectory(prefix='whisper-decoder-') as temp:
            root = Path(temp)
            build_decoder(store, config).write(root / 'decoder.fth', 'whisper_decoder')
            np.array(tokens, np.int64).tofile(root / 'tokens.bin')
            bindings = []
            for name, values in cross.items():
                values.tofile(root / (name + '.bin'))
                bindings.append(name + '=' + str(root / (name + '.bin')))
            for backend in backends():
                with self.subTest(backend=backend):
                    result = subprocess.run([str(probe), 'decoder', str(root / 'decoder.fth'), str(root / backend), backend,
                                             str(root / 'tokens.bin'), *bindings], capture_output=True, text=True, timeout=90)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    for i, reference in enumerate(expected):
                        actual = np.fromfile(root / backend / f'logits.{i}.bin', np.float32).reshape(reference.shape)
                        np.testing.assert_allclose(actual, reference, atol=2e-5, rtol=3e-4, err_msg=f'step {i}')
                    for i, layer in enumerate(final_cache):
                        for short, reference in (('k', layer[0]), ('v', layer[1])):
                            actual = np.fromfile(root / backend / f'cache_{short}.{i}.bin', np.float32).reshape(reference.shape)
                            np.testing.assert_allclose(actual, reference.numpy(), atol=2e-5, rtol=3e-4)


if __name__ == '__main__':
    unittest.main()
