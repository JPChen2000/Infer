#!/usr/bin/env python3
# Copyright 2026 JPChen2000 and the Feather contributors.
# SPDX-License-Identifier: Apache-2.0
"""Export native fixed-shape FP32 Whisper encoder and cached decoder graphs.

The source is an unquantized Hugging Face Whisper safetensors directory. Runtime
tokenizer resources and both graphs are published together after all export
steps succeed; failed exports leave the destination untouched.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
from safetensors import safe_open

from flux2_graph import FP32, INT64, Graph, TensorStore


DIMENSIONS = {
    'mel_bins': 'num_mel_bins', 'audio_positions': 'max_source_positions',
    'd_model': 'd_model', 'decoder_layers': 'decoder_layers',
    'decoder_heads': 'decoder_attention_heads', 'vocab_size': 'vocab_size',
    'max_target_positions': 'max_target_positions',
}


def validate_config(config):
    """Validate architectural assumptions, including synthetic small models."""
    fields = set(DIMENSIONS.values()) | {'encoder_layers', 'encoder_attention_heads',
                                        'encoder_ffn_dim', 'decoder_ffn_dim'}
    for key in fields:
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('encoder_attention_heads', 'decoder_attention_heads'):
        if config['d_model'] % config[key]:
            raise ValueError(f'd_model must be divisible by {key}')
    if config.get('activation_function', 'gelu') != 'gelu':
        raise ValueError('only exact gelu activation_function is supported')
    if config.get('scale_embedding', False):
        raise ValueError('scale_embedding is not supported')
    if config.get('model_type', 'whisper') != 'whisper':
        raise ValueError('model_type must be whisper')
    return {key: config[source] for key, source in DIMENSIONS.items()}


def _validate_weights(store, config, component):
    d = config['d_model']
    expected = {}
    for key in store.keys():
        match = re.match(r'^model\.(encoder|decoder)\.layers\.(\d+)\.', key)
        if match and int(match[2]) >= config[match[1] + '_layers']:
            raise ValueError(f'{key}: checkpoint layers exceed configured {match[1]}_layers')
    if 'proj_out.bias' in store:
        raise ValueError('unexpected checkpoint tensor: proj_out.bias')

    def affine(prefix, shape, bias=True):
        expected[prefix + '.weight'] = shape
        if bias:
            expected[prefix + '.bias'] = [shape[0]]
        elif prefix + '.bias' in store:
            raise ValueError(f'unexpected checkpoint tensor: {prefix}.bias')

    def attention(prefix, cross_only=False):
        for projection in ('k_proj', 'v_proj') if cross_only else ('q_proj', 'k_proj', 'v_proj', 'out_proj'):
            affine(prefix + '.' + projection, [d, d], projection != 'k_proj')

    def layer(prefix, ffn, decoder=False):
        attention(prefix + '.self_attn')
        affine(prefix + '.self_attn_layer_norm', [d])
        if decoder:
            attention(prefix + '.encoder_attn')
            affine(prefix + '.encoder_attn_layer_norm', [d])
        affine(prefix + '.fc1', [ffn, d])
        affine(prefix + '.fc2', [d, ffn])
        affine(prefix + '.final_layer_norm', [d])

    if component == 'encoder':
        affine('model.encoder.conv1', [d, config['num_mel_bins'], 3])
        affine('model.encoder.conv2', [d, d, 3])
        expected['model.encoder.embed_positions.weight'] = [config['max_source_positions'], d]
        for i in range(config['encoder_layers']):
            layer(f'model.encoder.layers.{i}', config['encoder_ffn_dim'])
        affine('model.encoder.layer_norm', [d])
        for i in range(config['decoder_layers']):
            attention(f'model.decoder.layers.{i}.encoder_attn', cross_only=True)
    else:
        expected['model.decoder.embed_tokens.weight'] = [config['vocab_size'], d]
        expected['model.decoder.embed_positions.weight'] = [config['max_target_positions'], d]
        for i in range(config['decoder_layers']):
            layer(f'model.decoder.layers.{i}', config['decoder_ffn_dim'], decoder=True)
        affine('model.decoder.layer_norm', [d])
        if 'proj_out.weight' in store:
            expected['proj_out.weight'] = [config['vocab_size'], d]
    for key, shape in expected.items():
        actual = store.shape(key)
        if actual != shape:
            raise ValueError(f'{key}: expected {shape}, got {actual}')
    if store.arrays is not None:
        for key in expected:
            tensor = store.arrays[key]
            dtype = getattr(tensor, 'dtype', None)
            floating = tensor.is_floating_point() if hasattr(tensor, 'is_floating_point') else (
                np.asarray(tensor).dtype.kind == 'f' or str(dtype) == 'bfloat16')
            if not floating:
                raise ValueError(f'{key}: checkpoint dtype must be floating point')
    else:
        for path in {store.files[key] for key in expected}:
            with safe_open(path, framework='pt', device='cpu') as handle:
                for key in expected:
                    if store.files[key] == path and handle.get_slice(key).get_dtype() not in ('F32', 'F16', 'BF16'):
                        raise ValueError(f'{key}: checkpoint dtype must be floating point')


class WhisperGraph(Graph):
    """Local validation around the shared, lazy FP32 graph writer."""
    def weight(self, *args, **kwargs):
        name = super().weight(*args, **kwargs)
        if name not in getattr(self, '_checked_weights', set()):
            loader = self.external_constant_loaders[name]

            def checked():
                value = loader()
                if not np.all(np.isfinite(value)):
                    raise ValueError(f'{name}: checkpoint weights must be finite')
                return value

            self.external_constant_loaders[name] = checked
            if not hasattr(self, '_checked_weights'):
                self._checked_weights = set()
            self._checked_weights.add(name)
        return name


def _graph(store, config, component):
    dims = validate_config(config)
    _validate_weights(store, config, component)
    graph = WhisperGraph(store)
    graph.metadata.update({'whisper.schema': 1, 'whisper.component': component})
    graph.metadata.update({'whisper.' + name: value for name, value in dims.items()})
    return graph


def _norm(g, x, prefix):
    return g.normalize(x, epsilon=1e-5, weight_key=prefix + '.weight', bias_key=prefix + '.bias')


def _gelu(g, x):
    # Exact Transformers GELU: x * 0.5 * (1 + erf(x / sqrt(2))).
    erf = g.unary_op('Erf', g.binary_op('Mul', x, g.constant_float(2 ** -0.5)))
    return g.binary_op('Mul', g.binary_op('Mul', x, g.constant_float(0.5)),
                       g.binary_op('Add', erf, g.constant_float(1.0)))


def _heads(g, x, heads):
    _, length, width = g.shape(x)
    x = g.reshape(x, [1, length, heads, width // heads], 'split_heads')
    return g.transpose(x, [0, 2, 1, 3], [1, heads, length, width // heads], 'heads')


def _projection(g, x, prefix, projection, heads):
    return _heads(g, g.linear(x, prefix + '.' + projection + '.weight', bias=projection != 'k_proj'), heads)


def _attend(g, x, prefix, heads, cross=None, cache=None):
    query = _projection(g, x, prefix, 'q_proj', heads)
    if cross is None:
        key = _projection(g, x, prefix, 'k_proj', heads)
        value = _projection(g, x, prefix, 'v_proj', heads)
    else:
        key, value = cross
    if cache is None:
        attended = g.attention(query, key, value)
    else:
        attended = g.node('CachedAttention', [query, key, value, *cache], g.fresh('cached_attention'),
                          [g.shape(query)], FP32, scale=float(g.shape(query)[-1] ** -0.5),
                          causal=1, round_intermediates=0)
    _, _, length, depth = g.shape(attended)
    attended = g.transpose(attended, [0, 2, 1, 3], [1, length, heads, depth], 'merge_heads')
    attended = g.reshape(attended, [1, length, heads * depth], 'attention_flat')
    return g.linear(attended, prefix + '.out_proj.weight', bias=True)


def _ffn(g, x, prefix):
    hidden = _norm(g, x, prefix + '.final_layer_norm')
    hidden = _gelu(g, g.linear(hidden, prefix + '.fc1.weight', bias=True))
    return g.binary_op('Add', x, g.linear(hidden, prefix + '.fc2.weight', bias=True))


def _output(g, x, name):
    g.node('Identity', [x], name, [g.shape(x)], FP32)
    g.output(name)


def build_encoder(store: TensorStore, config: dict) -> Graph:
    g = _graph(store, config, 'encoder')
    d, positions, mel = config['d_model'], config['max_source_positions'], config['num_mel_bins']
    x = g.input('input_features', [1, mel, positions * 2], FP32)
    x = g.reshape(x, [1, mel, 1, positions * 2], 'conv_input')
    for i, stride in ((1, 1), (2, 2)):
        prefix = f'model.encoder.conv{i}'
        length = positions * 2 if i == 1 else positions
        weight_shape = g.store.shape(prefix + '.weight')
        x = g.node('Conv2D', [x, g.weight(prefix + '.weight', reshape=[d, weight_shape[1], 1, 3]),
                              g.weight(prefix + '.bias')], g.fresh('conv'), [[1, d, 1, length]], FP32,
                   stride_h=1, stride_w=stride, pad_h=0, pad_w=1, group=1)
        x = _gelu(g, x)
    x = g.reshape(x, [1, d, positions], 'conv_flat')
    x = g.transpose(x, [0, 2, 1], [1, positions, d], 'encoder_tokens')
    x = g.binary_op('Add', x, g.weight('model.encoder.embed_positions.weight'))
    for i in range(config['encoder_layers']):
        prefix = f'model.encoder.layers.{i}'
        hidden = _norm(g, x, prefix + '.self_attn_layer_norm')
        x = g.binary_op('Add', x, _attend(g, hidden, prefix + '.self_attn', config['encoder_attention_heads']))
        x = _ffn(g, x, prefix)
    x = _norm(g, x, 'model.encoder.layer_norm')
    _output(g, x, 'encoder_hidden_states')
    for i in range(config['decoder_layers']):
        prefix = f'model.decoder.layers.{i}.encoder_attn'
        for short, projection in (('k', 'k_proj'), ('v', 'v_proj')):
            _output(g, _projection(g, x, prefix, projection, config['decoder_attention_heads']), f'cross_{short}.{i}')
    return g


def build_decoder(store: TensorStore, config: dict) -> Graph:
    g = _graph(store, config, 'decoder')
    d, heads = config['d_model'], config['decoder_attention_heads']
    positions, context = config['max_source_positions'], config['max_target_positions']
    ids = g.input('input_ids', [1, 1], INT64)
    position = g.input('position', [1], INT64)
    for i in range(config['decoder_layers']):
        for short in ('k', 'v'):
            g.input(f'cross_{short}.{i}', [1, heads, positions, d // heads], FP32)
        for short in ('k', 'v'):
            g.input(f'cache_{short}.{i}', [1, heads, context, d // heads], FP32)
    embedding = g.node('Gather', [g.weight('model.decoder.embed_tokens.weight'), ids],
                       g.fresh('embedding'), [[1, 1, d]], FP32, axis=0)
    pos = g.node('Gather', [g.weight('model.decoder.embed_positions.weight'), position],
                 g.fresh('position_embedding'), [[1, d]], FP32, axis=0)
    x = g.binary_op('Add', embedding, pos)
    for i in range(config['decoder_layers']):
        prefix = f'model.decoder.layers.{i}'
        hidden = _norm(g, x, prefix + '.self_attn_layer_norm')
        attended = _attend(g, hidden, prefix + '.self_attn', heads,
                           cache=[f'cache_k.{i}', f'cache_v.{i}', position])
        x = g.binary_op('Add', x, attended)
        hidden = _norm(g, x, prefix + '.encoder_attn_layer_norm')
        x = g.binary_op('Add', x, _attend(g, hidden, prefix + '.encoder_attn', heads,
                                        cross=(f'cross_k.{i}', f'cross_v.{i}')))
        x = _ffn(g, x, prefix)
    x = _norm(g, x, 'model.decoder.layer_norm')
    projection = 'proj_out.weight' if 'proj_out.weight' in store else 'model.decoder.embed_tokens.weight'
    _output(g, g.linear(x, projection), 'logits')
    return g


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def export_model(model_dir: Path, output_dir: Path):
    """Publish a complete model atomically; never overwrite existing artifacts."""
    model_dir, output_dir = Path(model_dir).resolve(), Path(output_dir).absolute()
    if not model_dir.is_dir():
        raise ValueError(f'model directory does not exist: {model_dir}')
    if output_dir.is_symlink() or (output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir()))):
        raise ValueError(f'output directory must be absent or empty: {output_dir}')
    config = json.loads((model_dir / 'config.json').read_text())
    validate_config(config)
    store = TensorStore(model_dir)
    encoder, decoder = build_encoder(store, config), build_decoder(store, config)
    from whisper_resources import export_resources
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.' + output_dir.name + '-', dir=output_dir.parent))
    try:
        encoder.write(stage / 'encoder.fth', 'whisper_encoder')
        decoder.write(stage / 'decoder.fth', 'whisper_decoder')
        export_resources(model_dir, stage, config)
        source_files = sorted(p for p in model_dir.iterdir() if p.is_file() and
                              (p.suffix in ('.json', '.safetensors', '.txt') or p.name == 'SOURCE.md'))
        info = {'schema': 1, 'model_type': 'whisper', 'dtype': 'fp32',
                'source_dir': str(model_dir), 'config': config,
                'source_sha256': {p.name: _sha256(p) for p in source_files},
                'artifacts_sha256': {p.name: _sha256(p) for p in sorted(stage.iterdir()) if p.is_file()}}
        (stage / 'export_info.json').write_text(json.dumps(info, indent=2, sort_keys=True) + '\n')
        if output_dir.exists():
            output_dir.rmdir()
        os.replace(stage, output_dir)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    try:
        export_model(args.model_dir, args.output_dir)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(1, f'Whisper export failed: {error}\n')


if __name__ == '__main__':
    main()
