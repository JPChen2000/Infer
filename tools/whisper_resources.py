# Copyright 2026 JPChen2000 and the Feather contributors.
# SPDX-License-Identifier: Apache-2.0

"""Native Whisper runtime resources, independent of Transformers.

write_resources(output_dir, config, token_bytes, special_token_ids, language_tokens=None)
accepts HF configuration spellings and one bytes object per exact vocabulary ID.
export_resources(source_dir, output_dir, config) reads HF JSON tokenizer resources.

whisper.resources v1 is little endian, without alignment/padding:
  magic[8] = FWHSP001
  uint32[7]: num_mel_bins, max_source_positions, d_model, decoder_layers,
             decoder_attention_heads, vocab_size, max_target_positions
  int64[5]: decoder_start, eos, transcribe, no_timestamps, no_speech (-1 absent)
  uint8: is_multilingual (0/1)
  two lists: uint32 count + int64[count] (suppress, begin_suppress)
  uint32 language count; each: uint32 ASCII code length + code + int64 ID
  uint32 vocabulary count; each in ID order: uint8 special (0/1),
                                            uint32 byte length, raw bytes
All fields are bounded, duplicate entries forbidden, trailing data forbidden.
Maximum file 64 MiB; dimensions/vocabulary/lists <= 1,000,000; language count
<=256, code length <=16, token piece <=65536 bytes. Both loading and writing
are transactional. Raw bytes may split UTF-8 characters across token boundaries.
"""
from pathlib import Path
import json
import os
import re
import struct
import tempfile

DIMENSIONS = ('num_mel_bins', 'max_source_positions', 'd_model', 'decoder_layers',
              'decoder_attention_heads', 'vocab_size', 'max_target_positions')
TOKEN_FIELDS = ('decoder_start_token_id', 'eos_token_id', 'transcribe_token_id',
                'no_timestamps_token_id', 'no_speech_token_id')
MAX_FILE = 64 * 1024 * 1024


def _integer(value, name, lower, upper):
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f'{name} must be an integer in [{lower}, {upper}]')
    return value


def write_resources(output_dir, config, token_bytes, special_token_ids, language_tokens=None):
    """Validate and atomically write a decoded vocabulary and HF runtime config."""
    dims = [_integer(config.get(key), key, 1, 1_000_000) for key in DIMENSIONS]
    if dims[0] not in (80, 128) or dims[2] % dims[4]:
        raise ValueError('unsupported Mel count or model width not divisible by heads')
    vocab = dims[5]
    ids = [_integer(config.get(k, -1 if k == 'no_speech_token_id' else None), k,
                    -1 if k == 'no_speech_token_id' else 0, vocab - 1) for k in TOKEN_FIELDS]
    if len(set(ids[:4])) != 4 or (ids[4] >= 0 and ids[4] in ids[:4]):
        raise ValueError('control token IDs must be distinct')
    multilingual = config.get('is_multilingual', True)
    if type(multilingual) is not bool:
        raise ValueError('is_multilingual must be boolean')
    pieces = list(token_bytes)
    if len(pieces) != vocab:
        raise ValueError('decoded vocabulary size does not match config')
    special_list = list(special_token_ids)
    specials = set(_integer(i, 'special token', 0, vocab - 1) for i in special_list)
    if len(specials) != len(special_list) or any(i not in specials for i in ids if i >= 0):
        raise ValueError('duplicate special IDs or control ID not marked special')
    languages = dict(language_tokens or {})
    if len(languages) > 256 or (multilingual and not languages):
        raise ValueError('invalid language token map')
    if len(set(languages.values())) != len(languages):
        raise ValueError('duplicate language token ID')
    data = bytearray(b'FWHSP001')
    data += struct.pack('<7I5qB', *dims, *ids, multilingual)
    for name in ('suppress_tokens', 'begin_suppress_tokens'):
        values = config.get(name, [])
        if not isinstance(values, (tuple, list)) or len(values) > vocab:
            raise ValueError(f'invalid {name}')
        values = [_integer(i, name, 0, vocab - 1) for i in values]
        if len(set(values)) != len(values):
            raise ValueError(f'duplicate {name}')
        data += struct.pack('<I', len(values))
        for value in values:
            data += struct.pack('<q', value)
    data += struct.pack('<I', len(languages))
    for name, value in sorted(languages.items()):
        if not isinstance(name, str) or not re.fullmatch('[a-z]{2,16}', name):
            raise ValueError('invalid language code')
        _integer(value, 'language token', 0, vocab - 1)
        if value not in specials or value in ids:
            raise ValueError('language ID must be a distinct special token')
        encoded = name.encode('ascii')
        data += struct.pack('<I', len(encoded)) + encoded + struct.pack('<q', value)
    data += struct.pack('<I', vocab)
    for index, piece in enumerate(pieces):
        if not isinstance(piece, bytes) or len(piece) > 65536:
            raise ValueError('token piece must be bytes, at most 65536 bytes')
        data += struct.pack('<BI', index in specials, len(piece)) + piece
        if len(data) > MAX_FILE:
            raise ValueError('resource exceeds 64 MiB')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.whisper.resources.', dir=output_dir)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(data)
        os.replace(temporary, output_dir / 'whisper.resources')
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _load_json(path, optional=False):
    if optional and not path.exists():
        return {}
    if path.stat().st_size > MAX_FILE:
        raise ValueError(f'{path.name} exceeds 64 MiB')
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'duplicate JSON key {key}')
            result[key] = value
        return result
    value = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError(f'{path.name} must be an object')
    return value


def _byte_decoder():
    values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    characters = list(values)
    extra = 0
    for value in range(256):
        if value not in values:
            values.append(value)
            characters.append(256 + extra)
            extra += 1
    return {chr(character): value for value, character in zip(values, characters)}


def export_resources(source_dir, output_dir, config):
    """Export local Hugging Face Whisper tokenizer/config files without downloads."""
    source_dir = Path(source_dir)
    merged = _load_json(source_dir / 'config.json', optional=True)
    merged.update(config)
    generation = _load_json(source_dir / 'generation_config.json', optional=True)
    tokenizer_config = _load_json(source_dir / 'tokenizer_config.json', optional=True)
    tokenizer = _load_json(source_dir / 'tokenizer.json', optional=True)
    decoder_config = tokenizer.get('decoder')
    if decoder_config is not None and (not isinstance(decoder_config, dict) or
                                       decoder_config.get('type') != 'ByteLevel'):
        raise ValueError('Whisper tokenizer decoder must be ByteLevel')
    model = tokenizer.get('model', {})
    if not isinstance(model, dict) or model.get('type', 'BPE') != 'BPE':
        raise ValueError('Whisper tokenizer must use byte-level BPE')
    vocab = model.get('vocab')
    if vocab is None:
        vocab = _load_json(source_dir / 'vocab.json')
    if not isinstance(vocab, dict):
        raise ValueError('vocabulary must be an object')
    size = _integer(merged.get('vocab_size'), 'vocab_size', 1, 1_000_000)
    by_id = {}
    by_token = {}
    specials = set()
    added_literals = set()
    def add(token, index, special=False, added=False):
        if not isinstance(token, str):
            raise ValueError('vocabulary token must be a string')
        _integer(index, 'vocabulary ID', 0, size - 1)
        if (index in by_id and by_id[index] != token) or (token in by_token and by_token[token] != index):
            raise ValueError('duplicate or conflicting vocabulary ID')
        by_id[index], by_token[token] = token, index
        if special or (token.startswith('<|') and token.endswith('|>')):
            specials.add(index)
        if added:
            added_literals.add(index)
    for token, index in vocab.items():
        add(token, index)
    added = tokenizer.get('added_tokens', [])
    if not isinstance(added, list):
        raise ValueError('added_tokens must be a list')
    seen_added = set()
    for item in added:
        if not isinstance(item, dict) or type(item.get('special', False)) is not bool:
            raise ValueError('invalid added token')
        _integer(item.get('id'), 'added token ID', 0, size - 1)
        if item.get('id') in seen_added:
            raise ValueError('duplicate added token ID')
        seen_added.add(item.get('id'))
        add(item.get('content'), item.get('id'), item.get('special', False), True)
    added_decoder = tokenizer_config.get('added_tokens_decoder', {})
    if not isinstance(added_decoder, dict):
        raise ValueError('added_tokens_decoder must be an object')
    for index, item in added_decoder.items():
        if not isinstance(item, dict) or type(item.get('special', False)) is not bool:
            raise ValueError('invalid added_tokens_decoder')
        if not re.fullmatch('[0-9]+', index):
            raise ValueError('invalid added token ID')
        add(item.get('content'), int(index), item.get('special', False), True)
    for token, index in _load_json(source_dir / 'added_tokens.json', optional=True).items():
        add(token, index, added=True)
    if len(by_id) != size:
        raise ValueError('vocabulary IDs must cover the configured vocabulary exactly')
    for name in ('decoder_start_token_id', 'eos_token_id', 'no_timestamps_token_id',
                 'no_speech_token_id', 'is_multilingual', 'suppress_tokens', 'begin_suppress_tokens'):
        if name in generation:
            merged[name] = generation[name]
    names = dict(decoder_start_token_id='<|startoftranscript|>', eos_token_id='<|endoftext|>',
                 transcribe_token_id='<|transcribe|>', no_timestamps_token_id='<|notimestamps|>')
    task = generation.get('task_to_id', {})
    if not isinstance(task, dict):
        raise ValueError('task_to_id must be an object')
    if 'transcribe' in task:
        merged['transcribe_token_id'] = task['transcribe']
    for name, spelling in names.items():
        if spelling not in by_token:
            raise ValueError(f'missing {spelling}')
        if name in merged:
            _integer(merged[name], name, 0, size - 1)
        if name in merged and merged[name] != by_token[spelling]:
            raise ValueError(f'{name} disagrees with tokenizer')
        merged[name] = by_token[spelling]
    no_speech = by_token.get('<|nospeech|>', by_token.get('<|nocaptions|>', -1))
    if 'no_speech_token_id' in merged:
        _integer(merged['no_speech_token_id'], 'no_speech_token_id', -1, size - 1)
    if 'no_speech_token_id' in merged and merged['no_speech_token_id'] != no_speech:
        raise ValueError('no_speech_token_id disagrees with tokenizer')
    merged['no_speech_token_id'] = no_speech
    if 'is_multilingual' not in merged:
        # Official English-only Whisper uses EOS 50256; multilingual uses 50257.
        if merged['eos_token_id'] not in (50256, 50257):
            raise ValueError('synthetic/nonstandard configs must specify is_multilingual')
        merged['is_multilingual'] = merged['eos_token_id'] == 50257
    languages = {}
    language_map = generation.get('lang_to_id')
    if language_map is None:
        language_map = {token: index for token, index in by_token.items()
                        if re.fullmatch(r'<\|[a-z]{2,3}\|>', token)}
    if not isinstance(language_map, dict):
        raise ValueError('lang_to_id must be an object')
    for token, index in language_map.items():
        if not isinstance(token, str) or not re.fullmatch(r'<\|[a-z]{2,16}\|>', token):
            raise ValueError('invalid language token name')
        if by_token.get(token) != index:
            raise ValueError('language token ID disagrees with vocabulary')
        languages[token[2:-2]] = index
    decoder = _byte_decoder()
    pieces = []
    for index in range(size):
        token = by_id[index]
        if index in specials or index in added_literals:
            piece = token.encode('utf-8')
        else:
            try:
                piece = bytes(decoder[character] for character in token)
            except KeyError as error:
                raise ValueError(f'non-byte-level vocabulary token at ID {index}') from error
        pieces.append(piece)
    write_resources(output_dir, merged, pieces, sorted(specials), languages)
