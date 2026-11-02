#!/usr/bin/env python3
# Copyright 2026 JPChen2000 and the Feather contributors.
# SPDX-License-Identifier: Apache-2.0
"""Compare real native Whisper transcription with explicit HF greedy decoding.

Example:
 python tools/whisper_reference_test.py --source-dir models/whisper-source/tiny \
   --model-dir models/whisper-tiny --audio models/whisper-audio/english.wav \
   --language en --backends common cuda --output report.json

Reference uses only local source files. Prefix, suppression, no timestamps,
single greedy hypothesis, EOS handling, and token budget are applied explicitly,
avoiding Transformers generation defaults which vary between releases.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np
import soundfile as sf
import torch
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizer


ROOT = Path(__file__).resolve().parents[1]


def generation_budget(context, prefix_length, max_new_tokens):
    return min(max_new_tokens, context - prefix_length)


def select_language(logits, language_tokens):
    token = max(language_tokens, key=lambda spelling: (logits[language_tokens[spelling]].item(), -language_tokens[spelling]))
    return token[2:-2]


def native_matches_reference(result, expected):
    text = result.stdout[:-1] if result.stdout.endswith('\n') else result.stdout
    native = {'returncode': result.returncode, 'text': text, 'stderr': result.stderr,
              'matches_reference': False}
    metadata = re.search(r'language=(\S+) tokens=(\d+) total_ms=([\d.]+)', result.stderr)
    if metadata:
        native.update(language=metadata[1], token_count=int(metadata[2]), total_ms=float(metadata[3]))
        native['matches_reference'] = (result.returncode == 0 and text == expected['text'] and
                                       metadata[1] == expected['language'] and int(metadata[2]) == len(expected['tokens']))
    return native


def reference(source_dir, audio_path, language, max_new_tokens, threads):
    source_dir = Path(source_dir)
    started = time.perf_counter()
    torch.set_num_threads(threads)
    model = WhisperForConditionalGeneration.from_pretrained(source_dir, local_files_only=True).eval()
    tokenizer = WhisperTokenizer.from_pretrained(source_dir, local_files_only=True)
    extractor = WhisperFeatureExtractor.from_pretrained(source_dir, local_files_only=True)
    audio, sample_rate = sf.read(audio_path, dtype='float32')
    if sample_rate != 16000 or audio.ndim != 1 or not 0 < len(audio) <= 480000 or not np.isfinite(audio).all():
        raise ValueError('reference requires finite 16 kHz mono audio with 1..480000 samples')
    generation_path = source_dir / 'generation_config.json'
    generation = json.loads(generation_path.read_text()) if generation_path.exists() else {}
    config = model.config.to_dict()
    controls = {**config, **generation}
    start, eos = controls['decoder_start_token_id'], controls['eos_token_id']
    multilingual = controls.get('is_multilingual', eos == 50257)
    language_tokens = generation.get('lang_to_id', {
        token: index for token, index in tokenizer.get_vocab().items() if re.fullmatch(r'<\|[a-z]{2,3}\|>', token)
    })
    features = extractor(audio, sampling_rate=16000, return_tensors='pt').input_features
    encoder_started = time.perf_counter()
    with torch.inference_mode():
        hidden = model.model.encoder(features).last_hidden_state
        if multilingual and language == 'auto':
            detect = model.model.decoder(torch.tensor([[start]]), encoder_hidden_states=hidden)
            logits = model.proj_out(detect.last_hidden_state)[0, -1]
            language = select_language(logits, language_tokens)
        prefix = [start]
        if multilingual:
            if f'<|{language}|>' not in language_tokens:
                raise ValueError(f'unknown language: {language}')
            prefix.extend([language_tokens[f'<|{language}|>'], tokenizer.convert_tokens_to_ids('<|transcribe|>')])
        else:
            language = 'en'
        prefix.append(tokenizer.convert_tokens_to_ids('<|notimestamps|>'))
        suppress = controls.get('suppress_tokens') or []
        begin_suppress = controls.get('begin_suppress_tokens') or []
        budget = generation_budget(config['max_target_positions'], len(prefix), max_new_tokens)
        inputs = torch.tensor([prefix])
        past = None
        tokens, ended = [], False
        for step in range(budget):
            decoded = model.model.decoder(inputs, encoder_hidden_states=hidden, past_key_values=past, use_cache=True)
            logits = model.proj_out(decoded.last_hidden_state)[0, -1].clone()
            logits[suppress] = -float('inf')
            if step == 0:
                logits[begin_suppress] = -float('inf')
            token = int(logits.argmax())
            if token == eos:
                ended = True
                break
            tokens.append(token)
            inputs = torch.tensor([[token]])
            past = decoded.past_key_values
    finished = time.perf_counter()
    return {'text': tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False),
            'language': language, 'tokens': tokens, 'prefix': prefix, 'ended_on_eos': ended,
            'inference_ms': (finished - encoder_started) * 1000, 'total_ms': (finished - started) * 1000,
            'torch_threads': threads, 'suppressed_token_count': len(suppress),
            'begin_suppress_tokens': begin_suppress, 'sample_rate': sample_rate, 'samples': len(audio)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', required=True, type=Path)
    parser.add_argument('--model-dir', required=True, type=Path)
    parser.add_argument('--audio', required=True, type=Path)
    parser.add_argument('--language', default='auto')
    parser.add_argument('--backends', nargs='+', choices=('common', 'cuda', 'host', 'x86'), default=['common', 'cuda'])
    parser.add_argument('--max-new-tokens', type=int, default=128)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--demo', type=Path, default=ROOT / 'build_new/bin/whisper_demo')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.max_new_tokens <= 0 or args.threads <= 0:
        parser.error('token count and thread count must be positive')
    expected = reference(args.source_dir, args.audio, args.language, args.max_new_tokens, args.threads)
    report = {'audio': str(args.audio), 'audio_sha256': hashlib.sha256(args.audio.read_bytes()).hexdigest(),
              'source_dir': str(args.source_dir), 'model_dir': str(args.model_dir),
              'max_new_tokens': args.max_new_tokens, 'reference': expected, 'native': {}}
    manifest = args.source_dir / 'source_manifest.json'
    if manifest.exists():
        report['source_provenance'] = json.loads(manifest.read_text())
    for backend in args.backends:
        started = time.perf_counter()
        result = subprocess.run([str(args.demo), '--model-dir', str(args.model_dir), '--audio', str(args.audio),
                                 '--language', args.language, '--backend', backend,
                                 '--max-new-tokens', str(args.max_new_tokens)], text=True, capture_output=True, timeout=600)
        native = native_matches_reference(result, expected)
        native['elapsed_ms'] = (time.perf_counter() - started) * 1000
        report['native'][backend] = native
    report['passed'] = all(item['matches_reference'] for item in report['native'].values())
    encoded = json.dumps(report, ensure_ascii=False, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
    print(encoded, end='')
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
