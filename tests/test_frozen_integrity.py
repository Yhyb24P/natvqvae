"""Verify SHA-256 integrity of frozen modules bound to public Release natv-prediction-study-2026-11-10."""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'src' / 'natvqvae'

FROZEN_SHA256 = {
    'model.py': '43e70474dfe37779008c9476a8061ecc4c76457736d39679a0bd3a9534732977',
    'data.py': '4cb18f0b9d1cc0f45c695fa5e972ccb0743c36f4d168043fb4174f00541c68ee',
    'evaluate.py': '39eff7fab9cc4197af2b68aa5ab6041127e482ec13a4d08640980343f145ca71',
    'head_probabilities.py': 'ab57cd2faea6337b6c064d16478357c6a9a27c6ababa6b185c6825f8adf00708',
    'head_mixture.py': '0063a7c4f3dc64a9a3dd4b6197151d52babac2aaaa8efeea2ce9777c4e760a5c',
    'head_generation.py': '0339c640b564efd602ac082839d0399adefdd97fbe6067fa9551dd7cbcbf7ff5',
    'head_complementarity.py': 'bf4e3803c12547743ac6fe1d3242a9e9148bc597e1887b88d0356ff33608ed1b',
    'manuscript_figures.py': 'cdd1c6851482c9849a084dd376ed441fd73be1d903e4bf009b6a95510b2cd9b2',
}


def test_frozen_release_modules_unchanged():
    for filename, expected in FROZEN_SHA256.items():
        actual = hashlib.sha256((ROOT / filename).read_bytes()).hexdigest()
        assert actual == expected, f'Frozen module modified: {filename}'
