#!/usr/bin/env python3
"""SpeechT5 → WAV (transformers, safe loading) — Sinhala fine-tunes supported.

Requires: torch + transformers + soundfile.
  model dir   : voices/speecht5   (custom Sinhala-script BPE vocab →
                feed RAW Sinhala text, no romanization)
  vocoder     : voices/hifigan    (microsoft/speecht5_hifigan)

Speaker embedding: 512-d x-vector. Many fine-tunes ship no x-vector file, so a
deterministic *seeded random* embedding is used — the timbre is then NOT the
author's intended speaker; judge pronunciation/prosody, and compare different
--emb-seed values. (Weights load from .safetensors; the vocoder's .bin loads
through transformers' safe loader.)

Usage:
  python generate_voice_speecht5.py \
      --text "…" --out out.wav --emb-seed 7

Refuses to overwrite an existing output file.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_MD = HERE / "voices/speecht5"
DEFAULT_VD = HERE / "voices/hifigan"


def main() -> None:
    ap = argparse.ArgumentParser(description="SpeechT5 → WAV.")
    ap.add_argument("--model-dir", default=str(DEFAULT_MD))
    ap.add_argument("--vocoder-dir", default=str(DEFAULT_VD))
    ap.add_argument("--emb-seed", type=int, default=7)
    ap.add_argument("--emb-file", default="", help="npy file with a 512-d x-vector")
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    md = Path(a.model_dir)
    vd = Path(a.vocoder_dir)
    if not md.is_dir() or not vd.is_dir():
        sys.exit(f"missing model dir ({md}) or vocoder dir ({vd})")

    out = Path(a.out)
    if not out.is_absolute():
        out = HERE / out
    if out.exists():
        sys.exit(f"refusing to overwrite: {out}")

    import soundfile as sf
    import torch
    from transformers import (
        AutoTokenizer,
        SpeechT5ForTextToSpeech,
        SpeechT5HifiGan,
    )

    # Fine-tunes often ship no audio feature-extractor config; inference needs
    # only the tokenizer (text → ids) + the vocoder, so skip SpeechT5Processor.
    tokenizer = AutoTokenizer.from_pretrained(str(md))
    model = SpeechT5ForTextToSpeech.from_pretrained(str(md))
    vocoder = SpeechT5HifiGan.from_pretrained(str(vd))

    ids = tokenizer(a.text).input_ids
    unk = sum(1 for i in ids if i == 0)
    print(f"tokens: {len(ids)}  unk(0): {unk}")

    t0 = time.time()
    inputs = tokenizer(a.text, return_tensors="pt")
    if a.emb_file:
        import numpy as np

        vec = np.load(a.emb_file)
        speaker_embeddings = torch.tensor(vec, dtype=torch.float32).unsqueeze(0)
        emb_note = f"emb-file={Path(a.emb_file).name}"
    else:
        torch.manual_seed(a.emb_seed)
        speaker_embeddings = torch.randn(1, 512)
        emb_note = f"emb-seed={a.emb_seed}"
    with torch.no_grad():
        speech = model.generate_speech(
            inputs["input_ids"], speaker_embeddings, vocoder=vocoder
        )
    arr = speech.squeeze().cpu().numpy()
    sf.write(str(out), arr, 16000)
    print(
        f"OK {out} ({out.stat().st_size} bytes, {len(arr) / 16000:.2f}s) "
        f"{emb_note} in {time.time() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
