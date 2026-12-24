#!/usr/bin/env python3
"""MMS-TTS (Meta) → WAV via transformers — Sinhala fine-tunes supported.

Requires: torch + transformers + soundfile.
Point --model-dir at a local copy of an MMS-TTS fine-tune (model.safetensors +
config + vocab.json). "Custom vocab" Sinhala variants are trained on Sinhala
script directly, so the text is fed as-is (no romanization step); older
romanized variants accept --romanize-with pointing at a romanizer.py.

Usage:
  python generate_voice_mms.py \
      --model-dir voices/si-extra/mms-v2 --text "…" --out out.wav

Refuses to overwrite the output file.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description="MMS-TTS → WAV (transformers).")
    ap.add_argument("--model-dir", required=True, help="e.g. voices/si-extra/mms-v2")
    ap.add_argument("--text", required=True, help="text to speak")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--romanize-with",
        default="",
        help="path to romanizer.py — for checkpoints that expect romanized text",
    )
    a = ap.parse_args()

    md = Path(a.model_dir)
    if not md.is_absolute():
        md = HERE / md
    if not md.is_dir():
        sys.exit(f"model dir not found: {md}")

    out = Path(a.out)
    if not out.is_absolute():
        out = HERE / out
    if out.exists():
        sys.exit(f"refusing to overwrite: {out}")

    import soundfile as sf  # noqa: E402
    import torch  # noqa: E402
    from transformers import AutoTokenizer, VitsModel  # noqa: E402

    tok = AutoTokenizer.from_pretrained(str(md))
    model = VitsModel.from_pretrained(str(md))
    print(f"tokenizer={type(tok).__name__}  sr={model.config.sampling_rate}")

    text = a.text
    if a.romanize_with:
        import importlib.util

        rp = Path(a.romanize_with)
        if not rp.is_absolute():
            rp = HERE / rp
        spec = importlib.util.spec_from_file_location("_mms_romanizer", rp)
        rmod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(rmod)
        text = rmod.sinhala_to_roman(text)
        print(f"romanized: {text[:80]}{'…' if len(text) > 80 else ''}")

    t0 = time.time()
    inputs = tok(text, return_tensors="pt")
    with torch.no_grad():
        wav = model(**inputs).waveform
    sf.write(str(out), wav.squeeze().cpu().numpy(), model.config.sampling_rate)
    print(f"OK {out} ({out.stat().st_size} bytes) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
