#!/usr/bin/env python3
"""SinhalaVITS (dialoglk fine-tunes) → WAV — safe-loader-only runner.

Requires: torch + coqui-tts (TTS==0.21.1).

Safety design:
  * the checkpoint is loaded with torch.load(..., weights_only=True) — the
    restricted unpickler that only rebuilds tensors and plain data;
  * if the checkpoint additionally needs data classes, ONLY names under the
    coqpit./TTS. packages are allowlisted (explicit, narrow, resolved from
    the installed packages); anything else makes the script refuse the file;
  * the model is then rebuilt with the TTS package's own Vits class and the
    JSON config (parsed as JSON). There is no unrestricted deserialization
    anywhere in this script.

Usage:
  python generate_voice_vits.py \
      --model-dir voices/si-extra/dialoglk-F1 --text "…" --out out.wav

Refuses to overwrite the output file.
"""

from __future__ import annotations

import argparse
import importlib
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
_ALLOWED_PREFIXES = ("coqpit.", "TTS.")


def _resolve(name: str):
    mod_name, _, attr = name.rpartition(".")
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr)


def safe_torch_load(path: Path):
    """weights_only=True load; narrowly allowlist coqpit./TTS. globals if named."""
    import torch

    allow: list = []
    last: Exception | None = None
    for _ in range(8):
        if allow:
            torch.serialization.add_safe_globals(allow)
        try:
            return torch.load(str(path), map_location="cpu", weights_only=True)
        except Exception as e:  # noqa: BLE001
            last = e
            named = set(re.findall(r"GLOBAL ([A-Za-z0-9_.]+)", str(e)))
            named.update(re.findall(r"([A-Za-z0-9_.]+) was not an allowed", str(e)))
            new = [n for n in sorted(named) if n.startswith(_ALLOWED_PREFIXES) and n not in allow]
            if not new:
                raise RuntimeError(
                    "checkpoint requires globals outside the allowed coqpit./TTS. scope — refusing"
                ) from e
            for n in new:
                try:
                    allow.append(_resolve(n))
                except Exception as e2:  # noqa: BLE001
                    raise RuntimeError(f"cannot resolve allowlisted global {n!r}") from e2
    raise RuntimeError("safe load still failing after allowlisting") from last


def _load_romanizer(model_dir: Path):
    """Import romanizer.py from the model dir (pure text mapping, reviewed).

    Raw-script checkpoints (e.g. ngpsanjaya) ship no romanizer → identity."""
    import importlib.util

    p = model_dir / "romanizer.py"
    if not p.exists():
        print("note: no romanizer.py in model dir — using text as-is (raw-script checkpoint)")
        return lambda t: t
    spec = importlib.util.spec_from_file_location(f"_rom_{model_dir.name}", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.sinhala_to_roman


def main() -> None:
    ap = argparse.ArgumentParser(description="VITS → WAV (safe loader only).")
    ap.add_argument("--model-dir", required=True, help="e.g. voices/si-extra/dialoglk-F1")
    ap.add_argument("--text", required=True, help="text to speak")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    md = Path(a.model_dir)
    if not md.is_absolute():
        md = HERE / md
    if not md.is_dir():
        sys.exit(f"model dir not found: {md}")

    pth = next(iter(sorted(md.glob("*.pth"))), None)
    cfg = next(iter(sorted(md.glob("*_config.json"))), None) or next(
        iter(sorted(md.glob("config.json"))), None
    )
    if not pth or not cfg:
        sys.exit(f"need a .pth checkpoint + a config json in {md}")

    out = Path(a.out)
    if not out.is_absolute():
        out = HERE / out
    if out.exists():
        sys.exit(f"refusing to overwrite: {out}")

    from TTS.config import load_config
    from TTS.tts.models.vits import Vits
    from TTS.tts.utils.text.tokenizer import TTSTokenizer
    from TTS.utils.audio import AudioProcessor

    romanize = _load_romanizer(md)
    roman = romanize(a.text)
    print(f"romanized: {roman[:100]}{'…' if len(roman) > 100 else ''}")

    t0 = time.time()
    ckpt = safe_torch_load(pth)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    print(f"safely loaded checkpoint: {type(ckpt).__name__}")

    config = load_config(str(cfg))
    aproc = AudioProcessor.init_from_config(config)
    model = Vits(config=config, ap=aproc)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"state_dict notes: missing={len(missing)} unexpected={len(unexpected)}")
    model.eval()

    tokenizer, config = TTSTokenizer.init_from_config(config)
    ids = tokenizer.text_to_ids(roman)
    print(f"phoneme ids: {len(ids)}")
    if not ids:
        sys.exit("tokenizer produced no ids — text/romanizer mismatch")

    import soundfile as sf
    import torch

    x = torch.LongTensor(ids).unsqueeze(0)
    with torch.no_grad():
        try:
            result = model.inference(
                x,
                aux_input={
                    "x_lengths": torch.LongTensor([len(ids)]),
                    "d_vectors": None,
                    "speaker_ids": None,
                    "language_ids": None,
                },
            )
        except TypeError:
            result = model.inference(x, aux_input={"d_vectors": None, "speaker_ids": None})
    if isinstance(result, dict):  # coqui 0.21 Vits.inference returns a dict
        result = result.get("model_outputs", result.get("wav"))
    if result is None:
        sys.exit("inference returned no waveform")
    wav = result
    sr = int(config.audio["sample_rate"]) if hasattr(config, "audio") else 22050
    import numpy as np

    arr = np.asarray(wav, dtype="float32")
    if arr.ndim > 2:  # e.g. (1, 1, T) from coqui
        arr = arr.reshape(-1)
    if arr.ndim == 1:
        arr = arr[:, None]  # soundfile needs (frames, channels)
    sf.write(str(out), arr, sr)
    print(f"OK {out} ({out.stat().st_size} bytes) in {time.time() - t0:.1f}s model={pth.name}")


if __name__ == "__main__":
    main()
