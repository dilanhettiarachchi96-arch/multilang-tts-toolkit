# Multilang TTS Toolkit

Small, scriptable, offline-first text-to-speech runners — built for a real
multilingual video/education pipeline where **Sinhala** had to work, at $0,
without sending text to a cloud service every time.

Every runner: refuses to overwrite an existing output, prints exactly what it
did, keeps credentials out of logs, and has no hidden telemetry.

## What's here

| Engine | Script | Requirements | Notes |
|---|---|---|---|
| Gemini TTS (cloud, premium) | `generate_voice_gemini.py` | stdlib only | Sinhala ✓; multi-key rotation on HTTP 429/403; keys only ever printed masked |
| MMS-TTS (Meta) | `generate_voice_mms.py` | torch + transformers + soundfile | any local MMS-TTS fine-tune (Sinhala script checkpoints supported) |
| VITS (coqui-tts 0.21) | `generate_voice_vits.py` | torch + coqui-tts | **safe loader**: `weights_only=True` + narrow `coqpit./TTS.` allowlist, refuses anything else |
| SpeechT5 | `generate_voice_speecht5.py` | torch + transformers + soundfile | Sinhala-script BPE fine-tunes + HiFi-GAN vocoder |
| Piper (offline, free, unlimited) | use the upstream `piper` CLI — see below | `pip install piper-tts` | 7 ready voice defaults incl. `si_LK-sinhala-medium` |
| Speech sanity checker | `voice_sanity_check.py` | numpy + soundfile | "is there actual speech in this wav, or just noise?" |

The Sinhala angle is deliberate: piper + MMS + VITS + SpeechT5 + Gemini gives
four **offline** routes and one **cloud** route for a language most TTS
tooling covers poorly.

## Quick start

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install soundfile numpy        # sanity checker
```

### Gemini (cloud — fastest to try)

```bash
export GEMINI_API_KEY=...          # or GOOGLE_API_KEY / GOOGLE_AI_STUDIO_API_KEY
python3 generate_voice_gemini.py --list-models
python3 generate_voice_gemini.py --text "Hello from the toolkit" --out hello.wav --voice Kore
./voice_sanity_check.py hello.wav
```

Multiple keys (handy on free tiers): put them in an env-style file and pass
`--key-file .env.local` — recognised labels (`GOOGLE_AI_STUDIO_API_KEY=…`,
`Google ai studio api key: …`, …) plus trailing `API-KEY-1=…` lines. Keys are
tried in order and rotate automatically on 429/403; only a masked `sha…` id is
ever printed. `--keys-status` checks every key at once.

### Piper (offline, no quota)

```bash
pip install piper-tts               # e.g. in ./venv-piper
# download a voice pair (.onnx + .onnx.json) from the piper-voices model repo
# (rhasspy/piper-voices on Hugging Face) into voices/<lang>/
echo "Hello world" | ./venv-piper/bin/piper -m voices/en/en_US-lessac-medium.onnx -f out.wav
echo "ආයුබෝවන්"    | ./venv-piper/bin/piper -m voices/si/si_LK-sinhala-medium.onnx -f si.wav
```

Default voice ids this toolkit was built around: en `en_US-lessac-medium` ·
de `de_DE-thorsten-medium` · fr `fr_FR-upmc-medium` · it `it_IT-serena-medium` ·
ja `ja_JP-hi_fi_captain-medium` · ko `ko_KR-kss-medium` · si `si_LK-sinhala-medium`.
Japanese needs piper-tts ≥ 1.9 with pyopenjtalk.

### Local model runners (MMS / VITS / SpeechT5)

```bash
# MMS / SpeechT5
pip install torch transformers soundfile
python3 generate_voice_mms.py --model-dir voices/mms-si --text "…" --out out.wav
python3 generate_voice_speecht5.py --text "…" --out out.wav --emb-seed 7

# VITS (coqui)
pip install torch "coqui-tts==0.21.1"
python3 generate_voice_vits.py --model-dir voices/vits-a --text "…" --out out.wav
```

Model directories are your own local copies — nothing model-related is
committed to this repo (see `voices/README.md` for the expected layout).

## Is the output actually speech?

`voice_sanity_check.py` measures RMS / zero-crossing rate / spectral flatness /
pitch strength / syllable-rate modulation and gives a verdict per file:

```text
out.wav                  3.42s rms= -18.3dB zcr=0.081 flat=0.113 pitch=0.63 syl= 44.2 -> SPEECH-LIKE
bad.wav                  2.00s rms=  -6.1dB zcr=0.980 flat=0.701 pitch=0.02 syl=  1.3 -> SUSPECT/NOISE?
```

## Safety notes

- **No credentials in the repo.** Cloud keys come from env vars or a
  `--key-file` you pass at runtime; only masked ids appear in output.
- **Safe model loading.** The VITS runner uses `torch.load(weights_only=True)`
  with an explicit narrow allowlist (`coqpit.` / `TTS.` only) and refuses
  checkpoints that ask for anything else. Other runners rely on
  `safetensors` / `transformers` safe loaders.
- **No overwrites.** Every script refuses to write over an existing file.
- **SSRF-hardened HTTP** in the Gemini runner: fixed https host, every
  resolved address must be public, redirects refused.

## Layout

```text
generate_voice_gemini.py    cloud TTS (+ key rotation, --keys-status)
generate_voice_mms.py       MMS-TTS via transformers
generate_voice_vits.py      coqui VITS via safe loader
generate_voice_speecht5.py  SpeechT5 + HiFi-GAN
voice_sanity_check.py       speech-vs-noise checker
voices/                     your local voice models (never committed)
```

## License

MIT — see [LICENSE](LICENSE). Voice models you download carry their own
licenses; check them before redistribution or commercial use.
