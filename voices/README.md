# voices/

Local voice models live here. **Nothing in this folder is committed** except
this README (see `.gitignore`) — the binaries are large and each model carries
its own license.

Expected layout (all paths are relative to the repo root):

```text
voices/
  en/en_US-lessac-medium.onnx + en_US-lessac-medium.onnx.json     # Piper
  si/si_LK-sinhala-medium.onnx + ….onnx.json                      # Piper (Sinhala)
  si-extra/dialoglk-F1/        # VITS checkpoint: *.pth + *_config.json (+ romanizer.py if any)
  si-extra/mms-v2/             # MMS-TTS: model + config + vocab.json
  speecht5/                    # SpeechT5 fine-tune (tokenizer + weights)
  hifigan/                     # microsoft/speecht5_hifigan vocoder
```

Where to get them:

- **Piper** — `rhasspy/piper-voices` model repository on Hugging Face. Always
  keep the `.onnx` and its matching `.onnx.json` together in the same folder.
- **MMS-TTS** — the `facebook/mms-tts-*` family plus community fine-tunes.
- **VITS (coqui)** — community fine-tunes (checkpoint + config JSON).
- **SpeechT5** — community Sinhala-script fine-tunes + the
  `microsoft/speecht5_hifigan` vocoder.

The Sinhala voice used as the toolkit default is `si_LK-sinhala-medium`
(piper); an alternate local Sinhala voice is `intellisr-sinhala-v1`.
