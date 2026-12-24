#!/usr/bin/env python3
"""Gemini TTS (Google AI Studio) → WAV — premium cloud route (Sinhala ✓).

Auth: the API key comes from the environment first —
GEMINI_API_KEY / GOOGLE_API_KEY / GOOGLE_AI_STUDIO_API_KEY — and if those are
unset, from an env-style file given with --key-file (a `.env.local`-style file;
lines like `GOOGLE_AI_STUDIO_API_KEY=…` or `Google ai studio api key: …` are
recognised). The key is never printed.

Usage:
  python3 generate_voice_gemini.py --list-models
  python3 generate_voice_gemini.py --keys-status
  python3 generate_voice_gemini.py --text "…" --out out.wav --voice Kore
  python3 generate_voice_gemini.py --text "…" --out out.wav --model gemini-3.8-flash-tts --voice Puck
  python3 generate_voice_gemini.py --key-file .env.local --text "…" --out out.wav

Multiple keys: recognised Gemini labels anywhere in the key file PLUS trailing
"API-KEY-<n>=" lines (new keys can be appended at the bottom of the file).
Keys are tried in order and rotation happens automatically on HTTP 429/403;
only a masked id (sha…) is ever printed, never the key itself.

SSRF hardening:
  * the request base URL is a hard-coded constant (https + one fixed host);
    callers can only pass an API *path*, never a URL;
  * before every request the host is resolved and ALL resolved addresses must
    be public — private / loopback / link-local / reserved / multicast are
    refused (guards against rebinding to internal services);
  * redirects are refused entirely (no cross-host hops, no https→http
    downgrade).

Refuses to overwrite output.
"""

from __future__ import annotations

import argparse
import base64
import ipaddress
import json
import os
import re
import socket
import sys
import urllib.error
import urllib.request
import wave
from pathlib import Path
from urllib.parse import urlparse

HOST = "generativelanguage.googleapis.com"
DEFAULT_MODEL = "gemini-3.8-flash-tts"
_MODEL_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


_KEY_FILE: str | None = None


def _parse_key_file(path: str) -> list[str]:
    """Extract ALL Google/Gemini keys from an env-style file (e.g. .env.local).

    Sources (in order):
      1. recognised Gemini labels anywhere:
         google ai studio api key / gemini_api_key / google_api_key /
         google_ai_studio_api_key;
      2. the file's BOTTOM block: trailing "API-KEY-<n>" style lines (new
         keys can be appended at the end of the file).
    Values are never printed; duplicates are dropped.
    """
    try:
        text = Path(path).read_text(errors="replace")
    except OSError as e:
        sys.exit(f"cannot read key file {path}: {e}")
    keys: list[str] = []

    def add(v: str) -> None:
        v = v.strip().strip('"').strip("'")
        if v and len(v) >= 20 and v not in keys:
            keys.append(v)

    pat = re.compile(
        r"(?im)^\s*(?:google\s*ai\s*studio\s*api\s*key|gemini_api_key"
        r"|google_api_key|google_ai_studio_api_key)\s*[=:]\s*(.+?)\s*$"
    )
    for m in pat.finditer(text):
        add(m.group(1))
    bpat = re.compile(r"(?i)^\s*api[\s_-]?key[\s_-]?\d+\s*[=:]\s*(.+?)\s*$")
    for ln in text.splitlines()[-30:]:
        m = bpat.match(ln)
        if m:
            add(m.group(1))
    if not keys:
        sys.exit(f"no recognised key line in {path}")
    return keys


def _keys() -> list[str]:
    """Keys to try, in order: env vars first, then --key-file entries."""
    out: list[str] = []
    for n in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_AI_STUDIO_API_KEY"):
        v = os.environ.get(n, "").strip()
        if v and v not in out:
            out.append(v)
    if _KEY_FILE:
        for v in _parse_key_file(_KEY_FILE):
            if v not in out:
                out.append(v)
    if not out:
        sys.exit(
            "no API key: set GEMINI_API_KEY (or GOOGLE_API_KEY / "
            "GOOGLE_AI_STUDIO_API_KEY) in the environment, or pass --key-file"
        )
    return out


def _mask(key: str) -> str:
    import hashlib

    return "sha " + hashlib.sha256(key.encode()).hexdigest()[:8]


def _assert_public_host() -> None:
    """Refuse unless every resolved address of HOST is a public IP."""
    try:
        infos = socket.getaddrinfo(HOST, 443, type=socket.SOCK_STREAM)
    except OSError as e:
        sys.exit(f"cannot resolve {HOST}: {e}")
    for info in infos:
        ip = info[4][0]
        addr = ipaddress.ip_address(ip)
        if (
            not addr.is_global
            or addr.is_private
            or addr.is_loopback
            or addr.is_link_local
            or addr.is_reserved
            or addr.is_multicast
        ):
            sys.exit(f"refusing: {HOST} resolved to non-public address ({ip})")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect (no cross-host or scheme downgrade)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        raise urllib.error.HTTPError(req.full_url, code, "redirect refused", headers, fp)


_OPENER = urllib.request.build_opener(_NoRedirect)


def _request(path: str, body: dict | None = None, key: str | None = None) -> dict:
    """GET/POST one API path under the fixed https base URL.

    Without an explicit key, tries the available keys in order and rotates
    on quota/permission errors (HTTP 429/403). Only a masked key id is
    printed, never the key itself.
    """
    if not path.startswith("/v1beta/models"):
        sys.exit(f"bad API path: {path!r}")
    url = f"https://{HOST}{path}"
    u = urlparse(url)
    if u.scheme != "https" or u.hostname != HOST:  # static sanity check
        sys.exit("internal: URL host check failed")
    _assert_public_host()
    data = None if body is None else json.dumps(body).encode()
    cand = [key] if key else _keys()
    last = ""
    for i, k in enumerate(cand, 1):
        req = urllib.request.Request(
            url,
            data=data,
            method="POST" if body is not None else "GET",
            headers={"Content-Type": "application/json", "x-goog-api-key": k},
        )
        try:
            with _OPENER.open(req, timeout=180) as r:
                if len(cand) > 1:
                    print(f"  (key #{i} {_mask(k)})", file=sys.stderr)
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            msg = e.read()[:3000].decode(errors="replace")
            if e.code in (429, 403) and i < len(cand):
                print(
                    f"  (key #{i} {_mask(k)} -> HTTP {e.code}, rotating)",
                    file=sys.stderr,
                )
                last = msg
                continue
            sys.exit(f"HTTP {e.code} from Gemini API:\n{msg}")
    sys.exit(f"all keys failed; last error:\n{last}")


def list_models() -> None:
    d = _request("/v1beta/models?pageSize=200")
    models = d.get("models", [])
    print("--- tts-ish models ---")
    for m in models:
        name = m.get("name", "").split("/")[-1]
        methods = m.get("supportedGenerationMethods", [])
        if "tts" in name.lower():
            print(f"  {name}   {methods}")
    print("--- all models (names) ---")
    for m in models:
        print("  " + m.get("name", "").split("/")[-1])


def generate(model: str, voice: str, text: str, out: Path) -> None:
    if not _MODEL_RE.match(model):
        sys.exit(f"bad model name: {model!r}")
    body = {
        "contents": [{"parts": [{"text": text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}
            },
        },
    }
    d = _request(f"/v1beta/models/{model}:generateContent", body)
    cands = d.get("candidates") or [{}]
    parts = ((cands[0].get("content") or {}).get("parts")) or []
    inline = None
    for p in parts:
        inline = p.get("inlineData") or p.get("inline_data")
        if inline:
            break
    if not inline or not inline.get("data"):
        sys.exit(f"no audio in response: {json.dumps(d)[:1500]}")
    raw = base64.b64decode(inline["data"])
    mime = (inline.get("mimeType") or inline.get("mime_type") or "").lower()
    if "wav" in mime or raw[:4] == b"RIFF":
        out.write_bytes(raw)
        note = "wav as-is"
    else:
        rate = 24000
        for tok in mime.replace(";", " ").split():
            if tok.startswith("rate="):
                try:
                    rate = int(tok.split("=", 1)[1])
                except ValueError:
                    pass
        with wave.open(str(out), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(raw)
        note = f"pcm rate={rate}"
    print(f"OK {out} ({out.stat().st_size} bytes) model={model} voice={voice} {note}")


def keys_status() -> None:
    """Check every available key (env + key file) and print masked results."""
    ks = _keys()
    print(f"keys found: {len(ks)}")
    ok = 0
    for i, k in enumerate(ks, 1):
        try:
            d = _request("/v1beta/models?pageSize=200", key=k)
            models = d.get("models", [])
            tts = [
                m.get("name", "").split("/")[-1]
                for m in models
                if "tts" in m.get("name", "").lower()
            ]
            print(f"  key #{i} {_mask(k)}: OK — {len(models)} models; tts: {', '.join(tts) or '(none)'}")
            ok += 1
        except SystemExit as e:
            print(f"  key #{i} {_mask(k)}: FAIL — {e}")
    print(f"working keys: {ok}/{len(ks)}")


def main() -> None:
    global _KEY_FILE
    ap = argparse.ArgumentParser(description="Gemini TTS → WAV (env key, or --key-file).")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument(
        "--keys-status",
        action="store_true",
        help="check every key (env + --key-file bottom block) — masked output only",
    )
    ap.add_argument("--text", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--voice", default="Kore")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument(
        "--key-file",
        default="",
        help="env-style file holding the key (e.g. .env.local); env vars win",
    )
    a = ap.parse_args()
    if a.key_file:
        _KEY_FILE = a.key_file
    if a.keys_status:
        keys_status()
        return
    if a.list_models:
        list_models()
        return
    if not a.text or not a.out:
        sys.exit("need --text and --out (or --list-models)")
    out = Path(a.out)
    if not out.is_absolute():
        out = Path.cwd() / out
    if out.exists():
        sys.exit(f"refusing to overwrite: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    generate(a.model, a.voice, a.text, out)


if __name__ == "__main__":
    main()
