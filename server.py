#!/usr/bin/env python3
"""SIMMI LiveKit token server (Python 3 stdlib only, zero external dependencies).

Endpoints:
  GET  /health  -> 200 {"ok": true, "service": "simmi-token-server", "t": <epoch>}
  POST /token   -> 200 {"verified": true, "url": "<wss>", "token": "<jwt>", "room": "<room>"}
                   or  {"verified": false, "transcript": "..."} when X-Simmi-Wake-Verify: 1 fails
                   Requires headers:
                     X-Simmi-Device-Id: <device_id>
                     X-Simmi-Device-Secret: <secret>
"""
from __future__ import annotations

import base64
import collections
import hashlib
import hmac
import json
import os
import re
import secrets
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LIVEKIT_URL = os.environ.get("LIVEKIT_URL", "").strip()
LIVEKIT_API_KEY = os.environ.get("LIVEKIT_API_KEY", "").strip()
LIVEKIT_API_SECRET = os.environ.get("LIVEKIT_API_SECRET", "").strip()
DEEPGRAM_API_KEY = os.environ.get("DEEPGRAM_API_KEY", "").strip()
SIMMI_AGENT_NAME = os.environ.get("SIMMI_AGENT_NAME", "simmi").strip() or "simmi"
TOKEN_TTL_SECONDS = int(os.environ.get("SIMMI_TOKEN_TTL_SECONDS", "900"))

DEVICE_PER_MIN = int(os.environ.get("SIMMI_RL_DEVICE_PER_MIN", "20"))
DEVICE_PER_HOUR = int(os.environ.get("SIMMI_RL_DEVICE_PER_HOUR", "240"))
IP_PER_MIN = int(os.environ.get("SIMMI_RL_IP_PER_MIN", "30"))
BAD_AUTH_IP_PER_MIN = int(os.environ.get("SIMMI_RL_BAD_AUTH_PER_MIN", "15"))
MAX_WAKE_AUDIO_BYTES = 250_000

_WAKE_RE = re.compile(
    r"\b(simmi|simi|simmy|simy|sinmi|simni|sammy|semi|summy|shimmi|shimi|cimi|seemi)\b|\bsee\s+me\b"
    r"|सिम्मी|सिमी|सिमि|सिन्मी|सिन्नी|सैमी|सीमी|सेमी|शिम्मी|शिमी",
    re.IGNORECASE,
)


def _load_devices() -> dict[str, str]:
    raw = os.environ.get("SIMMI_DEVICES_JSON", "").strip()
    if not raw:
        return {}
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("SIMMI_DEVICES_JSON must be a JSON object")
    out: dict[str, str] = {}
    for k, v in data.items():
        if isinstance(k, str) and isinstance(v, str) and len(v.strip()) == 64:
            out[k.strip()] = v.strip().lower()
    return out


DEVICES = _load_devices()


class RateLimiter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: dict[str, collections.deque[float]] = collections.defaultdict(collections.deque)

    def allow(self, key: str, limit: int, window_s: float) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - window_s
        with self._lock:
            q = self._hits[key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= limit:
                retry = max(1, int(window_s - (now - q[0])) + 1)
                return False, retry
            q.append(now)
            return True, 0


RL = RateLimiter()


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode("ascii")


def _mint_jwt(room: str, identity: str) -> str:
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    claims = {
        "video": {
            "roomJoin": True,
            "room": room,
            "canPublish": True,
            "canSubscribe": True,
            "canPublishData": True,
        },
        "roomConfig": {
            "emptyTimeout": 60,
            "departureTimeout": 10,
            "agents": [{"agentName": SIMMI_AGENT_NAME}],
        },
        "sub": identity,
        "iss": LIVEKIT_API_KEY,
        "nbf": now - 10,
        "exp": now + TOKEN_TTL_SECONDS,
    }
    msg = (
        _b64(json.dumps(header, separators=(",", ":")).encode("utf-8"))
        + "."
        + _b64(json.dumps(claims, separators=(",", ":")).encode("utf-8"))
    )
    sig = hmac.new(LIVEKIT_API_SECRET.encode("utf-8"), msg.encode("ascii"), hashlib.sha256).digest()
    return msg + "." + _b64(sig)


def _normalize_wav(wav_bytes: bytes, target_peak: int = 24000) -> tuple[bytes, int, float]:
    """Peak-normalize 16-bit mono PCM WAV so quiet tablet VOICE_RECOGNITION audio transcribes cleanly."""
    if len(wav_bytes) <= 44 or wav_bytes[:4] != b"RIFF":
        return wav_bytes, 0, 1.0
    n = (len(wav_bytes) - 44) // 2
    if n <= 0:
        return wav_bytes, 0, 1.0
    samples = struct.unpack(f"<{n}h", wav_bytes[44:44 + n * 2])
    peak = max((abs(s) for s in samples), default=0)
    if peak < 120:
        return wav_bytes, peak, 1.0
    gain = min(24.0, target_peak / float(peak))
    if gain <= 1.15:
        return wav_bytes, peak, 1.0
    scaled = [max(-32768, min(32767, int(s * gain))) for s in samples]
    return wav_bytes[:44] + struct.pack(f"<{n}h", *scaled), peak, gain


def _verify_wake_wav(wav_bytes: bytes) -> tuple[bool, str]:
    if not DEEPGRAM_API_KEY:
        return True, "(no_dg_key)"
    norm_wav, peak, gain = _normalize_wav(wav_bytes)
    params = [
        ("model", "nova-3"),
        ("language", "multi"),
        ("punctuate", "false"),
        ("keyterm", "simmi"),
        ("keyterm", "hey simmi"),
        ("keyterm", "simi"),
    ]
    url = "https://api.deepgram.com/v1/listen?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(
        url,
        data=norm_wav,
        method="POST",
        headers={
            "Authorization": f"Token {DEEPGRAM_API_KEY}",
            "Content-Type": "audio/wav",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            j = json.loads(resp.read().decode("utf-8"))
        tr = j["results"]["channels"][0]["alternatives"][0].get("transcript", "").strip()
        ok = bool(_WAKE_RE.search(tr))
        sys.stderr.write(f"wake_dg peak={peak} gain={gain:.1f}x ok={ok} tr={tr!r}\n")
        sys.stderr.flush()
        return ok, tr
    except Exception as e:
        sys.stderr.write(f"wake_verify error: {e}\n")
        sys.stderr.flush()
        return False, f"err:{type(e).__name__}"



# --- v1.3 wake confirmation (31 Dec 2026) -------------------------------------
# (a) fuzzy/phonetic match of any SIMMI wake variant in the first 1.5 s of the
#     nova-3 multi transcript, or of a nova-3 Hindi transcript (only requested
#     when the multi transcript did not match).
# (b) on-device wake score >= 0.85 (header X-Simmi-Wake-Score) and speech present.
import difflib as _difflib

_ARABIC = {
 'ا':'a','أ':'a','إ':'i','آ':'a','ب':'b','پ':'p','ت':'t','ٹ':'t','ث':'s','ج':'j','چ':'c','ح':'h','خ':'kh',
 'د':'d','ڈ':'d','ذ':'z','ر':'r','ڑ':'r','ز':'z','ژ':'zh','س':'s','ش':'sh','ص':'s','ض':'z','ط':'t','ظ':'z',
 'ع':'a','غ':'g','ف':'f','ق':'k','ک':'k','ك':'k','گ':'g','ل':'l','م':'m','ن':'n','ں':'n','و':'o','ہ':'h',
 'ه':'h','ی':'i','ي':'i','ے':'e','ئ':'i','ة':'h','ء':'',
}
_DEVA_V = {'अ':'a','आ':'a','इ':'i','ई':'i','उ':'u','ऊ':'u','ए':'e','ऐ':'ai','ओ':'o','औ':'au','ऋ':'ri'}
_DEVA_C = {'क':'k','ख':'kh','ग':'g','घ':'gh','च':'c','छ':'ch','ज':'j','झ':'jh','ट':'t','ठ':'th','ड':'d','ढ':'dh','ण':'n',
 'त':'t','थ':'th','द':'d','ध':'dh','न':'n','प':'p','फ':'ph','ब':'b','भ':'bh','म':'m','य':'y','र':'r','ल':'l','व':'v',
 'श':'sh','ष':'sh','स':'s','ह':'h','ळ':'l'}
_DEVA_M = {'ा':'a','ि':'i','ी':'i','ु':'u','ू':'u','े':'e','ै':'ai','ो':'o','ौ':'au','ृ':'ri','ॉ':'o','ॅ':'e'}
_TELU_V = {'అ':'a','ఆ':'a','ఇ':'i','ఈ':'i','ఉ':'u','ఊ':'u','ఎ':'e','ఏ':'e','ఐ':'ai','ఒ':'o','ఓ':'o','ఔ':'au'}
_TELU_C = {'క':'k','ఖ':'kh','గ':'g','ఘ':'gh','చ':'c','ఛ':'ch','జ':'j','ఝ':'jh','ట':'t','ఠ':'th','డ':'d','ఢ':'dh','ణ':'n',
 'త':'t','థ':'th','ద':'d','ధ':'dh','న':'n','ప':'p','ఫ':'ph','బ':'b','భ':'bh','మ':'m','య':'y','ర':'r','ల':'l','వ':'v',
 'శ':'sh','ష':'sh','స':'s','హ':'h','ళ':'l'}
_TELU_M = {'ా':'a','ి':'i','ీ':'i','ు':'u','ూ':'u','ె':'e','ే':'e','ై':'ai','ొ':'o','ో':'o','ౌ':'au'}
_VIRAMA = {'\u094d', '\u0c4d'}
_SKIP = {'\u0902', '\u0901', '\u0903', '\u0c02', '\u0c03', '\u0c01'}


def _to_latin(text: str) -> str:
    import unicodedata
    text = unicodedata.normalize('NFC', text or '')
    out = []
    chars = list(text)
    for i, ch in enumerate(chars):
        nxt = chars[i + 1] if i + 1 < len(chars) else ''
        if ch in _ARABIC:
            out.append(_ARABIC[ch])
        elif ch in _DEVA_V or ch in _TELU_V:
            out.append(_DEVA_V.get(ch) or _TELU_V.get(ch))
        elif ch in _DEVA_C or ch in _TELU_C:
            out.append(_DEVA_C.get(ch) or _TELU_C.get(ch))
            if nxt in _DEVA_M or nxt in _TELU_M:
                pass
            elif nxt in _VIRAMA:
                pass
            else:
                out.append('a')
        elif ch in _DEVA_M or ch in _TELU_M:
            out.append(_DEVA_M.get(ch) or _TELU_M.get(ch))
        elif ch in _VIRAMA or ch in _SKIP or ('\u064b' <= ch <= '\u0652'):
            pass
        else:
            out.append(ch.lower() if (ch.isalnum() or ch.isspace()) else ' ')
    return ''.join(out)


def _wnorm(text: str) -> str:
    w = re.sub(r'[^a-z]', '', _to_latin(text))
    w = w.replace('ph', 'f').replace('ck', 'k').replace('q', 'k').replace('x', 'ks').replace('z', 's').replace('c', 's').replace('w', 'v')
    return re.sub(r'(.)\1+', r'\1', w)


_WAKE_VARIANTS = ['simi', 'simmi', 'simmy', 'semi', 'sim me', 'see me', 'hey see me', 'hey simi', 'hey simmi',
                  'is it', 'hey is it', 'sami', 'shimmy', 'sinmi']
_WAKE_VN = [(v, _wnorm(v)) for v in _WAKE_VARIANTS]
_WAKE_FILLERS = {'hey', 'hay', 'he', 'hi', 'a', 'e', 'eh'}
WAKE_WINDOW_S = float(os.environ.get("SIMMI_WAKE_WINDOW_S", "1.5"))
WAKE_FUZZY_THRESHOLD = float(os.environ.get("SIMMI_WAKE_FUZZY_THRESHOLD", "0.75"))
WAKE_SCORE_MIN = float(os.environ.get("SIMMI_WAKE_SCORE_MIN", "0.85"))
WAKE_MIN_VOICED_S = float(os.environ.get("SIMMI_WAKE_MIN_VOICED_S", "0.30"))


def _fuzzy_wake_match(words: list, transcript: str) -> tuple[bool, str]:
    """words: [(word, start_s)]. Looks at 1-3 word groups starting before WAKE_WINDOW_S."""
    if words:
        ws = [w for w, st in words if st < WAKE_WINDOW_S]
    else:
        ws = (transcript or '').split()
    best = (0.0, '', '')
    for i in range(len(ws)):
        for n in (1, 2, 3):
            grp = ws[i:i + n]
            if len(grp) < n:
                continue
            cands = [_wnorm(''.join(grp))]
            if n >= 2 and _to_latin(grp[0]).strip() in _WAKE_FILLERS:
                cands.append(_wnorm(''.join(grp[1:])))
            for g in cands:
                if len(g) < 3:
                    continue
                for v, vn in _WAKE_VN:
                    r = _difflib.SequenceMatcher(None, g, vn).ratio()
                    if r > best[0]:
                        best = (r, ' '.join(grp), v)
    ok = best[0] >= WAKE_FUZZY_THRESHOLD
    return ok, f"{best[1]}~{best[2]}:{best[0]:.2f}"


def _voiced_seconds(wav_bytes: bytes) -> float:
    if len(wav_bytes) <= 44 or wav_bytes[:4] != b"RIFF":
        return 0.0
    try:
        sr = struct.unpack("<I", wav_bytes[24:28])[0] or 16000
    except Exception:
        sr = 16000
    n = (len(wav_bytes) - 44) // 2
    samples = struct.unpack(f"<{n}h", wav_bytes[44:44 + n * 2])
    frame = max(1, sr // 50)
    rms = []
    for i in range(0, n - frame + 1, frame):
        seg = samples[i:i + frame]
        rms.append((sum(s * s for s in seg) / frame) ** 0.5)
    if not rms:
        return 0.0
    peak = max(rms)
    if peak < 150:
        return 0.0
    thr = max(200.0, peak * 0.2)
    return sum(1 for r in rms if r >= thr) * 0.02


def _dg_listen(wav_bytes: bytes, language: str) -> tuple[str, list]:
    params = [
        ("model", "nova-3"),
        ("language", language),
        ("punctuate", "false"),
        ("keyterm", "simmi"),
        ("keyterm", "hey simmi"),
        ("keyterm", "simi"),
    ]
    url = "https://api.deepgram.com/v1/listen?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(
        url, data=wav_bytes, method="POST",
        headers={"Authorization": f"Token {DEEPGRAM_API_KEY}", "Content-Type": "audio/wav"},
    )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        j = json.loads(resp.read().decode("utf-8"))
    alt = j["results"]["channels"][0]["alternatives"][0]
    words = [(w.get("word", ""), float(w.get("start", 0.0))) for w in alt.get("words", [])]
    return alt.get("transcript", "").strip(), words


def _verify_wake_wav2(wav_bytes: bytes, wake_score: float | None = None) -> tuple[bool, str]:
    if not DEEPGRAM_API_KEY:
        return True, "(no_dg_key)"
    norm_wav, peak, gain = _normalize_wav(wav_bytes)
    try:
        tr, words = _dg_listen(norm_wav, "multi")
    except Exception as e:
        sys.stderr.write(f"wake_verify error: {e}\n")
        sys.stderr.flush()
        return False, f"err:{type(e).__name__}"
    ok_a, detail = _fuzzy_wake_match(words, tr)
    how = "multi"
    tr_hi = ""
    if not ok_a and not _WAKE_RE.search(tr):
        try:
            tr_hi, words_hi = _dg_listen(norm_wav, "hi")
            ok_hi, detail_hi = _fuzzy_wake_match(words_hi, tr_hi)
            if ok_hi or _WAKE_RE.search(tr_hi):
                ok_a, detail, how = True, detail_hi, "hi"
        except Exception as e:
            sys.stderr.write(f"wake_verify hi error: {e}\n")
    if not ok_a and _WAKE_RE.search(tr):
        ok_a, detail, how = True, "legacy_regex", "multi"
    ok_b = False
    voiced = 0.0
    if not ok_a and wake_score is not None and wake_score >= WAKE_SCORE_MIN:
        voiced = _voiced_seconds(wav_bytes)
        ok_b = voiced >= WAKE_MIN_VOICED_S
    ok = ok_a or ok_b
    sys.stderr.write(
        f"wake_dg peak={peak} gain={gain:.1f}x ok={ok} a={ok_a}({how} {detail}) b={ok_b} score={wake_score} voiced={voiced:.2f}s tr={tr!r} tr_hi={tr_hi!r}\n"
    )
    sys.stderr.flush()
    shown = tr if not tr_hi else f"{tr} | hi: {tr_hi}"
    return ok, shown

class Handler(BaseHTTPRequestHandler):
    server_version = "simmi-token-server/1.2"

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write(time.strftime("%Y-%m-%d %H:%M:%S ") + (fmt % args) + "\n")
        sys.stderr.flush()

    def _client_ip(self) -> str:
        xff = self.headers.get("X-Forwarded-For", "").strip()
        if xff:
            return xff.split(",")[0].strip()
        return self.client_address[0] if self.client_address else "unknown"

    def _send(self, code: int, obj: dict, extra_headers: dict[str, str] | None = None) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _verify_device(self) -> tuple[bool, str]:
        dev_id = self.headers.get("X-Simmi-Device-Id", "").strip()
        secret = self.headers.get("X-Simmi-Device-Secret", "").strip()
        if not dev_id or not secret:
            return False, ""
        want_hash = DEVICES.get(dev_id)
        if not want_hash:
            return False, dev_id
        got_hash = hashlib.sha256(secret.encode("utf-8")).hexdigest().lower()
        return hmac.compare_digest(got_hash, want_hash), dev_id

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/"):
            return self._send(200, {"ok": True, "service": "simmi-token-server", "version": "1.3", "wake_verify": bool(DEEPGRAM_API_KEY), "t": int(time.time())})
        self._send(404, {"error": "not found"})

    def do_HEAD(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/"):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path != "/token":
            return self._send(404, {"error": "not found"})

        ip = self._client_ip()
        ok, retry = RL.allow(f"ip:{ip}", IP_PER_MIN, 60.0)
        if not ok:
            return self._send(429, {"error": "rate_limited"}, {"Retry-After": str(retry)})

        authed, dev_id = self._verify_device()
        if not authed:
            RL.allow(f"bad:{ip}", BAD_AUTH_IP_PER_MIN, 60.0)
            return self._send(403, {"error": "forbidden"})

        ok1, r1 = RL.allow(f"dev_m:{dev_id}", DEVICE_PER_MIN, 60.0)
        ok2, r2 = RL.allow(f"dev_h:{dev_id}", DEVICE_PER_HOUR, 3600.0)
        if not ok1 or not ok2:
            return self._send(429, {"error": "device_rate_limited"}, {"Retry-After": str(max(r1, r2))})

        length = int(self.headers.get("Content-Length", "0") or "0")
        if length > MAX_WAKE_AUDIO_BYTES:
            return self._send(413, {"error": "payload_too_large"})
        body = self.rfile.read(length) if length > 0 else b""

        transcript = ""
        if self.headers.get("X-Simmi-Wake-Verify", "") == "1":
            if len(body) < 1000:
                return self._send(200, {"verified": False, "transcript": "", "reason": "short_audio"})
            t0 = time.monotonic()
            try:
                _ws = self.headers.get("X-Simmi-Wake-Score", "").strip()
                wake_score = float(_ws) if _ws else None
            except ValueError:
                wake_score = None
            passed, transcript = _verify_wake_wav2(body, wake_score)
            dt = int((time.monotonic() - t0) * 1000)
            sys.stderr.write(f"WAKE_VERIFY dev={dev_id} passed={passed} ({dt}ms) tr={transcript!r}\n")
            sys.stderr.flush()
            if not passed:
                return self._send(200, {"verified": False, "transcript": transcript})

        if not (LIVEKIT_URL and LIVEKIT_API_KEY and LIVEKIT_API_SECRET):
            return self._send(500, {"error": "server_misconfigured"})

        room = "simmi-" + secrets.token_hex(6)
        identity = f"{dev_id}-{secrets.token_hex(3)}"
        tok = _mint_jwt(room, identity)
        self._send(200, {"verified": True, "transcript": transcript, "url": LIVEKIT_URL, "token": tok, "room": room})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8095"))
    print(f"simmi-token-server listening on 0.0.0.0:{port} (devices={len(DEVICES)}, wake_verify={bool(DEEPGRAM_API_KEY)})", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


# Offline suite calls the original name; route it to the v1.3 confirmation.
_verify_wake_wav = _verify_wake_wav2
