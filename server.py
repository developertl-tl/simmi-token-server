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
import http.client
import hmac
import json
import math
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


# -3 dBFS for signed 16-bit PCM.
WAKE_TARGET_PEAK = int(round(32767 * (10 ** (-3.0 / 20.0))))
WAKE_MAX_GAIN = 30.0
WAKE_MIN_PEAK = 150
WAKE_MIN_RMS = 8.0


def _analyze_wav(wav_bytes: bytes):
    if len(wav_bytes) <= 44 or wav_bytes[:4] != b"RIFF":
        return (), 0, 0.0
    n = (len(wav_bytes) - 44) // 2
    samples = struct.unpack(f"<{n}h", wav_bytes[44:44 + n * 2])
    peak = max((abs(v) for v in samples), default=0)
    rms = math.sqrt(sum(v * v for v in samples) / n) if n else 0.0
    return samples, peak, rms


def _is_silent(peak: int, rms: float) -> bool:
    return peak < WAKE_MIN_PEAK or rms < WAKE_MIN_RMS


def _normalize_wav(wav_bytes: bytes, target_peak: int = WAKE_TARGET_PEAK) -> tuple[bytes, int, float]:
    """Single normalization pass before both Deepgram calls. Target about -3 dBFS peak."""
    samples, peak, rms = _analyze_wav(wav_bytes)
    if not samples or _is_silent(peak, rms):
        return wav_bytes, peak, 1.0
    gain = min(WAKE_MAX_GAIN, target_peak / float(peak))
    scaled = [max(-32768, min(32767, int(round(v * gain)))) for v in samples]
    return wav_bytes[:44] + struct.pack(f"<{len(samples)}h", *scaled) + wav_bytes[44 + len(samples) * 2:], peak, gain


# Temporary debug capture: original incoming clips, last 20 only.
DEBUG_CLIP_DIR = "/tmp/simmi-wake-debug"
DEBUG_CLIP_KEEP = 20
DEBUG_CLIPS_ENABLED = os.environ.get("SIMMI_DEBUG_WAKE_CLIPS", "1") == "1"
_DEBUG_LOCK = threading.Lock()
_DEBUG_SEQ = 0


def _save_debug_clip(wav_bytes: bytes, dev_id: str) -> None:
    global _DEBUG_SEQ
    if not DEBUG_CLIPS_ENABLED:
        return
    try:
        with _DEBUG_LOCK:
            os.makedirs(DEBUG_CLIP_DIR, mode=0o700, exist_ok=True)
            _DEBUG_SEQ += 1
            dev = re.sub(r"[^A-Za-z0-9_-]", "_", dev_id)[:48]
            name = f"{time.time_ns()}_{_DEBUG_SEQ:06d}_{dev}.wav"
            fd = os.open(os.path.join(DEBUG_CLIP_DIR, name), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(wav_bytes)
            names = sorted(n for n in os.listdir(DEBUG_CLIP_DIR) if n.endswith(".wav"))
            for old in names[:-DEBUG_CLIP_KEEP]:
                os.remove(os.path.join(DEBUG_CLIP_DIR, old))
    except Exception as e:
        sys.stderr.write("wake debug save failed: %s\n" % type(e).__name__)
        sys.stderr.flush()


_DG_LOCK = threading.Lock()
_DG_CONN = None
_DG_LOCK_HI = threading.Lock()
_DG_CONN_HI = None


def _deepgram_listen(url: str, wav_bytes: bytes) -> dict:
    """POST wake audio to Deepgram on a kept-alive TLS connection. Same request and checks as before."""
    global _DG_CONN
    parsed = urllib.parse.urlparse(url)
    path = parsed.path + ("?" + parsed.query if parsed.query else "")
    headers = {
        "Authorization": f"Token {DEEPGRAM_API_KEY}",
        "Content-Type": "audio/wav",
        "Connection": "keep-alive",
        "User-Agent": "simmi-token-server/1.2",
    }
    last_err = None
    with _DG_LOCK:
        for attempt in range(2):
            try:
                if _DG_CONN is None:
                    _DG_CONN = http.client.HTTPSConnection(parsed.hostname, timeout=5.0)
                _DG_CONN.request("POST", path, body=wav_bytes, headers=headers)
                resp = _DG_CONN.getresponse()
                body = resp.read()
                if resp.status != 200:
                    raise RuntimeError("deepgram status %s" % resp.status)
                return json.loads(body.decode("utf-8"))
            except Exception as e:
                last_err = e
                try:
                    if _DG_CONN is not None:
                        _DG_CONN.close()
                except Exception:
                    pass
                _DG_CONN = None
        raise last_err


def _deepgram_listen_hi(url: str, wav_bytes: bytes) -> dict:
    """Same as _deepgram_listen, on a second kept-alive connection for the parallel Hindi call."""
    global _DG_CONN_HI
    parsed = urllib.parse.urlparse(url)
    path = parsed.path + ("?" + parsed.query if parsed.query else "")
    headers = {
        "Authorization": f"Token {DEEPGRAM_API_KEY}",
        "Content-Type": "audio/wav",
        "Connection": "keep-alive",
        "User-Agent": "simmi-token-server/1.2",
    }
    last_err = None
    with _DG_LOCK_HI:
        for attempt in range(2):
            try:
                if _DG_CONN_HI is None:
                    _DG_CONN_HI = http.client.HTTPSConnection(parsed.hostname, timeout=5.0)
                _DG_CONN_HI.request("POST", path, body=wav_bytes, headers=headers)
                resp = _DG_CONN_HI.getresponse()
                body = resp.read()
                if resp.status != 200:
                    raise RuntimeError("deepgram status %s" % resp.status)
                return json.loads(body.decode("utf-8"))
            except Exception as e:
                last_err = e
                try:
                    if _DG_CONN_HI is not None:
                        _DG_CONN_HI.close()
                except Exception:
                    pass
                _DG_CONN_HI = None
        raise last_err


def _deepgram_keepalive() -> None:
    """Keep the Deepgram TLS connection warm so wake verify does not pay a new handshake."""
    global _DG_CONN
    while True:
        time.sleep(20)
        if not DEEPGRAM_API_KEY:
            continue
        with _DG_LOCK:
            try:
                if _DG_CONN is None:
                    _DG_CONN = http.client.HTTPSConnection("api.deepgram.com", timeout=5.0)
                _DG_CONN.request(
                    "GET",
                    "/v1/projects",
                    headers={"Authorization": "Token " + DEEPGRAM_API_KEY, "Connection": "keep-alive"},
                )
                resp = _DG_CONN.getresponse()
                resp.read()
            except Exception:
                try:
                    if _DG_CONN is not None:
                        _DG_CONN.close()
                except Exception:
                    pass
                _DG_CONN = None
        with _DG_LOCK_HI:
            try:
                global _DG_CONN_HI
                if _DG_CONN_HI is None:
                    _DG_CONN_HI = http.client.HTTPSConnection("api.deepgram.com", timeout=5.0)
                _DG_CONN_HI.request(
                    "GET",
                    "/v1/projects",
                    headers={"Authorization": "Token " + DEEPGRAM_API_KEY, "Connection": "keep-alive"},
                )
                resp = _DG_CONN_HI.getresponse()
                resp.read()
            except Exception:
                try:
                    if _DG_CONN_HI is not None:
                        _DG_CONN_HI.close()
                except Exception:
                    pass
                _DG_CONN_HI = None


def _verify_wake_wav(wav_bytes: bytes, score: float | None = None) -> tuple[bool, str]:
    _, raw_peak, raw_rms = _analyze_wav(wav_bytes)
    if _is_silent(raw_peak, raw_rms):
        sys.stderr.write("wake_silent rejected peak=%d rms=%.1f\n" % (raw_peak, raw_rms))
        sys.stderr.flush()
        return False, ""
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
    hi_params = [(k, "hi" if k == "language" else v) for k, v in params]
    hi_url = "https://api.deepgram.com/v1/listen?" + urllib.parse.urlencode(hi_params)
    hi_box: dict = {}

    def _hi_call() -> None:
        try:
            jh = _deepgram_listen_hi(hi_url, norm_wav)
            hi_box["tr"] = jh["results"]["channels"][0]["alternatives"][0].get("transcript", "").strip()
        except Exception as e:
            hi_box["err"] = e

    # Start Hindi in parallel so a multi miss does not pay a second sequential Deepgram call.
    hi_thread = threading.Thread(target=_hi_call, name="dg-hi", daemon=True)
    hi_thread.start()
    try:
        j = _deepgram_listen(url, norm_wav)
        tr = j["results"]["channels"][0]["alternatives"][0].get("transcript", "").strip()
        ok = bool(_WAKE_RE.search(tr))
        sys.stderr.write(f"wake_dg peak={peak} gain={gain:.1f}x ok={ok} tr={tr!r}\n")
        sys.stderr.flush()
        if ok:
            return True, tr
        hi_thread.join(timeout=6.0)
        if "err" in hi_box:
            sys.stderr.write("wake_verify hi error: %s\n" % hi_box["err"])
            sys.stderr.flush()
            tr_hi = None
        elif "tr" not in hi_box:
            sys.stderr.write("wake_verify hi timeout\n")
            sys.stderr.flush()
            tr_hi = None
        else:
            tr_hi = hi_box["tr"]
            ok_hi = bool(_WAKE_RE.search(tr_hi))
            sys.stderr.write("wake_dg_hi ok=%s tr=%r\n" % (ok_hi, tr_hi))
            sys.stderr.flush()
            if ok_hi:
                return True, tr_hi
        # Score fallback only when both transcripts are empty and the tablet score is >= 0.99.
        if tr == "" and tr_hi == "" and score is not None and score >= 0.99:
            sys.stderr.write("wake_score_accept score=%.4f\n" % score)
            sys.stderr.flush()
            return True, ""
        return False, tr
    except Exception as e:
        sys.stderr.write(f"wake_verify error: {e}\n")
        sys.stderr.flush()
        return False, f"err:{type(e).__name__}"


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
        if path == "/debug/wake-clips" and DEBUG_CLIPS_ENABLED:
            authed, dev_id = self._verify_device()
            if not authed:
                return self._send(403, {"error": "forbidden"})
            clips = []
            suffix = "_" + re.sub(r"[^A-Za-z0-9_-]", "_", dev_id)[:48] + ".wav"
            with _DEBUG_LOCK:
                if os.path.isdir(DEBUG_CLIP_DIR):
                    for name in sorted(os.listdir(DEBUG_CLIP_DIR)):
                        if name.endswith(suffix):
                            with open(os.path.join(DEBUG_CLIP_DIR, name), "rb") as f:
                                clips.append({"name": name, "wav_b64": base64.b64encode(f.read()).decode("ascii")})
            return self._send(200, {"clips": clips})
        if path in ("/health", "/"):
            return self._send(200, {"ok": True, "service": "simmi-token-server", "version": "1.2", "wake_verify": bool(DEEPGRAM_API_KEY), "t": int(time.time())})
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
        minted: dict = {}

        def _mint_now() -> None:
            room = "simmi-" + secrets.token_hex(6)
            identity = f"{dev_id}-{secrets.token_hex(3)}"
            minted["room"] = room
            minted["token"] = _mint_jwt(room, identity)

        mint_thread = None
        if self.headers.get("X-Simmi-Wake-Verify", "") == "1":
            if len(body) < 1000:
                return self._send(200, {"verified": False, "transcript": "", "reason": "short_audio"})
            # Mint the LiveKit token while Deepgram verify runs.
            mint_thread = threading.Thread(target=_mint_now, name="mint", daemon=True)
            mint_thread.start()
            score = None
            raw_score = self.headers.get("X-Simmi-Wake-Score", "").strip()
            if raw_score:
                try:
                    score = float(raw_score)
                except ValueError:
                    score = None
            t0 = time.monotonic()
            passed, transcript = _verify_wake_wav(body, score)
            dt = int((time.monotonic() - t0) * 1000)
            threading.Thread(target=_save_debug_clip, args=(body, dev_id), name="wake-debug", daemon=True).start()
            try:
                pcm = body[44:] if body[:4] == b"RIFF" else body
                n = len(pcm) // 2
                samples = struct.unpack("<%dh" % n, pcm[: n * 2]) if n else ()
                half = n // 2
                def _rms(xs):
                    if not xs:
                        return 0.0
                    return (sum(int(v) * int(v) for v in xs) / len(xs)) ** 0.5
                sys.stderr.write(
                    "WAKE_CLIP bytes=%d samples=%d dur=%.2fs rms_pre=%.1f rms_post=%.1f peak=%d\n"
                    % (
                        len(body),
                        n,
                        n / 16000.0,
                        _rms(samples[:half]),
                        _rms(samples[half:]),
                        max((abs(v) for v in samples), default=0),
                    )
                )
            except Exception as e:
                sys.stderr.write("WAKE_CLIP stats_failed %s\n" % type(e).__name__)
            sys.stderr.write(f"WAKE_VERIFY dev={dev_id} passed={passed} ({dt}ms) score={score} tr={transcript!r}\n")
            sys.stderr.flush()
            if not passed:
                return self._send(200, {"verified": False, "transcript": transcript})

        if not (LIVEKIT_URL and LIVEKIT_API_KEY and LIVEKIT_API_SECRET):
            return self._send(500, {"error": "server_misconfigured"})

        if mint_thread is not None:
            mint_thread.join(timeout=2.0)
        if "token" in minted:
            room = minted["room"]
            tok = minted["token"]
        else:
            _mint_now()
            room = minted["room"]
            tok = minted["token"]
        self._send(200, {"verified": True, "transcript": transcript, "url": LIVEKIT_URL, "token": tok, "room": room})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8095"))
    threading.Thread(target=_deepgram_keepalive, name="dg-keepalive", daemon=True).start()
    print(f"simmi-token-server listening on 0.0.0.0:{port} (devices={len(DEVICES)}, wake_verify={bool(DEEPGRAM_API_KEY)})", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
