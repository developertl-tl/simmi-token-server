# SIMMI Token Server

Minimal Python 3 stdlib LiveKit token-minting service for SIMMI tablet kiosks.
Contains no secrets; all configuration is supplied via environment variables:

- `LIVEKIT_URL`
- `LIVEKIT_API_KEY`
- `LIVEKIT_API_SECRET`
- `SIMMI_AGENT_NAME` (default: `simmi`)
- `SIMMI_DEVICES_JSON` (JSON map of `device_id -> sha256_hex(device_secret)`)
