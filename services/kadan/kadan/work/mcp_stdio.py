"""Stdio-to-loopback-HTTP MCP shim for external Kadan Work coding harnesses.

Pure Python stdlib so it starts in ~30ms on Linux and Windows without loading
FastAPI, httpx, or Pydantic. Reads JSON-RPC messages from stdin (newline-
delimited or Content-Length framed) and forwards each message to the local
`WorkMcpBridge` URL in `KADAN_WORK_MCP_URL` with `KADAN_WORK_MCP_TOKEN`.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request


def _read_message(stream) -> tuple[bytes | None, bool]:
    """Read one JSON-RPC message. Returns (payload_bytes, lsp_framed)."""
    while True:
        line = stream.readline()
        if not line:
            return None, False
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            try:
                length = int(stripped.split(b":", 1)[1].strip())
            except ValueError:
                continue
            # Consume remaining headers until blank line.
            while True:
                hdr = stream.readline()
                if not hdr or hdr in {b"\r\n", b"\n"}:
                    break
            body = stream.read(length)
            return (body if body else None), True
        return stripped, False


def _write_message(stream, payload: bytes, lsp_framed: bool) -> None:
    if lsp_framed:
        header = f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii")
        stream.write(header + payload)
    else:
        stream.write(payload + b"\n")
    stream.flush()


def main() -> int:
    url = os.environ.get("KADAN_WORK_MCP_URL", "").strip()
    token = os.environ.get("KADAN_WORK_MCP_TOKEN", "").strip()
    if not url or not token:
        sys.stderr.write("Missing KADAN_WORK_MCP_URL or KADAN_WORK_MCP_TOKEN.\n")
        return 1

    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    # Bypass any system HTTP proxies for 127.0.0.1 loopback calls.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        request_timeout = max(30, int(os.environ.get("KADAN_WORK_MCP_TIMEOUT", "600")))
    except ValueError:
        request_timeout = 600

    while True:
        raw, lsp_framed = _read_message(stdin)
        if raw is None:
            return 0
        req = urllib.request.Request(
            url,
            data=raw,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
            },
        )
        try:
            with opener.open(req, timeout=request_timeout) as resp:
                if resp.status == 202:
                    continue
                body = resp.read()
                if body:
                    _write_message(stdout, body, lsp_framed)
        except urllib.error.HTTPError as exc:
            body = exc.read()
            if body:
                _write_message(stdout, body, lsp_framed)
        except Exception as exc:  # noqa: BLE001
            try:
                parsed = json.loads(raw.decode("utf-8"))
                msg_id = parsed.get("id") if isinstance(parsed, dict) else None
            except ValueError:
                msg_id = None
            if msg_id is not None:
                err = json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "error": {"code": -32603, "message": str(exc)},
                    }
                ).encode("utf-8")
                _write_message(stdout, err, lsp_framed)


if __name__ == "__main__":
    raise SystemExit(main())
