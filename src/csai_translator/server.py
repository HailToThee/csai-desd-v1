from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .translator import CsaTranslator


class Bridge:
    def __init__(self, beam: int, threads: int, model_dir: str | None = None, spm_path: str | None = None):
        self.translator = CsaTranslator(
            model_dir=model_dir,
            spm_path=spm_path,
            beam=beam,
            threads=threads,
        )
        self.lock = threading.Lock()

    def translate(self, text: str, preserve_lines: bool = False) -> dict:
        with self.lock:
            return self.translator.translate(text, preserve_lines=preserve_lines)


def make_handler(bridge: Bridge):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path == "/health":
                return self._send(200, {"ok": True})
            if self.path == "/":
                return self._send(200, {"name": "Noetis CSAI EN-ZH", "endpoints": ["/health", "/translate"]})
            self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/translate":
                return self._send(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                text = str(body.get("text") or "")
                source = str(body.get("source") or "en")
                target = str(body.get("target") or "zh")
                if not text.strip():
                    return self._send(400, {"error": "empty text"})
                if (source, target) != ("en", "zh"):
                    return self._send(400, {"error": "only en->zh is supported"})
                preserve_lines = body.get("preserve_lines", False)
                if isinstance(preserve_lines, str):
                    preserve_lines = preserve_lines.strip().lower() not in ("0", "false", "off", "no")
                result = bridge.translate(text, preserve_lines=bool(preserve_lines))
                return self._send(
                    200,
                    {
                        "translation": result["translation"],
                        "sentences": result["sentences"],
                        "seconds": result["seconds"],
                        "warnings": result["warnings"],
                    },
                )
            except Exception as error:  # noqa: BLE001
                return self._send(500, {"error": str(error)})

        def log_message(self, fmt: str, *args) -> None:
            sys.stderr.write("csai-http " + fmt % args + "\n")

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Local HTTP bridge for Noetis selection translation.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--beam", type=int, default=2)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--model", default=None, help="CTranslate2 model directory")
    parser.add_argument("--spm", default=None, help="SentencePiece model path")
    args = parser.parse_args()
    bridge = Bridge(args.beam, args.threads, args.model, args.spm)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(bridge))
    print(f"csai bridge listening on http://{args.host}:{server.server_address[1]}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
