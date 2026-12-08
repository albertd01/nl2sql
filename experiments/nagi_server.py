"""Serve the nagi SDK (https://github.com/nagisanzenin/nagi) on the simple-jev HTTP contract,
so experiments/table_retrieval.py can use it via AKH_S1_URL without code changes.

    ~/.venvs/nagi/bin/python experiments/nagi_server.py --port 8003          # Nagi-Smol v0, CPU
    AKH_S1_URL=http://127.0.0.1:8003 AKH_S1_MODEL=nagi-smol-v0 uv run python experiments/table_retrieval.py ...

Endpoints: GET /health, POST /v1/systemone {model, state, questions} -> {model, answers, usage}.
"""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

from nagi import load_smol

MODEL_ID = "nagi-smol-v0"


def make_handler(nagi, lock: Lock):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "ready", "model": MODEL_ID})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path not in ("/v1/systemone", "/v1/classifier"):
                return self._send(404, {"error": "not found"})
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                with lock:  # one forward pass at a time
                    out = nagi.system_one(state=req["state"], questions=req["questions"])
            except Exception as e:  # report instead of dropping the connection
                return self._send(422, {"error": f"{type(e).__name__}: {e}"})
            answers = {qid: {"type": req["questions"][qid]["type"], **a} for qid, a in out["answers"].items()}
            self._send(200, {"model": MODEL_ID, "answers": answers, "usage": {"output_tokens": 0}})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8003)
    ap.add_argument("--device", default="cpu")  # MPS is not validated by the nagi authors
    args = ap.parse_args()
    nagi = load_smol(device=args.device)
    print(f"ready: {MODEL_ID} on {args.device}, http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(nagi, Lock())).serve_forever()


if __name__ == "__main__":
    main()
