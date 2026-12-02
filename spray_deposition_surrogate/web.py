"""Same-origin, loopback-only HTTP interface for the local predictor."""

from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path

from .export import prediction_zip, render_png
from .predictor import Predictor

INDEX = Path(__file__).with_name("index.html")


def run_server(predictor: Predictor, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        def allowed_host(self) -> bool:
            address = f"127.0.0.1:{self.server.server_port}"
            return self.headers.get("Host") == address and self.headers.get("Origin") in (None, f"http://{address}")

        def send_content(self, status: int, media_type: str, content: bytes, download: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", media_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            if download:
                self.send_header("Content-Disposition", 'attachment; filename="prediction.zip"')
            self.end_headers()
            self.wfile.write(content)

        def send_json(self, status: int, data: dict) -> None:
            self.send_content(status, "application/json", json.dumps(data, allow_nan=False).encode("utf-8"))

        def do_GET(self) -> None:
            if not self.allowed_host():
                self.send_json(403, {"error": "Open the 127.0.0.1 URL shown at startup."})
            elif self.path == "/":
                self.send_content(200, "text/html; charset=utf-8", INDEX.read_bytes())
            elif self.path == "/api/info":
                self.send_json(200, {"info": predictor.info, "ranges": predictor.ranges, "example": predictor.example})
            else:
                self.send_json(404, {"error": "Page not found."})

        def do_POST(self) -> None:
            if not self.allowed_host():
                self.send_json(403, {"error": "Open the 127.0.0.1 URL shown at startup."})
                return
            if self.path not in ("/api/predict", "/api/export"):
                self.send_json(404, {"error": "Endpoint not found."})
                return
            try:
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("Set Content-Type to application/json.")
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 8192:
                    raise ValueError("Provide a JSON request body of up to 8192 bytes.")
                prediction = predictor.predict(json.loads(self.rfile.read(size)))
            except ValueError as exc:
                self.send_json(400, {"error": str(exc)})
                return
            if self.path == "/api/export":
                self.send_content(200, "application/zip", prediction_zip(prediction), download=True)
            else:
                b64 = base64.b64encode(render_png(prediction)).decode("ascii")
                self.send_json(200, {**prediction.metadata, "image_data_url": "data:image/png;base64," + b64})

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Open http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
