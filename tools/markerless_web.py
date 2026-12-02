"""Serve the local markerless measurement UI on the IPv4 loopback interface."""

import argparse
import base64
from binascii import Error as Base64Error
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from src.markerless_hf import HuggingFaceBackend
from src.markerless_measure import measure_markerless


HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_UPLOAD_BYTES = 16 * 1024 * 1024
MAX_REQUEST_BYTES = 4 * ((MAX_UPLOAD_BYTES + 2) // 3) + 8192
MAX_IMAGE_PIXELS = 20_000_000
MAX_DESCRIPTION_CHARS = 200
ASSET_DIR = Path(__file__).resolve().with_name("markerless_web_assets")
_ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
_UPLOAD_FIELDS = {"image_base64", "reference", "target", "reference_height_cm"}
_EXTENSIONS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}


class _RequestError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def _description(value, name):
    if not isinstance(value, str):
        raise _RequestError(400, f"Enter a description for the {name} object.")
    value = value.strip()
    if not value or len(value) > MAX_DESCRIPTION_CHARS or not value.isprintable():
        raise _RequestError(400, f"The {name} description must contain 1 to {MAX_DESCRIPTION_CHARS} printable characters.")
    return value


def _image_bytes(encoded):
    if not isinstance(encoded, str) or not encoded:
        raise _RequestError(400, "Select a photo to upload.")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (Base64Error, ValueError) as error:
        raise _RequestError(400, "The photo upload is invalid base64.") from error
    if len(data) > MAX_UPLOAD_BYTES:
        raise _RequestError(413, "The photo exceeds the 16 MiB upload limit.")
    try:
        with Image.open(BytesIO(data), formats=tuple(_EXTENSIONS)) as photo:
            if photo.width * photo.height > MAX_IMAGE_PIXELS:
                raise _RequestError(413, "The photo exceeds the 20 megapixel limit.")
            if getattr(photo, "n_frames", 1) != 1:
                raise _RequestError(400, "Upload a single JPEG, PNG, or WebP photo.")
            extension = _EXTENSIONS[photo.format]
            photo.load()
    except Image.DecompressionBombError as error:
        raise _RequestError(413, "The photo exceeds the 20 megapixel limit.") from error
    except (OSError, SyntaxError, ValueError) as error:
        raise _RequestError(400, "The file could not be decoded as a JPEG, PNG, or WebP photo.") from error
    return data, extension


def _parse_upload(body):
    try:
        upload = json.loads(body.decode("utf-8"))
    except (ValueError, RecursionError) as error:
        raise _RequestError(400, "The request must contain valid UTF-8 JSON.") from error
    if not isinstance(upload, dict) or set(upload) != _UPLOAD_FIELDS:
        raise _RequestError(400, "Provide a photo, two object descriptions, and a reference height in centimeters.")
    reference = _description(upload["reference"], "reference")
    target = _description(upload["target"], "target")
    centimeters = upload["reference_height_cm"]
    if isinstance(centimeters, bool) or not isinstance(centimeters, (int, float)):
        raise _RequestError(400, "Reference height must be a finite positive number in centimeters.")
    try:
        meters = centimeters / 100.0
    except OverflowError:
        meters = math.inf
    if not math.isfinite(meters) or meters <= 0:
        raise _RequestError(400, "Reference height must be a finite positive number in centimeters.")
    photo, extension = _image_bytes(upload["image_base64"])
    return photo, extension, reference, target, meters


class _RequestHandler(BaseHTTPRequestHandler):
    timeout = 15

    def _send(self, status, mime, body):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status, payload):
        self._send(status, "application/json; charset=utf-8", json.dumps(payload, allow_nan=False).encode("utf-8"))

    def send_error(self, code, message=None, explain=None):
        self.close_connection = True
        self._json(code, {"error": message or self.responses.get(code, ("HTTP error",))[0]})

    def _check_origin(self):
        port = self.server.server_address[1]
        host = HOST if port == 80 else f"{HOST}:{port}"
        if self.headers.get_all("Host") != [host]:
            raise _RequestError(403, f"Open the app at http://{host}/.")
        if self.headers.get_all("Origin") not in (None, [f"http://{host}"]):
            raise _RequestError(403, "Measurements are available only from the local app.")

    def _read_body(self):
        if self.headers.get_all("Transfer-Encoding"):
            raise _RequestError(400, "Send a request with a fixed content length.")
        if self.headers.get_content_type() != "application/json":
            raise _RequestError(415, "Use application/json for the measurement request.")
        lengths = self.headers.get_all("Content-Length")
        if not lengths:
            raise _RequestError(411, "The request needs a content length.")
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
            raise _RequestError(400, "The request content length is invalid.")
        try:
            length = int(lengths[0])
        except ValueError:
            length = MAX_REQUEST_BYTES + 1
        if length > MAX_REQUEST_BYTES:
            raise _RequestError(413, "The photo exceeds the 16 MiB upload limit.")
        try:
            body = self.rfile.read(length)
        except TimeoutError as error:
            raise _RequestError(408, "The upload timed out.") from error
        if len(body) != length:
            raise _RequestError(400, "The upload ended before the full request arrived.")
        return body

    def do_GET(self):
        try:
            self._check_origin()
            asset = _ASSETS.get(self.path)
            if asset is None:
                raise _RequestError(404, "The page was not found.")
            name, mime = asset
            try:
                body = (self.server.asset_dir / name).read_bytes()
            except OSError as error:
                raise _RequestError(404, "The local page asset is unavailable.") from error
            self._send(200, mime, body)
        except _RequestError as error:
            self.send_error(error.status, str(error))

    def do_HEAD(self):
        self.do_GET()

    def do_POST(self):
        try:
            self._check_origin()
            if self.path != "/api/measure":
                raise _RequestError(404, "The endpoint was not found.")
            photo, extension, reference, target, meters = _parse_upload(self._read_body())
            with TemporaryDirectory(prefix="markerless-web-") as folder:
                root = Path(folder)
                image_path = root / f"photo{extension}"
                image_path.write_bytes(photo)
                output = root / "result"
                record = self.server.measure(image_path, reference, target, meters, output, self.server.backend)
                measurement, = record["measurements"]
                status = record["status"]
                if status not in ("ok", "rejected"):
                    raise ValueError("Unexpected measurement status")
                height_cm = None
                if status == "ok":
                    height = measurement["height_m"]
                    if isinstance(height, bool) or not isinstance(height, (int, float)):
                        raise ValueError("Measurement height is not a number")
                    height_cm = height * 100.0
                    if not math.isfinite(height_cm) or height_cm <= 0:
                        raise ValueError("Measurement height is outside the positive finite range")
                overlay = output / "overlay.png"
                overlay_url = None
                if overlay.is_file():
                    encoded = base64.b64encode(overlay.read_bytes()).decode("ascii")
                    overlay_url = f"data:image/png;base64,{encoded}"
                response = {
                    "status": status,
                    "height_cm": height_cm,
                    "reason": measurement["reason"],
                    "suggestion": record.get("suggestion"),
                    "overlay_data_url": overlay_url,
                    "record": record,
                    "heights_csv": (output / "heights.csv").read_bytes().decode("utf-8"),
                }
            self._json(200, response)
        except _RequestError as error:
            self.send_error(error.status, str(error))
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
            self.log_error("Measurement could not run: %s", error)
            self.send_error(500, "The local measurement could not finish. Check the server output.")


def create_server(backend, *, port=DEFAULT_PORT, measure=measure_markerless, asset_dir=ASSET_DIR):
    """Create a loopback server that serializes requests on one model backend."""
    server = HTTPServer((HOST, port), _RequestHandler)
    server.backend = backend
    server.measure = measure
    server.asset_dir = Path(asset_dir)
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(description="Serve local markerless photo measurement.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Local port (default: %(default)s)")
    parser.add_argument("--device", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--detector-model", help="Cached detector ID or local checkpoint directory")
    parser.add_argument("--detector-revision")
    parser.add_argument("--segmenter-model", help="Cached segmentation model ID or local checkpoint directory")
    parser.add_argument("--segmenter-revision")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    options = {name: getattr(args, name) for name in (
        "device", "detector_model", "detector_revision", "segmenter_model", "segmenter_revision",
    ) if getattr(args, name) is not None}
    try:
        with create_server(HuggingFaceBackend(**options), port=args.port) as server:
            print(f"Markerless measurement is available at http://{HOST}:{server.server_address[1]}/", flush=True)
            print("Press Ctrl+C to stop.", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
