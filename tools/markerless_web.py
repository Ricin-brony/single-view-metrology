"""Serve the local photo measurement UI on the IPv4 loopback interface."""

import argparse
import base64
from binascii import Error as Base64Error
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

from src.markerless_hf import HuggingFaceBackend
from src.markerless_measure import measure_markerless
from src.metrology import measure_scene


HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_UPLOAD_BYTES = 16 * 1024 * 1024
MAX_REQUEST_BYTES = 4 * ((MAX_UPLOAD_BYTES + 2) // 3) + 8192
MAX_IMAGE_PIXELS = 20_000_000
MAX_DESCRIPTION_CHARS = 200
ASSET_DIR = Path(__file__).resolve().with_name("markerless_web_assets")
SAMPLES_DIR = Path("results/classroom-demo/app-samples")
LOCAL_MODELS_DIR = Path("results/markerless-runtime/models")
_ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
_UPLOAD_FIELDS = {"image_base64", "reference", "target", "reference_height_cm"}
_SCENE_FIELDS = {"image_base64", "reference_height_cm"}
_AXIS_KEYS = ("reference_base", "reference_top", "target_base", "target_top")
_MEASUREMENT_ROUTES = {
    "/api/measure": "markerless",
    "/api/measure/aruco": "auto",
    "/api/measure/manual": "manual",
}
_EXTENSIONS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
_IMAGE_MIME = {".jpg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
_SAMPLE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}")
_ARUCO_RIG = {
    "dictionary": "DICT_4X4_50",
    "plane_tag_ids": [0, 1, 2, 3],
    "objects": [
        {"object_id": "reference", "base": {"id": 4, "corner": 0}, "top": {"id": 5, "corner": 0}},
        {"object_id": "target", "base": {"id": 6, "corner": 0}, "top": {"id": 7, "corner": 0}},
    ],
}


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


def _checked_image_extension(data):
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
    return extension


def _image_bytes(encoded):
    if not isinstance(encoded, str) or not encoded:
        raise _RequestError(400, "Select a photo to upload.")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (Base64Error, ValueError) as error:
        raise _RequestError(400, "The photo upload is invalid base64.") from error
    return data, _checked_image_extension(data)


def _parse_json(body):
    try:
        return json.loads(body.decode("utf-8"))
    except (ValueError, RecursionError) as error:
        raise _RequestError(400, "The request must contain valid UTF-8 JSON.") from error


def _reference_meters(centimeters):
    if isinstance(centimeters, bool) or not isinstance(centimeters, (int, float)):
        raise _RequestError(400, "Reference height must be a finite positive number in centimeters.")
    try:
        meters = centimeters / 100.0
    except OverflowError:
        meters = math.inf
    if not math.isfinite(meters) or meters <= 0:
        raise _RequestError(400, "Reference height must be a finite positive number in centimeters.")
    return meters


def _parse_upload(body):
    upload = _parse_json(body)
    if not isinstance(upload, dict) or set(upload) != _UPLOAD_FIELDS:
        raise _RequestError(400, "Provide a photo, two object descriptions, and a reference height in centimeters.")
    reference = _description(upload["reference"], "reference")
    target = _description(upload["target"], "target")
    meters = _reference_meters(upload["reference_height_cm"])
    photo, extension = _image_bytes(upload["image_base64"])
    return photo, extension, reference, target, meters


def _point_in_pixels(point, size):
    if (not isinstance(point, list) or len(point) != 2 or
            not all(type(value) in (int, float) and 0 <= value <= 1 for value in point)):
        raise _RequestError(400, "Each point must have finite x and y coordinates between 0 and 1.")
    return tuple(value * (length - 1) for value, length in zip(point, size, strict=True))


def _turn(a, b, c):
    return (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])


def _write_manual_points(scene, points, size):
    if not isinstance(points, dict) or set(points) != {"board_corners", *_AXIS_KEYS}:
        raise _RequestError(400, "Select four board corners and the base and top of both objects.")
    corners = points["board_corners"]
    if not isinstance(corners, list) or len(corners) != 4:
        raise _RequestError(400, "Select exactly four board corners.")
    corners = [_point_in_pixels(point, size) for point in corners]
    if any(_turn(corners[index - 2], corners[index - 1], corner) <= 1e-6
           for index, corner in enumerate(corners)) or any(
            math.dist(corners[index - 1], corner) < 1 for index, corner in enumerate(corners)):
        raise _RequestError(400, "Select distinct board corners in consecutive clockwise order.")
    reference_base, reference_top, target_base, target_top = [
        _point_in_pixels(points[key], size) for key in _AXIS_KEYS
    ]
    reference = reference_base, reference_top
    target = target_base, target_top
    if min(math.dist(*reference), math.dist(*target)) < 1:
        raise _RequestError(400, "The base and top of each object must be separate points.")
    if max(abs(_turn(*reference, point)) for point in target) < 1e-6:
        raise _RequestError(400, "Use two distinct projected measurement axes.")

    def segment(endpoints):
        return " ".join(f"{coordinate:.17g}" for point in endpoints for coordinate in point)

    a, b, c, d = corners
    groups = [(a, b, "h1"), (d, c, "h1"), (a, d, "h2"), (b, c, "h2"),
              (*reference, "v"), (*target, "v")]
    (scene / "lines.txt").write_text("".join(f"{segment((p, q))} {label}\n" for p, q, label in groups), encoding="utf-8")
    (scene / "objects.txt").write_text(f"reference {segment(reference)}\ntarget {segment(target)}\n", encoding="utf-8")


def _measure_geometry(body, mode, scene, output):
    upload = _parse_json(body)
    fields = _SCENE_FIELDS | {"points"} if mode == "manual" else _SCENE_FIELDS
    if not isinstance(upload, dict) or set(upload) != fields:
        message = "Provide a photo and a reference height in centimeters."
        if mode == "manual":
            message = "Provide a photo, reference height in centimeters, and the manual points."
        raise _RequestError(400, message)
    meters = _reference_meters(upload["reference_height_cm"])
    photo, _ = _image_bytes(upload["image_base64"])
    scene.mkdir()
    image_path = scene / "image.jpg"
    (scene / "reference.txt").write_text(f"reference {meters:.17g}\n", encoding="utf-8")
    if mode == "manual":
        with Image.open(BytesIO(photo)) as image:
            displayed = ImageOps.exif_transpose(image)
            _write_manual_points(scene, upload["points"], displayed.size)
            # The engine expects the name image.jpg, but decodes bytes by signature.
            displayed.convert("RGB").save(image_path, format="PNG")
    else:
        image_path.write_bytes(photo)
        (scene / "rig.json").write_text(json.dumps(_ARUCO_RIG), encoding="utf-8")
    return measure_scene(scene, output, mode=mode)


def _measurement_response(record, output):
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
    return {
        "status": status, "height_cm": height_cm, "reason": measurement["reason"],
        "suggestion": record.get("suggestion"), "overlay_data_url": overlay_url, "record": record,
        "heights_csv": (output / "heights.csv").read_bytes().decode("utf-8"),
    }


def _gallery(directory):
    try:
        directory = directory.resolve()
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8-sig"))
        rows = manifest["samples"]
        if not isinstance(rows, list):
            raise ValueError("Invalid samples list")
    except (KeyError, OSError, ValueError, TypeError, RuntimeError) as error:
        raise _RequestError(404, "No sample gallery is available.") from error
    samples = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        identifier, filename, title = (row.get(key) for key in ("id", "filename", "title"))
        if (not isinstance(identifier, str) or not _SAMPLE_ID.fullmatch(identifier)
                or identifier in samples or not isinstance(filename, str) or Path(filename).name != filename
                or not filename.isprintable() or any(separator in filename for separator in ("/", "\\", ":"))
                or not isinstance(title, str) or not title.strip() or row.get("mode") not in ("aruco", "manual", "markerless")):
            continue
        try:
            _reference_meters(row.get("reference_height_cm"))
            if "truth_height_cm" in row:
                _reference_meters(row["truth_height_cm"])
            descriptions = {}
            if row["mode"] == "markerless":
                descriptions = {role: _description(row.get(role), role) for role in ("reference", "target")}
            file = (directory / filename).resolve()
            if file.parent != directory or file.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"} or not file.is_file():
                continue
        except (OSError, RuntimeError, ValueError, _RequestError):
            continue
        metadata = {key: row[key] for key in ("id", "title", "mode", "reference_height_cm", "truth_height_cm") if key in row}
        metadata.update(descriptions)
        if isinstance(row.get("description"), str):
            metadata["description"] = row["description"]
        samples[identifier] = (metadata, file)
    return samples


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
            if self.path == "/api/samples":
                samples = _gallery(self.server.samples_dir)
                self._json(200, {"samples": [metadata for metadata, _ in samples.values()]})
                return
            if self.path.startswith("/samples/"):
                identifier = self.path.removeprefix("/samples/")
                sample = _gallery(self.server.samples_dir).get(identifier) if _SAMPLE_ID.fullmatch(identifier) else None
                if sample is None:
                    raise _RequestError(404, "The sample photo was not found.")
                _, path = sample
                try:
                    with path.open("rb") as photo:
                        data = photo.read(MAX_UPLOAD_BYTES + 1)
                    mime = _IMAGE_MIME[_checked_image_extension(data)]
                except (OSError, _RequestError) as error:
                    raise _RequestError(404, "The sample photo is unavailable.") from error
                self._send(200, mime, data)
                return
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
            mode = _MEASUREMENT_ROUTES.get(self.path)
            if mode is None:
                raise _RequestError(404, "The endpoint was not found.")
            body = self._read_body()
            with TemporaryDirectory(prefix="markerless-web-") as folder:
                root = Path(folder)
                output = root / "result"
                if mode == "markerless":
                    photo, extension, reference, target, meters = _parse_upload(body)
                    image_path = root / f"photo{extension}"
                    image_path.write_bytes(photo)
                    record = self.server.measure(image_path, reference, target, meters, output, self.server.backend)
                else:
                    record = _measure_geometry(body, mode, root / "scene", output)
                response = _measurement_response(record, output)
            self._json(200, response)
        except _RequestError as error:
            self.send_error(error.status, str(error))
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
            self.log_error("Measurement could not run: %s", error)
            self.send_error(500, "The local measurement could not finish. Check the server output.")


def create_server(backend=None, *, port=DEFAULT_PORT, measure=measure_markerless, asset_dir=ASSET_DIR,
                  samples_dir=SAMPLES_DIR):
    """Create a loopback server that serializes requests on one model backend."""
    server = HTTPServer((HOST, port), _RequestHandler)
    server.backend = backend
    server.measure = measure
    server.asset_dir = Path(asset_dir)
    server.samples_dir = Path(samples_dir)
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(description="Serve local photo measurement.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Local port (default: %(default)s)")
    parser.add_argument("--device", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--detector-model", help="Cached detector ID or local checkpoint directory")
    parser.add_argument("--detector-revision")
    parser.add_argument("--segmenter-model", help="Cached segmentation model ID or local checkpoint directory")
    parser.add_argument("--segmenter-revision")
    parser.add_argument("--samples-dir", type=Path, default=SAMPLES_DIR, help="Local sample photo gallery directory")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    options = {name: getattr(args, name) for name in (
        "device", "detector_model", "detector_revision", "segmenter_model", "segmenter_revision",
    ) if getattr(args, name) is not None}
    for role, folder in (("detector", "dino"), ("segmenter", "sam")):
        checkpoint = LOCAL_MODELS_DIR / folder
        if f"{role}_model" not in options and f"{role}_revision" not in options and all(
            (checkpoint / name).is_file() for name in ("config.json", "preprocessor_config.json", "model.safetensors")
        ):
            options[f"{role}_model"] = checkpoint
    try:
        with create_server(HuggingFaceBackend(**options), port=args.port, samples_dir=args.samples_dir) as server:
            print(f"Photo measurement is available at http://{HOST}:{server.server_address[1]}/", flush=True)
            print("Press Ctrl+C to stop.", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
