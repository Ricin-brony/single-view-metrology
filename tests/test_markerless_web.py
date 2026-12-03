import base64
from contextlib import redirect_stderr
from http.client import HTTPResponse
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from tools.generate_synthetic import generate_scenes
from tools.markerless_web import create_server


def oriented_photo():
    image = Image.new("RGB", (15, 20), (235, 180, 45))
    exif = image.getexif()
    exif[274] = 6
    stream = BytesIO()
    image.save(stream, format="JPEG", exif=exif)
    return stream.getvalue()


def manual_scene_points(scene, size):
    width, height = size

    def normalized(x, y):
        return [float(x) / (width - 1), float(y) / (height - 1)]

    points = {}
    for row in (scene / "objects.txt").read_text(encoding="utf-8").splitlines():
        role, bx, by, tx, ty = row.split()
        points.update({f"{role}_base": normalized(bx, by), f"{role}_top": normalized(tx, ty)})
    opposite_sides = (scene / "lines.txt").read_text(encoding="utf-8").splitlines()[:2]
    a, b, c, d, _ = opposite_sides[0].split()
    e, f, g, h, _ = opposite_sides[1].split()
    points["board_corners"] = [normalized(a, b), normalized(c, d), normalized(g, h), normalized(e, f)]
    return points


class MemorySocket:
    """Run the stdlib HTTP parser and handler without OS network permission."""

    def __init__(self, data):
        self.reader = BytesIO(data)
        self.sent = bytearray()

    def makefile(self, mode, *args):
        return self.reader

    def settimeout(self, timeout):
        pass

    def sendall(self, data):
        self.sent.extend(data)


class MarkerlessWebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.scenes = generate_scenes(Path(directory.name))

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        assets = Path(directory.name)
        for name, content in (("index.html", "<p>Measure</p>"), ("styles.css", "p {color: black}"),
                              ("app.js", "'use strict';")):
            (assets / name).write_text(content, encoding="utf-8")
        self.backend = object()
        self.calls = []
        self.status = "ok"
        self.server = create_server(self.backend, port=0, measure=self.measure, asset_dir=assets)
        self.addCleanup(self.server.server_close)
        self.host = f"127.0.0.1:{self.server.server_address[1]}"
        self.origin = f"http://{self.host}"
        self.input_image = oriented_photo()
        stream = BytesIO()
        Image.new("RGB", (3, 4)).save(stream, format="PNG")
        self.overlay = stream.getvalue()
        self.csv = "object_id,height_m\ntarget,0.3125\n"
        self.payload = {
            "image_base64": base64.b64encode(self.input_image).decode("ascii"),
            "reference": " right box ", "target": "left box", "reference_height_cm": 20.58,
        }

    def measure(self, image_path, reference, target, reference_height_m, output, backend):
        self.calls.append((image_path, image_path.read_bytes(), reference, target, reference_height_m, backend))
        output.mkdir()
        (output / "heights.csv").write_text(self.csv, encoding="utf-8", newline="")
        accepted = self.status == "ok"
        if accepted:
            (output / "overlay.png").write_bytes(self.overlay)
        return {
            "status": self.status,
            "measurements": [{"height_m": 0.3125 if accepted else None,
                              "reason": None if accepted else "The base is occluded."}],
            "suggestion": None if accepted else "Show the support surface.",
        }

    def request(self, method, path, *, body=None, headers=None):
        request_headers = {"Host": self.host, **(headers or {})}
        if body is not None:
            request_headers.setdefault("Content-Length", str(len(body)))
        request_lines = [f"{method} {path} HTTP/1.1", *(f"{k}: {v}" for k, v in request_headers.items()), "", ""]
        request = MemorySocket("\r\n".join(request_lines).encode("ascii") + (body or b""))
        with redirect_stderr(StringIO()):
            self.server.RequestHandlerClass(request, ("127.0.0.1", 1024), self.server)
        with HTTPResponse(MemorySocket(request.sent)) as response:
            response.begin()
            return response.status, response.getheader("Content-Type"), response.read()

    def measure_request(self, fields=None, *, endpoint="/api/measure", **headers):
        status, _, body = self.request(
            "POST", endpoint, body=json.dumps(self.payload if fields is None else fields).encode(),
            headers={"Content-Type": "application/json", "Origin": self.origin, **headers},
        )
        return status, json.loads(body)

    def test_upload_preserves_original_bytes_and_reuses_backend(self):
        for _ in range(2):
            status, result = self.measure_request()
            self.assertEqual(status, 200)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["height_cm"], 31.25)
            self.assertEqual(result["heights_csv"], self.csv)
            self.assertIsNone(result["reason"])
            self.assertIsNone(result["suggestion"])
            overlay = base64.b64encode(self.overlay).decode("ascii")
            self.assertEqual(result["overlay_data_url"], f"data:image/png;base64,{overlay}")
            self.assertEqual(result["record"]["measurements"][0]["height_m"], 0.3125)

        self.assertEqual(len(self.calls), 2)
        for path, raw, reference, target, meters, model in self.calls:
            self.assertEqual(raw, self.input_image)
            self.assertEqual((reference, target), ("right box", "left box"))
            self.assertAlmostEqual(meters, 0.2058)
            self.assertIs(model, self.backend)
            self.assertFalse(path.parent.exists())

    def test_engine_rejection_is_an_http_result(self):
        self.status = "rejected"

        status, result = self.measure_request()

        self.assertEqual(status, 200)
        self.assertEqual(result["status"], "rejected")
        self.assertIsNone(result["height_cm"])
        self.assertIsNone(result["overlay_data_url"])
        self.assertEqual(result["reason"], "The base is occluded.")
        self.assertEqual(result["suggestion"], "Show the support surface.")

    def test_validates_json_fields_base64_and_decoded_image(self):
        for change in (
            {"image_base64": "data:image/jpeg;base64,AA=="}, {"image_base64": "AA=="},
            {"image_base64": base64.b64encode(self.input_image[:70]).decode()},
            {"reference": "   "}, {"target": "a" * 201}, {"reference_height_cm": "20.58"},
            {"reference_height_cm": True}, {"reference_height_cm": 0}, {"reference_height_cm": -1},
            {"reference_height_cm": float("inf")}, {"reference_height_cm": float("nan")},
            {"target_truth_cm": 31.26},
        ):
            with self.subTest(fields=list(change)):
                status, result = self.measure_request({**self.payload, **change})
                self.assertEqual(status, 400)
                self.assertEqual(list(result), ["error"])
        status, _, response = self.request("POST", "/api/measure", body=b"{", headers={
            "Content-Type": "application/json",
        })
        self.assertEqual(status, 400)
        self.assertIn("error", json.loads(response))
        self.assertEqual(self.calls, [])

    def test_request_and_decode_limits_apply_before_measurement(self):
        with patch("tools.markerless_web.MAX_REQUEST_BYTES", 10):
            status, _ = self.measure_request()
        self.assertEqual(status, 413)
        with patch("tools.markerless_web.MAX_IMAGE_PIXELS", 10):
            status, _ = self.measure_request()
        self.assertEqual(status, 413)
        self.assertEqual(self.calls, [])

    def test_rejects_foreign_origin_and_host(self):
        for headers in ({"Origin": "https://example.invalid"}, {"Host": "example.invalid"}):
            status, result = self.measure_request(**headers)
            self.assertEqual(status, 403)
            self.assertIn("error", result)
        self.assertEqual(self.calls, [])

    def test_serves_only_named_assets_and_requires_json_for_the_api(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        for path, mime in (("/", "text/html"), ("/styles.css", "text/css"), ("/app.js", "text/javascript")):
            status, content_type, body = self.request("GET", path)
            self.assertEqual(status, 200)
            self.assertTrue(content_type.startswith(mime))
            self.assertTrue(body)
        status, _, _ = self.request("GET", "/../src/markerless_measure.py")
        self.assertEqual(status, 404)
        status, _ = self.measure_request(**{"Content-Type": "text/plain"})
        self.assertEqual(status, 415)

    def test_aruco_uses_the_fixed_rig_and_reports_missing_markers(self):
        for scene, expected in (("pitched_staggered", "ok"), ("missing_marker", "rejected")):
            with self.subTest(scene=scene):
                photo = (self.scenes[scene] / "image.jpg").read_bytes()
                status, result = self.measure_request({
                    "image_base64": base64.b64encode(photo).decode("ascii"),
                    "reference_height_cm": 20,
                }, endpoint="/api/measure/aruco")
                self.assertEqual(status, 200)
                self.assertEqual(result["status"], expected)
                self.assertEqual(result["record"]["rig"]["dictionary"], "DICT_4X4_50")
                self.assertTrue(result["overlay_data_url"].startswith("data:image/png;base64,"))
                if expected == "ok":
                    self.assertAlmostEqual(result["height_cm"], 29.74, delta=0.05)
                    self.assertIn("target,", result["heights_csv"])
                else:
                    self.assertIsNone(result["height_cm"])
                    self.assertIn("[7]", result["reason"])
        self.assertEqual(self.calls, [])

    def test_manual_coordinates_follow_exif_display_orientation(self):
        scene = self.scenes["pitched_staggered"]
        stream = BytesIO()
        with Image.open(scene / "image.jpg") as picture:
            width, height = picture.size
            raw = picture.transpose(Image.Transpose.ROTATE_90)
            exif = raw.getexif()
            exif[274] = 6  # The displayed photo rotates this stored image clockwise.
            raw.save(stream, format="JPEG", exif=exif)

        status, result = self.measure_request({
            "image_base64": base64.b64encode(stream.getvalue()).decode("ascii"),
            "reference_height_cm": 20,
            "points": manual_scene_points(scene, (width, height)),
        }, endpoint="/api/measure/manual")
        self.assertEqual(status, 200)
        self.assertEqual(result["status"], "ok")
        self.assertAlmostEqual(result["height_cm"], 30, places=5)
        self.assertEqual((result["record"]["source"]["width"], result["record"]["source"]["height"]), (width, height))
        image = base64.b64decode(result["overlay_data_url"].partition(",")[2])
        with Image.open(BytesIO(image)) as overlay:
            self.assertEqual(overlay.size, (width, height))
        self.assertEqual(self.calls, [])

    def test_geometric_modes_measure_book_and_round_objects(self):
        from tools.generate_synthetic import generate_mixed_object_scene

        with tempfile.TemporaryDirectory() as temporary:
            for mode, tolerance_cm in (("aruco", 0.4), ("manual", 0.0001)):
                with self.subTest(mode=mode):
                    scene = generate_mixed_object_scene(Path(temporary), tagged=mode == "aruco")
                    image_path = scene / "image.jpg"
                    payload = {
                        "image_base64": base64.b64encode(image_path.read_bytes()).decode("ascii"),
                        "reference_height_cm": 20,
                    }
                    if mode == "manual":
                        with Image.open(image_path) as picture:
                            payload["points"] = manual_scene_points(scene, picture.size)
                    status, result = self.measure_request(payload, endpoint=f"/api/measure/{mode}")
                    self.assertEqual(status, 200)
                    self.assertEqual(result["status"], "ok", result["reason"])
                    self.assertAlmostEqual(result["height_cm"], 30, delta=tolerance_cm)
                    self.assertTrue(result["overlay_data_url"].startswith("data:image/png;base64,"))
                    self.assertIn("target,", result["heights_csv"])
        self.assertEqual(self.calls, [])

    def test_manual_rejects_invalid_points_before_measurement(self):
        points = {"board_corners": [[.1, .15], [.9, .15], [.9, .85], [.1, .85]],
                  "reference_base": [.2, .85], "reference_top": [.2, .35],
                  "target_base": [.8, .8], "target_top": [.8, .25]}
        for bad in ({"reference_top": [True, .25]}, {"reference_top": [1.05, .25]},
                    {"reference_top": points["reference_base"]},
                    {"board_corners": [[.1, .15], [.9, .85], [.9, .15], [.1, .85]]}):
            with self.subTest(points=bad):
                status, result = self.measure_request({
                    "image_base64": self.payload["image_base64"], "reference_height_cm": 20,
                    "points": {**points, **bad},
                }, endpoint="/api/measure/manual")
                self.assertEqual(status, 400)
                self.assertIn("error", result)
        self.assertEqual(self.calls, [])

    def test_gallery_serves_only_declared_sample_images(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        gallery = Path(directory.name)
        (gallery / "figure.png").write_bytes(self.overlay)
        (gallery / "unlisted.png").write_bytes(self.overlay)
        manifest = gallery / "manifest.json"
        sample = {"id": "example-aruco", "filename": "figure.png", "title": "Sample",
                  "mode": "aruco", "reference_height_cm": 20.0, "truth_height_cm": 30.0}
        manifest.write_text(json.dumps({"samples": [sample]}), encoding="utf-8")
        self.server = create_server(self.backend, port=0, samples_dir=gallery)
        self.addCleanup(self.server.server_close)
        self.host = f"127.0.0.1:{self.server.server_address[1]}"

        status, _, body = self.request("GET", "/api/samples")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"samples": [{k: v for k, v in sample.items() if k != "filename"}]})
        self.assertEqual(self.request("GET", "/samples/example-aruco"), (200, "image/png", self.overlay))
        self.assertEqual(self.request("GET", "/samples/unlisted")[0], 404)
        self.assertEqual(self.request("GET", "/samples/../unlisted.png")[0], 404)
        manifest.write_text(json.dumps({"samples": [{**sample, "filename": "../figure.png"}]}), encoding="utf-8")
        self.assertEqual(self.request("GET", "/samples/example-aruco")[0], 404)

    def test_markerless_sample_exposes_the_two_verified_descriptions(self):
        with tempfile.TemporaryDirectory() as directory:
            gallery = Path(directory)
            (gallery / "boxes.png").write_bytes(self.overlay)
            sample = {"id": "plain-boxes", "filename": "boxes.png", "title": "Plain boxes", "mode": "markerless",
                      "reference_height_cm": 20.58, "reference": "right cardboard box", "target": "left cardboard box"}
            (gallery / "manifest.json").write_text(json.dumps({"samples": [sample]}), encoding="utf-8")
            self.server = create_server(self.backend, port=0, samples_dir=gallery)
            self.addCleanup(self.server.server_close)
            self.host = f"127.0.0.1:{self.server.server_address[1]}"

            status, _, body = self.request("GET", "/api/samples")
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body), {"samples": [{k: v for k, v in sample.items() if k != "filename"}]})


if __name__ == "__main__":
    unittest.main()
