"""Serve the chest study reviewer on this computer. Start with python -m integration.app."""

import argparse
import base64
import binascii
import json
import logging
from io import BytesIO
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit


UI = Path(__file__).resolve().parent / "ui"
EXAMPLE = UI.parents[1] / "outputs" / "integration" / "example"
PAIRED_EXAMPLE = EXAMPLE.parent / "two_view" / "example"
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/paired": ("paired.html", "text/html; charset=utf-8"),
    "/paired.js": ("paired.js", "text/javascript; charset=utf-8"),
    "/paired.css": ("paired.css", "text/css; charset=utf-8"),
}
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_REPORT_CHARS = 30000
MAX_SUMMARY_CHARS = 7999
MAX_BODY_BYTES = 4 * ((MAX_IMAGE_BYTES + 2) // 3) + 6 * MAX_REPORT_CHARS + 1024
MAX_EXPORT_BYTES = MAX_BODY_BYTES + 2 * 1024 * 1024
MAX_PAIR_BYTES = MAX_BODY_BYTES + 4 * ((MAX_IMAGE_BYTES + 2) // 3)
WORK_LOCK = Lock()


class ReviewServer(ThreadingHTTPServer):
    daemon_threads = True
    model = None

    def review(self, image, report):
        from integration.review import review_study
        from integration.vision import load_model

        with WORK_LOCK:
            if self.model is None:
                self.model = load_model()
            return review_study(image, report, model=self.model)

    def summarize(self, report):
        from integration.review import summarize_report

        with WORK_LOCK:
            return summarize_report(report)


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, content_type, data, attachment=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if attachment is not None:
            self.send_header("Content-Disposition", f'attachment; filename="{attachment}"')
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' blob:; object-src 'none'; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def json_response(self, status, data):
        self.respond(status, "application/json; charset=utf-8",
                     json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8"))

    def local_request(self):
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if port == 80:
            hosts.update({"127.0.0.1", "localhost"})
        host = self.headers.get("Host", "").lower()
        origin = self.headers.get("Origin")
        if host in hosts and (origin is None or origin == f"http://{host}"):
            return True
        self.json_response(403, {"error": "افتح التطبيق من عنوانه المحلي."})
        return False

    def do_GET(self):
        if not self.local_request():
            return
        path = urlsplit(self.path).path
        if path == "/api/capabilities":
            self.json_response(200, {"case_review": True, "pdf_export": True, "paired_review": True})
            return
        if path == "/api/paired-example":
            try:
                views = {view: base64.b64encode((PAIRED_EXAMPLE / (view + ".png")).read_bytes()).decode("ascii")
                         for view in ("frontal", "lateral")}
                report = (PAIRED_EXAMPLE / "report.txt").read_text(encoding="utf-8")
            except FileNotFoundError:
                self.json_response(404, {"error": "The sample study is unavailable."})
                return
            self.json_response(200, {**views, "report": report})
            return
        if path in {"/api/example", "/api/example/available"}:
            image = EXAMPLE / "frontal.png"
            report = EXAMPLE / "report.txt"
            available = image.is_file() and report.is_file()
            if path.endswith("/available"):
                self.json_response(200, {"available": available})
            elif available:
                self.json_response(200, {"image_base64": base64.b64encode(image.read_bytes()).decode("ascii"),
                                         "report": report.read_text(encoding="utf-8-sig")})
            else:
                self.json_response(404, {"error": "الحالة التجريبية غير متوفرة."})
            return
        asset = ASSETS.get(path)
        if asset is None:
            self.json_response(404, {"error": "الصفحة غير موجودة."})
            return
        name, content_type = asset
        self.respond(200, content_type, (UI / name).read_bytes())

    def do_POST(self):
        if not self.local_request():
            return
        route = urlsplit(self.path).path
        if route not in {"/api/review", "/api/summary", "/api/export-pdf", "/api/paired-review"}:
            self.json_response(404, {"error": "الطلب غير موجود."})
            return
        if self.headers.get_content_type() != "application/json":
            self.json_response(415, {"error": "صيغة الطلب غير مدعومة."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        limit = {"/api/review": MAX_BODY_BYTES, "/api/export-pdf": MAX_EXPORT_BYTES,
                 "/api/summary": 6 * MAX_SUMMARY_CHARS + 64, "/api/paired-review": MAX_PAIR_BYTES}[route]
        if not 0 < length <= limit:
            self.json_response(413, {"error": "الطلب فارغ أو أكبر من الحجم المسموح."})
            return
        try:
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("بيانات الطلب غير صالحة.")
            report = data.get("report", "")
            if not isinstance(report, str) or len(report) > MAX_REPORT_CHARS:
                if route == "/api/paired-review":
                    raise ValueError("Enter an English report up to 30,000 characters.")
                raise ValueError("أدخل تقريرًا نصيًا بحد أقصى ٣٠٬٠٠٠ حرف.")
            if route == "/api/paired-review":
                from integration.paired_review import review_pair
                try:
                    frontal = decode_image(data.get("frontal"))
                    lateral = decode_image(data.get("lateral"))
                except ValueError:
                    raise ValueError("Upload a valid PNG or JPEG for each view, up to 8 MB per file.") from None
                with WORK_LOCK:
                    result = review_pair(frontal, lateral, report)
            elif route == "/api/summary":
                if len(report) > MAX_SUMMARY_CHARS:
                    raise ValueError("للتلخيص، اختَر وصفًا أقل من ٨٬٠٠٠ حرف. مراجعة التقرير الكامل متاحة.")
                if not report.strip():
                    raise ValueError("أدخل نص التقرير لتلخيصه.")
                result = self.server.summarize(report)
            else:
                image = decode_image(data.get("image_base64"))
                result = self.server.review(image, report)
                if route == "/api/export-pdf":
                    from integration.pdf_export import export_pdf
                    from integration.review_document import build_review_document
                    document = build_review_document(report, result["case_review"],
                                                     decisions=data.get("decisions", []),
                                                     notes=data.get("notes", ""), draft=data.get("draft", ""))
                    try:
                        pdf = export_pdf(image, document)
                    except RuntimeError as exc:
                        self.json_response(503, {"error": str(exc)})
                        return
                    self.respond(200, "application/pdf", pdf, attachment="chest-study-review.pdf")
                    return
            self.json_response(200, result)
        except (UnicodeError, json.JSONDecodeError):
            self.json_response(400, {"error": "تعذّرت قراءة بيانات الطلب."})
        except ValueError as exc:
            self.json_response(400, {"error": str(exc)})
        except FileNotFoundError:
            message = ("The two-view model files are unavailable." if route == "/api/paired-review"
                       else "ملفات النموذج المطلوبة غير متوفرة. راجع إعداد المشروع.")
            self.json_response(503, {"error": message})
        except Exception:
            logging.exception("Local inference failed")
            self.json_response(500, {"error": "تعذّر تشغيل النموذج. راجع الرسالة في نافذة تشغيل التطبيق."})


def decode_image(value):
    from PIL import Image

    if not isinstance(value, str) or len(value) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
        raise ValueError("اختر صورة PNG أو JPEG بحجم أقصاه ٨ ميجابايت.")
    try:
        image = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error):
        raise ValueError("تعذّرت قراءة ملف الصورة.") from None
    if len(image) > MAX_IMAGE_BYTES:
        raise ValueError("حجم الصورة أكبر من ٨ ميجابايت.")
    if not image.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")):
        raise ValueError("ارفع صورة بصيغة PNG أو JPEG.")
    try:
        with Image.open(BytesIO(image)) as picture:
            if picture.format not in {"PNG", "JPEG"} or picture.width * picture.height > 25_000_000:
                raise ValueError("ارفع صورة PNG أو JPEG بأبعاد لا تتجاوز ٢٥ ميجابكسل.")
            picture.verify()
    except (OSError, SyntaxError, Image.DecompressionBombError):
        raise ValueError("ملف الصورة تالف أو أبعاده أكبر من المسموح.") from None
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    with ReviewServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Chest study reviewer: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
