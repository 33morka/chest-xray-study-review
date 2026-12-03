"""Print a local chest study review to a searchable PDF using the installed browser."""

import base64
import html
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from threading import Lock


PRINT_LOCK = Lock()
DECISION_NAMES = {
    "pending": "بانتظار المراجعة",
    "defer": "تحتاج إلى رأي إضافي",
    "keep": "الإبقاء على الأصل",
    "edit": "تعديل المراجع",
}


def browser_executable():
    installed = [
        Path(os.environ.get(variable, "")) / relative
        for variable in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA")
        for relative in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe")
        if os.environ.get(variable)
    ]
    for path in installed:
        if path.is_file():
            return str(path)
    for name in ("chromium", "google-chrome", "chromium-browser", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    raise RuntimeError("تصدير PDF يحتاج إلى Microsoft Edge أو Google Chrome على الجهاز.")


def prose(text):
    return f'<div class="prose" dir="auto">{html.escape(text)}</div>'


def decision_html(item):
    pieces = [
        '<article class="item">',
        f'<h3>{html.escape(item["label"])} <span>{DECISION_NAMES[item["state"]]}</span></h3>',
    ]
    if item["original"]:
        pieces.append('<section class="quote">' + prose(item["original"]) + '</section>')
    for reason in item["issues"]:
        pieces.append('<p class="reason" dir="auto">' + html.escape(reason) + '</p>')
    if item["replacement"]:
        pieces.append('<div class="mini">صياغة المراجع</div>' + prose(item["replacement"]))
    return "".join(pieces) + "</article>"


def review_html(image, document):
    mime = "image/png" if image.startswith(b"\x89PNG") else "image/jpeg"
    uri = f"data:{mime};base64," + base64.b64encode(image).decode("ascii")
    awaiting = [item for item in document["items"] if item["state"] in ("pending", "defer")]
    decided = [item for item in document["items"] if item["state"] in ("keep", "edit")]
    if document["has_report"]:
        result_title = "نص التقرير بعد المراجعة"
        description = "مراجعة صورة الصدر الأمامية والتقرير المرفق."
    else:
        result_title = "مسودة المراجع"
        description = "مراجعة صورة الصدر الأمامية دون تقرير مرفق."
    body = [
        '<header><h1>مراجعة أشعة الصدر</h1><p>' + description + '</p></header>',
        '<section class="overview"><div class="figure"><img alt="صورة الصدر الأمامية" src="' + uri + '"></div>',
        '<div class="overview-text"><p class="section-label">حالة المراجعة</p>',
        '<p>بنود مفتوحة للمتابعة <b>' + str(len(awaiting)) + '</b></p>',
        '<p>قرارات مسجّلة <b>' + str(len(decided)) + '</b></p>',
        '<p class="research">نسخة بحثية. يراجع المختص الصورة والتنبيهات قبل استخدامها طبيًا.</p></div></section>',
    ]
    if document["reviewed_report"]:
        body += ["<h2>" + result_title + "</h2>", prose(document["reviewed_report"])]
    if document["notes"]:
        body += ["<h2>ملاحظات المراجع</h2>", prose(document["notes"])]
    for title, items in (("ملاحظات مفتوحة للمتابعة", awaiting), ("قرارات المراجع", decided)):
        if items:
            body.append("<h2>" + title + "</h2>")
            body.extend(decision_html(item) for item in items)
    if document["has_report"]:
        body += ["<h2>التقرير الأصلي</h2>", prose(document["original_report"])]
    return '''<!doctype html><html dir="rtl" lang="ar"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>مراجعة أشعة الصدر</title><style>
@page {size:A4; margin:15mm 17mm 18mm; @bottom-center {content:counter(page);font:9pt Arial;color:#486663}}
* {box-sizing:border-box} body {margin:0;font:11pt/1.55 Tahoma,Arial,sans-serif;color:#193932;overflow-wrap:anywhere}
h1,h2,h3,p {margin:0} header {border-bottom:1.5pt solid #317363;padding-bottom:3mm;margin-bottom:4mm}
h1 {font: bold 21pt/1.5 Tahoma,Arial,sans-serif} header p,.research,.reason {color:#415953}
.overview {display:flex;align-items:center;gap:8mm;break-inside:avoid;margin:0 0 5mm}
.figure {width:76mm;height:68mm;background:#121615;display:flex;align-items:center;justify-content:center}
.figure img {max-width:100%;max-height:100%;object-fit:contain}
.overview-text {flex:1}.overview-text p {margin-bottom:2mm}.overview-text b {padding-inline-start:2mm}
.section-label,.mini {font-weight:bold;color:#16634f}.research {font-size:9.5pt}
h2 {font-size:14pt;color:#195f50;margin:5mm 0 2mm;padding-bottom:1mm;border-bottom:.65pt solid #cbd9d4}
h3 {font-size:11.5pt;margin:1.5mm 0} h3 span {font-weight:normal;color:#435f55;margin-inline-start:3mm;font-size:10pt}
h2,h3,.mini {break-after:avoid} .prose {white-space:pre-wrap;unicode-bidi:plaintext;word-wrap:break-word;orphans:3;widows:3}
.item {border-bottom:.4pt solid #dae3df;padding-bottom:2mm}.quote {border-inline-start:2pt solid #adcabd;padding-inline-start:3mm;margin:2mm 0}
.reason {margin:1mm 0}.mini {font-size:9pt}.item:last-child {border-bottom:0}
</style></head><body>''' + "".join(body) + "</body></html>"


def export_pdf(image, document):
    browser = browser_executable()
    with PRINT_LOCK, tempfile.TemporaryDirectory(prefix="chest-review-") as temp:
        directory = Path(temp)
        source = directory / "review.html"
        target = directory / "review.pdf"
        source.write_text(review_html(image, document), encoding="utf-8")
        command = [
            browser, "--headless", "--disable-gpu", "--disable-extensions",
            "--disable-background-networking", "--no-first-run", "--no-default-browser-check",
            "--disable-sync", "--disable-crash-reporter", "--no-pdf-header-footer",
            "--hide-scrollbars",
            f"--user-data-dir={directory / 'browser-profile'}", f"--print-to-pdf={target}", source.as_uri(),
        ]
        try:
            run = subprocess.run(command, cwd=directory, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, timeout=55, check=False,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError("تعذّر تشغيل محرّك PDF المحلي. أعد المحاولة بعد قليل.") from exc
        if run.returncode != 0 or not target.is_file():
            raise RuntimeError("تعذّر إنشاء PDF في المتصفح المحلي.")
        pdf = target.read_bytes()
        if not pdf.startswith(b"%PDF-") or b"%%EOF" not in pdf[-40:]:
            raise RuntimeError("لم يكتمل إنشاء ملف PDF.")
        return pdf
