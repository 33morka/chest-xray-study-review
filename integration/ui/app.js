"use strict";

const el = (id) => document.getElementById(id);
const formatNumber = new Intl.NumberFormat("ar-EG");
const formatScore = new Intl.NumberFormat("ar-EG", { minimumFractionDigits: 2, maximumFractionDigits: 3 });
const imageLimit = 8 * 1024 * 1024;
const reportLimit = 30000;
const attention = new Set(["possible_disagreement", "possible_omission", "needs_review"]);
const comparisonText = {
  possible_disagreement: "اختلاف محتمل",
  possible_omission: "إشارة من الصورة غير مذكورة بالتقرير",
  both_flagged: "إشارة من الصورة وذكر في التقرير",
  needs_review: "تحتاج إلى مراجعة",
  report_only: "ذكر بالتقرير دون تنبيه من الصورة",
  report_uncertain: "صياغة غير حاسمة في التقرير",
  no_alert: "دون تنبيه للمقارنة",
  image_flag: "إشارة من الصورة",
  image_no_flag: "دون تنبيه من الصورة",
};
const statusText = {
  affirmed: "مذكورة بصيغة الإثبات",
  positive: "مذكورة بصيغة الإثبات",
  negated: "منفيّة",
  negative: "منفيّة",
  uncertain: "غير مؤكدة",
  conflicting: "صياغات متعارضة",
  conflict: "صياغات متعارضة",
  not_mentioned: "لم تُستخرج إشارة صريحة",
  no_report: "لم يُضَف تقرير",
};

let imageFile = null;
let imageUrl = "";
let reviewRequest = 0;
let summaryRequest = 0;
let reviewData = null;
let reviewing = false;
let summarizing = false;
let chosenFilter = "";
let originalReport = "";
let caseImageBase64 = "";
let decisions = new Map();
let editBuffers = new Map();
let selectedSentence = null;
let selectedZoom = 0;
let exporting = false;

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function message(id, text) {
  const element = el(id);
  element.textContent = text;
  element.hidden = !text;
}

function syncButtons() {
  el("submit-review").disabled = reviewing;
  el("summarize").disabled = summarizing || !el("report").value.trim();
  el("summarize").textContent = summarizing ? "جارٍ التلخيص…" : "تلخيص التقرير";
  el("work-state").textContent = reviewing ? "جارٍ تحليل الدراسة على هذا الجهاز…" : "";
}

function clearReview() {
  reviewRequest += 1;
  reviewing = false;
  reviewData = null;
  el("results").hidden = true;
  el("return-review").hidden = true;
  el("intake").hidden = false;
  originalReport = "";
  caseImageBase64 = "";
  decisions = new Map();
  editBuffers = new Map();
  selectedSentence = null;
  chosenFilter = "";
  exporting = false;
  el("reviewer-notes").value = "";
  el("draft").value = "";
  el("export-pdf").disabled = false;
  message("export-status", "");
  message("form-error", "");
  syncButtons();
}

function reportChanged() {
  summaryRequest += 1;
  summarizing = false;
  el("summary-box").hidden = true;
  message("text-error", "");
  clearReview();
}

function setImage(file) {
  clearReview();
  message("image-error", "");
  if (imageUrl) URL.revokeObjectURL(imageUrl);
  imageFile = null;
  imageUrl = "";
  let error = "";
  if (file && !(/\.(?:png|jpe?g)$/i.test(file.name) || ["image/png", "image/jpeg"].includes(file.type))) {
    error = "اختَر صورة PNG أو JPEG.";
  } else if (file && (!file.size || file.size > imageLimit)) {
    error = "اختَر صورة غير فارغة بحجم أقصاه ٨ ميجابايت.";
  } else if (file) {
    imageFile = file;
    imageUrl = URL.createObjectURL(file);
  }
  el("image-file").value = "";
  el("preview").hidden = !imageFile;
  el("empty-image").hidden = Boolean(imageFile);
  el("image-controls").hidden = !imageFile;
  el("image-name").textContent = imageFile ? imageFile.name : "";
  if (imageFile) el("image-preview").src = imageUrl;
  else el("image-preview").removeAttribute("src");
  message("image-error", error);
}

function fileBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",", 2)[1]);
    reader.onerror = () => reject(new Error("تعذّرت قراءة الصورة من الجهاز."));
    reader.readAsDataURL(file);
  });
}

async function api(path, payload) {
  let response;
  try {
    response = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  } catch {
    throw new Error("تعذّر الاتصال بالتطبيق المحلي. تأكد من أنه يعمل ثم حاول مرة أخرى.");
  }
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "تعذّر إكمال الطلب.");
  return data;
}

function stat(list, label, value) {
  const group = node("div");
  group.append(node("dt", label), node("dd", value));
  list.append(group);
}

function numeric(value) {
  return typeof value === "number" && Number.isFinite(value);
}

function finding(data, hasReport) {
  const details = node("details", undefined, "finding");
  const title = node("summary");
  const name = node("span", undefined, "finding-name");
  const english = node("span", data.name_en, "finding-en");
  english.dir = "ltr";
  english.lang = "en";
  name.append(node("strong", data.name_ar), english);
  const state = node("span", comparisonText[data.comparison] || "مراجعة الإشارة", "state");
  if (attention.has(data.comparison)) state.classList.add("attention");
  else if (data.flagged) state.classList.add("flag");
  if (!hasReport && !data.review_enabled) state.textContent = "التنبيه غير مفعّل";
  if (data.comparison === "report_uncertain" && data.report_status === "not_mentioned") {
    state.textContent = "إشارة من نموذج النص تحتاج مراجعة";
  }
  title.append(name, state);
  const body = node("div", undefined, "finding-body");
  const stats = node("dl", undefined, "stats");
  if (numeric(data.score)) stat(stats, "درجة نموذج الصورة", formatScore.format(data.score));
  if (!data.review_enabled) stat(stats, "تنبيه الصورة", "غير مفعّل لهذه العلامة");
  else if (numeric(data.threshold)) stat(stats, "حد تنبيه الصورة", formatScore.format(data.threshold));
  if (hasReport) {
    stat(stats, "قراءة النص", statusText[data.report_status] || "تحتاج إلى مراجعة");
    if (numeric(data.text_score)) {
      stat(stats, "درجة نموذج النص", formatScore.format(data.text_score));
      if (data.text_flagged && data.report_status === "not_mentioned") {
        stat(stats, "إشارة النص", "اقتراح آلي بلا اقتباس داعم");
      }
    }
  }
  body.append(stats);
  if (hasReport && data.evidence?.length) {
    const evidence = node("div", undefined, "evidence");
    evidence.append(node("strong", "النص الأصلي"));
    const seen = new Set();
    for (const item of data.evidence) {
      if (!item?.text || seen.has(item.text)) continue;
      seen.add(item.text);
      const quote = node("blockquote", item.text);
      quote.dir = "ltr";
      quote.lang = "en";
      evidence.append(quote);
    }
    body.append(evidence);
  }
  details.append(title, body);
  return details;
}

function showModelDetails() {
  const rows = reviewData.results;
  const hasReport = reviewData.has_report;
  const isMention = (item) => !["no_report", "not_mentioned"].includes(item.report_status);
  const filters = [
    { id: "attention", label: "تحتاج للمراجعة", list: rows.filter((r) => attention.has(r.comparison)) },
    { id: "flagged", label: "إشارات الصورة", list: rows.filter((r) => r.flagged) },
    { id: "mentioned", label: "مذكورة في التقرير", list: hasReport ? rows.filter(isMention) : [] },
    { id: "all", label: "كل العلامات", list: rows },
  ].filter((filter) => filter.list.length);
  const selected = filters.find((item) => item.id === chosenFilter) || filters[0];
  chosenFilter = selected.id;
  const controls = el("filters");
  controls.replaceChildren();
  for (const filter of filters) {
    const button = node("button", filter.label + " · " + formatNumber.format(filter.list.length), "filter");
    button.type = "button";
    button.setAttribute("aria-pressed", String(filter.id === chosenFilter));
    button.addEventListener("click", () => {
      chosenFilter = filter.id;
      showModelDetails();
      controls.querySelector('[aria-pressed="true"]').focus();
    });
    controls.append(button);
  }
  const list = el("finding-list");
  list.replaceChildren(...selected.list.map((row) => finding(row, hasReport)));
  if (list.firstElementChild && selected.id === "attention") list.firstElementChild.open = true;
}

el("choose-image").onclick = el("replace-image").onclick = () => el("image-file").click();
el("remove-image").onclick = () => setImage(null);
el("image-file").onchange = (event) => {
  const file = event.target.files[0];
  if (file) setImage(file);
};
el("image-preview").onerror = () => {
  if (!imageFile || !el("image-preview").getAttribute("src")) return;
  setImage(null);
  message("image-error", "تعذّرت معاينة الصورة. اختَر ملف PNG أو JPEG صالحًا.");
};
for (const type of ["dragenter", "dragover", "dragleave", "drop"]) {
  el("image-drop").addEventListener(type, (event) => {
    event.preventDefault();
    el("image-drop").classList.toggle("dragging", type === "dragenter" || type === "dragover");
    if (type === "drop" && event.dataTransfer.files.length) setImage(event.dataTransfer.files[0]);
  });
}

el("report").oninput = reportChanged;
el("choose-text").onclick = () => el("text-file").click();
el("text-file").onchange = async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  event.target.value = "";
  if (!/\.txt$/i.test(file.name) || file.size > 4 * reportLimit) {
    message("text-error", "اختر ملف TXT يحتوي على ٣٠٬٠٠٠ حرف أو أقل.");
    return;
  }
  try {
    const text = await file.text();
    if (text.length > reportLimit) throw new Error("نص التقرير طويل. الحد للمراجعة ٣٠٬٠٠٠ حرف.");
    el("report").value = text;
    reportChanged();
  } catch (error) {
    message("text-error", error.message);
  }
};

el("summarize").onclick = async () => {
  const report = el("report").value;
  if (!report.trim()) return;
  if (report.length >= 8000) {
    message("text-error", "للتلخيص، اختَر وصفًا أقل من ٨٬٠٠٠ حرف. مراجعة التقرير الكامل متاحة.");
    return;
  }
  const request = ++summaryRequest;
  summarizing = true;
  syncButtons();
  message("text-error", "");
  el("summary-box").hidden = true;
  try {
    const result = await api("/api/summary", { report });
    if (request !== summaryRequest) return;
    el("summary-heading").textContent = result.method === "original_impression"
      ? "الخلاصة الأصلية من التقرير" : "مسودة خلاصة من وصف الأشعة · T5";
    el("summary-text").textContent = result.summary;
    el("summary-box").hidden = false;
  } catch (error) {
    if (request === summaryRequest) message("text-error", error.message);
  } finally {
    if (request === summaryRequest) { summarizing = false; syncButtons(); }
  }
};

fetch("/api/example/available").then((r) => r.json()).then((data) => {
  el("load-example").hidden = !data.available;
}).catch(() => {});

el("load-example").onclick = async () => {
  const button = el("load-example");
  button.disabled = true;
  try {
    const response = await fetch("/api/example");
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "تعذّر تحميل الحالة التجريبية.");
    const bytes = Uint8Array.from(atob(data.image_base64), (ch) => ch.charCodeAt(0));
    setImage(new File([bytes], "frontal.png", { type: "image/png" }));
    el("report").value = data.report;
    reportChanged();
  } catch (error) {
    message("form-error", error.message);
  } finally {
    button.disabled = false;
  }
};

el("study-form").onsubmit = async (event) => {
  event.preventDefault();
  if (!imageFile) {
    message("image-error", "اختَر صورة الأشعة عشان تبدأ المراجعة.");
    el("choose-image").focus();
    return;
  }
  if (reviewData) {
    openResult();
    return;
  }
  const request = ++reviewRequest;
  const report = el("report").value;
  reviewing = true;
  syncButtons();
  message("form-error", "");
  el("results").hidden = true;
  try {
    const image = await fileBase64(imageFile);
    if (request !== reviewRequest) return;
    const result = await api("/api/review", { image_base64: image, report });
    if (request !== reviewRequest) return;
    if (!Array.isArray(result.results) || !result.case_review) throw new Error("تعذّر تجهيز تقرير المراجعة. حدّث التطبيق وأعد المحاولة.");
    originalReport = report;
    caseImageBase64 = image;
    reviewData = result;
    showCase();
    openResult();
  } catch (error) {
    if (request === reviewRequest) message("form-error", error.message);
  } finally {
    if (request === reviewRequest) { reviewing = false; syncButtons(); }
  }
};

function openResult() {
  el("intake").hidden = true;
  el("return-review").hidden = false;
  el("results").hidden = false;
  el("result-heading").focus();
  window.scrollTo(0, 0);
}

function unit(count, one, two, few, many) {
  if (count === 1) return one;
  if (count === 2) return two;
  return formatNumber.format(count) + " " + (count >= 3 && count <= 10 ? few : many);
}

const states = { keep: "الإبقاء على الجملة", edit: "تعديل الجملة", defer: "تحتاج رأيًا إضافيًا" };

function statusChoices(id, isSentence) {
  const group = node("div", undefined, "action-group");
  const options = isSentence ? ["keep", "edit", "defer"] : ["keep", "defer"];
  for (const state of options) {
    const label = !isSentence && state === "keep" ? "تمت مراجعتها" : states[state];
    const button = node("button", label, "action-choice");
    button.type = "button";
    button.dataset.state = state;
    button.setAttribute("aria-pressed", String(decisions.get(id)?.state === state));
    button.onclick = () => {
      const sentence = isSentence && reviewData.case_review.sentences.find((s) => s.id === id);
      const decision = { id, state };
      if (state === "edit") decision.replacement = editBuffers.get(id) ?? sentence.text;
      decisions.set(id, decision);
      if (isSentence) {
        renderAnnotations();
        renderEditor();
        if (state === "edit") el("replacement").focus();
        else el("decision-buttons").querySelector('[data-state="' + state + '"]').focus();
      } else {
        group.querySelectorAll("[data-state]").forEach((control) => {
          control.setAttribute("aria-pressed", String(control.dataset.state === state));
        });
      }
      updateDraftPreview();
      message("export-status", "");
    };
    group.append(button);
  }
  return group;
}

function renderAnnotations() {
  const surface = el("original-text");
  surface.replaceChildren();
  const chars = Array.from(originalReport);
  let cursor = 0;
  for (const sentence of reviewData.case_review.sentences) {
    surface.append(document.createTextNode(chars.slice(cursor, sentence.start).join("")));
    const button = node("button", chars.slice(sentence.start, sentence.end).join(""), "annotation");
    button.type = "button";
    button.dataset.sentenceId = sentence.id;
    button.setAttribute("aria-controls", "issue-editor");
    button.setAttribute("aria-pressed", String(sentence.id === selectedSentence));
    if (!sentence.issues.some((issue) => issue.attention)) button.classList.add("context");
    if (["edit", "keep"].includes(decisions.get(sentence.id)?.state)) button.classList.add("saved");
    button.onclick = () => {
      selectedSentence = sentence.id;
      for (const other of surface.querySelectorAll("button")) other.setAttribute("aria-pressed", String(other === button));
      renderEditor();
      el("editor-heading").focus();
    };
    surface.append(button);
    cursor = sentence.end;
  }
  surface.append(document.createTextNode(chars.slice(cursor).join("")));
}

function renderEditor() {
  const item = reviewData.case_review.sentences.find((s) => s.id === selectedSentence);
  el("issue-editor").hidden = !item;
  if (!item) return;
  el("issue-reasons").replaceChildren(...item.issues.map((issue) => {
    const text = node("div", undefined, "reason");
    text.append(node("strong", issue.name_ar), node("p", issue.reason));
    return text;
  }));
  el("decision-buttons").replaceChildren(...statusChoices(item.id, true).children);
  const edit = decisions.get(item.id);
  el("edit-field").hidden = edit?.state !== "edit";
  if (edit?.state === "edit") el("replacement").value = edit.replacement;
}

function updateDraftPreview() {
  if (!reviewData.has_report) return;
  const chars = Array.from(originalReport);
  const text = [];
  let cursor = 0;
  for (const sentence of reviewData.case_review.sentences) {
    text.push(chars.slice(cursor, sentence.start).join(""));
    const decision = decisions.get(sentence.id);
    text.push(decision?.state === "edit" ? decision.replacement : sentence.text);
    cursor = sentence.end;
  }
  text.push(chars.slice(cursor).join(""));
  el("revised-text").textContent = text.join("");
}

function renderNotices() {
  const withReport = reviewData.has_report;
  const notices = reviewData.case_review.unlocated;
  const container = el(withReport ? "unmentioned-list" : "image-signals");
  container.replaceChildren();
  el("unmentioned-panel").hidden = !withReport || notices.length === 0;
  if (withReport && notices.length) {
    el("unmentioned-help").textContent = "كل ملاحظة هنا تفتقد جملة صريحة يمكن تظليلها. دوّن رأيك في ملاحظات المراجع.";
  }
  for (const item of notices) {
    const line = node(withReport ? "div" : "li", undefined, "notice-item");
    line.dataset.noticeId = item.id;
    line.append(node("strong", item.name_ar), node("p", item.reason), statusChoices(item.id, false));
    container.append(line);
  }
  if (!withReport) {
    el("image-only-guidance").textContent = notices.length
      ? "هذه إشارات أولية من نموذج الصورة. يمكنك تدوين وصفك في المسودة أسفل الدراسة."
      : "لم تتجاوز أي علامة حدّ التنبيه المفعّل لهذه الصورة. النتيجة لا تستبعد وجود تغيّرات تحتاج مراجعة.";
  }
}

function showCase() {
  const withReport = reviewData.has_report;
  const info = reviewData.case_review;
  el("result-heading").textContent = withReport ? "مراجعة التقرير" : "مراجعة الصورة";
  const total = info.counts.sentences_requiring_review;
  const outside = info.counts.unlocated_requiring_review;
  const overview = total
    ? unit(total, "جملة واحدة", "جملتان", "جُمل", "جملة") + " للمراجعة"
    : "لم يحدّد النظام جملة تحتاج مراجعة";
  const imageCount = reviewData.results.filter((r) => r.flagged).length;
  el("case-overview").textContent = withReport ? overview + (outside
    ? " · " + unit(outside, "ملاحظة إضافية", "ملاحظتان إضافيتان", "ملاحظات إضافية", "ملاحظة إضافية") + " خارج النص"
    : "") : (imageCount ? unit(imageCount, "إشارة أولية واحدة", "إشارتان أوليتان", "إشارات أولية", "إشارة أولية")
    : "لم يرفع نموذج الصورة تنبيهًا");
  el("study-name").textContent = imageFile.name;
  el("case-image").src = imageUrl;
  el("reading-heading").textContent = withReport ? "التقرير الأصلي" : "إشارات الصورة";
  el("report-language").hidden = !withReport;
  el("original-text").hidden = !withReport;
  el("image-only-panel").hidden = withReport;
  el("draft-block").hidden = withReport;
  el("revised-wrap").hidden = !withReport;
  el("revised-wrap").open = false;
  el("all-findings").open = false;
  el("reading-tip").hidden = !(withReport && info.sentences.length);
  if (!el("reading-tip").hidden) el("reading-tip").textContent = "اختَر جملة مميّزة لعرض السبب وتسجيل قرارك.";
  selectedSentence = info.sentences.find((s) => s.issues.some((issue) => issue.attention))?.id ?? null;
  if (withReport) renderAnnotations();
  renderEditor();
  renderNotices();
  updateDraftPreview();
  showModelDetails();
}

el("replacement").oninput = (event) => {
  const value = event.target.value;
  if (!selectedSentence || decisions.get(selectedSentence)?.state !== "edit") return;
  editBuffers.set(selectedSentence, value);
  decisions.set(selectedSentence, { id: selectedSentence, state: "edit", replacement: value });
  updateDraftPreview();
  message("export-status", "");
};

el("change-study").onclick = () => {
  el("intake").hidden = false;
  el("results").hidden = true;
  el("return-review").focus();
};
el("return-review").onclick = openResult;

function zoom(level) {
  selectedZoom = Math.max(0, Math.min(3, level));
  el("zoom-image").dataset.level = String(selectedZoom);
  el("zoom-level").textContent = ["100%", "150%", "200%", "300%"][selectedZoom];
  el("zoom-out").disabled = selectedZoom === 0;
  el("zoom-in").disabled = selectedZoom === 3;
}
el("open-zoom").onclick = () => {
  el("zoom-image").src = imageUrl;
  zoom(0);
  el("zoom-dialog").showModal();
  el("zoom-scroll").scrollTo(0, 0);
  el("close-zoom").focus();
};
el("close-zoom").onclick = () => el("zoom-dialog").close();
el("zoom-in").onclick = () => zoom(selectedZoom + 1);
el("zoom-out").onclick = () => zoom(selectedZoom - 1);
el("zoom-dialog").onclose = () => el("open-zoom").focus();

el("export-pdf").onclick = async () => {
  if (exporting || !reviewData) return;
  const all = Array.from(decisions.values());
  const unresolvedEdit = all.find((d) => d.state === "edit" && (!d.replacement.trim() || Array.from(d.replacement).length > 30000));
  el("export-status").classList.remove("error");
  if (unresolvedEdit) {
    selectedSentence = unresolvedEdit.id;
    renderAnnotations();
    renderEditor();
    el("replacement").focus();
    message("export-status", "أدخل صياغة بديلة بين حرف واحد و٣٠٬٠٠٠ حرف، أو اختَر الإبقاء على الجملة.");
    el("export-status").classList.add("error");
    return;
  }
  const request = reviewRequest;
  exporting = true;
  el("export-pdf").disabled = true;
  message("export-status", "جارٍ تجهيز ملف المراجعة…");
  try {
    const response = await fetch("/api/export-pdf", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image_base64: caseImageBase64, report: originalReport, decisions: all,
        notes: el("reviewer-notes").value, draft: reviewData.has_report ? "" : el("draft").value,
      }),
    });
    if (!response.ok) {
      const details = await response.json().catch(() => ({}));
      throw new Error(details.error || "تعذّر تجهيز ملف PDF.");
    }
    if (!response.headers.get("Content-Type")?.includes("application/pdf")) throw new Error("لم يصل ملف PDF صالح.");
    const blob = await response.blob();
    if (request !== reviewRequest) return;
    const href = URL.createObjectURL(blob);
    const download = document.createElement("a");
    download.href = href;
    download.download = "chest-study-review.pdf";
    document.body.append(download);
    download.click();
    download.remove();
    window.setTimeout(() => URL.revokeObjectURL(href), 60000);
    message("export-status", "تم إرسال ملف المراجعة للتنزيل.");
  } catch (error) {
    if (request === reviewRequest) {
      message("export-status", error.message || "تعذّر تنزيل الملف.");
      el("export-status").classList.add("error");
    }
  } finally {
    if (request === reviewRequest) {
      exporting = false;
      el("export-pdf").disabled = false;
    }
  }
};
