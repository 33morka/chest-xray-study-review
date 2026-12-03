const get = (id) => document.getElementById(id);
const form = get("pair-form");
let urls = [];
let revision = 0;

function clear() {
  revision += 1;
  get("results").hidden = true;
  urls.forEach((url) => URL.revokeObjectURL(url));
  urls = [];
}

function read(file) {
  if (!file || !file.size || file.size > 8 * 1024 * 1024) {
    throw new Error("Choose both X-ray files. Each file must be 8 MB or smaller.");
  }
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",")[1]);
    reader.onerror = () => reject(new Error("The image file could not be read."));
    reader.readAsDataURL(file);
  });
}

function showSections(container, sections) {
  container.replaceChildren();
  for (const part of sections) {
    const title = document.createElement("h4");
    title.textContent = part.section;
    const text = document.createElement("p");
    text.textContent = part.text;
    container.append(title, text);
  }
}

form.addEventListener("input", () => {
  clear();
  get("status").textContent = "";
  get("submit").disabled = false;
});

get("example").addEventListener("click", async () => {
  clear();
  const active = revision;
  get("example").disabled = true;
  get("status").textContent = "Loading sample study…";
  try {
    const response = await fetch("/api/paired-example");
    const sample = await response.json();
    if (!response.ok) throw new Error(sample.error);
    if (active !== revision) return;
    for (const view of ["frontal", "lateral"]) {
      const data = new DataTransfer();
      const bytes = Uint8Array.from(atob(sample[view]), (char) => char.charCodeAt(0));
      data.items.add(new File([bytes], `${view}.png`, { type: "image/png" }));
      get(view).files = data.files;
    }
    get("report").value = sample.report;
    get("submit").disabled = false;
    get("status").textContent = "Sample loaded. Select Review study.";
  } catch (error) {
    if (active === revision) get("status").textContent = error.message;
  } finally {
    get("example").disabled = false;
    if (active === revision) get("submit").disabled = false;
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  clear();
  const active = revision;
  const frontal = get("frontal").files[0];
  const lateral = get("lateral").files[0];
  const report = get("report").value;
  get("submit").disabled = true;
  get("status").textContent = "Reviewing both views and the report…";
  try {
    if (!report.trim()) throw new Error("Paste the original English report to continue.");
    const images = await Promise.all([read(frontal), read(lateral)]);
    const response = await fetch("/api/paired-review", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ frontal: images[0], lateral: images[1], report }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "The study could not be reviewed.");
    if (active !== revision) return;
    urls = [URL.createObjectURL(frontal), URL.createObjectURL(lateral)];
    get("frontal-image").src = urls[0];
    get("lateral-image").src = urls[1];
    showSections(get("patient"), result.patient_summary);
    showSections(get("doctor"), result.doctor_notes);
    get("image-note").textContent = result.image_note;
    get("results").hidden = false;
    get("result-title").focus();
    get("status").textContent = "";
  } catch (error) {
    if (active === revision) get("status").textContent = error.message;
  } finally {
    if (active === revision) get("submit").disabled = false;
  }
});
