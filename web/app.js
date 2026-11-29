"use strict";
/* SUB_AI page logic: talks to app.py (/api/*). */

const I18N = {
  tr: {
    tagline: "Filmine doğru zamanlanmış altyazı çıkar",
    secVideo: "Video", secLang: "Diller", secTr: "Çeviri", secOptions: "Seçenekler",
    dropTitle: "Bir video seç ya da buraya bırak",
    dropHint: "Göz at ile bilgisayarındaki herhangi bir klasörden seçebilirsin. Buraya bırakmak dosyayı inputs klasörüne kopyalar.",
    browse: "Göz at…",
    video: "Video", pathPlaceholder: "Dosya penceresi açılamadı: tam yolu buraya yapıştır",
    noVideos: "Henüz video yok: Göz at ile seç",
    audio: "Ses izi", src: "Konuşulan dil", tgt: "Altyazı dili", auto: "Otomatik", none: "Çeviri yok",
    llm: "Çeviri modeli", refresh: "Yenile",
    llmDown: "Ollama çalışmıyor; çeviri yapılamaz. Ollama'yı açıp ↻'ye bas.",
    llmEmpty: "Ollama'da model yok. Önerilen: ollama pull {m}",
    llmReco: "Bu bilgisayar için önerilen: {m}",
    burn: "Altyazıyı videoya da göm", burnNote: "Ayrı bir video dosyası üretir; filmin süresine göre uzun sürer.",
    scale: "Yazı boyutu", advanced: "Gelişmiş", whisper: "Konuşma tanıma modeli", device: "Cihaz",
    devAuto: "Otomatik", reuse: "Bu videonun önceki transkriptini kullan (çok daha hızlı)",
    wAuto: "Otomatik (önerilen): GPU'da large-v3, GPU yoksa İngilizcede turbo",
    wTurbo: "large-v3-turbo · 2 kat hızlı, biraz daha az doğru", wLarge: "large-v3 · en doğru", wSmall: "small · en hafif",
    start: "Altyazı oluştur", stop: "Durdur", log: "Kayıt",
    stepPre: "Hazırlık", stepTrans: "Yazıya dökme", stepTr: "Çeviri", stepBurn: "Videoya gömme",
    stPre: "Hazırlanıyor", stTrans: "Konuşma yazıya dökülüyor", stTr: "Çevriliyor", stBurn: "Videoya gömülüyor",
    stStopping: "Durduruluyor", left: "kalan", elapsed: "geçen",
    capIdle: "Altyazılar burada belirecek.", capSelected: "Hazır. Sağdan ayarları kontrol edip başlat.",
    capWaiting: "İlk altyazı satırları birazdan burada belirecek.",
    speech: "konuşma", subs: "altyazı",
    hdr: "HDR", transcriptFound: "önceki transkript var",
    uploading: "Yükleniyor… %{p}", uploadFailed: "Yükleme başarısız. Dosyayı inputs klasörüne kopyalayıp listeden seç.",
    pickFirst: "Önce bir video seç.", badPath: "Bu yolda okunabilir bir video yok.",
    doneTitle: "Altyazı hazır",
    doneText: "VLC'de filmi aç, Altyazı → Altyazı Dosyası Ekle… ile .srt dosyasını seç.",
    subFile: "{l} altyazı", openFolder: "Klasörü aç", videoReady: "Altyazılı video: {n}",
    errTitle: "Tamamlanamadı", errText: "Ayrıntılar aşağıdaki kayıtta.", stoppedTitle: "Durduruldu",
    stoppedText: "Yaptığın ilerleme kaydedildi; tekrar başlatınca kaldığı yerden devam eder.",
    gpu: "GPU: {n}", noGpu: "GPU yok, CPU ile çalışır",
    h: "sa", m: "dk", s: "sn",
  },
  en: {
    tagline: "Well-timed subtitles for any movie",
    secVideo: "Video", secLang: "Languages", secTr: "Translation", secOptions: "Options",
    dropTitle: "Choose a video or drop it here",
    dropHint: "Browse picks a file from any folder on your PC. Dropping copies the file into the inputs folder.",
    browse: "Browse…",
    video: "Video", pathPlaceholder: "The file dialog could not open: paste the full path here",
    noVideos: "No videos yet: use Browse",
    audio: "Audio track", src: "Spoken language", tgt: "Subtitle language", auto: "Auto-detect", none: "No translation",
    llm: "Translation model", refresh: "Refresh",
    llmDown: "Ollama is not running, so nothing can be translated. Start Ollama and press ↻.",
    llmEmpty: "No models in Ollama. Recommended: ollama pull {m}",
    llmReco: "Recommended for this PC: {m}",
    burn: "Also burn the subtitles into the video", burnNote: "Creates a separate video file; takes a while for a full movie.",
    scale: "Text size", advanced: "Advanced", whisper: "Speech recognition model", device: "Device",
    devAuto: "Automatic", reuse: "Reuse this video's previous transcript (much faster)",
    wAuto: "Automatic (recommended): large-v3 on GPU, turbo for English without a GPU",
    wTurbo: "large-v3-turbo · 2× faster, a bit less accurate", wLarge: "large-v3 · most accurate", wSmall: "small · lightest",
    start: "Create subtitles", stop: "Stop", log: "Log",
    stepPre: "Preparation", stepTrans: "Transcription", stepTr: "Translation", stepBurn: "Burn-in",
    stPre: "Preparing", stTrans: "Transcribing speech", stTr: "Translating", stBurn: "Burning into the video",
    stStopping: "Stopping", left: "left", elapsed: "elapsed",
    capIdle: "Subtitles will appear here.", capSelected: "Ready. Check the settings on the right and start.",
    capWaiting: "The first subtitle lines will appear here shortly.",
    speech: "speech", subs: "subtitles",
    hdr: "HDR", transcriptFound: "previous transcript found",
    uploading: "Uploading… {p}%", uploadFailed: "Upload failed. Copy the file into the inputs folder and pick it from the list.",
    pickFirst: "Choose a video first.", badPath: "There is no readable video at this path.",
    doneTitle: "Subtitles ready",
    doneText: "Open the movie in VLC and choose Subtitle → Add Subtitle File… to load the .srt file.",
    subFile: "{l} subtitles", openFolder: "Open folder", videoReady: "Subtitled video: {n}",
    errTitle: "Could not finish", errText: "Details are in the log below.", stoppedTitle: "Stopped",
    stoppedText: "Progress is saved; starting again continues where it stopped.",
    gpu: "GPU: {n}", noGpu: "No GPU, runs on CPU",
    h: "h", m: "min", s: "s",
  },
};
const LANG_NAMES = {
  tr: { tr: "Türkçe", en: "İngilizce", de: "Almanca", fr: "Fransızca", es: "İspanyolca", it: "İtalyanca", pt: "Portekizce",
        ru: "Rusça", ja: "Japonca", ko: "Korece", zh: "Çince", ar: "Arapça", nl: "Felemenkçe", pl: "Lehçe", sv: "İsveççe",
        hi: "Hintçe", uk: "Ukraynaca", el: "Yunanca", he: "İbranice", fa: "Farsça" },
  en: { tr: "Turkish", en: "English", de: "German", fr: "French", es: "Spanish", it: "Italian", pt: "Portuguese",
        ru: "Russian", ja: "Japanese", ko: "Korean", zh: "Chinese", ar: "Arabic", nl: "Dutch", pl: "Polish", sv: "Swedish",
        hi: "Hindi", uk: "Ukrainian", el: "Greek", he: "Hebrew", fa: "Persian" },
};
const STEPS = ["pre", "trans", "tr", "burn"];

const $ = (id) => document.getElementById(id);
const S = { lang: "en", info: null, meta: null, running: false, poll: null, tlVersion: -1, timeline: null,
            progress: null, stage: null, lastCaption: "" };

function t(key, vars) {
  let s = (I18N[S.lang] && I18N[S.lang][key]) || I18N.en[key] || key;
  if (vars) for (const k in vars) s = s.replace("{" + k + "}", vars[k]);
  return s;
}
function store(k, v) { try { localStorage.setItem("subai." + k, JSON.stringify(v)); } catch (e) {} }
function recall(k, d) { try { const v = localStorage.getItem("subai." + k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } }
async function api(path, opts) {
  const r = await fetch(path, opts);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.error || body.detail || r.statusText);
  return body;
}
function fmtDur(sec) {
  sec = Math.max(0, Math.round(sec || 0));
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  if (h) return `${h} ${t("h")} ${String(m).padStart(2, "0")} ${t("m")}`;
  return m ? `${m} ${t("m")} ${String(s).padStart(2, "0")} ${t("s")}` : `${s} ${t("s")}`;
}
function fmtTc(sec) {
  sec = Math.max(0, Math.floor(sec || 0));
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  return `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}
function fmtSize(b) { return b > 1e9 ? (b / 1e9).toFixed(1) + " GB" : Math.max(1, Math.round(b / 1e6)) + " MB"; }
function opt(sel, items, value) {
  sel.innerHTML = "";
  for (const [label, val] of items) {
    const o = document.createElement("option");
    o.value = val; o.textContent = label;
    sel.appendChild(o);
  }
  if (value !== undefined && [...sel.options].some((o) => o.value === String(value))) sel.value = String(value);
}

/* ---------------- metinler ---------------- */
function applyTexts() {
  document.documentElement.lang = S.lang;
  document.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
  document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => { el.placeholder = t(el.dataset.i18nPlaceholder); });
  document.querySelectorAll("[data-i18n-title]").forEach((el) => { el.title = t(el.dataset.i18nTitle); el.setAttribute("aria-label", t(el.dataset.i18nTitle)); });
  document.querySelectorAll(".segmented button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lang === S.lang)));
  const names = LANG_NAMES[S.lang];
  const src = $("src").value || recall("src", "auto");
  const tgt = $("tgt").value || recall("tgt", S.lang === "tr" ? "tr" : "en");
  opt($("src"), [[t("auto"), "auto"], ...Object.entries(names).map(([k, v]) => [v, k])], src);
  opt($("tgt"), [...Object.entries(names).map(([k, v]) => [v, k]), [t("none"), "none"]], tgt);
  opt($("whisper"), [[t("wAuto"), "auto"], [t("wTurbo"), "large-v3-turbo"], [t("wLarge"), "large-v3"], ["medium", "medium"],
                     [t("wSmall"), "small"]], $("whisper").value || recall("whisper2", "auto"));
  opt($("device"), [[t("devAuto"), "auto"], ["GPU", "gpu"], ["CPU", "cpu"]], $("device").value || recall("device", "auto"));
  if (S.info) { renderHw(); renderVideos($("video").value); renderLlm(); }
  if (S.meta) renderMeta();
  renderLegend();
  if (!S.running && !S.lastCaption) setCaption(S.meta ? t("capSelected") : t("capIdle"), true);
}

function renderHw() {
  const g = S.info.gpu;
  $("hw").textContent = g ? t("gpu", { n: `${g.name} · ${Math.round(g.total / 1024)} GB` }) : t("noGpu");
}

function renderVideos(current) {
  const vids = S.info.videos || [];
  const items = vids.map((v) => [`${v.name}  (${fmtSize(v.size)})`, v.path]);
  if (current && !vids.some((v) => v.path === current)) items.unshift([current.split(/[\\/]/).pop(), current]);
  if (!items.length) items.push([t("noVideos"), ""]);
  opt($("video"), items, current);
  if (!current && vids.length === 0) $("video").value = "";
}

function renderLlm() {
  const models = S.info.models;
  const note = $("llmNote");
  note.classList.remove("warn");
  if (models === null) {
    opt($("llm"), []); note.textContent = t("llmDown"); note.classList.add("warn");
  } else if (!models.length) {
    opt($("llm"), []); note.textContent = t("llmEmpty", { m: S.info.reco }); note.classList.add("warn");
  } else {
    opt($("llm"), models.map((m) => [m, m]), $("llm").value || recall("llm", S.info.model));
    note.textContent = t("llmReco", { m: S.info.reco });
  }
  $("llmField").hidden = $("tgt").value === "none";
}

function renderMeta() {
  const m = S.meta;
  $("drop").hidden = true; $("now").hidden = false;
  $("nowTitle").textContent = m.name;
  const parts = [fmtDur(m.duration), `${m.w}×${m.h}`];
  if (m.hdr) parts.push(t("hdr"));
  if (m.has_transcript) parts.push(t("transcriptFound"));
  $("nowMeta").textContent = parts.join("  ·  ");
  const tracks = m.audios.map((a) => [`${a.n + 1}. ${(LANG_NAMES[S.lang][a.lang] || a.lang_raw || "?")} · ${a.codec} · ${a.ch} ch ${a.title || ""}`.trim(), a.n]);
  const src = $("src").value;
  const pref = m.audios.find((a) => src !== "auto" && a.lang === src);
  opt($("audio"), tracks, $("audio").value !== "" && S.metaPath === m.path ? $("audio").value : (pref ? pref.n : 0));
  $("audioField").hidden = m.audios.length < 2;
  S.metaPath = m.path;
  if (!S.timeline || !S.timeline.duration) drawTimeline({ duration: m.duration, speech: [], cues: [] }, null);
}

function renderLegend() {
  $("tlLegend").innerHTML = `<span class="swatch" style="background:rgba(235,235,245,.38)"></span>${t("speech")}` +
    `<span class="swatch" style="background:#fff"></span>${t("subs")}`;
}

function setCaption(text, placeholder) {
  const c = $("caption");
  if (c.textContent === text && c.classList.contains("placeholder") === !!placeholder) return;
  c.textContent = text;
  c.classList.toggle("placeholder", !!placeholder);
  c.classList.remove("fresh"); void c.offsetWidth; if (!placeholder) c.classList.add("fresh");
}

/* ---------------- zaman çizelgesi ---------------- */
function drawTimeline(tl, playhead) {
  const cv = $("timeline");
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = 28;
  if (!w) return;
  cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  const g = cv.getContext("2d");
  g.scale(dpr, dpr);
  g.clearRect(0, 0, w, h);
  g.fillStyle = "rgba(235,235,245,0.16)"; g.fillRect(0, 17, w, 3);
  const d = tl && tl.duration;
  $("tlEnd").textContent = fmtTc(d || 0);
  if (!d) return;
  const x = (s) => (s / d) * w;
  g.fillStyle = "rgba(235,235,245,0.38)";
  for (const [a, b] of tl.speech || []) g.fillRect(x(a), 15, Math.max(1, x(b) - x(a)), 7);
  g.fillStyle = "#FFFFFF";
  for (const [a, b] of tl.cues || []) g.fillRect(x(a), 4, Math.max(1, x(b) - x(a)), 6);
  if (playhead !== null && playhead !== undefined) {
    const px = Math.min(w - 3, x(playhead));
    g.fillStyle = "#0A84FF"; g.fillRect(0, 17, px, 3);
    g.beginPath(); g.arc(px, 18.5, 5, 0, Math.PI * 2); g.fill();
  }
}

/* ---------------- video seçimi / yükleme ---------------- */
async function selectVideo(path) {
  $("formError").textContent = "";
  if (!path) { S.meta = null; $("drop").hidden = false; $("now").hidden = true; $("audioField").hidden = true; return; }
  try {
    S.meta = await api("/api/video?path=" + encodeURIComponent(path));
    S.timeline = null;
    renderMeta();
    if (!S.running) setCaption(t("capSelected"), true);
    store("video", path);
  } catch (e) {
    S.meta = null; $("formError").textContent = t("badPath");
  }
}

function upload(file) {
  return new Promise((resolve, reject) => {
    const fd = new FormData(); fd.append("file", file);
    const x = new XMLHttpRequest();
    x.open("POST", "/api/upload");
    x.upload.onprogress = (e) => { if (e.lengthComputable) $("statusLine").textContent = t("uploading", { p: Math.round(e.loaded / e.total * 100) }); };
    x.onload = () => { $("statusLine").textContent = ""; x.status === 200 ? resolve(JSON.parse(x.responseText).path) : reject(new Error(x.statusText)); };
    x.onerror = () => { $("statusLine").textContent = ""; reject(new Error("network")); };
    x.send(fd);
  });
}
async function handleFile(file) {
  if (!file || S.running) return;
  try {
    const path = await upload(file);
    S.info = await api("/api/info");
    renderVideos(path);
    await selectVideo(path);
  } catch (e) { $("formError").textContent = t("uploadFailed"); }
}

/* ---------------- iş: başlat / izle ---------------- */
function currentVideoPath() {
  const typed = $("videoPathCell").hidden ? "" : $("videoPath").value.trim().replace(/^"|"$/g, "");
  return typed || $("video").value;
}

async function browse() {
  if (S.running) return;
  $("formError").textContent = "";
  try {
    const r = await api("/api/browse", { method: "POST" });
    if (r.unsupported) { $("videoPathCell").hidden = false; $("videoPath").focus(); return; }
    if (!r.path) return;
    S.info = await api("/api/info");
    renderVideos(r.path);
    $("video").value = r.path;
    await selectVideo(r.path);
  } catch (e) { $("formError").textContent = e.message; }
}

async function start(ev) {
  ev.preventDefault();
  $("formError").textContent = "";
  const video = currentVideoPath();
  if (!video || !S.meta) { $("formError").textContent = t("pickFirst"); return; }
  const p = { video, audio: Number($("audio").value || 0), src: $("src").value, tgt: $("tgt").value,
              llm: $("llm").value || null, burn: $("burn").checked, scale: Number($("scale").value),
              whisper: $("whisper").value, device: $("device").value, reuse: $("reuse").checked };
  ["src", "tgt", "llm", "device"].forEach((k) => store(k, p[k])); store("whisper2", p.whisper);
  store("burn", p.burn); store("scale", p.scale);
  try {
    await api("/api/start", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(p) });
  } catch (e) { $("formError").textContent = e.message; return; }
  S.tlVersion = -1; S.timeline = null; S.lastCaption = "";
  $("result").hidden = true;
  setCaption(t("capWaiting"), true);
  setRunning(true);
  poll();
}

function setRunning(on) {
  S.running = on;
  $("startBtn").disabled = on;
  $("stopBtn").hidden = !on;
  $("stopBtn").disabled = false;
  document.querySelectorAll("#form select, #form input").forEach((el) => { el.disabled = on; });
  $("stopBtn").disabled = false;
}

function renderSteps(st) {
  const idx = STEPS.indexOf(st.stage);
  document.querySelectorAll("#steps li").forEach((li, i) => {
    const key = li.dataset.step;
    li.className = "";
    if (st.skipped.includes(key)) li.classList.add("skipped");
    else if (st.stage === "done" || (idx > i)) li.classList.add("done");
    else if (i === idx && st.running) li.classList.add("active");
    else if (i === idx && st.error) li.classList.add("failed");
  });
}

async function poll() {
  clearTimeout(S.poll);
  let st;
  try { st = await api("/api/status"); } catch (e) { S.poll = setTimeout(poll, 1500); return; }
  renderSteps(st);
  $("log").textContent = st.log || "";
  const logEl = $("log"); logEl.scrollTop = logEl.scrollHeight;

  if (st.preview && st.preview !== S.lastCaption) { S.lastCaption = st.preview; setCaption(st.preview, false); }

  if (st.tl_version !== S.tlVersion) {
    S.tlVersion = st.tl_version;
    try { S.timeline = await api("/api/timeline"); } catch (e) {}
  }
  const tl = S.timeline && S.timeline.duration ? S.timeline : (S.meta ? { duration: S.meta.duration, speech: [], cues: [] } : null);
  let head = null;
  if (st.running && st.progress && tl) {
    head = st.progress.pos !== null && st.stage === "trans" ? st.progress.pos : st.progress.p * tl.duration;
  }
  if (tl) drawTimeline(tl, head);

  $("progress").hidden = !st.running;
  $("progressBar").style.width = st.running && st.progress ? `${Math.round(st.progress.p * 100)}%` : (st.running ? "0%" : "100%");
  if (st.running) {
    const label = { pre: t("stPre"), trans: t("stTrans"), tr: t("stTr"), burn: t("stBurn") }[st.stage] || t("stPre");
    let line = `<strong>${S.stopping ? t("stStopping") : label}</strong>`;
    if (st.progress) {
      line += `  ${Math.round(st.progress.p * 100)}%`;
      if (st.progress.eta) line += ` · ${t("left")} ~${fmtDur(st.progress.eta)}`;
    }
    line += ` · ${t("elapsed")} ${fmtDur(st.elapsed)}`;
    $("statusLine").innerHTML = line;
    S.poll = setTimeout(poll, 700);
    return;
  }
  // bitti
  $("statusLine").textContent = "";
  S.stopping = false;
  if (S.running) { setRunning(false); showResult(st); }
}

function showResult(st) {
  const box = $("result");
  box.hidden = false; box.className = "card result";
  box.innerHTML = "";
  const h = document.createElement("h2"), p = document.createElement("p");
  if (st.error) {
    const stopped = !!st.stopped;
    box.classList.toggle("error", !stopped);
    h.textContent = stopped ? t("stoppedTitle") : t("errTitle");
    p.textContent = stopped ? t("stoppedText") : `${st.error} ${t("errText")}`;
    box.append(h, p);
    if (!stopped) document.querySelector(".log").open = true;
    return;
  }
  h.textContent = t("doneTitle"); p.textContent = t("doneText");
  const files = document.createElement("div"); files.className = "files";
  (st.result.files || []).forEach((f, i) => {
    const a = document.createElement("a");
    a.className = "btn " + (i === 0 ? "btn-filled" : "btn-tinted");
    a.href = "/api/file?path=" + encodeURIComponent(f.path);
    a.download = f.name;
    a.textContent = `↓ ${t("subFile", { l: LANG_NAMES[S.lang][f.lang] || f.lang })}`;
    a.title = f.name;
    files.appendChild(a);
  });
  const open = document.createElement("button");
  open.type = "button"; open.className = "btn btn-gray"; open.textContent = t("openFolder");
  open.onclick = () => api("/api/open", { method: "POST" });
  files.appendChild(open);
  box.append(h, p, files);
  if (st.result.video) {
    const v = document.createElement("p");
    v.style.marginTop = "12px";
    v.textContent = t("videoReady", { n: st.result.video });
    box.appendChild(v);
  }
}

/* ---------------- başlangıç ---------------- */
async function init() {
  S.info = await api("/api/info");
  S.lang = recall("ui", S.info.lang || "en");
  $("burn").checked = recall("burn", false);
  $("scale").value = recall("scale", 1.0);
  $("scaleOut").textContent = Number($("scale").value).toFixed(1) + "×";
  $("scaleRow").hidden = !$("burn").checked;
  applyTexts();
  const last = recall("video", "");
  const vids = S.info.videos || [];
  const pick = vids.find((v) => v.path === last) || vids[0];
  if (pick) { $("video").value = pick.path; await selectVideo(pick.path); }

  $("video").addEventListener("change", () => { $("videoPath").value = ""; selectVideo($("video").value); });
  $("browseBtn").addEventListener("click", browse);
  $("browseBtn2").addEventListener("click", browse);
  $("videoPath").addEventListener("change", () => selectVideo(currentVideoPath()));
  $("src").addEventListener("change", () => { if (S.meta) renderMeta(); });
  $("tgt").addEventListener("change", () => { $("llmField").hidden = $("tgt").value === "none"; });
  $("burn").addEventListener("change", () => { $("scaleRow").hidden = !$("burn").checked; });
  $("scale").addEventListener("input", () => { $("scaleOut").textContent = Number($("scale").value).toFixed(1) + "×"; });
  $("llmRefresh").addEventListener("click", async () => { S.info = await api("/api/info"); renderLlm(); renderVideos(currentVideoPath() || $("video").value); });
  $("form").addEventListener("submit", start);
  $("stopBtn").addEventListener("click", async () => { S.stopping = true; $("stopBtn").disabled = true; await api("/api/cancel", { method: "POST" }); });
  $("fileInput").addEventListener("change", (e) => handleFile(e.target.files[0]));
  document.querySelectorAll(".segmented button").forEach((b) => b.addEventListener("click", () => {
    S.lang = b.dataset.lang; store("ui", S.lang); applyTexts();
    api("/api/lang", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ lang: S.lang }) }).catch(() => {});
  }));
  const scr = $("screen");
  ["dragenter", "dragover"].forEach((n) => scr.addEventListener(n, (e) => { e.preventDefault(); if (!S.running) scr.classList.add("dragging"); }));
  ["dragleave", "drop"].forEach((n) => scr.addEventListener(n, (e) => { e.preventDefault(); scr.classList.remove("dragging"); }));
  scr.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0]));
  window.addEventListener("resize", () => { if (S.timeline || S.meta) drawTimeline(S.timeline && S.timeline.duration ? S.timeline : { duration: S.meta ? S.meta.duration : 0, speech: [], cues: [] }, null); });

  if (S.info.running) { setRunning(true); poll(); }
}
init().catch((e) => { $("formError").textContent = e.message; });
