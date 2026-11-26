"""
SUB_AI app (Gradio) - easy, browser-based subtitle tool.  /  SUB_AI arayüzü - tarayıcıda açılan altyazı aracı.

Start:  double-click SUB_AI.bat   or   python app.py
UI language: automatic (system language); override with SUBAI_LANG=en|tr or in "Advanced".
"""
import gc
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main as M  # noqa: E402
import gradio as gr  # noqa: E402

SETTINGS = HERE / "settings.json"
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


# ---------------------------------------------------------------------------
# Dil / Language
# ---------------------------------------------------------------------------
def load_settings():
    try:
        return json.loads(SETTINGS.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_settings(**kw):
    d = load_settings()
    d.update(kw)
    try:
        SETTINGS.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def detect_ui_lang():
    v = (os.environ.get("SUBAI_LANG") or load_settings().get("ui_lang") or "").lower()
    if v in ("tr", "en"):
        return v
    try:
        import locale
        if sys.platform == "win32":
            import ctypes
            name = locale.windows_locale.get(ctypes.windll.kernel32.GetUserDefaultUILanguage(), "")
        else:
            name = locale.getlocale()[0] or os.environ.get("LANG", "")
        return "tr" if (name or "").lower().startswith("tr") else "en"
    except Exception:
        return "en"


UI = detect_ui_lang()

LANG_NAMES_UI = {
    "tr": {"tr": "Türkçe", "en": "İngilizce", "de": "Almanca", "fr": "Fransızca", "es": "İspanyolca",
           "it": "İtalyanca", "pt": "Portekizce", "ru": "Rusça", "ja": "Japonca", "ko": "Korece", "zh": "Çince",
           "ar": "Arapça", "nl": "Felemenkçe", "pl": "Lehçe", "sv": "İsveççe", "hi": "Hintçe", "uk": "Ukraynaca",
           "el": "Yunanca", "he": "İbranice", "fa": "Farsça"},
    "en": {k: v for k, v in M.LANG_NAMES.items()},
}

STR = {
    "tr": {
        "title": "# 🎬 SUB_AI — otomatik altyazı\nVideoyu seç, dilleri ayarla, **Başlat**'a bas. "
                 "Altyazı VLC'de *Altyazı → Altyazı Dosyası Ekle…* ile açılır.",
        "gpu": "🟢 GPU: {name} ({gb} GB)", "gpu_generic": "🟢 GPU (CUDA)",
        "no_gpu": "🟡 GPU yok: CPU ile çalışır (daha yavaş)", "reco": "Önerilen çeviri modeli",
        "video": "Video", "video_info": "'inputs' klasöründekiler listelenir; başka yerdeyse tam yolu yapıştır.",
        "upload": "…veya küçük bir videoyu buraya bırak (büyük filmleri listeden seç: yükleme dosyayı kopyalar)",
        "audio": "Ses izi", "src": "Videoda konuşulan dil", "auto": "Otomatik algıla", "tgt": "Altyazı dili",
        "no_tr": "Çeviri yok (konuşulan dilde)", "llm": "Çeviri modeli (Ollama)",
        "review": "Çeviriyi ikinci kez kontrol et (daha doğru, daha yavaş)",
        "burn": "Altyazıyı videoya da göm (ayrı video dosyası, uzun sürer)", "scale": "Gömülü yazı boyutu",
        "advanced": "Gelişmiş", "whisper": "Konuşma tanıma modeli", "device": "Cihaz",
        "dev_auto": "Otomatik", "reuse": "Bu video için önceki transkript varsa kullan (çok daha hızlı)",
        "ui_lang": "Arayüz dili / UI language", "restart": "Dil kaydedildi. Uygulamayı yeniden başlat.",
        "start": "▶ Başlat", "cancel": "⏹ İptal", "open": "📂 Çıktı klasörünü aç",
        "files": "Altyazı dosyaları", "log": "Kayıt",
        "w_turbo": "large-v3-turbo (önerilen: hızlı, hafif)", "w_large": "large-v3 (en doğru, daha ağır)",
        "w_small": "small (en hafif)",
        "ollama_down": "⚠️ Ollama çalışmıyor: çeviri yapılamaz. Ollama'yı açıp ↻'ye bas.",
        "ollama_empty": "⚠️ Ollama'da model yok. Önerilen: `ollama pull {m}`",
        "reco_missing": "Önerilen model kurulu değil: `ollama pull {m}`",
        "not_found": "❌ Dosya bulunamadı. Tam yolu kontrol et.",
        "unreadable": "❌ Video okunamadı (FFmpeg/ffprobe kurulu mu?)", "no_audio": "❌ Bu videoda ses yok.",
        "has_transcript": "💾 önceki transkript var", "channels": "kanal",
        "busy": "Zaten çalışan bir iş var.", "pick_video": "❌ Önce geçerli bir video seç.",
        "done": "✅ Tamamlandı ({t}). VLC'de: Altyazı → Altyazı Dosyası Ekle… ile .srt dosyasını seç.",
        "failed": "❌ {e}  ·  {t}", "cancelled": "İptal edildi.", "step_failed": "Bir adım başarısız oldu (ayrıntı kayıtta).",
        "cancelling": "⏹ İptal ediliyor... (mevcut adımın küçük bir parçası bitince durur)",
        "video_out": "🎬 Altyazılı video: `{p}`", "elapsed": "geçen süre", "left": "kalan",
        "st_prep": "Hazırlanıyor", "st_pre": "Ön kontroller", "st_burntest": "Gömme ön testi",
        "st_audio": "Ses çıkarılıyor", "st_model": "Konuşma tanıma modeli yükleniyor (ilk seferde indirilir)",
        "st_trans": "Transkript", "st_tr": "Çeviri", "st_burn": "Videoya gömülüyor", "st_cancel": "İptal ediliyor",
        "p_reuse": "Önceki transkript kullanılıyor (transkript adımı atlandı).",
        "p_no_llm": "⚠️ Ollama modeli yok/çalışmıyor: çeviri atlanacak, sadece konuşulan dilde altyazı üretilecek.",
        "p_llm_fail": "⚠️ Çeviri modeli test edilemedi: çeviri atlanacak.",
        "p_burn_fail": "⚠️ Gömme ön testi başarısız: sadece .srt üretilecek.",
        "p_gpu_fail": "⚠️ GPU başlatılamadı ({e}); CPU ile devam ediliyor (daha yavaş).",
        "p_gpu_retry": "⚠️ GPU hatası ({e}); daha az bellekle yeniden deneniyor...",
        "p_no_speech": "Videoda konuşma bulunamadı.", "p_src_srt": "Konuşulan dilde altyazı: {n}  ({r})",
        "p_tr_srt": "Çevrilmiş altyazı: {n}",
        "p_tr_failed": "⚠️ {n} cümle çevrilemedi (kaynak dilde kaldı). Tekrar çalıştırırsan kaldığı yerden devam eder.",
        "p_abort": "⚠️ Ollama bağlantısı koptu ({e}). İlerleme kaydedildi; tekrar başlatınca devam eder.",
        "p_same_lang": "Konuşulan dil zaten hedef dil: çeviri gerekmedi.",
        "p_burn_err": "⚠️ Gömme başarısız oldu; .srt dosyaları hazır.", "p_no_audio": "Videoda ses yok.",
        "h": "sa", "m": "dk", "s": "sn",
    },
    "en": {
        "title": "# 🎬 SUB_AI — automatic subtitles\nPick a video, set the languages, press **Start**. "
                 "In VLC open the subtitle with *Subtitle → Add Subtitle File…*.",
        "gpu": "🟢 GPU: {name} ({gb} GB)", "gpu_generic": "🟢 GPU (CUDA)",
        "no_gpu": "🟡 No GPU: runs on CPU (slower)", "reco": "Recommended translation model",
        "video": "Video", "video_info": "Files in the 'inputs' folder are listed; otherwise paste the full path.",
        "upload": "…or drop a small video here (pick large movies from the list: uploading copies the file)",
        "audio": "Audio track", "src": "Spoken language", "auto": "Auto-detect", "tgt": "Subtitle language",
        "no_tr": "No translation (spoken language)", "llm": "Translation model (Ollama)",
        "review": "Double-check the translation (more accurate, slower)",
        "burn": "Also burn subtitles into the video (separate video file, slow)", "scale": "Burned text size",
        "advanced": "Advanced", "whisper": "Speech recognition model", "device": "Device",
        "dev_auto": "Automatic", "reuse": "Reuse the previous transcript of this video if available (much faster)",
        "ui_lang": "UI language / Arayüz dili", "restart": "Language saved. Restart the app.",
        "start": "▶ Start", "cancel": "⏹ Cancel", "open": "📂 Open output folder",
        "files": "Subtitle files", "log": "Log",
        "w_turbo": "large-v3-turbo (recommended: fast, light)", "w_large": "large-v3 (most accurate, heavier)",
        "w_small": "small (lightest)",
        "ollama_down": "⚠️ Ollama is not running: no translation possible. Start Ollama and press ↻.",
        "ollama_empty": "⚠️ No models in Ollama. Recommended: `ollama pull {m}`",
        "reco_missing": "Recommended model not installed: `ollama pull {m}`",
        "not_found": "❌ File not found. Check the full path.",
        "unreadable": "❌ Could not read the video (are FFmpeg/ffprobe installed?)",
        "no_audio": "❌ This video has no audio.", "has_transcript": "💾 previous transcript found", "channels": "ch",
        "busy": "A job is already running.", "pick_video": "❌ Pick a valid video first.",
        "done": "✅ Done ({t}). In VLC: Subtitle → Add Subtitle File… and pick the .srt file.",
        "failed": "❌ {e}  ·  {t}", "cancelled": "Cancelled.", "step_failed": "A step failed (see the log).",
        "cancelling": "⏹ Cancelling... (stops after a small part of the current step)",
        "video_out": "🎬 Subtitled video: `{p}`", "elapsed": "elapsed", "left": "left",
        "st_prep": "Preparing", "st_pre": "Pre-checks", "st_burntest": "Burn-in pre-test",
        "st_audio": "Extracting audio", "st_model": "Loading speech recognition model (downloaded on first use)",
        "st_trans": "Transcribing", "st_tr": "Translating", "st_burn": "Burning into video", "st_cancel": "Cancelling",
        "p_reuse": "Reusing the previous transcript (transcription skipped).",
        "p_no_llm": "⚠️ No Ollama model / Ollama not running: translation skipped, subtitles in the spoken language only.",
        "p_llm_fail": "⚠️ Translation model test failed: translation skipped.",
        "p_burn_fail": "⚠️ Burn-in pre-test failed: only .srt files will be created.",
        "p_gpu_fail": "⚠️ GPU could not start ({e}); continuing on CPU (slower).",
        "p_gpu_retry": "⚠️ GPU error ({e}); retrying with less memory...",
        "p_no_speech": "No speech found in the video.", "p_src_srt": "Spoken-language subtitles: {n}  ({r})",
        "p_tr_srt": "Translated subtitles: {n}",
        "p_tr_failed": "⚠️ {n} sentences could not be translated (left in the source language). Run again to resume.",
        "p_abort": "⚠️ Lost connection to Ollama ({e}). Progress saved; start again to resume.",
        "p_same_lang": "Spoken language already equals the target language: no translation needed.",
        "p_burn_err": "⚠️ Burn-in failed; the .srt files are ready.", "p_no_audio": "The video has no audio.",
        "h": "h", "m": "min", "s": "s",
    },
}


def T(key, **kw):
    s = STR[UI].get(key) or STR["en"][key]
    return s.format(**kw) if kw else s


# ---------------------------------------------------------------------------
# İş durumu, kayıt ve ilerleme / job state, log and progress
# ---------------------------------------------------------------------------
class Job:
    def __init__(self):
        self.lock = threading.Lock()
        self.thread = None
        self.reset()

    def reset(self):
        self.lines, self.partial = [], ""
        self.bar, self.stage = None, T("st_prep")
        self.error, self.result = None, {}
        self.t0 = time.time()

    def write(self, s):
        s = ANSI.sub("", s)
        with self.lock:
            for tok in re.split(r"(\r|\n)", s):
                if tok == "\n":
                    if self.partial.strip():
                        self.lines.append(self.partial.rstrip())
                    self.partial = ""
                elif tok == "\r":
                    self.partial = ""  # \r: aynı satırın üzerine yaz (indirme çubukları vb.)
                else:
                    self.partial += tok
            if len(self.lines) > 400:
                self.lines = self.lines[-400:]

    def log_text(self):
        with self.lock:
            return "\n".join(self.lines[-200:] + ([self.partial] if self.partial.strip() else []))

    def status(self):
        bar = self.bar.text() if self.bar else ""
        return f"**{self.stage}**" + (f" — {bar}" if bar else "") + f"  ·  {T('elapsed')} {fmt_dur(time.time() - self.t0)}"


JOB = Job()


class LogWriter:
    encoding = "utf-8"

    def write(self, s):
        JOB.write(s)
        return len(s)

    def flush(self):
        pass

    def isatty(self):
        return False


class UITqdm:
    """main.py'deki tqdm yerine: ilerlemeyi arayüze bildirir, konsola yazmaz."""

    def __init__(self, iterable=None, total=None, desc="", unit="", **kw):
        self.iterable, self.total, self.desc, self.n = iterable, total, desc or "", 0
        if self.total is None and iterable is not None and hasattr(iterable, "__len__"):
            self.total = len(iterable)
        self.start = time.time()
        JOB.bar = self

    def update(self, k=1):
        self.n += k

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def __iter__(self):
        for x in self.iterable:
            yield x
            self.n += 1

    def text(self):
        if not self.total:
            return ""
        p = max(0.0, min(1.0, self.n / self.total))
        el = time.time() - self.start
        eta = (el / p - el) if p > 0.02 else None
        return f"%{p * 100:.0f}" + (f" · {T('left')} ~{fmt_dur(eta)}" if eta else "")


def fmt_dur(sec):
    sec = int(max(0, sec or 0))
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    if h:
        return f"{h} {T('h')} {m:02} {T('m')}"
    return f"{m} {T('m')} {s:02} {T('s')}" if m else f"{s} {T('s')}"


# ---------------------------------------------------------------------------
# Donanım profili ve Ollama / hardware profile and Ollama
# ---------------------------------------------------------------------------
def gpu_info():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        name, total = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")[:2]]
        return {"name": name, "total": int(float(total))}
    except Exception:
        return None


def ollama_models():
    try:
        with urllib.request.urlopen(M.OLLAMA_URL.rstrip("/") + "/api/tags", timeout=3) as r:
            return [m["name"] for m in json.loads(r.read().decode("utf-8")).get("models", [])]
    except Exception:
        return None


def profile():
    cuda = M.cuda_count() > 0
    g = gpu_info() if cuda else None
    vram = g["total"] if g else 0
    # Benchmark: 14B ~9.5 GB VRAM ister; daha azında gemma3:4b (~4 GB) en iyi küçük model
    llm_order = ["qwen3:14b", "gemma3:12b", "gemma3:4b"] if vram >= 11000 else ["gemma3:4b", "qwen3:14b", "gemma3:12b"]
    return {"cuda": cuda, "gpu": g, "llm_order": llm_order}


PROFILE = profile()


def pick_llm(installed):
    if not installed:
        return None
    for want in PROFILE["llm_order"]:
        for n in installed:
            if n == want or n == want + ":latest":
                return n
    return installed[0]


def llm_update():
    inst = ollama_models()
    if inst is None:
        return gr.update(choices=[], value=None), T("ollama_down")
    if not inst:
        return gr.update(choices=[], value=None), T("ollama_empty", m=PROFILE["llm_order"][0])
    best = pick_llm(inst)
    note = "" if best in PROFILE["llm_order"] else T("reco_missing", m=PROFILE["llm_order"][0])
    return gr.update(choices=inst, value=best), note


def profile_md():
    g = PROFILE["gpu"]
    if g:
        hw = T("gpu", name=g["name"], gb=f"{g['total'] / 1024:.0f}")
    else:
        hw = T("gpu_generic") if PROFILE["cuda"] else T("no_gpu")
    return f"{hw}  ·  {T('reco')}: `{PROFILE['llm_order'][0]}`"


# ---------------------------------------------------------------------------
# Video seçimi / video selection
# ---------------------------------------------------------------------------
def input_choices():
    try:
        return [(v.name, str(v)) for v in M.list_videos()]
    except Exception:
        return []


def clean_path(p):
    return (p or "").strip().strip('"').strip("'")


def on_video(path, src):
    path = clean_path(path)
    if not path:
        return gr.update(choices=[], value=None), ""
    f = Path(path)
    if not f.is_file():
        return gr.update(choices=[], value=None), T("not_found")
    try:
        meta = M.probe(f)
    except (SystemExit, Exception):
        return gr.update(choices=[], value=None), T("unreadable")
    if not meta["audios"]:
        return gr.update(choices=[], value=None), T("no_audio")
    choices = [(f"{a['n'] + 1}. {a['lang_raw'] or '??'} · {a['codec']} · {a['ch']} {T('channels')} {a['title']}".strip(),
                a["n"]) for a in meta["audios"]]
    default = next((a["n"] for a in meta["audios"] if src and src != "auto" and a["lang"] == src), 0)
    old = M.load_transcript(M.OUTPUT_DIR / f"{f.stem}.segments.json") is not None
    info_ = (f"⏱ {fmt_dur(meta['duration'])} · {meta['w']}x{meta['h']}" + (" · HDR" if meta.get("hdr") else "")
             + (f" · {T('has_transcript')}" if old else ""))
    return gr.update(choices=choices, value=default), info_


def on_upload(file):
    if not file:
        return gr.update()
    return gr.update(value=file if isinstance(file, str) else getattr(file, "name", None))


def open_folder():
    try:
        if hasattr(os, "startfile"):
            os.startfile(M.OUTPUT_DIR)
        else:
            subprocess.Popen(["xdg-open", str(M.OUTPUT_DIR)])
    except Exception:
        pass
    return gr.update()


def set_ui_lang(v):
    if v in ("tr", "en") and v != UI:
        save_settings(ui_lang=v)
        return T("restart")
    return ""


# ---------------------------------------------------------------------------
# İş akışı (arka plan iş parçacığında) / pipeline (background thread)
# ---------------------------------------------------------------------------
def pipeline(p):
    video = Path(p["video"])
    meta = M.probe(video)
    if not meta["audios"]:
        raise RuntimeError(T("p_no_audio"))
    try:
        audio_n = int(p["audio"])
    except (TypeError, ValueError):
        audio_n = 0
    if not 0 <= audio_n < len(meta["audios"]):
        audio_n = 0
    stem = video.stem
    seg_json = M.OUTPUT_DIR / f"{stem}.segments.json"
    gloss_path = M.OUTPUT_DIR / f"{stem}.glossary.json"
    cuda = PROFILE["cuda"]
    use_gpu = cuda if p["device"] == "auto" else (p["device"] == "gpu")
    files, video_out = [], None

    data = M.load_transcript(seg_json) if p["reuse"] and seg_json.exists() else None
    if data:
        print(T("p_reuse"))

    # --- ön kontroller: uzun işten önce sorunları yakala ---
    JOB.stage = T("st_pre")
    translator, tgt = None, (p["tgt"] if p["tgt"] != "none" else None)
    if tgt:
        if not p["llm"]:
            print(T("p_no_llm"))
            tgt = None
        else:
            translator = M.Translator(model=p["llm"], review=p["review"])
            if not translator.smoke_test(tgt):
                print(T("p_llm_fail"))
                translator, tgt = None, None
    settings = None
    if p["burn"]:
        JOB.stage = T("st_burntest")
        settings = M.find_burn_settings(video, meta, cuda, audio_n)
        if settings is None:
            print(T("p_burn_fail"))

    # --- transkript ---
    if data is None:
        JOB.stage = T("st_audio")
        audio_path = M.OUTPUT_DIR / "temp_audio.wav"
        M.extract_audio(video, audio_path, audio_n, meta["audios"][audio_n]["ch"])
        M.check_cancel()
        JOB.stage = T("st_model")
        try:
            tr = M.Transcriber(p["whisper"], use_gpu, compute_type=M.WHISPER_COMPUTE_GPU,
                               allow_cpu_fallback=False, batch_size=M.WHISPER_BATCH)
        except RuntimeError as e:
            if not use_gpu:
                raise
            print(T("p_gpu_fail", e=str(e)[:150]))
            tr = M.Transcriber(p["whisper"], False, batch_size=M.WHISPER_BATCH)
        names = []
        if gloss_path.exists():
            try:
                names = json.loads(gloss_path.read_text(encoding="utf-8")).get("names", [])
            except Exception:
                names = []
        JOB.stage = T("st_trans")
        src = p["src"] if p["src"] != "auto" else None
        try:
            data = tr.transcribe(audio_path, language=src, names=names)
        except M.Cancelled:
            raise
        except Exception as e:
            if tr.device != "cuda":
                raise
            print(T("p_gpu_retry", e=str(e)[:150]))
            del tr
            gc.collect()
            tr = M.Transcriber(p["whisper"], True, compute_type="int8_float16", allow_cpu_fallback=False)
            data = tr.transcribe(audio_path, language=src, names=names)
        del tr
        gc.collect()
        seg_json.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    cues = M.words_to_cues(data["segments"], data.get("speech"))
    if not cues:
        raise RuntimeError(T("p_no_speech"))
    src_lang = data["language"]
    src_srt = M.OUTPUT_DIR / f"{stem}.{src_lang}.srt"
    final = M.write_srt(cues, src_srt)
    files.append(str(src_srt))
    print(T("p_src_srt", n=src_srt.name, r=M.sync_report(final, data.get("speech"))))

    # --- çeviri ---
    if tgt and tgt != src_lang and translator:
        JOB.stage = f"{T('st_tr')} ({translator.model})"
        try:
            ctx = translator.build_context(cues, src_lang, tgt, gloss_path)
            translator.translate(cues, src_lang, tgt, ctx, M.OUTPUT_DIR / f"{stem}.{tgt}.tr_cache.json")
            tgt_srt = M.OUTPUT_DIR / f"{stem}.{tgt}.srt"
            final = M.write_srt(cues, tgt_srt, key="tr")
            files.insert(0, str(tgt_srt))
            print(T("p_tr_srt", n=tgt_srt.name))
            if translator.failed_idx:
                print(T("p_tr_failed", n=len(translator.failed_idx)))
        except M.TranslationAbort as e:
            print(T("p_abort", e=str(e)[:100]))
    elif tgt and tgt == src_lang:
        print(T("p_same_lang"))

    # --- gömme ---
    if p["burn"] and settings:
        JOB.stage = T("st_burn")
        out = M.OUTPUT_DIR / f"{stem}_subbed.mp4"
        if M.burn_subtitles(video, out, meta, audio_n, settings, final, p["scale"]):
            video_out = str(out)
        else:
            print(T("p_burn_err"))
    return {"files": files, "video": video_out}


def worker(p):
    old_out, old_err, old_tqdm = sys.stdout, sys.stderr, M.tqdm
    sys.stdout = sys.stderr = LogWriter()
    M.tqdm = UITqdm
    M.keep_awake(True)
    try:
        JOB.result = pipeline(p)
    except M.Cancelled:
        JOB.error = T("cancelled")
    except SystemExit:
        JOB.error = T("step_failed")
    except Exception as e:
        JOB.error = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        sys.stdout, sys.stderr, M.tqdm = old_out, old_err, old_tqdm
        M.keep_awake(False)
        M.cleanup()


def start(video, audio, src, tgt, whisper, device, llm, burn, scale, reuse):
    busy = gr.update(interactive=False)
    if JOB.thread and JOB.thread.is_alive():
        yield T("busy"), JOB.log_text(), gr.update(), gr.update(), gr.update(), gr.update()
        return
    path = clean_path(video)
    if not path or not Path(path).is_file():
        yield T("pick_video"), "", None, "", gr.update(interactive=True), gr.update(interactive=False)
        return
    JOB.reset()
    M.CANCEL.clear()
    M.OUTPUT_DIR.mkdir(exist_ok=True)
    params = {"video": str(Path(path).resolve()), "audio": audio, "src": src, "tgt": tgt, "whisper": whisper,
              "device": device, "llm": llm, "review": None, "burn": bool(burn),
              "scale": float(scale or 1.0), "reuse": bool(reuse)}
    JOB.thread = threading.Thread(target=worker, args=(params,), daemon=True)
    JOB.thread.start()
    while JOB.thread.is_alive():
        yield JOB.status(), JOB.log_text(), gr.update(), gr.update(), busy, gr.update(interactive=True)
        time.sleep(0.8)
    took = fmt_dur(time.time() - JOB.t0)
    res = JOB.result or {}
    msg = T("failed", e=JOB.error, t=took) if JOB.error else T("done", t=took)
    vid = T("video_out", p=res["video"]) if res.get("video") else ""
    yield msg, JOB.log_text(), (res.get("files") or None), vid, gr.update(interactive=True), gr.update(interactive=False)


def cancel():
    if JOB.thread and JOB.thread.is_alive():
        M.CANCEL.set()
        JOB.stage = T("st_cancel")
        return T("cancelling")
    return gr.update()


# ---------------------------------------------------------------------------
# Arayüz / UI
# ---------------------------------------------------------------------------
def build():
    names = LANG_NAMES_UI[UI]
    lang_src = [(T("auto"), "auto")] + [(v, k) for k, v in names.items()]
    lang_tgt = [(v, k) for k, v in names.items()] + [(T("no_tr"), "none")]
    default_tgt = "tr" if UI == "tr" else "en"
    with gr.Blocks(title="SUB_AI") as demo:
        gr.Markdown(T("title"))
        gr.Markdown(profile_md())
        with gr.Row():
            with gr.Column(scale=3):
                with gr.Row():
                    video = gr.Dropdown(label=T("video"), choices=input_choices(), value=None, allow_custom_value=True,
                                        info=T("video_info"), scale=5)
                    refresh = gr.Button("↻", scale=0, min_width=50)
                upload = gr.File(label=T("upload"), file_types=["video"], type="filepath", height=160)
                audio = gr.Dropdown(label=T("audio"), choices=[], value=None, allow_custom_value=True)
                vinfo = gr.Markdown()
            with gr.Column(scale=2):
                src = gr.Dropdown(label=T("src"), choices=lang_src, value="auto")
                tgt = gr.Dropdown(label=T("tgt"), choices=lang_tgt, value=default_tgt)
                with gr.Row():
                    llm = gr.Dropdown(label=T("llm"), choices=[], value=None, scale=5, allow_custom_value=True)
                    llm_refresh = gr.Button("↻", scale=0, min_width=50)
                llm_note = gr.Markdown()
                burn = gr.Checkbox(label=T("burn"), value=False)
                scale = gr.Slider(0.7, 1.5, value=1.0, step=0.1, label=T("scale"), visible=False)
                with gr.Accordion(T("advanced"), open=False):
                    whisper = gr.Dropdown(label=T("whisper"), value="large-v3-turbo", choices=[
                        (T("w_turbo"), "large-v3-turbo"), (T("w_large"), "large-v3"), ("medium", "medium"),
                        (T("w_small"), "small")])
                    device = gr.Radio(label=T("device"), value="auto",
                                      choices=[(T("dev_auto"), "auto"), ("GPU", "gpu"), ("CPU", "cpu")])
                    reuse = gr.Checkbox(label=T("reuse"), value=True)
                    ui_lang = gr.Radio(label=T("ui_lang"), choices=[("Türkçe", "tr"), ("English", "en")], value=UI)
                    ui_note = gr.Markdown()
        with gr.Row():
            start_btn = gr.Button(T("start"), variant="primary", scale=3)
            cancel_btn = gr.Button(T("cancel"), variant="stop", interactive=False, scale=1)
            open_btn = gr.Button(T("open"), scale=1)
        status = gr.Markdown()
        files = gr.File(label=T("files"), file_count="multiple", interactive=False)
        vout = gr.Markdown()
        log = gr.Textbox(label=T("log"), lines=12, max_lines=12, autoscroll=True, interactive=False)

        refresh.click(lambda: gr.update(choices=input_choices()), outputs=video)
        upload.change(on_upload, inputs=upload, outputs=video)
        video.change(on_video, inputs=[video, src], outputs=[audio, vinfo])
        burn.change(lambda b: gr.update(visible=bool(b)), inputs=burn, outputs=scale)
        llm_refresh.click(llm_update, outputs=[llm, llm_note])
        ui_lang.change(set_ui_lang, inputs=ui_lang, outputs=ui_note)
        demo.load(llm_update, outputs=[llm, llm_note])
        open_btn.click(open_folder, outputs=open_btn)
        start_btn.click(start, inputs=[video, audio, src, tgt, whisper, device, llm, burn, scale, reuse],
                        outputs=[status, log, files, vout, start_btn, cancel_btn])
        cancel_btn.click(cancel, outputs=status)
    return demo


if __name__ == "__main__":
    M.OUTPUT_DIR.mkdir(exist_ok=True)
    M.INPUT_DIR.mkdir(exist_ok=True)
    port = os.environ.get("SUBAI_PORT")
    build().queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", server_port=int(port) if port else None, inbrowser="--no-browser" not in sys.argv,
        allowed_paths=[str(M.OUTPUT_DIR)])
