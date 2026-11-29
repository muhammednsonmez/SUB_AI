"""
SUB_AI app: local web interface (FastAPI) + background job.  /  SUB_AI arayüzü: yerel web sayfası + arka plan işi.

Start:  double-click SUB_AI.bat   or   python app.py   (opens in your browser)
The page is in web/ (index.html, style.css, app.js). Everything runs on 127.0.0.1 only.
"""
import gc
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main as M  # noqa: E402
from fastapi import FastAPI, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

WEB = HERE / "web"
SETTINGS = HERE / "settings.json"
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


# ---------------------------------------------------------------------------
# Ayarlar ve dil / settings and language (log messages; page texts live in web/app.js)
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

STR = {
    "tr": {
        "cancelled": "Durduruldu.", "step_failed": "Bir adım başarısız oldu (ayrıntı kayıtta).",
        "p_reuse": "Önceki transkript kullanılıyor (yazıya dökme adımı atlandı).",
        "p_no_llm": "⚠️ Ollama modeli yok/çalışmıyor: çeviri atlanacak, sadece konuşulan dilde altyazı üretilecek.",
        "p_llm_fail": "⚠️ Çeviri modeli test edilemedi: çeviri atlanacak.",
        "p_burn_fail": "⚠️ Gömme ön testi başarısız: sadece .srt üretilecek.",
        "p_gpu_fail": "⚠️ GPU başlatılamadı ({e}); CPU ile devam ediliyor (daha yavaş).",
        "p_gpu_retry": "⚠️ GPU hatası ({e}); daha az bellekle yeniden deneniyor...",
        "p_no_speech": "Videoda konuşma bulunamadı.", "p_src_srt": "Konuşulan dilde altyazı: {n}  ({r})",
        "p_tr_srt": "Çevrilmiş altyazı: {n}",
        "p_tr_failed": "⚠️ {n} cümle çevrilemedi (kaynak dilde kaldı). Tekrar başlatırsan kaldığı yerden devam eder.",
        "p_abort": "⚠️ Ollama bağlantısı koptu ({e}). İlerleme kaydedildi; tekrar başlatınca devam eder.",
        "p_same_lang": "Konuşulan dil zaten altyazı dili: çeviri gerekmedi.",
        "p_burn_err": "⚠️ Gömme başarısız oldu; .srt dosyaları hazır.", "p_no_audio": "Videoda ses yok.",
        "bad_video": "Dosya bulunamadı ya da okunamadı.", "busy": "Zaten çalışan bir iş var.",
    },
    "en": {
        "cancelled": "Stopped.", "step_failed": "A step failed (see the log).",
        "p_reuse": "Reusing the previous transcript (transcription skipped).",
        "p_no_llm": "⚠️ No Ollama model / Ollama not running: translation skipped, subtitles in the spoken language only.",
        "p_llm_fail": "⚠️ Translation model test failed: translation skipped.",
        "p_burn_fail": "⚠️ Burn-in pre-test failed: only .srt files will be created.",
        "p_gpu_fail": "⚠️ GPU could not start ({e}); continuing on CPU (slower).",
        "p_gpu_retry": "⚠️ GPU error ({e}); retrying with less memory...",
        "p_no_speech": "No speech found in the video.", "p_src_srt": "Spoken-language subtitles: {n}  ({r})",
        "p_tr_srt": "Translated subtitles: {n}",
        "p_tr_failed": "⚠️ {n} sentences could not be translated (left in the source language). Start again to resume.",
        "p_abort": "⚠️ Lost connection to Ollama ({e}). Progress saved; start again to resume.",
        "p_same_lang": "The spoken language already is the subtitle language: no translation needed.",
        "p_burn_err": "⚠️ Burn-in failed; the .srt files are ready.", "p_no_audio": "The video has no audio.",
        "bad_video": "File not found or unreadable.", "busy": "A job is already running.",
    },
}


def T(key, **kw):
    s = STR[UI].get(key) or STR["en"][key]
    return s.format(**kw) if kw else s


# ---------------------------------------------------------------------------
# İş durumu / job state
# ---------------------------------------------------------------------------
class Job:
    def __init__(self):
        self.lock = threading.Lock()
        self.thread = None
        self.reset()
        self.running = False

    def reset(self):
        self.lines, self.partial = [], ""
        self.bar, self.stage = None, "pre"
        self.error, self.result, self.stopped = None, None, False
        self.preview, self.preview_kind = "", ""
        self.timeline = {"duration": 0, "speech": [], "cues": []}
        self.tl_version = 0
        self.t0 = time.time()
        self.skipped = set()

    def write(self, s):
        s = ANSI.sub("", s)
        with self.lock:
            for tok in re.split(r"(\r|\n)", s):
                if tok == "\n":
                    if self.partial.strip():
                        self.lines.append(self.partial.rstrip())
                    self.partial = ""
                elif tok == "\r":
                    self.partial = ""
                else:
                    self.partial += tok
            if len(self.lines) > 500:
                self.lines = self.lines[-500:]

    def log_text(self):
        with self.lock:
            return "\n".join(self.lines[-250:] + ([self.partial] if self.partial.strip() else []))

    def on_event(self, kind, *data):
        with self.lock:
            if kind == "timeline":
                self.timeline = {"duration": float(data[0]), "speech": data[1], "cues": []}
                self.tl_version += 1
            elif kind == "seg":
                s, e, text = data
                self.timeline["cues"].append([round(float(s), 2), round(float(e), 2)])
                self.preview, self.preview_kind = M.clean_text(text), "src"
                if len(self.timeline["cues"]) % 10 == 1:
                    self.tl_version += 1
            elif kind == "tr":
                self.preview, self.preview_kind = data[1] or "", "tr"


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
    """main.py'deki tqdm yerine: ilerlemeyi sayfaya bildirir."""

    def __init__(self, iterable=None, total=None, desc="", unit="", **kw):
        self.iterable, self.total, self.desc, self.unit, self.n = iterable, total, desc or "", unit, 0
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

    def info(self):
        if not self.total:
            return None
        p = max(0.0, min(1.0, self.n / self.total))
        el = time.time() - self.start
        return {"p": p, "eta": (el / p - el) if p > 0.02 else None, "pos": self.n if self.unit == "s" else None}


# ---------------------------------------------------------------------------
# Donanım ve Ollama / hardware and Ollama
# ---------------------------------------------------------------------------
def gpu_info():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10)
        name, total = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")[:2]]
        return {"name": name, "total": int(float(total))}
    except Exception:
        return None


def ollama_models():
    M.ensure_ollama(wait=15)
    try:
        with urllib.request.urlopen(M.OLLAMA_URL.rstrip("/") + "/api/tags", timeout=3) as r:
            return [m["name"] for m in json.loads(r.read().decode("utf-8")).get("models", [])]
    except Exception:
        return None


def make_profile():
    cuda = M.cuda_count() > 0
    g = gpu_info() if cuda else None
    vram = g["total"] if g else 0
    # Benchmark: 14B ~9.5 GB VRAM ister; daha azında gemma3:4b (~4 GB) en iyi küçük model
    order = ["qwen3:14b", "gemma3:12b", "gemma3:4b"] if vram >= 11000 else ["gemma3:4b", "qwen3:14b", "gemma3:12b"]
    return {"cuda": cuda, "gpu": g, "llm_order": order}


PROFILE = make_profile()


def pick_llm(installed):
    if not installed:
        return None
    for want in PROFILE["llm_order"]:
        for n in installed:
            if n == want or n == want + ":latest":
                return n
    return installed[0]


def video_list():
    """inputs klasöründekiler + Göz at ile seçilen son dosyalar."""
    out, seen = [], set()
    try:
        files = list(M.list_videos())
    except Exception:
        files = []
    files += [Path(p) for p in load_settings().get("recent", [])]
    for v in files:
        try:
            key = str(v.resolve())
            if key in seen or not v.is_file():
                continue
            seen.add(key)
            out.append({"name": v.name, "path": key, "size": v.stat().st_size})
        except OSError:
            continue
    return out


def remember(path):
    d = load_settings()
    recent = [path] + [p for p in d.get("recent", []) if p != path]
    save_settings(recent=recent[:8], last_dir=str(Path(path).parent))


def native_pick():
    """Windows'un kendi 'Dosya aç' penceresi (tkinter). Kullanılamıyorsa None döner + unsupported."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return None, True
    res = {}

    def run():
        try:
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            root.update()
            exts = " ".join("*" + e for e in sorted(M.VIDEO_EXTENSIONS))
            res["p"] = filedialog.askopenfilename(
                parent=root, initialdir=load_settings().get("last_dir") or str(M.INPUT_DIR),
                title="SUB_AI", filetypes=[("Video", exts), ("*", "*.*")])
            root.destroy()
        except Exception as e:  # ekran yok (sunucu ortamı) vb.
            res["err"] = str(e)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join()
    if "err" in res:
        return None, True
    return (str(Path(res["p"]).resolve()) if res.get("p") else None), False


# ---------------------------------------------------------------------------
# İş akışı / pipeline (background thread)
# ---------------------------------------------------------------------------
def pipeline(p):
    video = Path(p["video"])
    meta = M.probe(video)
    if not meta["audios"]:
        raise RuntimeError(T("p_no_audio"))
    try:
        audio_n = int(p.get("audio") or 0)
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

    whisper = p["whisper"]
    if whisper == "auto":
        lang = p["src"] if p["src"] != "auto" else meta["audios"][audio_n].get("lang")
        whisper = M.auto_whisper(lang, use_gpu)
    data = M.load_transcript(seg_json) if p["reuse"] and seg_json.exists() else None
    if data and data.get("model") != whisper:
        data = None  # farklı (ya da bilinmeyen) modelle çıkarılmış transkript: seçilen modelle yeniden çıkar
    if data:
        print(T("p_reuse"))

    JOB.stage = "pre"
    translator, tgt = None, (p["tgt"] if p["tgt"] != "none" else None)
    if tgt:
        if not p.get("llm"):
            print(T("p_no_llm"))
            tgt = None
        else:
            translator = M.Translator(model=p["llm"])
            if not translator.smoke_test(tgt):
                print(T("p_llm_fail"))
                translator, tgt = None, None
    if not tgt:
        JOB.skipped.add("tr")
    settings = None
    if p["burn"]:
        settings = M.find_burn_settings(video, meta, cuda, audio_n)
        if settings is None:
            print(T("p_burn_fail"))
    if not (p["burn"] and settings):
        JOB.skipped.add("burn")

    if data is None:
        JOB.stage = "trans"
        print(f"Whisper: {whisper}")
        audio_path = M.OUTPUT_DIR / "temp_audio.wav"
        M.extract_audio(video, audio_path, audio_n, meta["audios"][audio_n]["ch"])
        M.check_cancel()
        try:
            tr = M.Transcriber(whisper, use_gpu, compute_type=M.WHISPER_COMPUTE_GPU,
                               allow_cpu_fallback=False, batch_size=M.WHISPER_BATCH)
        except RuntimeError as e:
            if not use_gpu:
                raise
            print(T("p_gpu_fail", e=str(e)[:150]))
            tr = M.Transcriber(whisper, False, batch_size=M.WHISPER_BATCH)
        names = []
        if gloss_path.exists():
            try:
                names = json.loads(gloss_path.read_text(encoding="utf-8")).get("names", [])
            except Exception:
                names = []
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
            tr = M.Transcriber(whisper, True, compute_type="int8_float16", allow_cpu_fallback=False)
            data = tr.transcribe(audio_path, language=src, names=names)
        del tr
        gc.collect()
        seg_json.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    cues = M.words_to_cues(data["segments"], data.get("speech"))
    if not cues:
        raise RuntimeError(T("p_no_speech"))
    with JOB.lock:
        JOB.timeline = {"duration": float(data.get("duration") or 0), "speech": data.get("speech") or [],
                        "cues": [[c["start"], c["end"]] for c in cues]}
        JOB.tl_version += 1
        JOB.preview, JOB.preview_kind = cues[-1]["text"], "src"
    src_lang = data["language"]
    src_srt = M.OUTPUT_DIR / f"{stem}.{src_lang}.srt"
    final = M.write_srt(cues, src_srt)
    files.append({"path": str(src_srt), "name": src_srt.name, "lang": src_lang})
    print(T("p_src_srt", n=src_srt.name, r=M.sync_report(final, data.get("speech"))))

    if tgt and tgt != src_lang and translator:
        JOB.stage = "tr"
        try:
            ctx = translator.build_context(cues, src_lang, tgt, gloss_path)
            translator.translate(cues, src_lang, tgt, ctx, M.OUTPUT_DIR / f"{stem}.{tgt}.tr_cache.json")
            tgt_srt = M.OUTPUT_DIR / f"{stem}.{tgt}.srt"
            final = M.write_srt(cues, tgt_srt, key="tr")
            files.insert(0, {"path": str(tgt_srt), "name": tgt_srt.name, "lang": tgt})
            print(T("p_tr_srt", n=tgt_srt.name))
            if translator.failed_idx:
                print(T("p_tr_failed", n=len(translator.failed_idx)))
        except M.TranslationAbort as e:
            print(T("p_abort", e=str(e)[:100]))
    elif tgt and tgt == src_lang:
        print(T("p_same_lang"))
        JOB.skipped.add("tr")

    if p["burn"] and settings:
        JOB.stage = "burn"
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
    M.EVENT_HOOK = JOB.on_event
    M.keep_awake(True)
    try:
        JOB.result = pipeline(p)
        JOB.stage = "done"
    except M.Cancelled:
        JOB.error, JOB.stopped = T("cancelled"), True
    except SystemExit:
        JOB.error = T("step_failed")
    except Exception as e:
        JOB.error = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        sys.stdout, sys.stderr, M.tqdm = old_out, old_err, old_tqdm
        M.EVENT_HOOK = None
        M.keep_awake(False)
        M.cleanup()
        M.unload_llm(p.get("llm") if p.get("tgt") not in (None, "none") else None)
        JOB.running = False


# ---------------------------------------------------------------------------
# HTTP API
# ---------------------------------------------------------------------------
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/web", StaticFiles(directory=str(WEB)), name="web")


@app.get("/")
def index():
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/info")
def api_info():
    inst = ollama_models()
    return {"lang": UI, "gpu": PROFILE["gpu"], "cuda": PROFILE["cuda"], "reco": PROFILE["llm_order"][0],
            "models": inst, "model": pick_llm(inst) if inst else None, "videos": video_list(),
            "running": JOB.running}


@app.get("/api/video")
def api_video(path: str):
    f = Path(path.strip().strip('"').strip("'"))
    if not f.is_file():
        raise HTTPException(404, T("bad_video"))
    try:
        meta = M.probe(f)
    except (SystemExit, Exception):
        raise HTTPException(422, T("bad_video"))
    return {"path": str(f.resolve()), "name": f.name, "duration": meta["duration"], "w": meta["w"], "h": meta["h"],
            "hdr": bool(meta.get("hdr")), "audios": meta["audios"],
            "has_transcript": M.load_transcript(M.OUTPUT_DIR / f"{f.stem}.segments.json") is not None}


@app.post("/api/browse")
def api_browse():
    path, unsupported = native_pick()
    if path:
        remember(path)
    return {"path": path, "unsupported": unsupported}


@app.post("/api/upload")
async def api_upload(file: UploadFile):
    name = Path(file.filename or "video").name
    if Path(name).suffix.lower() not in M.VIDEO_EXTENSIONS:
        raise HTTPException(415, "unsupported")
    M.INPUT_DIR.mkdir(exist_ok=True)
    dest = M.INPUT_DIR / name
    k = 1
    while dest.exists():
        dest = M.INPUT_DIR / f"{Path(name).stem} ({k}){Path(name).suffix}"
        k += 1
    with open(dest, "wb") as out:
        while chunk := await file.read(8 * 1024 * 1024):
            out.write(chunk)
    return {"path": str(dest)}


@app.post("/api/start")
def api_start(p: dict):
    if JOB.running:
        return JSONResponse({"error": T("busy")}, status_code=409)
    path = Path(str(p.get("video") or "").strip().strip('"'))
    if not path.is_file():
        return JSONResponse({"error": T("bad_video")}, status_code=400)
    remember(str(path.resolve()))
    params = {"video": str(path.resolve()), "audio": p.get("audio", 0), "src": p.get("src") or "auto",
              "tgt": p.get("tgt") or "none", "whisper": p.get("whisper") or "auto",
              "device": p.get("device") or "auto", "llm": p.get("llm"), "burn": bool(p.get("burn")),
              "scale": float(p.get("scale") or 1.0), "reuse": p.get("reuse", True) is not False}
    JOB.reset()
    JOB.running = True
    M.CANCEL.clear()
    M.OUTPUT_DIR.mkdir(exist_ok=True)
    JOB.thread = threading.Thread(target=worker, args=(params,), daemon=True)
    JOB.thread.start()
    return {"ok": True}


@app.post("/api/cancel")
def api_cancel():
    if JOB.running:
        M.CANCEL.set()
    return {"ok": True}


@app.get("/api/status")
def api_status():
    bar = JOB.bar.info() if (JOB.bar and JOB.running) else None
    return {"running": JOB.running, "stage": JOB.stage, "skipped": sorted(JOB.skipped), "progress": bar,
            "elapsed": time.time() - JOB.t0, "preview": JOB.preview, "preview_kind": JOB.preview_kind,
            "tl_version": JOB.tl_version, "log": JOB.log_text(), "result": JOB.result, "error": JOB.error,
            "stopped": JOB.stopped}


@app.get("/api/timeline")
def api_timeline():
    with JOB.lock:
        return JOB.timeline


@app.get("/api/file")
def api_file(path: str):
    f = Path(path).resolve()
    try:
        f.relative_to(M.OUTPUT_DIR.resolve())
    except ValueError:
        raise HTTPException(403, "forbidden")
    if not f.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(f, filename=f.name)


@app.post("/api/open")
def api_open():
    try:
        if hasattr(os, "startfile"):
            os.startfile(M.OUTPUT_DIR)
        else:
            subprocess.Popen(["xdg-open", str(M.OUTPUT_DIR)])
    except Exception:
        pass
    return {"ok": True}


@app.post("/api/lang")
def api_lang(p: dict):
    global UI
    if p.get("lang") in ("tr", "en"):
        UI = p["lang"]
        save_settings(ui_lang=UI)
    return {"lang": UI}


def free_port(start=7860):
    env = os.environ.get("SUBAI_PORT")
    if env:
        return int(env)
    for port in range(start, start + 40):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return 0


if __name__ == "__main__":
    import uvicorn
    M.OUTPUT_DIR.mkdir(exist_ok=True)
    M.INPUT_DIR.mkdir(exist_ok=True)
    port = free_port()
    url = f"http://127.0.0.1:{port}/"
    print(f"SUB_AI: {url}")
    if "--no-browser" not in sys.argv:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
