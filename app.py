"""
SUB_AI arayüzü (Gradio) - tarayıcıda açılan, kullanımı kolay altyazı aracı.

Başlatma:  SUB_AI.bat'a çift tıkla  ya da  python app.py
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

LANG_TR = {
    "tr": "Türkçe", "en": "İngilizce", "de": "Almanca", "fr": "Fransızca", "es": "İspanyolca", "it": "İtalyanca",
    "pt": "Portekizce", "ru": "Rusça", "ja": "Japonca", "ko": "Korece", "zh": "Çince", "ar": "Arapça",
    "nl": "Felemenkçe", "pl": "Lehçe", "sv": "İsveççe", "hi": "Hintçe", "uk": "Ukraynaca", "el": "Yunanca",
    "he": "İbranice", "fa": "Farsça",
}
WHISPER_CHOICES = [
    ("large-v3-turbo (önerilen: hızlı, hafif)", "large-v3-turbo"),
    ("large-v3 (en doğru, daha ağır)", "large-v3"),
    ("medium", "medium"),
    ("small (en hafif)", "small"),
]
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


# ---------------------------------------------------------------------------
# İş durumu, kayıt ve ilerleme
# ---------------------------------------------------------------------------
class Job:
    def __init__(self):
        self.lock = threading.Lock()
        self.thread = None
        self.reset()

    def reset(self):
        self.lines, self.partial = [], ""
        self.bar, self.stage = None, "Hazırlanıyor"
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
        el = fmt_dur(time.time() - self.t0)
        bar = self.bar.text() if self.bar else ""
        return f"**{self.stage}**" + (f" — {bar}" if bar else "") + f"  ·  geçen süre {el}"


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
            return self.desc
        p = max(0.0, min(1.0, self.n / self.total))
        el = time.time() - self.start
        eta = (el / p - el) if p > 0.02 else None
        return f"{self.desc} %{p * 100:.0f}" + (f" · kalan ~{fmt_dur(eta)}" if eta else "")


def fmt_dur(sec):
    sec = int(max(0, sec or 0))
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    return f"{h} sa {m:02} dk" if h else (f"{m} dk {s:02} sn" if m else f"{s} sn")


# ---------------------------------------------------------------------------
# Donanım profili ve Ollama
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
        return gr.update(choices=[], value=None), "⚠️ Ollama çalışmıyor: çeviri yapılamaz. Ollama'yı açıp ↻'ye bas."
    if not inst:
        return gr.update(choices=[], value=None), f"⚠️ Ollama'da model yok. Önerilen: `ollama pull {PROFILE['llm_order'][0]}`"
    best = pick_llm(inst)
    note = ""
    if best not in PROFILE["llm_order"] and best + ":latest" not in PROFILE["llm_order"]:
        note = f"Önerilen model kurulu değil: `ollama pull {PROFILE['llm_order'][0]}`"
    return gr.update(choices=inst, value=best), note


def profile_md():
    g = PROFILE["gpu"]
    hw = f"🟢 GPU: {g['name']} ({g['total'] / 1024:.0f} GB)" if g else ("🟢 GPU (CUDA)" if PROFILE["cuda"] else "🟡 GPU yok: CPU ile çalışır (daha yavaş)")
    return f"{hw}  ·  Önerilen çeviri modeli: `{PROFILE['llm_order'][0]}`"


# ---------------------------------------------------------------------------
# Video seçimi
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
        return gr.update(choices=[], value=None), "❌ Dosya bulunamadı. Tam yolu kontrol et."
    try:
        meta = M.probe(f)
    except (SystemExit, Exception):
        return gr.update(choices=[], value=None), "❌ Video okunamadı (FFmpeg/ffprobe kurulu mu?)"
    if not meta["audios"]:
        return gr.update(choices=[], value=None), "❌ Bu videoda ses yok."
    choices = [(f"{a['n'] + 1}. {a['lang_raw'] or '??'} · {a['codec']} · {a['ch']} kanal {a['title']}".strip(), a["n"])
               for a in meta["audios"]]
    default = next((a["n"] for a in meta["audios"] if src and src != "auto" and a["lang"] == src), 0)
    old = M.load_transcript(M.OUTPUT_DIR / f"{f.stem}.segments.json") is not None
    info_ = (f"⏱ {fmt_dur(meta['duration'])} · {meta['w']}x{meta['h']}" + (" · HDR" if meta.get("hdr") else "")
             + (" · 💾 önceki transkript var" if old else ""))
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


# ---------------------------------------------------------------------------
# İş akışı (arka plan iş parçacığında)
# ---------------------------------------------------------------------------
def pipeline(p):
    video = Path(p["video"])
    meta = M.probe(video)
    if not meta["audios"]:
        raise RuntimeError("Videoda ses yok.")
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
        print("Önceki transkript kullanılıyor (transkript adımı atlandı).")

    # --- ön kontroller: uzun işten önce sorunları yakala ---
    JOB.stage = "Ön kontroller"
    translator, tgt = None, (p["tgt"] if p["tgt"] != "none" else None)
    if tgt:
        if not p["llm"]:
            print("⚠️ Ollama modeli yok/çalışmıyor: çeviri atlanacak, sadece konuşulan dilde altyazı üretilecek.")
            tgt = None
        else:
            translator = M.Translator(model=p["llm"])
            if not translator.smoke_test(tgt):
                print("⚠️ Çeviri modeli test edilemedi: çeviri atlanacak.")
                translator, tgt = None, None
    settings = None
    if p["burn"]:
        JOB.stage = "Gömme ön testi"
        settings = M.find_burn_settings(video, meta, cuda, audio_n)
        if settings is None:
            print("⚠️ Gömme ön testi başarısız: sadece .srt üretilecek.")

    # --- transkript ---
    if data is None:
        JOB.stage = "Ses çıkarılıyor"
        audio_path = M.OUTPUT_DIR / "temp_audio.wav"
        M.extract_audio(video, audio_path, audio_n, meta["audios"][audio_n]["ch"])
        M.check_cancel()
        JOB.stage = "Whisper modeli yükleniyor (ilk seferde indirilir)"
        try:
            tr = M.Transcriber(p["whisper"], use_gpu, compute_type=M.WHISPER_COMPUTE_GPU,
                               allow_cpu_fallback=False, batch_size=M.WHISPER_BATCH)
        except RuntimeError as e:
            if not use_gpu:
                raise
            print(f"⚠️ GPU başlatılamadı ({str(e)[:150]}); CPU ile devam ediliyor (daha yavaş).")
            tr = M.Transcriber(p["whisper"], False, batch_size=M.WHISPER_BATCH)
        names = []
        if gloss_path.exists():
            try:
                names = json.loads(gloss_path.read_text(encoding="utf-8")).get("names", [])
            except Exception:
                names = []
        JOB.stage = "Transkript"
        src = p["src"] if p["src"] != "auto" else None
        try:
            data = tr.transcribe(audio_path, language=src, names=names)
        except M.Cancelled:
            raise
        except Exception as e:
            if tr.device != "cuda":
                raise
            print(f"⚠️ GPU hatası ({str(e)[:150]}); daha az bellekle yeniden deneniyor...")
            del tr
            gc.collect()
            tr = M.Transcriber(p["whisper"], True, compute_type="int8_float16", allow_cpu_fallback=False)
            data = tr.transcribe(audio_path, language=src, names=names)
        del tr
        gc.collect()
        seg_json.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    cues = M.words_to_cues(data["segments"], data.get("speech"))
    if not cues:
        raise RuntimeError("Videoda konuşma bulunamadı.")
    src_lang = data["language"]
    src_srt = M.OUTPUT_DIR / f"{stem}.{src_lang}.srt"
    final = M.write_srt(cues, src_srt)
    files.append(str(src_srt))
    print(f"Konuşulan dilde altyazı: {src_srt.name}  ({M.sync_report(final, data.get('speech'))})")

    # --- çeviri ---
    if tgt and tgt != src_lang and translator:
        JOB.stage = f"Çeviri ({translator.model})"
        try:
            ctx = translator.build_context(cues, src_lang, tgt, gloss_path)
            translator.translate(cues, src_lang, tgt, ctx, M.OUTPUT_DIR / f"{stem}.{tgt}.tr_cache.json")
            tgt_srt = M.OUTPUT_DIR / f"{stem}.{tgt}.srt"
            final = M.write_srt(cues, tgt_srt, key="tr")
            files.insert(0, str(tgt_srt))
            print(f"Çevrilmiş altyazı: {tgt_srt.name}")
            if translator.failed_idx:
                print(f"⚠️ {len(translator.failed_idx)} cümle çevrilemedi (kaynak dilde kaldı). Tekrar çalıştırırsan "
                      "kaldığı yerden devam eder.")
        except M.TranslationAbort as e:
            print(f"⚠️ Ollama bağlantısı koptu ({str(e)[:100]}). İlerleme kaydedildi; tekrar başlatınca devam eder.")
    elif tgt and tgt == src_lang:
        print("Konuşulan dil zaten hedef dil: çeviri gerekmedi.")

    # --- gömme ---
    if p["burn"] and settings:
        JOB.stage = "Videoya gömülüyor"
        out = M.OUTPUT_DIR / f"{stem}_subbed.mp4"
        if M.burn_subtitles(video, out, meta, audio_n, settings, final, p["scale"]):
            video_out = str(out)
        else:
            print("⚠️ Gömme başarısız oldu; .srt dosyaları hazır.")
    return {"files": files, "video": video_out}


def worker(p):
    old_out, old_err, old_tqdm = sys.stdout, sys.stderr, M.tqdm
    sys.stdout = sys.stderr = LogWriter()
    M.tqdm = UITqdm
    M.keep_awake(True)
    try:
        JOB.result = pipeline(p)
    except M.Cancelled:
        JOB.error = "İptal edildi."
    except SystemExit:
        JOB.error = "Bir adım başarısız oldu (ayrıntı kayıtta)."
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
        yield "Zaten çalışan bir iş var.", JOB.log_text(), gr.update(), gr.update(), gr.update(), gr.update()
        return
    path = clean_path(video)
    if not path or not Path(path).is_file():
        yield "❌ Önce geçerli bir video seç.", "", None, "", gr.update(interactive=True), gr.update(interactive=False)
        return
    JOB.reset()
    M.CANCEL.clear()
    M.OUTPUT_DIR.mkdir(exist_ok=True)
    params = {"video": str(Path(path).resolve()), "audio": audio, "src": src, "tgt": tgt, "whisper": whisper,
              "device": device, "llm": llm, "burn": bool(burn), "scale": float(scale or 1.0), "reuse": bool(reuse)}
    JOB.thread = threading.Thread(target=worker, args=(params,), daemon=True)
    JOB.thread.start()
    while JOB.thread.is_alive():
        yield JOB.status(), JOB.log_text(), gr.update(), gr.update(), busy, gr.update(interactive=True)
        time.sleep(0.8)
    took = fmt_dur(time.time() - JOB.t0)
    res = JOB.result or {}
    if JOB.error:
        msg = f"❌ {JOB.error}  ·  {took}"
    else:
        msg = f"✅ Tamamlandı ({took}). VLC'de: Altyazı → Altyazı Dosyası Ekle… ile .srt dosyasını seç."
    vid = f"🎬 Altyazılı video: `{res['video']}`" if res.get("video") else ""
    yield msg, JOB.log_text(), (res.get("files") or None), vid, gr.update(interactive=True), gr.update(interactive=False)


def cancel():
    if JOB.thread and JOB.thread.is_alive():
        M.CANCEL.set()
        JOB.stage = "İptal ediliyor"
        return "⏹ İptal ediliyor... (mevcut adımın küçük bir parçası bitince durur)"
    return gr.update()


# ---------------------------------------------------------------------------
# Arayüz
# ---------------------------------------------------------------------------
def build():
    lang_src = [("Otomatik algıla", "auto")] + [(v, k) for k, v in LANG_TR.items()]
    lang_tgt = [(v, k) for k, v in LANG_TR.items()] + [("Çeviri yok (konuşulan dilde)", "none")]
    with gr.Blocks(title="SUB_AI") as demo:
        gr.Markdown("# 🎬 SUB_AI — otomatik altyazı\nVideoyu seç, dilleri ayarla, **Başlat**'a bas. "
                    "Altyazı VLC'de *Altyazı → Altyazı Dosyası Ekle…* ile açılır.")
        gr.Markdown(profile_md())
        with gr.Row():
            with gr.Column(scale=3):
                with gr.Row():
                    video = gr.Dropdown(label="Video", choices=input_choices(), value=None, allow_custom_value=True,
                                        info="'inputs' klasöründekiler listelenir; başka yerdeyse tam yolu yapıştır.",
                                        scale=5)
                    refresh = gr.Button("↻", scale=0, min_width=50)
                upload = gr.File(label="…veya küçük bir videoyu buraya bırak (büyük filmleri listeden seç: "
                                       "yükleme dosyayı kopyalar)", file_types=["video"], type="filepath", height=110)
                audio = gr.Dropdown(label="Ses izi", choices=[], value=None, allow_custom_value=True)
                vinfo = gr.Markdown()
            with gr.Column(scale=2):
                src = gr.Dropdown(label="Videoda konuşulan dil", choices=lang_src, value="auto")
                tgt = gr.Dropdown(label="Altyazı dili", choices=lang_tgt, value="tr")
                with gr.Row():
                    llm = gr.Dropdown(label="Çeviri modeli (Ollama)", choices=[], value=None, scale=5,
                                      allow_custom_value=True)
                    llm_refresh = gr.Button("↻", scale=0, min_width=50)
                llm_note = gr.Markdown()
                burn = gr.Checkbox(label="Altyazıyı videoya da göm (ayrı video dosyası, uzun sürer)", value=False)
                scale = gr.Slider(0.7, 1.5, value=1.0, step=0.1, label="Gömülü yazı boyutu", visible=False)
                with gr.Accordion("Gelişmiş", open=False):
                    whisper = gr.Dropdown(label="Konuşma tanıma modeli", choices=WHISPER_CHOICES,
                                          value="large-v3-turbo")
                    device = gr.Radio(label="Cihaz", choices=[("Otomatik", "auto"), ("GPU", "gpu"), ("CPU", "cpu")],
                                      value="auto")
                    reuse = gr.Checkbox(label="Bu video için önceki transkript varsa kullan (çok daha hızlı)", value=True)
        with gr.Row():
            start_btn = gr.Button("▶ Başlat", variant="primary", scale=3)
            cancel_btn = gr.Button("⏹ İptal", variant="stop", interactive=False, scale=1)
            open_btn = gr.Button("📂 Çıktı klasörünü aç", scale=1)
        status = gr.Markdown()
        files = gr.File(label="Altyazı dosyaları", file_count="multiple", interactive=False)
        vout = gr.Markdown()
        log = gr.Textbox(label="Kayıt", lines=12, max_lines=12, autoscroll=True, interactive=False)

        refresh.click(lambda: gr.update(choices=input_choices()), outputs=video)
        upload.change(on_upload, inputs=upload, outputs=video)
        video.change(on_video, inputs=[video, src], outputs=[audio, vinfo])
        burn.change(lambda b: gr.update(visible=bool(b)), inputs=burn, outputs=scale)
        llm_refresh.click(llm_update, outputs=[llm, llm_note])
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
