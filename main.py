"""
SUB_AI - Otomatik altyazı (.srt) üretici + tutarlı çevirmen

Akış:
  0) Tüm sorular en başta; ön kontroller (GPU, Ollama) ilk dakikada yapılır.
  1) Seçilen ses izinden ses çıkar (5.1 ise diyalog/center kanalı)
  2) Faster-Whisper ile kelime zaman damgalı transkript + VAD ile gerçek konuşma bölgeleri
  3) Altyazı satırları KELİME zamanlarından kurulur (duraklamada/cümle sonunda kesilir) ve
     konuşma bölgelerine oturtulur -> altyazı konuşmadan önce çıkmaz, sessizlikte ekranda kalmaz
  4) Ollama'daki yerel LLM ile satır satır, bağlamlı ve sözlüklü çeviri (zamanlar aynen korunur)
  5) VLC'de "Altyazı Dosyası Ekle" ile açılacak .srt dosyası

Test modu:  python main.py --test
"""
import os
import sys
import re
import gc
import json
import time
import bisect
import hashlib
import logging
import subprocess
import threading
import urllib.request
import urllib.error
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "inputs"
OUTPUT_DIR = BASE_DIR / "outputs"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".flv", ".webm", ".m4v", ".ts"}

# --- Ayarlar (ortam değişkeniyle değiştirilebilir) ---
OLLAMA_URL = os.environ.get("SUBAI_OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("SUBAI_OLLAMA_MODEL", "qwen3:14b")
BATCH_SIZE = 20          # tek seferde çevrilen satır sayısı
CONTEXT_BEFORE = 6       # bağlam: önceki (çevrilmiş) satır sayısı
CONTEXT_AFTER = 3        # bağlam: sonraki (çevrilmemiş) satır sayısı
MAX_FAIL_RATIO = 0.03    # bundan fazla satır çevrilemezse uyarı verilir
REVIEW_DEFAULT = os.environ.get("SUBAI_REVIEW", "0") == "1"   # çeviri kontrol turu (benchmark sonucuna göre)

# Altyazı biçimi
MAX_LINE = 42
MAX_CHARS = 42         # tek satır: metin söylenmeden önce ekranda görünmesin (benchmark: en iyi senkron)
MAX_DUR = 4.0
MIN_DUR = 1.0
PAUSE_SPLIT = 0.5      # bu kadar sessizlikte altyazı satırı kesilir
READ_CPS = 17.0        # okuma hızı (karakter/sn)

LANG_NAMES = {
    "tr": "Turkish", "en": "English", "de": "German", "fr": "French", "es": "Spanish",
    "it": "Italian", "pt": "Portuguese", "ru": "Russian", "ja": "Japanese", "ko": "Korean",
    "zh": "Chinese", "ar": "Arabic", "nl": "Dutch", "pl": "Polish", "sv": "Swedish",
    "hi": "Hindi", "uk": "Ukrainian", "el": "Greek", "he": "Hebrew", "fa": "Persian",
}
ISO3_TO_2 = {
    "eng": "en", "tur": "tr", "deu": "de", "ger": "de", "fra": "fr", "fre": "fr", "spa": "es",
    "ita": "it", "por": "pt", "rus": "ru", "jpn": "ja", "kor": "ko", "zho": "zh", "chi": "zh",
    "ara": "ar", "nld": "nl", "dut": "nl", "pol": "pl", "swe": "sv", "hin": "hi", "ukr": "uk",
    "ell": "el", "gre": "el", "heb": "he", "fas": "fa", "per": "fa",
}


# ---------------------------------------------------------------------------
# Windows: cuBLAS / cuDNN DLL klasörlerini tanıt (pip veya NVIDIA kurulumu)
# ---------------------------------------------------------------------------
def _register_nvidia_dlls():
    if sys.platform != "win32":
        return
    dirs = []
    try:
        import site
        roots = list(site.getsitepackages()) + [site.getusersitepackages()]
    except Exception:
        roots = []
    roots += [p for p in sys.path if p]
    for root in roots:
        nv = Path(root) / "nvidia"
        if nv.is_dir():
            dirs += list(nv.glob("*/bin"))
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        dirs.append(Path(cuda_path) / "bin")
    cudnn_root = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA" / "CUDNN"
    if cudnn_root.is_dir():
        dirs += list(cudnn_root.glob("v*/bin/*")) + list(cudnn_root.glob("v*/bin"))
    for d in dirs:
        try:
            if not d.is_dir():
                continue
            if not (any(d.glob("cudnn*64_9.dll")) or any(d.glob("cublas64_12.dll"))):
                continue
            os.add_dll_directory(str(d))
            os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
        except Exception:
            pass


_register_nvidia_dlls()

from faster_whisper import WhisperModel  # noqa: E402
from tqdm import tqdm  # noqa: E402
from colorama import Fore, Style, init  # noqa: E402

init(autoreset=True)
logging.basicConfig(level=logging.INFO, format="%(message)s", handlers=[logging.StreamHandler(sys.stdout)])
logger = logging.getLogger(__name__)
logging.getLogger("faster_whisper").setLevel(logging.ERROR)


def info(msg):
    print(f"{Fore.CYAN}{msg}{Style.RESET_ALL}")


def ok(msg):
    print(f"{Fore.GREEN}{msg}{Style.RESET_ALL}")


def warn(msg):
    print(f"{Fore.YELLOW}{msg}{Style.RESET_ALL}")


def err(msg):
    print(f"{Fore.RED}{msg}{Style.RESET_ALL}")


def ask(prompt, default=""):
    v = input(prompt).strip()
    return v or default


# Proje klasöründeki ffmpeg/bin varsa PATH'e ekle (FFmpeg'i PATH'e kurmamış kullanıcılar için)
_FF_BIN = BASE_DIR / "ffmpeg" / "bin"
if _FF_BIN.is_dir():
    os.environ["PATH"] = str(_FF_BIN) + os.pathsep + os.environ.get("PATH", "")


class Cancelled(Exception):
    """Kullanıcı işi iptal etti."""


CANCEL = threading.Event()


EVENT_HOOK = None  # arayüz canlı önizleme için: EVENT_HOOK(tür, *veri)


def emit(kind, *data):
    if EVENT_HOOK:
        try:
            EVENT_HOOK(kind, *data)
        except Exception:
            pass


def check_cancel():
    if CANCEL.is_set():
        raise Cancelled("İşlem kullanıcı tarafından iptal edildi.")


def keep_awake(on=True):
    """Uzun işlemde Windows'un uykuya geçmesini engeller."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# ffprobe
# ---------------------------------------------------------------------------
def probe(video_path):
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=index,codec_type,codec_name,channels,width,height,color_transfer,pix_fmt"
         ":stream_disposition=attached_pic:stream_tags=language,title:format=duration",
         "-of", "json", str(video_path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        err("ffprobe başarısız (FFmpeg kurulu ve PATH'te mi?):\n" + r.stderr[-500:])
        sys.exit(1)
    d = json.loads(r.stdout)
    vids = [s for s in d.get("streams", []) if s.get("codec_type") == "video"]
    vn = next((k for k, s in enumerate(vids) if not (s.get("disposition") or {}).get("attached_pic")), 0)
    video = vids[vn] if vids else {}
    audios = []
    for s in d.get("streams", []):
        if s.get("codec_type") == "audio":
            tags = s.get("tags") or {}
            lang = (tags.get("language") or "").lower()
            audios.append({"n": len(audios), "lang": ISO3_TO_2.get(lang, lang[:2]), "lang_raw": lang,
                           "ch": int(s.get("channels") or 2), "codec": s.get("codec_name", "?"),
                           "title": tags.get("title", "")})
    try:
        duration = float((d.get("format") or {}).get("duration") or 0)
    except ValueError:
        duration = 0.0
    return {"duration": duration, "w": int(video.get("width") or 1920), "h": int(video.get("height") or 1080),
            "has_video": bool(video), "vn": vn, "audios": audios,
            "hdr": video.get("color_transfer") in ("smpte2084", "arib-std-b67")}


def choose_audio(audios, src):
    if not audios:
        err("Videoda ses akışı yok!")
        sys.exit(1)
    if len(audios) == 1:
        return 0
    default = 0
    if src:
        for a in audios:
            if a["lang"] == src[:2]:
                default = a["n"]
                break
    print(f"{Fore.CYAN}SES İZLERİ:{Style.RESET_ALL}")
    for a in audios:
        mark = " (önerilen)" if a["n"] == default else ""
        print(f"  [{a['n'] + 1}] {a['lang_raw'] or '??'} | {a['codec']} | {a['ch']} kanal | {a['title']}{mark}")
    c = ask(f"Ses izi [Enter = {default + 1}]: ", str(default + 1))
    try:
        n = int(c) - 1
        return n if 0 <= n < len(audios) else default
    except ValueError:
        return default


# ---------------------------------------------------------------------------
# Altyazı biçimlendirme (bölme, satır kırma, zamanlama)
# ---------------------------------------------------------------------------
def fmt_ts(seconds):
    ms = int(round(max(0.0, seconds) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def _split_points(text, parts):
    """Metni `parts` parçaya bölecek boşluk indekslerini döndürür (noktalama tercih edilir)."""
    cuts, prev, n = [], 0, len(text)
    for k in range(1, parts):
        ideal = round(k * n / parts)
        best, best_score = None, 1e9
        for s in range(max(prev + 1, ideal - 20), min(n - 1, ideal + 20) + 1):
            if text[s] != " ":
                continue
            score = abs(s - ideal)
            if text[s - 1] in ".!?…":
                score -= 12
            elif text[s - 1] in ",;:—-":
                score -= 6
            if score < best_score:
                best, best_score = s, score
        if best is None:
            sp = text.find(" ", max(prev + 1, ideal))
            if sp == -1:
                sp = text.rfind(" ", prev + 1, ideal)
            best = sp if sp != -1 else None
        if best is None:
            break
        cuts.append(best)
        prev = best
    return cuts


def wrap_lines(text):
    text = " ".join(text.split())
    if len(text) <= MAX_LINE:
        return text
    cut = _split_points(text, 2)
    if not cut:
        return text
    c = cut[0]
    return text[:c].strip() + "\n" + text[c:].strip()


class Speech:
    """VAD ile bulunan konuşma bölgeleri: altyazıyı gerçek konuşmaya oturtmak için."""

    def __init__(self, regions):
        self.r = sorted((float(a), float(b)) for a, b in (regions or []))
        self.starts = [a for a, _ in self.r]

    def overlap(self, a, b):
        i = max(0, bisect.bisect_right(self.starts, a) - 1)
        tot = 0.0
        while i < len(self.r) and self.r[i][0] < b:
            tot += max(0.0, min(b, self.r[i][1]) - max(a, self.r[i][0]))
            i += 1
        return tot

    def snap(self, a, b):
        """Başlangıç sessizliğe düşmüşse ilk konuşma anına; bitiş konuşma bittikten çok sonraysa konuşma sonuna çeker."""
        if not self.r:
            return a, b
        i = bisect.bisect_right(self.starts, a) - 1
        inside = i >= 0 and self.r[i][0] - 0.1 <= a <= self.r[i][1] + 0.1
        if not inside:
            j = bisect.bisect_left(self.starts, a)
            if j < len(self.r) and self.r[j][0] < b:
                a = self.r[j][0]
        k = bisect.bisect_left(self.starts, b) - 1
        if k >= 0 and self.r[k][0] >= a - 0.1 and b > self.r[k][1] + 0.3:
            b = max(a + 0.3, self.r[k][1] + 0.15)
        return a, b


def _wtext(ws):
    return "".join(w[2] for w in ws).strip()


SENT_END = ".?!…"
CLAUSE_END = ",;:—"
CONJ = {"and", "but", "or", "so", "because", "if", "when", "that", "which", "who", "then", "to", "while",
        "ve", "ama", "fakat", "çünkü", "eğer", "ki", "veya", "yoksa"}


def _best_split(ws):
    """Uzun grubu nereden bölelim? Konuşmadaki duraklama + noktalama + bağlaç + denge puanı."""
    n = len(ws)
    if n < 2:
        return 0
    total = len(_wtext(ws)) or 1
    best, best_score = n - 2, -1e9
    for i in range(max(0, n // 3 - 1), n - 1):
        left = _wtext(ws[:i + 1])
        if len(left) > MAX_CHARS:
            break
        gap = ws[i + 1][0] - ws[i][1]
        end = ws[i][2].rstrip()[-1:]
        nxt = ws[i + 1][2].strip().lower().strip(",.!?;:")
        score = 2.0 * gap + (1.0 if end in SENT_END else 0.6 if end in CLAUSE_END else 0.0) \
            + (0.4 if nxt in CONJ else 0.0) - 0.8 * abs(len(left) / total - 0.5)
        if score > best_score:
            best, best_score = i, score
    return best


def words_to_cues(segments, speech=None):
    """Altyazı satırlarını kelime zaman damgalarından kurar.

    Satır şu durumlarda kesilir: konuşmada duraklama, cümle sonu, karakter/süre sınırı (sınırda en doğal
    noktadan: duraklama, noktalama, bağlaç). Kısa satırlar = metin söylenmeden önce ekranda görünmez.
    """
    words = []
    for s in segments:
        for w in s.get("words") or []:
            st, en, tx = w
            if tx.strip():
                words.append((float(st), float(en), tx))
    groups, cur = [], []
    for w in words:
        if cur:
            gap = w[0] - cur[-1][1]
            cur_t = _wtext(cur)
            short = len(cur_t) < 8  # "Okay." "No." gibi çok kısa cümleler sonrakiyle birleşebilir
            if gap >= PAUSE_SPLIT or (cur_t[-1:] in SENT_END and not (short and gap < 0.3)):
                groups.append(cur)
                cur = []
        cur.append(w)
        while len(cur) > 1 and (len(_wtext(cur)) > MAX_CHARS or cur[-1][1] - cur[0][0] > MAX_DUR):
            k = _best_split(cur)
            groups.append(cur[:k + 1])
            cur = cur[k + 1:]
    if cur:
        groups.append(cur)

    # 1-2 kelimelik yarım parçaları ("Why do", yanlış zamanlanmış tek "I") sonraki satıra ekle
    merged, i = [], 0
    while i < len(groups):
        g = groups[i]
        if i + 1 < len(groups) and len(g) <= 2 and _wtext(g)[-1:] not in SENT_END \
                and len(_wtext(g)) + len(_wtext(groups[i + 1])) <= MAX_CHARS + 10:
            gap = groups[i + 1][0][0] - g[-1][1]
            if gap <= 1.5:
                groups[i + 1] = g + groups[i + 1]
                i += 1
                continue
            if gap <= 4.0:  # büyük ihtimalle yanlış zaman damgası: sonraki satırın zamanını kullan
                s0 = groups[i + 1][0][0]
                groups[i + 1] = [(s0, s0, x[2]) for x in g] + groups[i + 1]
                i += 1
                continue
        merged.append(g)
        i += 1

    sp = Speech(speech) if speech else None
    cues = []
    for g in merged:
        text = clean_text(_wtext(g))
        if not text:
            continue
        a, b = g[0][0], g[-1][1]
        if sp:
            a, b = sp.snap(a, b)
            if sp.overlap(a, b) < 0.1:  # konuşma yok: müzik/efekt üzerine uydurulmuş metin
                continue
        cues.append({"start": round(a, 3), "end": round(b, 3), "text": text})
    return cues


def finalize_cues(items):
    """Okunabilir süre (en az 1 sn, ~17 karakter/sn), kısa kuyruk (en fazla +1.5 sn), çakışma yok."""
    items = sorted(items, key=lambda x: x[0])
    out = []
    for i, (a, b, t) in enumerate(items):
        e = max(b + 0.2, a + max(MIN_DUR, len(t) / READ_CPS))
        e = max(min(e, b + 1.5), a + 0.5)
        if i + 1 < len(items):
            e = min(e, items[i + 1][0] - 0.05)  # asla bir sonrakiyle çakışmasın
        out.append((a, max(e, a + 0.1), t))
    # Okunamayacak kadar kısa kalan satırları (<0.6 sn) komşusuyla birleştir
    merged = []
    for a, e, t in out:
        if merged and (e - a < 0.6 or merged[-1][1] - merged[-1][0] < 0.6) and a - merged[-1][1] <= 0.3 \
                and len(merged[-1][2]) + len(t) <= 2 * MAX_LINE + 10:
            pa, _, pt = merged[-1]
            merged[-1] = (pa, e, pt + " " + t)
        else:
            merged.append((a, e, t))
    return merged


def write_srt(cues, path, key="text"):
    items = [(c["start"], c["end"], c.get(key) or "") for c in cues if (c.get(key) or "").strip()]
    final = finalize_cues(items)
    with open(path, "w", encoding="utf-8-sig") as f:  # BOM: VLC ve Windows Türkçe karakterleri doğru okur
        for i, (a, b, t) in enumerate(final, 1):
            f.write(f"{i}\n{fmt_ts(a)} --> {fmt_ts(b)}\n{wrap_lines(t)}\n\n")
    return final


# ---------------------------------------------------------------------------
# Metin temizleme
# ---------------------------------------------------------------------------
HALLUCINATION_RE = re.compile(
    r"amara\.org|subtitles? by|altyaz[ıi]\s+m\.k\.|thanks? for watching|izlediğiniz için teşekkür",
    re.IGNORECASE,
)


def clean_text(text):
    text = re.sub(r"[\(\[\{].*?[\)\]\}]", "", text)
    text = re.sub(r"[🎵🎼🎶🎸🎹🎺📢♪♫]", "", text)
    text = " ".join(text.split()).strip()
    if HALLUCINATION_RE.search(text):
        return ""
    return text


def dedupe(segs):
    """Whisper'ın takıldığı tekrar döngülerini (aynı satırın ardı ardına 3+ kez gelmesi) temizler."""
    out, run = [], 0
    for s in segs:
        if out and s["text"].strip().lower() == out[-1]["text"].strip().lower():
            run += 1
            if run >= 2:
                continue
        else:
            run = 0
        out.append(s)
    return out


# ---------------------------------------------------------------------------
# Ses çıkarma
# ---------------------------------------------------------------------------
def extract_audio(video_path, audio_path, audio_n, channels, limit=None):
    info("Ses çıkarılıyor...")
    base = ["ffmpeg", "-hide_banner"] + (["-t", str(limit)] if limit else []) + \
           ["-i", str(video_path), "-map", f"0:a:{audio_n}", "-vn"]
    tail = ["-ac", "1", "-ar", "16000", str(audio_path), "-y"]
    if channels >= 6:
        # 5.1/7.1: diyalog ağırlıklı olarak center (FC) kanalındadır
        af = "pan=mono|c0=FC,highpass=f=100,lowpass=f=7500,dynaudnorm"
    else:
        af = "highpass=f=80,lowpass=f=7500,dynaudnorm"
    r = subprocess.run(base + ["-af", af] + tail, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0 and channels >= 6:
        warn("Center kanal filtresi başarısız, standart karışıma dönülüyor...")
        r = subprocess.run(base + tail, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0 or not audio_path.exists():
        err("Ses çıkarılamadı:\n" + r.stderr[-1200:])
        sys.exit(1)


# ---------------------------------------------------------------------------
# Whisper
# ---------------------------------------------------------------------------
def cuda_count():
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count()
    except Exception:
        return 0


class Transcriber:
    """Whisper sarmalayıcı.

    compute_type: GPU'da float16 (en doğru) veya int8_float16 (~yarı VRAM); CPU'da int8.
    batch_size > 0: faster-whisper'ın BatchedInferencePipeline'ı (aynı modelle birkaç kat hızlı).
    """

    def __init__(self, model_size, use_gpu, compute_type="float16", allow_cpu_fallback=False, batch_size=0):
        self.model, self.device, self.model_size, self.pipe = None, "cpu", model_size, None
        self.batch_size = int(batch_size or 0)
        if use_gpu:
            print(f"{Fore.CYAN}Model yükleniyor ({model_size}, {compute_type}) - GPU...{Style.RESET_ALL}")
            try:
                m = WhisperModel(model_size, device="cuda", compute_type=compute_type)
                self._warmup(m)  # DLL hataları genelde ilk çalıştırmada ortaya çıkar
                self.model, self.device = m, "cuda"
            except Exception as e:
                if not allow_cpu_fallback:
                    raise RuntimeError(str(e))
                err(f"GPU başlatılamadı: {str(e)[:300]}")
        if self.model is None:
            print(f"{Fore.CYAN}Model yükleniyor ({model_size}, int8) - CPU...{Style.RESET_ALL}")
            self.model = WhisperModel(model_size, device="cpu", compute_type="int8",
                                      cpu_threads=min(os.cpu_count() or 4, 16))
        if self.batch_size > 0:
            from faster_whisper import BatchedInferencePipeline
            self.pipe = BatchedInferencePipeline(model=self.model)
        mode = f", batch={self.batch_size}" if self.pipe else ""
        ok(f"Whisper hazır: {model_size} / {self.device.upper()}{mode}")

    @staticmethod
    def _warmup(m):
        import numpy as np
        segs, _ = m.transcribe(np.zeros(16000, dtype="float32"), beam_size=1)
        list(segs)

    def detect_language(self, audio):
        """Filmin başındaki müzik/sessizlik yanıltmasın diye birden çok konuşma noktasından dil tespiti."""
        try:
            lang, prob, _ = self.model.detect_language(audio, vad_filter=True, language_detection_segments=6)
            print(f"Dil tespiti: {Fore.MAGENTA}{lang.upper()}{Style.RESET_ALL} (güven: {prob:.2f})")
            return lang
        except Exception as e:
            warn(f"Çoklu dil tespiti kullanılamadı ({str(e)[:80]}); otomatik algılamaya bırakılıyor.")
        return None

    def transcribe(self, audio_path, language=None, names=None):
        from faster_whisper import decode_audio
        from faster_whisper.vad import get_speech_timestamps, VadOptions

        audio = decode_audio(str(audio_path), sampling_rate=16000)
        if not language:
            language = self.detect_language(audio)
        info("Konuşma bölgeleri tespit ediliyor (VAD)...")
        sp = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=300, speech_pad_ms=0))
        speech = [[round(x["start"] / 16000, 3), round(x["end"] / 16000, 3)] for x in sp]

        prompt = ("Names and terms: " + ", ".join(names[:40]) + ".") if names else None
        print(f"{Fore.YELLOW}Transkript çıkarılıyor... (dil: {language or 'otomatik'}){Style.RESET_ALL}")
        # without_timestamps=False: batched mod aksi halde 30 sn'lik pencerede ilk cümlelerden sonra durup
        # konuşmanın kalanını atabiliyor (Türkçe testte görüldü)
        extra = {"batch_size": self.batch_size, "without_timestamps": False} if self.pipe else {}
        segments, inf = (self.pipe or self.model).transcribe(
            audio,
            **extra,
            beam_size=5,
            task="transcribe",
            language=language,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500, speech_pad_ms=200),
            initial_prompt=prompt,
            condition_on_previous_text=False,
            word_timestamps=True,
            hallucination_silence_threshold=2.0,
        )
        print(f"Dil: {Fore.MAGENTA}{inf.language.upper()}{Style.RESET_ALL} | Süre: {inf.duration:.0f}s")
        emit("timeline", inf.duration, speech)
        out = []
        with tqdm(total=inf.duration, unit="s", desc="Transkript", ncols=80,
                  bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]") as pbar:
            for seg in segments:
                check_cancel()
                text = seg.text.strip()
                if text and not HALLUCINATION_RE.search(text):
                    words = [[round(w.start, 3), round(w.end, 3), w.word] for w in (seg.words or [])]
                    if not words:
                        words = [[round(seg.start, 3), round(seg.end, 3), " " + text]]
                    out.append({"start": round(seg.start, 3), "end": round(seg.end, 3), "text": text, "words": words})
                    emit("seg", words[0][0], words[-1][1], text)
                step = min(seg.end, inf.duration) - pbar.n
                if step > 0:
                    pbar.update(step)
            if pbar.n < inf.duration:
                pbar.update(inf.duration - pbar.n)
        return {"version": 2, "model": self.model_size, "language": inf.language, "duration": inf.duration,
                "segments": dedupe(out), "speech": speech}


# ---------------------------------------------------------------------------
# Çeviri (Ollama, yerel LLM)
# ---------------------------------------------------------------------------
_OLLAMA_TRIED = False


def ensure_ollama(url=None, wait=25):
    """Ollama kurulu ama kapalıysa arka planda başlatır (Windows'ta pencere açmadan). Ulaşılabiliyorsa True."""
    global _OLLAMA_TRIED
    import shutil
    base = (url or OLLAMA_URL).rstrip("/")

    def up():
        try:
            with urllib.request.urlopen(base + "/api/tags", timeout=3):
                return True
        except Exception:
            return False
    if up():
        return True
    if _OLLAMA_TRIED or not any(h in base for h in ("localhost", "127.0.0.1")):
        return False
    _OLLAMA_TRIED = True
    exe = shutil.which("ollama")
    if not exe and os.name == "nt":
        for c in (Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe",
                  Path(os.environ.get("ProgramFiles", "")) / "Ollama" / "ollama.exe"):
            if c.is_file():
                exe = str(c)
                break
    if not exe:
        return False
    try:
        flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
        subprocess.Popen([exe, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         stdin=subprocess.DEVNULL, creationflags=flags)
    except Exception:
        return False
    t = time.time()
    while time.time() - t < wait:
        time.sleep(1)
        if up():
            return True
    return False


def unload_llm(model, url=None):
    """İş bitince çeviri modelini ekran kartı belleğinden boşaltır (Ollama normalde 30 dk tutar)."""
    if not model:
        return
    try:
        body = json.dumps({"model": model, "keep_alive": 0}).encode("utf-8")
        req = urllib.request.Request((url or OLLAMA_URL).rstrip("/") + "/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10).read()
    except Exception:
        pass


class TranslationAbort(Exception):
    pass


def ollama_chat(url, model, system, user, json_mode=True, timeout=900, keep_alive="30m",
                temperature=0.0, retries=3):
    payload = {
        "model": model, "stream": False, "keep_alive": keep_alive,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "options": {"temperature": temperature, "seed": 42, "num_ctx": 4096},
    }
    if json_mode:
        payload["format"] = "json"
    if "qwen3" in model.lower():
        payload["think"] = False  # düşünme modu çeviriyi gereksiz yavaşlatır
    data = json.dumps(payload).encode("utf-8")
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url.rstrip("/") + "/api/chat", data=data,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))["message"]["content"]
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            last = e
            time.sleep(5 * (attempt + 1))
    raise last


def parse_json(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None


def load_global_glossary():
    """BASE_DIR/glossary.txt: 'Kaynak = Hedef' satırları veya sadece değişmeyecek isimler."""
    names, terms = [], {}
    p = BASE_DIR / "glossary.txt"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                a, b = line.split("=", 1)
                if a.strip() and b.strip():
                    terms[a.strip()] = b.strip()
            else:
                names.append(line)
    return names, terms


def sample_text(segs, limit=12000, chunks=20):
    full = " / ".join(s["text"] for s in segs)
    if len(full) <= limit:
        return full
    size = limit // chunks
    step = (len(full) - size) / (chunks - 1)
    return " [...] ".join(full[int(i * step): int(i * step) + size] for i in range(chunks))


def group_sentences(cues, max_cues=4, max_chars=220, max_gap=1.5):
    """Ardışık altyazı satırlarını cümle birimlerine toplar (indeks listeleri)."""
    units, cur = [], []
    for i, c in enumerate(cues):
        if cur:
            prev = cues[cur[-1]]
            size = sum(len(cues[j]["text"]) for j in cur) + len(c["text"])
            if (prev["text"].rstrip()[-1:] in SENT_END or c["start"] - prev["end"] > max_gap
                    or len(cur) >= max_cues or size > max_chars):
                units.append(cur)
                cur = []
        cur.append(i)
    if cur:
        units.append(cur)
    return units


def split_by_ratio(text, weights):
    """Çevrilmiş cümleyi, orijinal satırların uzunluk oranına göre kelime sınırlarından parçalar."""
    k = len(weights)
    words = text.split()
    if k == 1:
        return [text.strip()]
    if len(words) <= k:
        return words + [""] * (k - len(words))
    ends, pos = [], 0
    for w in words:
        pos += len(w) + 1
        ends.append(pos - 1)
    total, acc, prev, cuts = sum(weights) or 1, 0, 0, []
    for b in range(k - 1):
        acc += weights[b]
        target = ends[-1] * acc / total
        best, best_score = prev, 1e9
        for wi in range(prev, len(words) - (k - 1 - b)):
            score = abs(ends[wi] - target) - (6 if words[wi][-1:] in ",;:.!?…" else 0)
            if score < best_score:
                best, best_score = wi, score
        cuts.append(best)
        prev = best + 1
    parts, start = [], 0
    for c in cuts:
        parts.append(" ".join(words[start:c + 1]))
        start = c + 1
    parts.append(" ".join(words[start:]))
    return parts


class Translator:
    def __init__(self, url=OLLAMA_URL, model=OLLAMA_MODEL, review=None):
        self.url, self.model = url, model
        self.failed_idx = set()
        self.conn_errors = 0
        self.review_enabled = REVIEW_DEFAULT if review is None else bool(review)
        self.review_changed = 0

    def check(self):
        ensure_ollama(self.url)
        try:
            with urllib.request.urlopen(self.url.rstrip("/") + "/api/tags", timeout=5) as r:
                installed = [m["name"] for m in json.loads(r.read().decode("utf-8")).get("models", [])]
        except Exception:
            err("Ollama'ya ulaşılamadı (" + self.url + "). Ollama uygulaması açık mı?")
            return False
        if any(n == self.model or n == self.model + ":latest" or n.split(":")[0] == self.model for n in installed):
            return True
        if not installed:
            err(f"Ollama'da hiç model yok. Çalıştır: ollama pull {self.model}")
            return False
        warn(f"'{self.model}' kurulu değil. Kurulu modeller:")
        for i, n in enumerate(installed, 1):
            print(f"  {i}. {n}")
        print(f"  (Önerilen: ollama pull {self.model})")
        c = ask("Model numarası (Enter = çeviriyi atla): ")
        if c.isdigit() and 1 <= int(c) <= len(installed):
            self.model = installed[int(c) - 1]
            return True
        return False

    def smoke_test(self, tgt):
        """Modelin JSON biçimini ve hedef dili gerçekten üretebildiğini baştan doğrular."""
        tn = LANG_NAMES.get(tgt, tgt)
        system = (f"Translate subtitle lines to {tn}. Return exactly one translation per input line. "
                  'Output JSON only: {"translations": ["...", "..."]}')
        try:
            res = parse_json(ollama_chat(self.url, self.model, system,
                                         'Translate these 2 lines:\n["Where are you going?", "I will be back soon."]',
                                         keep_alive="0", retries=2))
        except Exception as e:
            err(f"Model testi başarısız: {str(e)[:200]}")
            return False
        tr = res.get("translations") if isinstance(res, dict) else None
        if isinstance(tr, list) and len(tr) == 2 and all(isinstance(x, str) and x.strip() for x in tr):
            ok(f"Çeviri modeli hazır: {self.model}  (örnek: {tr[0]!r})")
            return True
        err("Model beklenen JSON biçiminde cevap vermedi; farklı bir model seç.")
        return False

    # -- film sözlüğü ------------------------------------------------------
    def build_context(self, segs, src, tgt, path):
        ctx = None
        if path.exists():
            try:
                ctx = json.loads(path.read_text(encoding="utf-8"))
                ok(f"Mevcut sözlük kullanılıyor: {path.name}")
            except Exception:
                ctx = None
        if ctx is None:
            info("Film analiz ediliyor (isimler, terimler, hitap şekli)...")
            sn, tn = LANG_NAMES.get(src, src), LANG_NAMES.get(tgt, tgt)
            user = (
                f"Below is a sample of subtitle dialogue ({sn}). Prepare a translation guide into {tn}. "
                "Return JSON with exactly these keys:\n"
                '"synopsis": 2-3 sentences on setting, genre and tone;\n'
                '"names": list of character and place names that must be spelled consistently;\n'
                f'"terms": object mapping recurring special terms, titles, ranks or jargon to ONE fixed {tn} rendering;\n'
                f'"register": "informal" or "formal" (how characters mostly address each other in {tn});\n\n'
                f"Dialogue sample:\n{sample_text(segs)}"
            )
            res = None
            try:
                res = parse_json(ollama_chat(self.url, self.model,
                                             "You analyze dialogue to prepare translations. Reply with JSON only.", user))
            except Exception as e:
                warn(f"Analiz başarısız: {str(e)[:200]}")
            res = res if isinstance(res, dict) else {}
            names = res.get("names") if isinstance(res.get("names"), list) else []
            terms = res.get("terms") if isinstance(res.get("terms"), dict) else {}
            ctx = {
                "synopsis": str(res.get("synopsis", ""))[:600],
                "register": "formal" if str(res.get("register", "")).lower() == "formal" else "informal",
                "names": [str(n) for n in names][:60],
                "terms": {str(k): str(v) for k, v in terms.items()},
            }
        gnames, gterms = load_global_glossary()
        for n in gnames:
            if n not in ctx["names"]:
                ctx["names"].append(n)
        ctx["terms"].update(gterms)
        try:
            path.write_text(json.dumps(ctx, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
        return ctx

    # -- çeviri ------------------------------------------------------------
    def _system(self, src, tgt, ctx):
        sn, tn = LANG_NAMES.get(src, src), LANG_NAMES.get(tgt, tgt)
        terms = "\n".join(f"- {k} => {v}" for k, v in ctx["terms"].items()) or "(none)"
        names = ", ".join(ctx["names"]) or "(none)"
        extra = ""
        if tgt == "tr":
            extra = ("\n- Use natural, spoken Turkish. Address people consistently: "
                     + ("'sen' (informal)" if ctx["register"] == "informal" else "'siz' (formal)")
                     + " unless the scene clearly requires otherwise.")
        return (
            f"You are a professional subtitle translator. Translate movie dialogue from {sn} to {tn}.\n"
            f"Story context: {ctx.get('synopsis') or '(unknown)'}\n"
            f"Names (keep spelling unchanged unless glossary says otherwise): {names}\n"
            f"Glossary (ALWAYS use exactly these translations):\n{terms}\n\n"
            "Rules:\n"
            "- Input is a JSON list of subtitle lines. Return exactly one translation per line, same order. "
            "Never merge, split, skip or add lines.\n"
            "- Keep it concise and natural like spoken dialogue; preserve tone, humor and profanity level.\n"
            "- A line may be the middle of a sentence; use the context lines so wording stays consistent.\n"
            "- Translate recurring terms the same way every time.\n"
            f"- No explanations or notes.{extra}\n"
            'Output JSON only: {"translations": ["...", "..."]}'
        )

    def _call(self, system, segs, out, i, j, temp=0.0):
        before = [{"src": segs[k]["text"], "tgt": out[k]}
                  for k in range(max(0, i - CONTEXT_BEFORE), i) if out[k]]
        after = [s["text"] for s in segs[j:j + CONTEXT_AFTER]]
        lines = [s["text"] for s in segs[i:j]]
        user = (
            "Previous lines with their final translations (context only):\n"
            f"{json.dumps(before, ensure_ascii=False)}\n"
            "Upcoming lines (context only, do NOT translate):\n"
            f"{json.dumps(after, ensure_ascii=False)}\n\n"
            f"Translate these {len(lines)} lines:\n{json.dumps(lines, ensure_ascii=False)}"
        )
        try:
            raw = ollama_chat(self.url, self.model, system, user, temperature=temp)
            self.conn_errors = 0
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            self.conn_errors += 1
            warn(f"Ollama bağlantı hatası ({self.conn_errors}/3): {str(e)[:120]}")
            if self.conn_errors >= 3:
                raise TranslationAbort(str(e))
            return None
        res = parse_json(raw)
        tr = res.get("translations") if isinstance(res, dict) else None
        if isinstance(tr, list) and len(tr) == len(lines) and all(isinstance(x, str) and x.strip() for x in tr):
            return [" ".join(x.split()) for x in tr]
        return None

    def _range(self, system, segs, out, i, j):
        res = self._call(system, segs, out, i, j)
        if res is not None:
            out[i:j] = res
            return
        if j - i > 1:
            mid = (i + j) // 2
            self._range(system, segs, out, i, mid)
            self._range(system, segs, out, mid, j)
            return
        res = self._call(system, segs, out, i, j, temp=0.4)  # tek satır: farklı sıcaklıkla bir şans daha
        if res is not None:
            out[i] = res[0]
        else:
            out[i] = segs[i]["text"]  # son çare: kaynak metni koru, sonra kontrol turunda tekrar denenecek
            self.failed_idx.add(i)

    def translate(self, cues, src, tgt, ctx, cache_path):
        """Cümle bazlı çeviri: kısa altyazı satırları cümle olarak birleştirilip çevrilir,
        çeviri aynı satırlara (aynı zamanlara) orijinal uzunluk oranıyla geri dağıtılır.
        Böylece senkron korunur, Türkçe cümle parçalanmaz (fiil sonda kalır)."""
        units = group_sentences(cues)
        useg = [{"text": " ".join(cues[i]["text"] for i in u)} for u in units]
        self._translate_units(useg, src, tgt, ctx, cache_path)
        if self.review_enabled:
            self.review(useg, src, tgt, ctx, cache_path.with_name(cache_path.stem + ".review.json"))
        for u, us in zip(units, useg):
            parts = split_by_ratio(us.get("tr") or "", [len(cues[i]["text"]) for i in u])
            for i, part in zip(u, parts):
                cues[i]["tr"] = part
        self.n_units = len(units)
        self._consistency_report(useg, ctx)  # cümle düzeyinde: terim komşu satıra kaysa da doğru
        return cues

    def _translate_units(self, segs, src, tgt, ctx, cache_path):
        system = self._system(src, tgt, ctx)
        blob = "\n".join(s["text"] for s in segs) + tgt + self.model + json.dumps(ctx, sort_keys=True, ensure_ascii=False)
        fp = hashlib.md5(blob.encode("utf-8")).hexdigest()
        out = [None] * len(segs)
        if cache_path.exists():
            try:
                d = json.loads(cache_path.read_text(encoding="utf-8"))
                if d.get("fp") == fp and len(d.get("out", [])) == len(segs):
                    out = d["out"]
                    done = sum(1 for x in out if x is not None)
                    ok(f"Önceki çeviri ilerlemesi bulundu: {done}/{len(segs)} satır, devam ediliyor.")
            except Exception:
                pass

        def save():
            tmp = cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"fp": fp, "out": out}, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, cache_path)

        info(f"Çeviriliyor ({LANG_NAMES.get(src, src)} -> {LANG_NAMES.get(tgt, tgt)}, model: {self.model})...")
        with tqdm(total=len(segs), unit="satır", desc="Çeviri", ncols=80,
                  bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]") as pbar:
            i = 0
            while i < len(segs):
                check_cancel()
                j = min(i + BATCH_SIZE, len(segs))
                if all(x is not None for x in out[i:j]):
                    pbar.update(j - i)
                    i = j
                    continue
                try:
                    self._range(system, segs, out, i, j)
                except TranslationAbort:
                    save()
                    raise
                save()
                emit("tr", segs[j - 1]["text"], out[j - 1])
                pbar.update(j - i)
                i = j

        # Kontrol turu: kaynakla birebir aynı kalan (çevrilmemiş görünen) satırları tekrar dene
        suspects = {k for k, (s, t) in enumerate(zip(segs, out))
                    if t and t.strip().lower() == s["text"].strip().lower()
                    and len(s["text"]) > 12 and " " in s["text"].strip()}
        suspects |= self.failed_idx
        if suspects:
            todo = sorted(suspects)[:200]
            info(f"Kontrol turu: {len(todo)} şüpheli satır yeniden deneniyor...")
            for k in todo:
                try:
                    res = self._call(system, segs, out, k, k + 1, temp=0.3)
                except TranslationAbort:
                    save()
                    raise
                if res and res[0].strip().lower() != segs[k]["text"].strip().lower():
                    out[k] = res[0]
                    self.failed_idx.discard(k)
            save()
        if self.failed_idx:
            warn(f"{len(self.failed_idx)} satır çevrilemedi, kaynak metin bırakıldı.")
        for s, t in zip(segs, out):
            s["tr"] = t
        return segs

    # -- ikinci tur: düzeltme -----------------------------------------------
    def review(self, useg, src, tgt, ctx, cache_path):
        """Taslak çeviriyi kaynakla karşılaştırıp yalnızca hatalı cümleleri düzeltir (anlam, kelime seçimi,
        dil bilgisi, terim tutarlılığı). Doğru cümleler aynen kalır."""
        sn, tn = LANG_NAMES.get(src, src), LANG_NAMES.get(tgt, tgt)
        terms = "\n".join(f"- {k} => {v}" for k, v in ctx["terms"].items()) or "(none)"
        system = (
            f"You are a senior subtitle editor checking a {sn} to {tn} translation.\n"
            f"Story context: {ctx.get('synopsis') or '(unknown)'}\n"
            f"Names: {', '.join(ctx['names']) or '(none)'}\nGlossary (must be used):\n{terms}\n\n"
            "For each item you get the source sentence and a draft translation. Fix ONLY real errors: wrong meaning, "
            "wrong word choice for this context, missing or added meaning, grammar mistakes, unnatural phrasing, "
            "names/terms not matching the glossary. If a draft is correct, return it unchanged. Keep subtitles "
            "concise. Return exactly one translation per item, same order.\n"
            'Output JSON only: {"translations": ["...", "..."]}'
        )
        blob = json.dumps([u.get("tr") for u in useg], ensure_ascii=False) + system + self.model
        fp = hashlib.md5(blob.encode("utf-8")).hexdigest()
        done = {}
        if cache_path.exists():
            try:
                d = json.loads(cache_path.read_text(encoding="utf-8"))
                if d.get("fp") == fp:
                    done = {int(k): v for k, v in d.get("out", {}).items()}
            except Exception:
                done = {}

        def save():
            tmp = cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"fp": fp, "out": done}, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, cache_path)

        info(f"Çeviri kontrol ediliyor ({self.model})...")
        size = 15
        with tqdm(total=len(useg), unit="cümle", desc="Kontrol", ncols=80) as pbar:
            for i in range(0, len(useg), size):
                check_cancel()
                j = min(i + size, len(useg))
                if all(k in done for k in range(i, j)):
                    pbar.update(j - i)
                    continue
                items = [{"src": useg[k]["text"], "draft": useg[k].get("tr") or ""} for k in range(i, j)]
                res = None
                try:
                    raw = ollama_chat(self.url, self.model, system,
                                      f"Check these {len(items)} items:\n{json.dumps(items, ensure_ascii=False)}")
                    res = parse_json(raw)
                except (urllib.error.URLError, OSError, TimeoutError) as e:
                    warn(f"Kontrol turu atlandı (Ollama hatası: {str(e)[:80]}).")
                    break
                tr = res.get("translations") if isinstance(res, dict) else None
                ok_batch = isinstance(tr, list) and len(tr) == len(items)
                for k in range(i, j):
                    draft = useg[k].get("tr") or ""
                    new = " ".join(str(tr[k - i]).split()) if ok_batch and isinstance(tr[k - i], str) else draft
                    # güvenlik: boş ya da uzunluğu çok değişen düzeltmeyi kabul etme
                    if not new or not (0.4 <= len(new) / max(len(draft), 1) <= 2.2):
                        new = draft
                    done[k] = new
                save()
                pbar.update(j - i)
        changed = 0
        for k, u in enumerate(useg):
            if k in done and done[k] != (u.get("tr") or ""):
                u["tr"] = done[k]
                changed += 1
        self.review_changed = changed
        print(f"Kontrol turu: {changed}/{len(useg)} cümle düzeltildi.")

    @staticmethod
    def _consistency_report(segs, ctx):
        issues = []
        for src_term, tgt_term in ctx["terms"].items():
            a, b = src_term.lower(), tgt_term.lower()
            for k, s in enumerate(segs):
                if a in s["text"].lower() and b not in (s.get("tr") or "").lower():
                    issues.append((k + 1, src_term, tgt_term))
        if issues:
            warn(f"Sözlükle uyuşmayan {len(issues)} olası satır (ilk 5):")
            for k, a, b in issues[:5]:
                print(f"  #{k}: '{a}' -> '{b}' bekleniyordu")


# ---------------------------------------------------------------------------
# Videoya gömme (isteğe bağlı)
# ---------------------------------------------------------------------------
VENC = {
    "nvenc": ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "21", "-b:v", "0", "-profile:v", "high"],
    "x264": ["-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-profile:v", "high"],
}
AENC = {"copy": ["-c:a", "copy"], "aac": ["-c:a", "aac", "-b:a", "256k"]}
ASS_NAME = "_burn.ass"
# HDR (PQ/HLG) -> SDR: yapılmazsa gömülü videoda renkler soluk/gri görünür
TONEMAP = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=hable:desat=0,"
           "zscale=t=bt709:m=bt709:r=tv,")


def ass_ts(t):
    cs = int(round(max(0.0, t) * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02}:{s:02}.{cs:02}"


def write_ass(final, path, w, h, scale=1.0):
    """final: write_srt'nin döndürdüğü (başlangıç, bitiş, metin) listesi. Yazı boyutu görüntü yüksekliğine göre."""
    fs = max(14, round(h * 0.046 * scale))
    outline = max(1, round(fs / 18))
    shadow = max(0, round(fs / 30))
    mv = round(h * 0.05)
    ml = round(w * 0.06)
    head = (
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {w}\nPlayResY: {h}\nWrapStyle: 2\nScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
        "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,Arial,{fs},&H00FFFFFF,&H000000FF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,"
        f"{outline},{shadow},2,{ml},{ml},{mv},1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(head)
        for a, b, t in final:
            txt = wrap_lines(t).replace("{", "(").replace("}", ")").replace("\n", "\\N")
            f.write(f"Dialogue: 0,{ass_ts(a)},{ass_ts(b)},Default,,0,0,0,,{txt}\n")


def burn_cmd(video, out, meta, audio_n, venc, amode, tonemap=False, limit=None):
    vf = (TONEMAP if tonemap else "") + f"ass={ASS_NAME},format=yuv420p"
    cmd = ["ffmpeg", "-hide_banner", "-y"]
    if limit:
        cmd += ["-t", str(limit)]
    cmd += ["-i", str(video), "-map", f"0:v:{meta.get('vn', 0)}"]
    if meta.get("audios"):
        cmd += ["-map", f"0:a:{audio_n}"]
    cmd += ["-vf", vf, *VENC[venc]]
    if meta.get("audios"):
        cmd += AENC[amode]
    cmd += ["-sn", "-dn", "-map_chapters", "-1", "-movflags", "+faststart", str(out)]
    return cmd


def run_ffmpeg(cmd, duration=None, desc="Gömme"):
    """ffmpeg'i ilerleme çubuğuyla çalıştırır (iptal edilebilir). (returncode, hata_özeti) döndürür."""
    full = [cmd[0], "-progress", "pipe:1", "-nostats"] + cmd[1:]
    log = OUTPUT_DIR / "_ffmpeg.log"
    cancelled = False
    with open(log, "w", encoding="utf-8", errors="replace") as lf:
        p = subprocess.Popen(full, stdout=subprocess.PIPE, stderr=lf, text=True, encoding="utf-8", errors="replace", cwd=str(OUTPUT_DIR))
        pbar = tqdm(total=duration, unit="s", desc=desc, ncols=80,
                    bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]") if duration else None
        for line in p.stdout:
            if CANCEL.is_set():
                p.kill()
                cancelled = True
                break
            if pbar and (line.startswith("out_time_us=") or line.startswith("out_time_ms=")):
                try:
                    cur = int(line.split("=", 1)[1]) / 1_000_000
                except ValueError:
                    continue
                step = min(cur, duration) - pbar.n
                if step > 0:
                    pbar.update(step)
        p.wait()
        if pbar:
            if p.returncode == 0 and pbar.n < duration:
                pbar.update(duration - pbar.n)
            pbar.close()
    if cancelled:
        raise Cancelled("İşlem kullanıcı tarafından iptal edildi.")
    try:
        tail = log.read_text(encoding="utf-8", errors="replace")[-1200:]
    except Exception:
        tail = ""
    return p.returncode, tail


def nvenc_works():
    try:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-f", "lavfi", "-i", "color=c=black:s=320x240:d=0.5",
                            "-c:v", "h264_nvenc", "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8", errors="replace")
        return r.returncode == 0
    except Exception:
        return False


def render_check(w, h):
    """Gerçek fontla bir kare üretip yazının gerçekten çizildiğini doğrular (font/libass sorunlarını yakalar)."""
    write_ass([(0.0, 1.0, "Test: ğüşıöç ĞÜŞİÖÇ")], OUTPUT_DIR / ASS_NAME, w, h)
    cmd = ["ffmpeg", "-hide_banner", "-f", "lavfi", "-i", f"color=c=black:s={w}x{h}:d=1:r=10",
           "-vf", f"ass={ASS_NAME}", "-frames:v", "1", "-pix_fmt", "gray", "-f", "rawvideo", "-"]
    r = subprocess.run(cmd, capture_output=True, cwd=str(OUTPUT_DIR))
    if r.returncode != 0:
        err("ASS filtresi çalışmadı:\n" + r.stderr.decode("utf-8", "replace")[-600:])
        return False
    if sum(1 for b in r.stdout if b > 200) < 100:
        err("Altyazı karede görünmüyor (font/libass sorunu olabilir).")
        return False
    return True


def find_burn_settings(video, meta, use_gpu, audio_n):
    """Videonun ilk 4 saniyesinde gömmeyi dener; çalışan (encoder, ses modu, tonemap) üçlüsünü döndürür."""
    if not render_check(meta["w"], meta["h"]):
        return None
    test = OUTPUT_DIR / "_preflight.mp4"
    tonemaps = [True, False] if meta.get("hdr") else [False]
    encoders = (["nvenc"] if use_gpu and nvenc_works() else []) + ["x264"]
    for tm in tonemaps:
        for venc in encoders:
            for amode in ("copy", "aac"):
                check_cancel()
                rc, tail = run_ffmpeg(burn_cmd(video, test, meta, audio_n, venc, amode, tonemap=tm, limit=4))
                try:
                    test.unlink(missing_ok=True)
                except OSError:
                    pass
                if rc == 0:
                    if meta.get("hdr") and not tm:
                        warn("HDR video: renk dönüşümü (tonemap) bu FFmpeg'de çalışmadı, renkler soluk görünebilir.")
                    ok(f"Gömme testi başarılı: video={venc}, ses={'kopya' if amode == 'copy' else 'AAC'}"
                       + (", HDR->SDR" if tm else ""))
                    return venc, amode, tm
                last = (tail.strip().splitlines() or [""])[-1]
                warn(f"Gömme testi başarısız ({venc}/{amode}{'/tonemap' if tm else ''}): {last[:150]}")
    return None


def burn_subtitles(video, out, meta, audio_n, settings, final, scale=1.0):
    """final: write_srt'nin döndürdüğü liste. Başarıda True."""
    info("Altyazı videoya gömülüyor (uzun sürebilir)...")
    write_ass(final, OUTPUT_DIR / ASS_NAME, meta["w"], meta["h"], scale)
    venc, amode, tm = settings
    attempts = [(venc, amode)] + ([("x264", "aac")] if (venc, amode) != ("x264", "aac") else [])
    try:
        for v, a in attempts:
            rc, tail = run_ffmpeg(burn_cmd(video, out, meta, audio_n, v, a, tonemap=tm), meta["duration"])
            if rc == 0:
                return verify_output(out, meta)
            warn(f"Gömme başarısız ({v}/{a}), diğer ayar deneniyor...\n{tail[-300:]}")
        return False
    finally:
        try:
            (OUTPUT_DIR / ASS_NAME).unlink(missing_ok=True)
        except OSError:
            pass


def verify_output(out, src_meta):
    if not out.exists() or out.stat().st_size < 100_000:
        err("Çıktı dosyası eksik veya çok küçük!")
        return False
    m = probe(out)
    good = m["has_video"] and (m["audios"] or not src_meta["audios"]) and abs(m["duration"] - src_meta["duration"]) < 5
    if good:
        ok(f"Video doğrulandı: süre {m['duration']:.0f}s, boyut {out.stat().st_size / 1_048_576:.0f} MB")
    else:
        err(f"Video doğrulaması başarısız: süre {m['duration']:.0f}s / kaynak {src_meta['duration']:.0f}s")
    return bool(good)


# ---------------------------------------------------------------------------
# Senkron raporu
# ---------------------------------------------------------------------------
def sync_report(final, speech):
    """Altyazıların konuşmayla ne kadar örtüştüğünü ölçer (VAD konuşma bölgelerine göre)."""
    if not final or not speech:
        return "ölçülemedi"
    sp = Speech(speech)
    shown = sum(b - a for a, b, _ in final) or 1e-9
    ov = sum(sp.overlap(a, b) for a, b, _ in final)
    early = 0
    for a, b, _ in final:
        j = bisect.bisect_right([r[1] for r in sp.r], a)
        if j < len(sp.r) and sp.r[j][0] - a > 1.0:
            early += 1
    longest = max(b - a for a, b, _ in final)
    return (f"{len(final)} satır | konuşmayla örtüşme %{100 * ov / shown:.0f} | "
            f">1 sn erken başlayan: {early} | en uzun gösterim: {longest:.1f} sn")


# ---------------------------------------------------------------------------
# Menü / ana akış
# ---------------------------------------------------------------------------
def list_videos():
    INPUT_DIR.mkdir(exist_ok=True)
    return sorted(f for f in INPUT_DIR.iterdir() if f.suffix.lower() in VIDEO_EXTENSIONS)


WHISPER_MODELS = {"1": "auto", "2": "large-v3-turbo", "3": "large-v3", "4": "medium", "5": "small"}
# Benchmark (İngilizce + Türkçe klipler, resmi altyazıya karşı):
#  - large-v3 int8: en doğru (EN WER %10, TR hatasız), ~2.4 GB VRAM, GPU'da ~15-18x gerçek zaman
#  - turbo: ~2x hızlı, ~1.2 GB VRAM ama EN WER %12-13 ve Türkçede kelime hatası (yapmayayım -> yapmayın)
#  - batched mod: zaman damgasız çalışınca konuşmanın sonunu atabiliyor; düzeltilince doğruluk ve senkron düştü.
#    Sadece hız kazandırdığı için varsayılan KAPALI.
WHISPER_COMPUTE_GPU = "int8_float16"
WHISPER_BATCH = 0


def auto_whisper(lang, gpu=True):
    """GPU varsa her dilde large-v3 (int8). GPU yoksa hız için İngilizcede turbo, diğer dillerde large-v3."""
    if gpu:
        return "large-v3"
    return "large-v3-turbo" if (lang or "").lower().startswith("en") else "large-v3"


def pick_model(use_gpu):
    default = "1"
    print(f"{Fore.CYAN}WHISPER MODELİ:{Style.RESET_ALL} [1] otomatik (GPU: large-v3; GPU yoksa İngilizcede turbo) "
          "| [2] large-v3-turbo | [3] large-v3 | [4] medium | [5] small")
    c = ask(f"Model [Enter = {WHISPER_MODELS[default]}]: ", default).lower()
    return WHISPER_MODELS.get(c, c if c in WHISPER_MODELS.values() else WHISPER_MODELS[default])


def cleanup():
    p = OUTPUT_DIR / "temp_audio.wav"
    try:
        if p.exists():
            p.unlink()
    except Exception:
        pass


def load_transcript(path):
    """Önceki transkripti yükler; kelime zamanları yoksa (eski sürüm) None döner."""
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    segs = d.get("segments") or []
    if d.get("version") != 2 or not segs or "words" not in segs[0]:
        return None
    return d


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    videos = list_videos()
    if not videos:
        err("'inputs' klasöründe video yok!")
        return

    # ------------------------- 1) TÜM SORULAR -------------------------
    print(f"\n{Fore.CYAN}VİDEOLAR:{Style.RESET_ALL}")
    for idx, v in enumerate(videos, 1):
        print(f"{Fore.YELLOW}{idx}.{Style.RESET_ALL} {v.name}")
    try:
        video = videos[int(input(f"Video seç (1-{len(videos)}): ").strip()) - 1]
    except (ValueError, IndexError):
        err("Geçersiz seçim!")
        return
    meta = probe(video)
    if meta["duration"] <= 0:
        err("Video süresi okunamadı.")
        return
    print(f"Süre: {meta['duration'] / 3600:.2f} saat")

    stem = video.stem
    seg_json = OUTPUT_DIR / f"{stem}.segments.json"
    gloss_path = OUTPUT_DIR / f"{stem}.glossary.json"
    data = None
    if seg_json.exists():
        old = load_transcript(seg_json)
        if old is None:
            warn("Önceki transkript eski sürümden (kelime zamanları yok); senkron için yeniden çıkarılacak.")
        elif ask("Önceki transkript bulundu, yeniden kullanılsın mı? [E/h]: ", "e").lower() in ("e", "y", "evet"):
            data = old

    print("-" * 30)
    use_gpu, model_size, src, audio_n = False, "small", None, 0
    if data is None:
        gpu_n = cuda_count()
        print(f"{Fore.CYAN}CİHAZ:{Style.RESET_ALL} [1] CPU | [2] GPU {'(CUDA bulundu)' if gpu_n else '(CUDA görünmüyor)'}")
        use_gpu = ask("Cihaz: ", "2" if gpu_n else "1").lower() in ("2", "gpu", "cuda")
        model_size = pick_model(use_gpu)
        print("-" * 30)
        src = ask("Kaynak dil (Enter = otomatik, örn. en): ").lower() or None
        audio_n = choose_audio(meta["audios"], src)
        if model_size == "auto":
            model_size = auto_whisper(src or meta["audios"][audio_n]["lang"], use_gpu)
            print(f"Konuşma tanıma modeli: {model_size}")
    tgt = ask("Hedef dil (Enter = tr, 'yok' = çeviri yapma): ", "tr").lower()
    if tgt in ("yok", "none", "-", "no"):
        tgt = None
    burn = ask("Altyazı videoya da gömülsün mü? (ayrı bir video dosyası üretir, uzun sürer) [e/H]: ", "h").lower() \
        in ("e", "y", "evet")
    if burn and data is not None:
        audio_n = choose_audio(meta["audios"], data.get("language"))

    # ------------------------- 2) ÖN KONTROLLER -------------------------
    print("-" * 30)
    info("Ön kontroller yapılıyor...")
    translator = None
    if tgt:
        translator = Translator()
        if not (translator.check() and translator.smoke_test(tgt)):
            if ask("Çeviri olmadan (sadece kaynak dil altyazısı) devam edilsin mi? [e/H]: ", "h").lower() not in ("e", "y"):
                return
            translator, tgt = None, None

    transcriber = None
    if data is None:
        while transcriber is None:
            try:
                transcriber = Transcriber(model_size, use_gpu, compute_type=WHISPER_COMPUTE_GPU,
                                          allow_cpu_fallback=False, batch_size=WHISPER_BATCH)
            except RuntimeError as e:
                err(f"GPU başlatılamadı: {str(e)[:300]}")
                if not use_gpu:
                    raise
                if ask("CPU ile devam edilsin mi? (large-v3 CPU'da saatler sürer) [e/H]: ", "h").lower() not in ("e", "y"):
                    return
                use_gpu = False
                model_size = pick_model(False)

    burn_settings = None
    if burn:
        burn_settings = find_burn_settings(video, meta, cuda_count() > 0, audio_n)
        if burn_settings is None:
            warn("Gömme testi başarısız; sadece .srt üretilecek.")
            burn = False

    ok("Ön kontroller tamam. İşlem başlıyor; bilgisayarın uykuya geçmesi engellendi.")
    keep_awake(True)
    t0 = time.time()
    audio_path = OUTPUT_DIR / "temp_audio.wav"

    # ------------------------- 3) İŞLEM -------------------------
    try:
        if data is None:
            names = []
            if gloss_path.exists():
                try:
                    names = json.loads(gloss_path.read_text(encoding="utf-8")).get("names", [])
                except Exception:
                    names = []
            extract_audio(video, audio_path, audio_n, meta["audios"][audio_n]["ch"])
            try:
                data = transcriber.transcribe(audio_path, language=src, names=names)
            except Exception as e:
                if transcriber.device != "cuda":
                    raise
                warn(f"GPU hatası ({str(e)[:150]}); int8_float16 ile yeniden deneniyor...")
                del transcriber
                gc.collect()
                transcriber = Transcriber(model_size, True, compute_type="int8_float16", allow_cpu_fallback=False)  # batchsiz yedek
                data = transcriber.transcribe(audio_path, language=src, names=names)
            del transcriber
            transcriber = None
            gc.collect()  # VRAM'i çeviri modeli için serbest bırak
            seg_json.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        else:
            ok("Transkript dosyadan yüklendi.")

        src_lang = data["language"]
        cues = words_to_cues(data["segments"], data.get("speech"))
        if not cues:
            err("Konuşma bulunamadı.")
            return

        src_srt = OUTPUT_DIR / f"{stem}.{src_lang}.srt"
        final = write_srt(cues, src_srt)
        ok(f"Kaynak altyazı: {src_srt.name}")
        print("Senkron: " + sync_report(final, data.get("speech")))
        result_srt = src_srt

        if tgt and tgt != src_lang and translator:
            try:
                ctx = translator.build_context(cues, src_lang, tgt, gloss_path)
                translator.translate(cues, src_lang, tgt, ctx, OUTPUT_DIR / f"{stem}.{tgt}.tr_cache.json")
                tgt_srt = OUTPUT_DIR / f"{stem}.{tgt}.srt"
                final = write_srt(cues, tgt_srt, key="tr")
                ok(f"Çevrilmiş altyazı: {tgt_srt.name}")
                print("Senkron: " + sync_report(final, data.get("speech")))
                result_srt = tgt_srt
                if len(translator.failed_idx) > MAX_FAIL_RATIO * len(cues):
                    warn(f"{len(translator.failed_idx)}/{len(cues)} satır çevrilemedi (kaynak dilde kaldı). "
                         "Programı tekrar çalıştırırsan sadece eksikler için kaldığı yerden devam eder.")
            except TranslationAbort as e:
                err(f"Ollama bağlantısı koptu: {str(e)[:150]}")
                err("İlerleme kaydedildi. Ollama'yı açıp programı tekrar çalıştır; transkripti yeniden kullan (E), "
                    "çeviri kaldığı satırdan devam eder.")

        if burn:
            out_video = OUTPUT_DIR / f"{stem}_subbed.mp4"
            if burn_subtitles(video, out_video, meta, audio_n, burn_settings, final):
                ok(f"Altyazılı video: {out_video}")
            else:
                err("Gömme başarısız oldu; .srt dosyası hazır.")

        elapsed = (time.time() - t0) / 60
        ok(f"\nİŞLEM TAMAMLANDI ({elapsed:.0f} dk)")
        print(f"Altyazı dosyası: {result_srt}")
        print("VLC'de: filmi aç -> Altyazı menüsü -> 'Altyazı Dosyası Ekle...' -> bu .srt dosyasını seç.")
        if hasattr(os, "startfile"):
            os.startfile(OUTPUT_DIR)
    except (KeyboardInterrupt, Cancelled):
        print("\nİptal edildi.")
    finally:
        keep_awake(False)
        cleanup()


# ---------------------------------------------------------------------------
# Kendi kendini test modu:  python main.py --test
# ---------------------------------------------------------------------------
def selftest():
    import platform
    from importlib import metadata

    OUTPUT_DIR.mkdir(exist_ok=True)
    INPUT_DIR.mkdir(exist_ok=True)
    stem = "_selftest"
    results, S = [], {}
    clip_path = OUTPUT_DIR / f"{stem}.mkv"

    def step(name, fn, needs=()):
        t = time.time()
        if any(k not in S for k in needs):
            results.append((name, None, "önceki adım başarısız olduğu için atlandı", 0.0))
            warn(f"[ATLANDI] {name}")
            return False
        try:
            detail = fn() or ""
            results.append((name, True, str(detail), time.time() - t))
            ok(f"[ÇALIŞTI] {name}  {detail}")
            return True
        except (Exception, SystemExit) as e:
            msg = (str(e) or e.__class__.__name__)[:400]
            results.append((name, False, msg, time.time() - t))
            err(f"[HATA] {name}: {msg}")
            return False

    def ver(p):
        try:
            return metadata.version(p)
        except Exception:
            return "yok"

    def s_env():
        return (f"Python {platform.python_version()} | faster-whisper {ver('faster-whisper')} | "
                f"ctranslate2 {ver('ctranslate2')}")

    def s_clip():
        vids = list_videos()
        if not vids:
            raise RuntimeError("'inputs' klasöründe video yok")
        v = min(vids, key=lambda p: p.stat().st_size)
        meta = probe(v)
        src = v
        if meta["duration"] > 120:
            r = subprocess.run(["ffmpeg", "-hide_banner", "-y", "-t", "90", "-i", str(v), "-map", "0:v:0",
                                "-map", "0:a", "-c", "copy", "-sn", "-dn", str(clip_path)], capture_output=True, text=True, encoding="utf-8", errors="replace")
            if r.returncode != 0 or not clip_path.exists():
                raise RuntimeError("Kısa kesit çıkarılamadı: " + r.stderr[-200:])
            src, meta = clip_path, probe(clip_path)
        S.update(video=src, meta=meta)
        return f"{v.name} | {meta['duration']:.0f}s"

    def s_gpu():
        n = cuda_count()
        if n < 1:
            raise RuntimeError("ctranslate2 CUDA cihazı görmüyor")
        S["gpu"] = True
        return f"{n} cihaz"

    def s_ollama():
        tr = Translator()
        if not (tr.check() and tr.smoke_test("tr")):
            raise RuntimeError("Ollama veya model hazır değil")
        S["translator"] = tr
        return tr.model

    def s_whisper():
        if S.get("gpu"):
            S["tr"] = Transcriber("large-v3", True, compute_type=WHISPER_COMPUTE_GPU,
                                  allow_cpu_fallback=False, batch_size=WHISPER_BATCH)
            return "large-v3 / GPU"
        S["tr"] = Transcriber("large-v3-turbo", False, batch_size=WHISPER_BATCH)
        return "large-v3-turbo / CPU"

    def s_audio():
        ap = OUTPUT_DIR / "temp_audio.wav"
        ch = S["meta"]["audios"][0]["ch"] if S["meta"]["audios"] else 2
        extract_audio(S["video"], ap, 0, ch)
        S["audio"] = ap
        return f"{ap.stat().st_size / 1e6:.0f} MB"

    def s_transcribe():
        data = S["tr"].transcribe(S["audio"], language=None)
        if not data["segments"]:
            raise RuntimeError("Konuşma bulunamadı (test videosunda konuşma var mı?)")
        S["data"] = data
        del S["tr"]
        gc.collect()
        S["cues"] = words_to_cues(data["segments"], data["speech"])
        final = write_srt(S["cues"], OUTPUT_DIR / f"{stem}.{data['language']}.srt")
        return f"dil={data['language']} | " + sync_report(final, data["speech"])

    def s_translate():
        tr, cues = S["translator"], S["cues"]
        for suf in (".glossary.json", ".tr.tr_cache.json"):
            (OUTPUT_DIR / f"{stem}{suf}").unlink(missing_ok=True)
        ctx = tr.build_context(cues, S["data"]["language"], "tr", OUTPUT_DIR / f"{stem}.glossary.json")
        tr.translate(cues, S["data"]["language"], "tr", ctx, OUTPUT_DIR / f"{stem}.tr.tr_cache.json")
        final = write_srt(cues, OUTPUT_DIR / f"{stem}.tr.srt", key="tr")
        if tr.failed_idx:
            raise RuntimeError(f"{len(tr.failed_idx)}/{len(cues)} satır çevrilemedi")
        return f"{stem}.tr.srt | örnek: {cues[0]['tr'][:60]!r}"

    print(f"\n{Fore.CYAN}=== SUB_AI KENDİ KENDİNİ TEST ==={Style.RESET_ALL}")
    step("Ortam", s_env)
    step("Test videosu", s_clip)
    step("GPU (CUDA)", s_gpu)
    step("Ollama modeli ve Türkçe çeviri testi", s_ollama)
    step("Whisper yükleme", s_whisper)
    step("Ses çıkarma", s_audio, needs=("video",))
    step("Transkript ve senkron", s_transcribe, needs=("tr", "audio"))
    step("Çeviri ve .srt", s_translate, needs=("translator", "cues"))

    lines = ["==== SUB_AI TEST RAPORU ===="]
    for name, state, detail, dt in results:
        tag = "ÇALIŞTI" if state else ("ATLANDI" if state is None else "HATA")
        lines.append(f"[{tag}] {name} ({dt:.0f}s): {detail}")
    report = "\n".join(lines)
    print("\n" + report)
    try:
        (OUTPUT_DIR / "selftest_rapor.txt").write_text(report, encoding="utf-8")
    except Exception:
        pass
    try:
        clip_path.unlink(missing_ok=True)
    except Exception:
        pass
    cleanup()


if __name__ == "__main__":
    if "--test" in sys.argv:
        selftest()
    else:
        main()
