"""
SUB_AI benchmark - hafif ayarların isabeti düşürüp düşürmediğini ölçer.

Hazırlık:
  bench/ klasörüne video (veya ses) dosyası ve RESMİ altyazılarını aynı adla koy:
      bench/film.mkv
      bench/film.en.srt   <- kaynak dil (konuşulan dil) resmi altyazısı   [zorunlu]
      bench/film.tr.srt   <- hedef dil resmi altyazısı (çeviri ölçümü için) [isteğe bağlı]
  Altyazının videoyla senkron olduğundan emin ol (resmi/doğru sürüm).

Çalıştırma:
  python benchmark.py                      # tüm Whisper ayarları + varsayılan LLM
  python benchmark.py --minutes 5          # her klipten ilk 5 dakika (varsayılan 10)
  python benchmark.py --llm qwen3:14b,qwen3:8b,gemma3:4b
  python benchmark.py --only turbo         # adında 'turbo' geçen ayarlar
  python benchmark.py --skip-llm

Ölçülenler:
  Whisper:  WER (yanlış kelime oranı, düşük iyi), başlangıç isabeti (resmi satırların ±0.5 / ±1 sn
            içinde başlayan bizim satırımız olanların oranı), gösterim örtüşmesi (P/R),
            hız (x gerçek zaman), tepe VRAM ve RAM.
  Çeviri:   chrF (resmi çeviriye karakter benzerliği, yüksek iyi), süre, tepe VRAM.

Sonuçlar: bench/results/results.md ve results.json (+ her ayarın ürettiği .srt dosyaları)
"""
import argparse
import json
import re
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main as M  # noqa: E402

BENCH = HERE / "bench"
RES = BENCH / "results"
MEDIA_EXT = M.VIDEO_EXTENSIONS | {".wav", ".mp3", ".m4a", ".flac"}

CONFIGS = [
    {"name": "large-v3 fp16 (referans)", "model": "large-v3", "gpu": True, "ct": "float16", "batch": 0},
    {"name": "large-v3 int8", "model": "large-v3", "gpu": True, "ct": "int8_float16", "batch": 0},
    {"name": "turbo fp16", "model": "large-v3-turbo", "gpu": True, "ct": "float16", "batch": 0},
    {"name": "turbo int8", "model": "large-v3-turbo", "gpu": True, "ct": "int8_float16", "batch": 0},
    {"name": "turbo CPU int8", "model": "large-v3-turbo", "gpu": False, "ct": "int8", "batch": 0},
    {"name": "small CPU int8", "model": "small", "gpu": False, "ct": "int8", "batch": 0},
    # batched mod varsayılan olarak kapalı (konuşma atabiliyor / doğruluk düşüyor); karşılaştırma için:
    {"name": "large-v3 int8 batched", "model": "large-v3", "gpu": True, "ct": "int8_float16", "batch": 8},
]


def rm(path):
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# SRT okuma ve metrikler
# ---------------------------------------------------------------------------
TS_RE = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")


def parse_srt(path):
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace").replace("\r", "")
    cues = []
    for block in re.split(r"\n\s*\n", text):
        lines = [x for x in block.strip().split("\n") if x.strip()]
        for i, line in enumerate(lines):
            m = TS_RE.search(line)
            if m:
                g = [int(x) for x in m.groups()]
                a = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / (10 ** len(m.group(4)))
                b = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / (10 ** len(m.group(8)))
                body = " ".join(lines[i + 1:])
                body = re.sub(r"<[^>]+>|\{\\[^}]*\}", "", body)        # <i>, {\an8}
                body = re.sub(r"(^|\s)-\s*", " ", body)                # konuşmacı tireleri
                body = M.clean_text(body)                              # [MÜZİK], (iç çeker)
                if body:
                    cues.append((a, b, body))
                break
    return sorted(cues)


def norm_words(text):
    text = text.lower().replace("’", "'").replace("'", "")
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


def wer(ref_text, hyp_text):
    r, h = norm_words(ref_text), norm_words(hyp_text)
    if not r:
        return float("nan")
    prev = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        cur = [i] + [0] * len(h)
        ri = r[i - 1]
        for j in range(1, len(h) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ri != h[j - 1]))
        prev = cur
    return 100.0 * prev[-1] / len(r)


def write_diff(ref_text, hyp_text, path, ctx=6):
    """Referansla farklı yazılan yerleri bağlamıyla listeler (insan incelemesi için)."""
    import difflib
    rw, hw = ref_text.split(), hyp_text.split()
    rn = [" ".join(norm_words(w)) for w in rw]
    hn = [" ".join(norm_words(w)) for w in hw]
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, rn, hn, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        pre = " ".join(rw[max(0, i1 - ctx):i1])
        post = " ".join(rw[i2:i2 + ctx])
        out.append(f"...{pre} [{' '.join(rw[i1:i2]) or '∅'} → {' '.join(hw[j1:j2]) or '∅'}] {post}...")
    Path(path).write_text(f"{len(out)} fark\n\n" + "\n".join(out), encoding="utf-8")


def merge_intervals(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def timing(ref, hyp):
    starts = sorted(a for a, _, _ in hyp)
    import bisect

    def near(t, tol):
        i = bisect.bisect_left(starts, t - tol)
        return i < len(starts) and starts[i] <= t + tol
    offs = []
    for a, _, _ in ref:  # yaklaşık: en yakın satır başlangıcı (dil bağımsız)
        i = bisect.bisect_left(starts, a)
        cand = [starts[k] for k in (i - 1, i) if 0 <= k < len(starts)]
        if cand:
            offs.append(min(cand, key=lambda x: abs(x - a)) - a)
    sync = sync_stats(offs)
    ref_sp = M.Speech(merge_intervals([(a, b) for a, b, _ in ref]))
    hyp_iv = merge_intervals([(a, b) for a, b, _ in hyp])
    ov = sum(ref_sp.overlap(a, b) for a, b in hyp_iv)
    hyp_total = sum(b - a for a, b in hyp_iv) or 1e-9
    ref_total = sum(b - a for a, b in ref_sp.r) or 1e-9
    return {**sync, "prec": 100 * ov / hyp_total, "rec": 100 * ov / ref_total}


def sync_stats(offs):
    if not offs:
        return {"sync05": None, "early": None, "med": None}
    srt = sorted(abs(o) for o in offs)
    return {"sync05": 100.0 * sum(abs(o) <= 0.5 for o in offs) / len(offs),
            "early": 100.0 * sum(o < -1.0 for o in offs) / len(offs),
            "med": srt[len(srt) // 2]}


def text_sync(ref, hyp, data):
    """Resmi her satırın METNİ bizim altyazıda ne zaman görünüyor? (kelime hizalamasıyla)

    Resmi satırın ilk kelimelerinden biri transkriptte bulunur; o kelimeyi içeren BİZİM altyazı satırının
    başlangıcı ile resmi satırın başlangıcı karşılaştırılır. Negatif = bizde erken görünüyor.
    """
    import bisect
    rw = [(w, ci, k) for ci, (_, _, t) in enumerate(ref) for k, w in enumerate(norm_words(t))]
    hw = [(w, float(st)) for sg in data["segments"] for st, _, tx in sg.get("words") or [] for w in norm_words(tx)]
    if not rw or not hw:
        return None
    n, m = len(rw), len(hw)
    # Levenshtein hizalama (geri izleme ile)
    back = [bytearray(m + 1) for _ in range(n + 1)]
    prev = list(range(m + 1))
    for j in range(1, m + 1):
        back[0][j] = 2
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        back[i][0] = 1
        ri = rw[i - 1][0]
        for j in range(1, m + 1):
            d = prev[j - 1] + (ri != hw[j - 1][0])
            u, l = prev[j] + 1, cur[j - 1] + 1
            if d <= u and d <= l:
                cur[j], back[i][j] = d, 0
            elif u <= l:
                cur[j], back[i][j] = u, 1
            else:
                cur[j], back[i][j] = l, 2
        prev = cur
    i, j, match = n, m, {}
    while i > 0 or j > 0:
        op = back[i][j]
        if op == 0 and i > 0 and j > 0:
            if rw[i - 1][0] == hw[j - 1][0]:
                match[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif op == 1 and i > 0:
            i -= 1
        else:
            j -= 1
    hstarts = [a for a, _, _ in hyp]
    offs, seen = [], set()
    for ri in sorted(match):
        w, ci, k = rw[ri]
        if ci in seen or k > 1:  # satırın ilk iki kelimesinden biri
            continue
        seen.add(ci)
        t = hw[match[ri]][1]
        # kelimeyi içeren bizim satırımız (VAD kaydırması / düzeltilmiş zaman damgası için tolerans)
        h = bisect.bisect_right(hstarts, t + 0.6) - 1
        while h > 0 and hyp[h][1] + 0.2 < t and hyp[h][0] > t:
            h -= 1
        if h >= 0 and hyp[h][1] + 0.2 >= t:
            offs.append(hstarts[h] - ref[ci][0])
        elif hstarts:
            k = min(range(len(hstarts)), key=lambda x: abs(hstarts[x] - t))
            offs.append(hstarts[k] - ref[ci][0])
    return sync_stats(offs) if len(offs) >= max(3, len(ref) // 4) else None


def chrf(hyp, ref, n=6, beta=2.0):
    h, r = re.sub(r"\s+", "", hyp), re.sub(r"\s+", "", ref)
    ps, rs = [], []
    for k in range(1, n + 1):
        hc = Counter(h[i:i + k] for i in range(len(h) - k + 1))
        rc = Counter(r[i:i + k] for i in range(len(r) - k + 1))
        m = sum((hc & rc).values())
        ps.append(m / max(sum(hc.values()), 1))
        rs.append(m / max(sum(rc.values()), 1))
    p, rr = sum(ps) / n, sum(rs) / n
    if p + rr == 0:
        return 0.0
    return 100 * (1 + beta ** 2) * p * rr / (beta ** 2 * p + rr)


# ---------------------------------------------------------------------------
# Bellek ölçümü
# ---------------------------------------------------------------------------
def gpu_used_mb():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10)
        return sum(int(x) for x in r.stdout.split() if x.strip().isdigit())
    except Exception:
        return None


class PeakMonitor:
    """Bir süreç (ve alt süreçleri) çalışırken tepe RAM ve toplam GPU belleği artışını ölçer."""

    def __init__(self, pid=None):
        self.pid, self.ram, self.vram = pid, 0, 0
        self.base_vram = gpu_used_mb()
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        try:
            import psutil
        except ImportError:
            psutil = None
        while not self._stop.is_set():
            if psutil and self.pid:
                try:
                    p = psutil.Process(self.pid)
                    rss = p.memory_info().rss + sum(c.memory_info().rss for c in p.children(recursive=True))
                    self.ram = max(self.ram, rss // 1_048_576)
                except Exception:
                    pass
            if self.base_vram is not None:
                v = gpu_used_mb()
                if v is not None:
                    self.vram = max(self.vram, v - self.base_vram)
            self._stop.wait(0.5)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join(2)


# ---------------------------------------------------------------------------
# Whisper işçisi (her ayar ayrı süreçte: bellek ölçümü temiz olsun, model bellekten tamamen çıksın)
# ---------------------------------------------------------------------------
def worker(cfg_json, audio, out_json, lang):
    cfg = json.loads(cfg_json)
    t0 = time.time()
    t = M.Transcriber(cfg["model"], cfg["gpu"], compute_type=cfg["ct"], allow_cpu_fallback=False,
                      batch_size=cfg["batch"])
    t1 = time.time()
    data = t.transcribe(Path(audio), language=lang or None)
    t2 = time.time()
    Path(out_json).write_text(json.dumps({"data": data, "load_s": t1 - t0, "run_s": t2 - t1},
                                         ensure_ascii=False), encoding="utf-8")


def run_config(cfg, audio, lang, out_json):
    rm(out_json)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", json.dumps(cfg), str(audio),
           str(out_json), lang or ""]
    p = subprocess.Popen(cmd, cwd=str(HERE))
    with PeakMonitor(p.pid) as mon:
        p.wait()
    if p.returncode != 0 or not out_json.exists():
        return None, mon
    return json.loads(out_json.read_text(encoding="utf-8")), mon


# ---------------------------------------------------------------------------
# Ollama yardımcıları
# ---------------------------------------------------------------------------
def ollama_get(path):
    with urllib.request.urlopen(M.OLLAMA_URL.rstrip("/") + path, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def ollama_unload_all():
    try:
        for m in ollama_get("/api/ps").get("models", []):
            req = urllib.request.Request(M.OLLAMA_URL.rstrip("/") + "/api/generate",
                                         data=json.dumps({"model": m["name"], "keep_alive": 0}).encode(),
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=60).read()
    except Exception:
        pass


def ollama_installed():
    try:
        return [m["name"] for m in ollama_get("/api/tags").get("models", [])]
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Ana akış
# ---------------------------------------------------------------------------
def find_clips(target, pseudo=False):
    clips = []
    for f in sorted(BENCH.iterdir()) if BENCH.exists() else []:
        if f.suffix.lower() not in MEDIA_EXT:
            continue
        refs = {}
        for s in BENCH.glob(f"{f.stem}.*.srt"):
            lang = s.name[len(f.stem) + 1:-4].lower()
            if re.fullmatch(r"[a-z]{2,3}", lang):
                refs[lang] = s
        src = next((lang for lang in refs if lang != target), None)
        if not src and target not in refs:
            if pseudo:
                clips.append({"media": f, "src": None, "src_ref": None, "tgt_ref": None, "pseudo": True})
                continue
            M.warn(f"{f.name}: altyazı yok (örn. {f.stem}.en.srt veya {f.stem}.{target}.srt), atlanıyor.")
            continue
        clips.append({"media": f, "src": src, "src_ref": refs.get(src), "tgt_ref": refs.get(target)})
    return clips


def fmt(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser(description="SUB_AI benchmark")
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--only", default="", help="ayar adında geçen metin (virgülle birden çok)")
    ap.add_argument("--llm", default=M.OLLAMA_MODEL, help="virgülle ayrılmış Ollama modelleri")
    ap.add_argument("--target", default="tr")
    ap.add_argument("--dir", default="", help="klip klasörü (varsayılan: bench)")
    ap.add_argument("--pseudo-ref", action="store_true",
                    help="altyazısı olmayan klipleri de ölç: ilk ayarın çıktısı referans olur (sapma ölçümü)")
    ap.add_argument("--lang", default="", help="altyazısız kliplerin konuşma dili (örn. tr)")
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--review", action="store_true", help="çeviri kontrol turunu da ölç (önce/sonra)")
    ap.add_argument("--worker", nargs=4)
    a = ap.parse_args()
    if a.worker:
        worker(*a.worker)
        return
    global BENCH, RES
    if a.dir:
        BENCH = Path(a.dir).resolve()
        RES = BENCH / "results"

    BENCH.mkdir(exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    clips = find_clips(a.target, a.pseudo_ref)
    if not clips:
        M.err("bench/ klasöründe uygun klip yok. Dosyanın başındaki açıklamaya bak.")
        return
    has_gpu = M.cuda_count() > 0
    try:
        import psutil  # noqa: F401
    except ImportError:
        M.warn("RAM ölçümü için: pip install psutil (olmadan da çalışır, RAM sütunu boş kalır)")
    wanted = [x.strip().lower() for x in a.only.split(",") if x.strip()]
    configs = [c for c in CONFIGS if (not wanted or any(w in c["name"].lower() for w in wanted))]
    if not has_gpu:
        M.warn("CUDA yok: GPU ayarları atlanıyor.")
        configs = [c for c in configs if not c["gpu"]]
    limit = int(a.minutes * 60)
    ollama_unload_all()  # ölçüm sırasında VRAM'de LLM kalmasın

    results = {"minutes": a.minutes, "clips": []}
    md = [f"# SUB_AI benchmark ({a.minutes:g} dk/klip)\n"]
    for clip in clips:
        media, stem = clip["media"], clip["media"].stem
        M.info(f"\n=== {media.name} (kaynak altyazı: {clip['src'] or 'yok, zamanlama hedef dil altyazısından'}) ===")
        meta = M.probe(media)
        audio_n = next((x["n"] for x in meta["audios"] if x["lang"] == clip["src"]), 0)
        audio = RES / f"{stem}.wav"
        M.extract_audio(media, audio, audio_n, meta["audios"][audio_n]["ch"] if meta["audios"] else 2, limit=limit)
        dur = min(meta["duration"] or limit, limit)
        pseudo = clip.get("pseudo", False)
        ref = [] if pseudo else [c for c in parse_srt(clip["src_ref"] or clip["tgt_ref"]) if c[0] < dur]
        ref_text = " ".join(t for _, _, t in ref) if clip["src_ref"] else None
        if pseudo and a.lang:
            clip["src"] = a.lang
        rows, best_data = [], None
        for cfg in configs:
            M.info(f"--- {cfg['name']} ---")
            out, mon = run_config(cfg, audio, clip["src"], RES / f"{stem}.raw.json")
            row = {"config": cfg["name"], "ram_mb": mon.ram or None, "vram_mb": mon.vram if cfg["gpu"] else None}
            if out is None:
                row["error"] = "başarısız (yukarıdaki çıktıya bak)"
                rows.append(row)
                continue
            data = out["data"]
            cues = M.words_to_cues(data["segments"], data.get("speech"))
            safe = re.sub(r"[^\w.-]+", "_", cfg["name"])
            hyp = M.write_srt(cues, RES / f"{stem}.{safe}.srt")
            if pseudo and not ref:  # ilk başarılı ayar referans olur
                ref, ref_text = hyp, " ".join(t for _, _, t in hyp)
            elif pseudo:
                write_diff(ref_text, " ".join(t for _, _, t in hyp), RES / f"{stem}.diff.{safe}.txt")
            row.update(wer=wer(ref_text, " ".join(t for _, _, t in hyp)) if ref_text else None, speed=dur / max(out["run_s"], 1e-6),
                       load_s=out["load_s"], lines=len(hyp), **timing(ref, hyp))
            if ref_text:
                ts_ = text_sync(ref, hyp, data)
                if ts_:
                    row.update(ts_)
            rows.append(row)
            if best_data is None:
                best_data = (data, cues)
            M.ok(f"WER %{fmt(row['wer'])} | senkron ±0.5s %{fmt(row['sync05'], 0)} | >1sn erken %{fmt(row['early'], 0)} | {row['speed']:.1f}x | "
                 f"VRAM {fmt(row['vram_mb'], 0)} MB | RAM {fmt(row['ram_mb'], 0)} MB")
        base = next((r for r in rows if r.get("wer") is not None), None)
        first_ok = next((r for r in rows if "speed" in r), None)
        note = "" if ref_text else " - senkron: hedef dil altyazısına göre yaklaşık"
        md.append(f"## {media.name}  ({len(ref)} resmi satır, {dur / 60:.1f} dk{note})\n")
        md.append("| Ayar | WER % ↓ | ΔWER | Senkron ±0.5s % ↑ | >1 sn erken % ↓ | Medyan sapma sn | Gösterim P/R % | Hız (x) ↑ | VRAM MB | RAM MB |")
        md.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            if "error" in r:
                md.append(f"| {r['config']} | {r['error']} ||||||||| ")
                continue
            d = f"{r['wer'] - base['wer']:+.1f}" if base and r.get("wer") is not None else "-"
            md.append(f"| {r['config']} | {fmt(r['wer'])} | {d} | {fmt(r['sync05'], 0)} | {fmt(r['early'], 0)} | {fmt(r['med'], 2)} | "
                      f"{r['prec']:.0f}/{r['rec']:.0f} | {r['speed']:.1f} | {fmt(r['vram_mb'], 0)} | {fmt(r['ram_mb'], 0)} |")
        clip_res = {"media": media.name, "ref_lines": len(ref), "minutes": dur / 60, "whisper": rows, "llm": []}

        # ---------------- Çeviri ----------------
        if clip["tgt_ref"] and best_data and not a.skip_llm:
            installed = ollama_installed()
            tgt_ref = [c for c in parse_srt(clip["tgt_ref"]) if c[0] < dur]
            tgt_text = " ".join(t for _, _, t in tgt_ref)
            data, cues0 = best_data
            llm_rows = []
            for llm in [x.strip() for x in a.llm.split(",") if x.strip()]:
                if installed is None:
                    M.err("Ollama'ya ulaşılamadı; çeviri ölçümü atlandı.")
                    break
                if not any(n == llm or n.split(":")[0] == llm or n == llm + ":latest" for n in installed):
                    M.warn(f"{llm} kurulu değil (ollama pull {llm}); atlandı.")
                    continue
                M.info(f"--- Çeviri: {llm} ---")
                cues = [dict(c) for c in cues0]
                safe = re.sub(r"[^\w.-]+", "_", llm)
                cache = RES / f"{stem}.{safe}.cache.json"
                rm(cache)
                tr = M.Translator(model=llm, review=False)
                t0 = time.time()
                with PeakMonitor() as mon:
                    ctx = tr.build_context(cues, data["language"], a.target, RES / f"{stem}.{safe}.glossary.json")
                    tr.translate(cues, data["language"], a.target, ctx, cache)
                secs = time.time() - t0
                hyp = M.write_srt(cues, RES / f"{stem}.{safe}.{a.target}.srt", key="tr")
                row = {"llm": llm, "chrf": chrf(" ".join(t for _, _, t in hyp), tgt_text), "seconds": secs,
                       "lines_per_s": len(cues) / max(secs, 1e-6), "failed": len(tr.failed_idx),
                       "vram_mb": mon.vram or None}
                M.ok(f"chrF {row['chrf']:.1f} | {secs:.0f} sn | {row['lines_per_s']:.2f} satır/sn | VRAM {fmt(row['vram_mb'], 0)} MB")
                if a.review:
                    rm(cache.with_name(cache.stem + ".review.json"))
                    tr.review_enabled = True
                    t1 = time.time()
                    tr.translate(cues, data["language"], a.target, ctx, cache)  # taslaklar önbellekten, sadece kontrol
                    row["review_s"] = time.time() - t1
                    hyp2 = M.write_srt(cues, RES / f"{stem}.{safe}.review.{a.target}.srt", key="tr")
                    row["chrf_review"] = chrf(" ".join(t for _, _, t in hyp2), tgt_text)
                    row["review_changed"] = tr.review_changed
                    M.ok(f"kontrol turu sonrası chrF {row['chrf_review']:.1f} ({row['chrf_review'] - row['chrf']:+.1f}) | "
                         f"+{row['review_s']:.0f} sn | {tr.review_changed} cümle değişti")
                llm_rows.append(row)
                ollama_unload_all()
            if llm_rows:
                md.append(f"\n**Çeviri** ({len(cues0)} satır, transkript: {first_ok['config'] if first_ok else '?'})\n")
                md.append("| Model | chrF ↑ | Kontrol turu sonrası chrF | Süre sn | Kontrol +sn | Satır/sn | VRAM MB |")
                md.append("|---|---|---|---|---|---|---|")
                for r in llm_rows:
                    rv = (f"{r['chrf_review']:.1f} ({r['chrf_review'] - r['chrf']:+.1f}, {r['review_changed']} değişti)"
                          if "chrf_review" in r else "-")
                    md.append(f"| {r['llm']} | {r['chrf']:.1f} | {rv} | {r['seconds']:.0f} | "
                              f"{fmt(r.get('review_s'), 0)} | {r['lines_per_s']:.2f} | {fmt(r['vram_mb'], 0)} |")
            clip_res["llm"] = llm_rows
        md.append("")
        results["clips"].append(clip_res)
        for tmp in (audio, RES / f"{stem}.raw.json"):
            rm(tmp)

    # ---- tüm kliplerin özeti ----
    agg = {}
    for c in results["clips"]:
        for r in c["whisper"]:
            if "speed" not in r:
                continue
            g = agg.setdefault(r["config"], {"wer": [], "sync05": [], "early": [], "speed": [], "vram": [], "ram": []})
            if r.get("wer") is not None:
                g["wer"].append(r["wer"])
            for k in ("sync05", "early", "speed"):
                if r.get(k) is not None:
                    g[k].append(r[k])
            g["vram"].append(r.get("vram_mb") or 0)
            g["ram"].append(r.get("ram_mb") or 0)
    if len(results["clips"]) > 1 and agg:
        avg = lambda v: sum(v) / len(v) if v else None  # noqa: E731
        md.append("## Genel (tüm kliplerin ortalaması)\n")
        md.append("| Ayar | WER % | Senkron ±0.5s % | >1 sn erken % | Hız (x) | Tepe VRAM MB | Tepe RAM MB |")
        md.append("|---|---|---|---|---|---|---|")
        for name, g in agg.items():
            md.append(f"| {name} | {fmt(avg(g['wer']))} | {fmt(avg(g['sync05']), 0)} | {fmt(avg(g['early']), 0)} | "
                      f"{avg(g['speed']):.1f} | {max(g['vram']) or '-'} | {max(g['ram']) or '-'} |")
        md.append("")
    md.append("Notlar: WER sayılar/yazım farklarından dolayı mutlak olarak yüksek çıkabilir; ayarları birbiriyle "
              "karşılaştırmak için kullan. Senkron: resmi satırın metninin bizim altyazıda ekrana geldiği an ile resmi "
              "zamanın farkı (negatif = erken). Resmi altyazılar okuma süresi eklediği için gösterim P/R hiçbir zaman %100 olmaz.")
    (RES / "results.md").write_text("\n".join(md), encoding="utf-8")
    (RES / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + "\n".join(md))
    M.ok(f"\nSonuçlar: {RES / 'results.md'}")


if __name__ == "__main__":
    main()
