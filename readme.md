# SUB_AI — accurate, local, AI subtitles

Generate **well-timed `.srt` subtitles** for movies and series that have none, and **translate them consistently** with a local LLM — everything runs on your own PC, nothing is uploaded (internet is only needed once, to download the models). Load the result in VLC (or any player), or burn it into the video.

<p align="center">
  <img src="images/app.png" alt="SUB_AI app" width="900">
</p>

## Why SUB_AI

- **Subtitles that don't jump ahead.** Lines are built from word-level timestamps, split at pauses, sentence ends and natural break points, and snapped to detected speech. Text rarely shows up before it's spoken and doesn't linger in silence.
- **Consistent translation.** Whole sentences are translated (not line fragments), with surrounding context and a per-film glossary (names, terms, formal/informal address). Timing is never changed by translation.
- **Light enough for normal PCs.** `large-v3-turbo` + int8 + batched inference by default: ~1.5 GB VRAM on GPU, also usable on CPU-only machines. The translation model is picked for your hardware.
- **Built for long movies.** Everything is checked before the long work starts (GPU, Ollama, burn-in), progress is saved and resumes after an interruption, sleep is prevented, and you can cancel at any time.
- **Easy app.** Browser UI (English/Turkish) with progress, log, cancel and download. Optional burn-in with automatic HDR→SDR tone-mapping. A command line and a self-test are included too.

## Benchmark (summary)

Measured against official subtitles on short clips (≈2.5 min of audio, RTX 3080). Small sample: treat as a direction, not a final verdict. Run your own with `benchmark.py`.

**Speech recognition** (average of 2 clips)

| Setting | WER % ↓ | Sync: within ±0.5 s ↑ | Speed | Memory |
|---|---|---|---|---|
| large-v3 fp16 | 10.4 | 70 % | 22× real time | 4.3 GB VRAM |
| large-v3 int8 | 10.0 | 71 % | 24× | 2.4 GB VRAM |
| **large-v3-turbo int8 batched (default)** | 11.5 | **84 %** | **82×** | **1.5 GB VRAM** |
| large-v3-turbo int8 batched, CPU | 11.5 | 84 % | 7× | 2.1 GB RAM |

**Translation EN→TR** (chrF ↑, sentence-level translation)

| Model | Clip A (official subs) | Clip B | VRAM |
|---|---|---|---|
| qwen3:14b (default ≥ 11 GB VRAM) | 51.5 | 56.6 | ~9.8 GB |
| gemma3:12b | 47.3 | 57.0 | ~9.1 GB |
| gemma3:4b (default < 11 GB VRAM) | 45.3 | 51.8 | ~4.0 GB |

## Installation (Windows)

1. Download or clone this repository.
2. Double-click **`install.bat`**. It checks and installs only what is missing:
   Python 3.12, a virtual environment with the packages, NVIDIA CUDA/cuDNN libraries (if you have an NVIDIA GPU), FFmpeg, Ollama, the translation model recommended for your GPU and the speech model. It also adds a **SUB_AI** shortcut to your desktop.

<details>
<summary>Manual installation (Windows / Linux / macOS)</summary>

```bash
python -m venv subaivenv
# Windows: subaivenv\Scripts\activate    Linux/macOS: source subaivenv/bin/activate
pip install -r requirements.txt
# NVIDIA GPU (if CUDA 12 / cuDNN 9 are not installed system-wide):
pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
```

Also install [FFmpeg](https://www.ffmpeg.org/download.html) (`ffmpeg` and `ffprobe` on PATH) and, for translation, [Ollama](https://ollama.com) with a model, e.g. `ollama pull qwen3:14b` (or `gemma3:4b` for GPUs with less than 11 GB VRAM).
</details>

## Usage

### App (recommended)

Double-click the **SUB_AI** desktop shortcut (or `SUB_AI.bat`, or run `python app.py`). A page opens in your browser:

1. Pick a video from the `inputs` folder or paste a full path (small files can also be dropped in; large movies should be picked from the list, uploading copies the file).
2. Choose the spoken language (or auto-detect), the subtitle language and the translation model.
3. Optionally tick **burn into video**.
4. Press **Start**. When it's done, download the `.srt` from the page or open the `outputs` folder.

In VLC: open the video → **Subtitle → Add Subtitle File…** → select the `.srt`.

### Command line

```bash
python main.py
```

### Output files (`outputs/`)

- `<video>.<spoken-lang>.srt` – subtitles in the spoken language
- `<video>.<target-lang>.srt` – translated subtitles
- `<video>.glossary.json` – editable glossary (names, terms); edit it and run again with "reuse transcript" to re-translate consistently
- `<video>_subbed.mp4` – only if burn-in was selected

A global glossary can be put in `glossary.txt` in the project folder: `Source = Target` lines, or just names that must not be translated.

### Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `SUBAI_OLLAMA_MODEL` | `qwen3:14b` | Translation model for the command line |
| `SUBAI_REVIEW` | `0` | `1` = experimental second proofreading pass (no measurable gain in our benchmark) |
| `SUBAI_LANG` | system language | App language: `en` or `tr` |
| `SUBAI_OLLAMA_URL` | `http://localhost:11434` | Ollama address |
| `SUBAI_PORT` | first free from 7860 | App port |

### Self-test

```bash
python main.py --test
```

Checks GPU, Ollama, audio extraction, transcription and translation on the smallest video in `inputs` and prints a report.

### Benchmark

```bash
python benchmark.py --minutes 10 --llm qwen3:14b,gemma3:4b --review
```

Put a video and its official subtitles in `bench/` (`clip.mkv`, `clip.en.srt`, optionally `clip.tr.srt`). Compares Whisper settings (WER, sync, speed, memory) and Ollama models (chrF, speed; `--review` also measures the experimental proofreading pass). Results: `bench/results/results.md`.

## Türkçe

SUB_AI, altyazısı olmayan film ve dizilere **doğru zamanlanmış `.srt` altyazı** üretir ve yerel bir yapay zekâ modeliyle (Ollama) **tutarlı şekilde Türkçeye çevirir**. Her şey kendi bilgisayarında çalışır, hiçbir veri dışarı gönderilmez (internet sadece modelleri bir kez indirmek için gerekir).

- **Kurulum:** `install.bat` dosyasına çift tıkla; eksik olanları kurar ve masaüstüne **SUB_AI** kısayolu ekler.
- **Kullanım:** Kısayola çift tıkla, videoyu seç, dilleri ayarla, **Başlat**'a bas. VLC'de *Altyazı → Altyazı Dosyası Ekle…* ile `.srt` dosyasını aç.
- Arayüz sistem diline göre Türkçe/İngilizce açılır; *Gelişmiş* bölümünden değiştirilebilir.

## License

MIT. Models are downloaded separately and keep their own licenses (Whisper: MIT; Ollama models: see each model's license).
