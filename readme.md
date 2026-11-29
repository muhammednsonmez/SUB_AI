# SUB_AI — accurate, local, AI subtitles

Generate **well-timed `.srt` subtitles** for movies and series that have none, and **translate them consistently** with a local LLM — everything runs on your own PC, nothing is uploaded (internet is only needed once, to download the models). Load the result in VLC (or any player), or burn it into the video.

<p align="center">
  <img src="images/app.png" alt="SUB_AI app" width="900">
</p>

## Why SUB_AI

- **Subtitles that don't jump ahead.** Lines are built from word-level timestamps, split at pauses, sentence ends and natural break points, and snapped to detected speech. Text rarely shows up before it's spoken and doesn't linger in silence.
- **Consistent translation.** Whole sentences are translated (not line fragments), with surrounding context and a per-film glossary (names, terms, formal/informal address). Timing is never changed by translation.
- **Runs on normal PCs.** `large-v3` with int8 by default (~2.4 GB VRAM, a 3-hour movie in about 10–12 minutes on an RTX 3080); without a GPU it uses lighter settings on the CPU. The translation model is picked for your hardware.
- **Built for long movies.** Everything is checked before the long work starts (GPU, Ollama, burn-in), progress is saved and resumes after an interruption, sleep is prevented, and you can cancel at any time.
- **Easy app.** A local page in your browser (English/Turkish): a live preview shows each new subtitle line as it is created, plus a timeline of speech and subtitles, progress, cancel and download. Optional burn-in with automatic HDR→SDR tone-mapping. A command line and a self-test are included too.

## Benchmark (summary)

Measured against official subtitles on short clips (≈2.5 min of audio, RTX 3080). Small sample: treat as a direction, not a final verdict. Run your own with `benchmark.py`.

**Speech recognition** (English: average of 2 clips vs. official subtitles; Turkish: 14-min commentary video vs. large-v3 fp16)

| Setting | English WER % ↓ | Turkish | Sync within ±0.5 s ↑ | Speed (GPU) | Memory |
|---|---|---|---|---|---|
| **large-v3 int8 (default with a GPU)** | **10.0** | ≈ fp16 (3.8 % different) | 71–76 % | 15–24× real time | 2.4 GB VRAM |
| large-v3 fp16 | 10.4 | reference | 70 % | 13–22× | 4.3 GB VRAM |
| large-v3-turbo int8 (default for English without a GPU) | 12.7 | 6.5 % different, more wrong words | 59 % | 27–60× | 1.2 GB VRAM |
| small int8, CPU | 11.5 | not suitable | 80 % | 7–9× on CPU | 0.7 GB RAM |

Batched inference is off: it only adds speed, and in our tests it either dropped speech at the end of a window or lowered accuracy.

**Translation EN→TR** (chrF ↑, sentence-level translation)

| Model | Clip A (official subs) | Clip B | VRAM |
|---|---|---|---|
| qwen3:14b (default ≥ 11 GB VRAM) | 51.5 | 56.6 | ~9.8 GB |
| gemma3:12b | 47.3 | 57.0 | ~9.1 GB |
| gemma3:4b (default < 11 GB VRAM) | 45.3 | 51.8 | ~4.0 GB |

## Installation (Windows)

1. Download or clone this repository.
2. Double-click **`install.bat`**. It checks and installs only what is missing:
   Python 3.12, a virtual environment with the packages, NVIDIA CUDA/cuDNN libraries (if you have an NVIDIA GPU), FFmpeg, Ollama, the translation model recommended for your GPU and the speech model.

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

Double-click **`SUB_AI.bat`** (or run `python app.py`). A page opens in your browser (it only listens on 127.0.0.1):

1. Press **Browse…** to pick a video anywhere on your PC (or choose one from the `inputs` folder, or drop a small file onto the preview).
2. Choose the spoken language (or auto-detect), the subtitle language and the translation model.
3. Optionally tick **burn into video**.
4. Press **Create subtitles**. New lines appear on the preview as they are made; when it's done, download the `.srt` or open the output folder.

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

- **Kurulum:** `install.bat` dosyasına çift tıkla; eksik olanları kurar.
- **Kullanım:** `SUB_AI.bat` dosyasına çift tıkla, videoyu seç, dilleri ayarla, **Başlat**'a bas. VLC'de *Altyazı → Altyazı Dosyası Ekle…* ile `.srt` dosyasını aç.
- Arayüz sistem diline göre Türkçe/İngilizce açılır; *Gelişmiş* bölümünden değiştirilebilir.

## License

MIT. Models are downloaded separately and keep their own licenses (Whisper: MIT; Ollama models: see each model's license).
