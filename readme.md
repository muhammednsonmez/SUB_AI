# SUBAI Auto Subtitler

A Python tool that generates accurately timed `.srt` subtitles for movies and series using Faster-Whisper, and optionally translates them with a local LLM (Ollama). The `.srt` can be loaded in VLC or any player.

<p align="center">
  <em>Screenshots</em>
</p>

<p align="center">
  <img src="images/TR_to_TR.png" alt="Turkish to Turkish" width="900">
  <br><br> <img src="images/EN_to_EN.png" alt="English to English" width="900">
</p>

## Features

- **Accurate sync:** Subtitle lines are built from word-level timestamps and snapped to speech regions detected by VAD, so subtitles don't appear before the dialogue or linger during silence.
- **Consistent translation:** Translation with a local LLM via Ollama (default `qwen3:14b`). A per-film glossary (names, terms, formal/informal address) is generated and editable; lines are translated in batches with surrounding context. Timestamps are never changed by translation.
- **Long-film safe:** All questions are asked up front, GPU/Ollama are checked before the long work starts, translation progress is saved and resumes after an interruption, and Windows sleep is prevented while running.
- **Audio handling:** Audio track selection for multi-track files; dialogue (center) channel is used for 5.1/7.1 audio.
- **Light & fast:** `large-v3-turbo` with int8 and batched inference by default (~1.5 GB VRAM, ~80x real time on an RTX 3080, also usable on CPU-only PCs); `large-v3` available for maximum accuracy. See the benchmark below.
- **Easy app:** browser UI with automatic hardware profile (picks the translation model for your GPU), progress, cancel and optional burn-in with HDR tone-mapping.
- **Self-test:** `python main.py --test` checks the whole pipeline on a short video and prints a report.

## Installation

1. Clone or download this repository.
2. Install the required Python libraries:
   ```bash
   pip install -r requirements.txt
   ```
3. Install [FFmpeg](https://www.ffmpeg.org/download.html) (`ffmpeg` and `ffprobe` on PATH).
4. For GPU: NVIDIA driver with CUDA 12 and cuDNN 9. Alternatively:
   ```bash
   pip install nvidia-cublas-cu12 nvidia-cudnn-cu12==9.*
   ```
5. For translation: install [Ollama](https://ollama.com) and pull a model:
   ```bash
   ollama pull qwen3:14b
   ```
   Another model can be used with the `SUBAI_OLLAMA_MODEL` environment variable.

## Usage

### App (recommended)

Double-click **`SUB_AI.bat`** (installs the requirements on first run) or run:

```bash
python app.py
```

A page opens in your browser:

1. Pick a video from the `inputs` folder, paste a full path, or drop a small file (large movies: use the list, uploading copies the file).
2. Choose the spoken language (or auto-detect), the subtitle language and the translation model.
3. Optionally tick **burn into video** (HDR sources are tone-mapped automatically).
4. Press **Start**. Progress, a log and a cancel button are shown; finished `.srt` files can be downloaded from the page.

In VLC: open the video → **Subtitle → Add Subtitle File…** → select the `.srt`.

### Command line

```bash
python main.py
```

Output files are written to **`outputs`**:

- `<video>.<source-lang>.srt` – original language subtitles
- `<video>.<target-lang>.srt` – translated subtitles
- `<video>.glossary.json` – editable glossary; edit it and re-run (reuse transcript) to re-translate consistently
- `<video>_subbed.mp4` – only if burn-in was selected

Optional global glossary: create `glossary.txt` in the project folder with `Source = Target` lines (or just names that must not be translated).

### Self-test

```bash
python main.py --test
```

### Benchmark

Compares Whisper settings (accuracy, timing, speed, memory) and Ollama models (translation quality) against official subtitles:

```bash
python benchmark.py --minutes 10 --llm qwen3:14b,qwen3:8b
```

Put a video and its official subtitles in `bench/` (e.g. `bench/clip.mkv`, `bench/clip.en.srt`, `bench/clip.tr.srt`). Results: `bench/results/results.md`.
