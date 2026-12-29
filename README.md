# AI Mock Interview Coach (STT + TTS)

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![CI](https://github.com/Prabirprojects/ai-mock-interview-coach/actions/workflows/ci.yml/badge.svg)](https://github.com/Prabirprojects/ai-mock-interview-coach/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Local AI Models](https://img.shields.io/badge/Local%20AI%20Models-Zero-8A2BE2)](#architecture)

A lightweight, **headless voice AI Mock Interview Coach** supporting **any custom role** (plus built-in fresher presets for QA/Manual Testing, Python & SQL, AI/ML, and HR). Records your spoken answers, runs pure-Python **Speech Radar** metrics (pace/WPM, long pauses, filler words), transcribes via **Gemini Cloud STT**, scores your answer across 4 dimensions, speaks back a sharper rewrite via **Gemini TTS**, and saves a complete **Markdown scorecard**.

---

## Architecture

```mermaid
flowchart LR
    U["You (Microphone)"] --> REC["recorder.py (16 kHz PCM)"]
    REC --> RADAR["speech_radar.py (WPM, pauses, fillers)"]
    REC --> STT["stt.py (Gemini Cloud STT)"]
    RADAR --> EVAL["evaluator.py (Scores + Rewrite)"]
    STT --> EVAL
    EVAL --> TTS["tts.py (Gemini TTS Voice)"]
    EVAL --> REP["reporter.py (Markdown Scorecard)"]
```

---

## Completed 5-Day Build Roadmap

- [x] **Day 1:** Project scaffold, **custom role resolver** + fresher question packs (`qa`, `python`, `ai_ml`, `hr`), microphone WAV recorder, pure-Python **Speech Radar** DSP, and unit tests.
- [x] **Day 2:** Cloud **STT** transcription (`stt.py`, `gemini-transcribe-1` with multimodal fallback) preserving filler words for Speech Radar WPM & hesitation analysis.
- [x] **Day 3:** **AI Interviewer Evaluator** (`evaluator.py`) — dynamic custom-role question generation + validated JSON scoring (*Clarity, STAR Structure, Technical Accuracy, Confidence*) + rewritten stronger spoken answer.
- [x] **Day 4:** **TTS Interviewer Voice** (`tts.py`, `gemini-3.8-flash-lite-tts`) — speaks interview questions aloud and reads back the upgraded answer via `sounddevice`.
- [x] **Day 5:** Full multi-question session runner (`main.py`), auto-saved **Markdown scorecards** in `reports/` (`reporter.py`), CLI flags (`--role`, `--questions`, `--no-tts`, `--text-only`, `--audio-file`, `--save-audio`), and full unit test suite.

---

## Quick Start

```powershell
uv venv .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
Copy-Item .env.example .env   # add your GEMINI_API_KEY
```

### Run a full voice interview
```powershell
.venv\Scripts\python.exe main.py --role "Backend Node.js Developer" --questions 5
```

### Useful modes
```powershell
# Preset role without TTS playback
.venv\Scripts\python.exe main.py --role qa --no-tts

# Score an existing WAV recording
.venv\Scripts\python.exe main.py --role python --audio-file recordings\sample.wav

# Text-only dry run (no microphone required)
.venv\Scripts\python.exe main.py --role ai_ml --text-only --questions 3
```

### Run unit tests
```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## Environment Variables

See [`.env.example`](.env.example):

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | *(required)* | API key from Google AI Studio |
| `GEMINI_STT_MODEL` | `gemini-transcribe-1` | Dedicated cloud STT model |
| `GEMINI_EVAL_MODEL` | `gemini-3.5-flash` | Evaluator & question generator |
| `GEMINI_TTS_MODEL` | `gemini-3.8-flash-lite-tts` | Spoken interviewer TTS model |
| `GEMINI_TTS_VOICE` | `Kore` | Prebuilt Gemini TTS voice name |
| `SAMPLE_RATE` | `16000` | Mic recording sample rate (Hz) |
| `PAUSE_THRESHOLD_SEC` | `1.5` | Long-pause threshold in seconds |
| `SILENCE_RMS_THRESHOLD` | `350` | RMS loudness floor for speech |

---

## License

Released under the [MIT License](LICENSE). Built by [Prabir kumar Pattanayak](https://github.com/Prabirprojects).
