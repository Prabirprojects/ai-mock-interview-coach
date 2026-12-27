# AI Mock Interview Coach (STT + TTS)

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Local AI Models](https://img.shields.io/badge/Local%20AI%20Models-Zero-8A2BE2)](#architecture)

A lightweight, **headless voice AI Mock Interview Coach** supporting **any custom role** (plus built-in fresher presets for QA/Manual Testing, Python & SQL, AI/ML, and HR). Records your spoken answers, runs real-time **Speech Radar** metrics (pace/WPM, long pauses, filler words), scores your answer, and speaks back a sharper rewrite via TTS.

---

## Architecture

```mermaid
flowchart LR
    U["You (Microphone)"] --> REC["recorder.py (16 kHz PCM)"]
    REC --> RADAR["speech_radar.py (WPM, pauses, fillers)"]
    REC --> STT["Cloud STT (Day 2)"]
    RADAR --> EVAL["AI Coach Scoring (Day 3)"]
    STT --> EVAL
    EVAL --> TTS["Spoken Rewrite TTS (Day 4)"]
    EVAL --> REP["Markdown Scorecard (Day 5)"]
```

---

## 5-Day Build Roadmap

- [x] **Day 1:** Project scaffold, **custom role resolver** + fresher question packs (`qa`, `python`, `ai_ml`, `hr`), microphone WAV recorder, pure-Python **Speech Radar** DSP, and unit tests.
- [ ] **Day 2:** Cloud **STT** transcription (Gemini audio) + live WPM & filler-word breakdown on recorded answers.
- [ ] **Day 3:** **AI Interviewer Evaluator** — dynamic custom-role question generation + JSON scoring (*Clarity, STAR Structure, Technical Accuracy, Confidence*) + rewritten stronger answer.
- [ ] **Day 4:** **TTS Interviewer Voice** — speaks interview questions aloud and reads back the upgraded answer.
- [ ] **Day 5:** Full multi-question session runner, auto-saved Markdown scorecards in `reports/`, demo output, and GitHub polish.

---

## Quick Start (Day 1)

```powershell
uv venv .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe main.py --role "Backend Node.js Developer"
```

Run tests:
```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## License

Released under the [MIT License](LICENSE). Built by [Prabir kumar Pattanayak](https://github.com/Prabirprojects).
