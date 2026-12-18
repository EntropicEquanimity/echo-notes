# Measured Quality Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `evals/run.py` measures Echo Notes' transcription, speaker separation, speaker memory and speed, through the app's own code, and writes reproducible results.

**Architecture:** Pure metric code (`metrics.py`), dataset download and preparation (`datasets.py`), thin drivers of `backend` code (`pipeline.py`), orchestration (`run.py`) and Markdown rendering (`report.py`). Nothing in `backend/` changes.

**Tech Stack:** Python 3.14, the app's `requirements.txt`, plus `jiwer` and `scipy` (`requirements-evals.txt`), pytest.

## Global Constraints

- Go through the app's code: `WhisperTranscriber.transcribe_block`, `audio_capture._StreamChunker`, `redo._transcribe_audio`, `redo._split_channel`, `IsolatedSpeakers`, `VoiceStore`, `assign_labels`, `fit_to_count`. No reimplementation.
- Settings are `AppSettings()` defaults (model `large-v3-turbo`, languages `en,tl,zh`, `traditional`). Never call `load_settings()`/`save_settings()` and never import `backend.main`: both write to the user's files.
- Every results table states date, hardware, model versions and sample size.
- Audio and datasets live under `evals/data/` (git-ignored). Nothing under it is committed.
- No personal paths, user names or host names in code, results JSON or Markdown. Paths in output are relative to the repo.
- Scratch files of the app (voice store, temporary WAVs) go under `evals/data/work/`.
- All tests under `tests/` run without network, models or GPU.
- `--quick` finishes in a few minutes on CPU; `--full` in about an hour or less on the GPU.

## Review Focus

- A download interrupted or answered 503 (the AMI mirror does this often): retry, never leave a truncated file under its final name.
- `--device cuda` when CUDA fails to load: the app silently falls back to CPU; the eval must stop with a clear message instead of reporting CPU speed as GPU speed.
- A hypothesis that is empty, or a reference speaker the diarizer never separates: counted as errors or `not_separated`, never dropped from the denominator.
- A long run that dies late: results for finished sections are already on disk.
- Running on Windows: `IsolatedSpeakers` spawns a child process, so `run.py` needs an `if __name__ == "__main__":` guard and must work when started as `python evals/run.py`.

---

### Task 1: Metrics

**Files:** Create `evals/__init__.py` (empty), `evals/metrics.py`, `requirements-evals.txt` (`-r requirements.txt`, `jiwer`, `scipy`); add `-r requirements-evals.txt` use to `requirements-dev.txt` (`jiwer`, `scipy` lines). Test `tests/test_eval_metrics.py`.

**Produces:**

```python
def normalize_words(text: str) -> str      # NFKC, lower-case, apostrophes removed, other punctuation/symbols -> space, spaces collapsed
def normalize_chars(text: str) -> str      # traditional->simplified (OpenCC "t2s"), then drop punctuation, symbols and ALL whitespace, lower-case
def mixed_tokens(text: str) -> list[str]   # after t2s: each CJK ideograph is one token, other letter/digit runs are words
def error_rate(refs: list[str], hyps: list[str], unit: str) -> dict
    # unit "word" | "char" | "mixed"; corpus level. Returns {"rate", "errors", "substitutions",
    # "deletions", "insertions", "ref_units"}. Uses jiwer. Empty hyps count as deletions.
Segment = tuple[float, float, str]         # start, end, speaker
def diarization_error(ref: list[Segment], hyp: list[Segment], collar: float = 0.0, skip_overlap: bool = False) -> dict
    # {"der", "missed", "false_alarm", "confusion", "total"} (seconds except der). NIST definition:
    # collar is excluded on EACH side of every reference boundary; with skip_overlap, time where two or
    # more reference speakers talk is excluded; speakers are mapped one-to-one by
    # scipy.optimize.linear_sum_assignment on co-occurring scored time. Exact interval sweep, no frames.
def main_labels(ref: list[Segment], hyp: list[Segment]) -> dict[str, str | None]
    # for each reference speaker: the hyp label sharing most time with them among labels whose own
    # majority reference speaker is them; None if there is none.
def memory_outcome(speaker: str, label: str | None, suggestion: str | None, known: bool) -> str
    # "not_separated" (label None); label "Speaker N": "asked_right" / "asked_wrong" (a suggestion) or
    # "unnamed"; otherwise "named_right" (known and label == speaker) or "named_wrong".
    # With known=False a suggestion is always "asked_wrong" and any name "named_wrong".
def tally(outcomes: list[str]) -> dict[str, int]   # all six keys present, plus "trials"
```

- [ ] **Step 1: Write the failing tests.** Required cases (exact values):
  - `normalize_words("Hello, World — it's 5 o'clock!") == "hello world its 5 oclock"`
  - `normalize_chars("學習 中文。") == "学习中文"`
  - `mixed_tokens("我们 use Zoom, 好吗?") == ["我", "们", "use", "zoom", "好", "吗"]`
  - `error_rate(["the cat sat"], ["the bat sat down"], "word")`: substitutions 1, insertions 1, deletions 0, ref_units 3, rate == 2/3
  - `error_rate(["今天天气"], [""], "char")`: deletions 4, rate 1.0
  - corpus level: `error_rate(["a b c d", "e"], ["a b c d", "x"], "word")["rate"] == 0.2`
  - DER: ref `[(0,10,"A"),(10,20,"B")]` with hyp `[(0,10,"1"),(10,20,"2")]` -> 0.0; hyp all `"1"` -> confusion 10, der 0.5; hyp `[(0,10,"1")]` -> missed 10, der 0.5; extra hyp speech `(20,25,"2")` -> false_alarm 5, der 0.25; `collar=0.25` with hyp boundary at 10.2 instead of 10 -> 0.0
  - DER overlap: ref `[(0,10,"A"),(5,10,"B")]`, hyp `[(0,10,"1")]` -> total 15, missed 5; with `skip_overlap=True` -> total 5, der 0.0
  - DER with no reference speech -> `der` is `None`, no exception
  - `main_labels`: a label mostly belonging to A that also covers a bit of B gives `{"A": label, "B": None}`
  - `memory_outcome`: one assertion per branch above; `tally([])["trials"] == 0`
- [ ] **Step 2: Run** `python -m pytest tests/test_eval_metrics.py -q` — expected: fails to import.
- [ ] **Step 3: Implement `evals/metrics.py`.**
- [ ] **Step 4: Run again** — expected: all pass. **Commit** `feat(evals): metric code`.

### Task 2: Datasets

**Files:** Create `evals/datasets.py`, `evals/DATASETS.md`; add `evals/data/` and `evals/results/*-quick.*` to `.gitignore`. Test `tests/test_eval_datasets.py`.

**Sources (pinned):**

| Set | Source | Licence |
|---|---|---|
| FLEURS `en_us`, `cmn_hans_cn`, `fil_ph`, test split | `https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/{code}/test.tsv` and `.../data/{code}/audio/test.tar.gz` | CC BY 4.0 |
| AMI headset-mix audio | `https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{m}/audio/{m}.Mix-Headset.wav` | CC BY 4.0 |
| AMI reference speaker times | `https://raw.githubusercontent.com/BUTSpeechFIT/AMI-diarization-setup/2509d8933721023fab4def2618aabd5c28eb82e9/only_words/rttms/test/{m}.rttm` | Apache-2.0 (derived from AMI annotations, CC BY 4.0) |

TSV columns, tab-separated, no header, no quoting: `id, file_name, raw_transcription, transcription, chars, num_samples, gender`. Archive members are `test/<file_name>`.

**Produces:**

```python
DATA_DIR: Path                                  # evals/data
FLEURS_CODES = {"en": "en_us", "zh": "cmn_hans_cn", "tl": "fil_ph"}
AMI_SERIES = ("ES2004", "IS1009", "TS3003", "EN2002")   # the standard AMI test split; each series is one group of 4 people
@dataclass(frozen=True)
class Clip: id: str; path: Path; text: str      # text = raw_transcription
def fleurs(lang: str, count: int, data_dir: Path = DATA_DIR) -> list[Clip]
def ami(meeting: str, data_dir: Path = DATA_DIR) -> tuple[Path, list[metrics.Segment]]
def read_rttm(text: str) -> list[metrics.Segment]        # SPEAKER file 1 start duration <NA> <NA> name ...
def read_audio(path: Path) -> np.ndarray                 # WhisperTranscriber._decode_audio_file_16k
def write_wav(path: Path, audio: np.ndarray) -> None     # 16 kHz mono int16
def join(clips: list[np.ndarray], gap_seconds: float) -> np.ndarray   # silence between, none at the ends
def trim_silence(audio: np.ndarray, threshold: float = 0.005, keep_seconds: float = 0.05) -> np.ndarray  # 20 ms RMS frames, edges only
def download(url: str, dest: Path, attempts: int = 30) -> Path   # to dest + ".part", size checked against Content-Length, then renamed; waits min(60, 2**n) s after 5xx/network errors, no retry on 4xx; keeps an existing dest; prints progress
```

`fleurs` takes the first `count` archive members in archive order whose sentence `id` has not been taken yet, streaming the tarball (`tarfile` mode `"r|gz"`) and stopping as soon as it has enough. It writes only `Path(member.name).name` for regular files (no `extractall`). It records what it took in `data_dir/fleurs/<code>/manifest.json` and reuses it when the manifest already holds at least `count`, so a smaller run is a prefix of a larger one.

- [ ] **Step 1: Write the failing tests** (build a small `tar.gz` and TSV in `tmp_path` and replace the module's `_open(url)` helper, the only function that touches the network): selection order and duplicate-id skipping; a second call with a smaller count does not open the network; a member named `test/../../evil.wav` is written as `evil.wav` inside the data folder or skipped, never outside; `read_rttm` parses two lines; `join` of two 1 s arrays with 0.5 s gap has 40000 samples; `trim_silence` removes 1 s of leading zeros but keeps 0.05 s; `download` retries after a 503 and leaves no `dest` when every attempt fails or the body is short.
- [ ] **Step 2: Run** — fail. **Step 3: Implement**, and write `DATASETS.md`: table above, attribution lines for FLEURS (Conneau et al., 2022), AMI (Carletta et al.) and BUTSpeechFIT, what is taken from each, that audio is never committed, and that the pyannote segmentation model was trained partly on AMI's training split (test meetings are held out, but other audio will likely score worse).
- [ ] **Step 4: Run** — pass. **Commit** `feat(evals): dataset download and licences`.

### Task 3: Driving the app's code

**Files:** Create `evals/pipeline.py`. Test `tests/test_eval_pipeline.py`.

**Consumes:** `backend.*`, `evals.metrics`, `evals.datasets.write_wav`.

**Produces:**

```python
def settings(device: str) -> AppSettings                     # AppSettings(whisper_device=device)
def load_transcriber(device: str, model: str) -> WhisperTranscriber   # ensure_loaded; RuntimeError if device=="cuda" and status["device"]!="cuda"
def live_pass(audio: np.ndarray, transcriber, cfg: AppSettings) -> str
def careful_pass(wav: Path, transcriber, speakers, cfg: AppSettings, work: Path) -> str
def diarize(audio: np.ndarray, speakers) -> list[Turn]       # speakers.diarize with a progress line every 10 %
class CachedTurns:   # wraps real speakers: available() True, diarize(audio, on_progress=None) returns the given turns, embed delegates
    def __init__(self, turns: list[Turn], speakers) -> None
def label_meeting(audio, turns, transcriber, speakers, store) -> tuple[list[Segment], dict[str, list[float]], dict[str, str]]
    # redo._split_channel("system", audio, transcriber, CachedTurns(turns, speakers), store, threading.Lock(), 1, lambda f: None, None)
```

`live_pass`: feed the audio to `_StreamChunker("system", "System Audio", cfg.vad_threshold, cfg.silence_duration, cfg.max_chunk_duration)` in 0.1 s packets, with `audio_capture.time` replaced for the duration (context manager that restores it) by a fake clock that advances 0.1 s per packet, so pauses are judged in audio time. Call `push_audio` then `tick` per packet, `flush()` at the end. Transcribe each chunk exactly as `main._transcribe_worker` does (no prompt, `accurate=False`), join the texts with spaces.

`careful_pass`: `redo._transcribe_audio({"system": wav}, transcriber, speakers, VoiceStore(work / "empty-speakers.json"), threading.Lock(), cfg, lambda stage, value: None, {})`; join `segment.text` in timestamp order with spaces.

- [ ] **Step 1: Write the failing tests** with a fake transcriber (records calls; `_speech_blocks` returns `[(0, len(audio))]`; `_decode_audio_file_16k` returns the real staticmethod) and a fake speakers object:
  - `live_pass` on 2 s tone, 2 s silence, 2 s tone makes exactly 2 transcribe calls, each with `accurate` absent or False and no `prompt`; on 30 s continuous tone no chunk is longer than 14 s
  - `audio_capture.time` is the real `time` module again afterwards, also when the transcriber raises
  - `careful_pass` with two fake turns calls with `accurate=True` and passes the first text as the second call's prompt
  - `label_meeting` with an enrolled store returns the enrolled name for the matching cluster
  - `load_transcriber("cuda", ...)` raises when the fake reports `cpu`
- [ ] **Step 2: Run** — fail. **Step 3: Implement.** **Step 4: Run** — pass. **Commit** `feat(evals): run the app's own passes`.

### Task 4: Runner and report

**Files:** Create `evals/run.py`, `evals/report.py`. Test `tests/test_eval_report.py`.

**CLI:** `python evals/run.py (--quick | --full) [--device auto|cpu|cuda] [--model large-v3-turbo] [--models-dir DIR] [--meetings all] [--only transcription,codeswitch,diarization,memory,speed] [--update-readme]`. `--device` defaults to `auto` with `--quick` and `cuda` with `--full`.

**Sizes:**

| | quick | full |
|---|---|---|
| FLEURS clips per language | 3 | 100 |
| clips per recording (1.5 s apart) | 3 | 20 |
| code-switch items per pair (en+zh, en+tl) | 1 | 20 |
| code-switch pauses | 0.3 s and 1.5 s | same |
| AMI meetings | ES2004a, ES2004b, first 4 min | a and b of the 4 series (`--meetings all`: a–d) |
| CPU speed sample | the English recording | first 10 English clips, on `cpu` |

**Sections:**
1. *Transcription*: bring every clip to one speaking level (`datasets.level`, -26 dBFS; FLEURS volume varies too much to score otherwise), and also run `live_pass` on the files as published. Per language build recordings, run `live_pass` and `careful_pass`, score corpus level: `en`/`tl` unit `word`, `zh` unit `char`.
2. *Code-switching*: item k = `trim_silence(english clip)`, gap, `trim_silence(other clip)`, order swapped on odd k. One recording per (pair, pause), items 3 s apart. Unit `mixed`. Uses clips from the transcription section.
3. *Diarization*: per meeting `diarize` once through `IsolatedSpeakers`; DER for those turns and for `fit_to_count(audio, turns, speakers.embed, true_count)` ("Redo Speakers"), each with (`collar=0`, overlap scored) and (`collar=0.25`, `skip_overlap=True`). Overall = summed errors / summed totals. Also speakers found vs true.
4. *Speaker memory*: per series enrol from meeting `a`: `label_meeting` with an empty store, `main_labels` against the reference, `store.remember(ref_id, voices[label])` as naming a voice in the app does. Store A holds all enrolled people; per series store B holds everyone except that series. Test on meeting `b` (and `c`, `d` with `--meetings all`): known trials against A, unknown trials against B; `memory_outcome` + `tally`. Count `not_enrolled` separately. Turns are reused from section 3.
5. *Speed*: real-time factor (seconds of processing / seconds of audio, model already loaded) for the live pass, the careful pass, and diarization alone, summed over sections 1 and 3 on the chosen device; then the CPU sample if the device was `cuda`. Say that diarization runs on the CPU either way (the sherpa-onnx package has no CUDA).

**Results:** `evals/results/<YYYY-MM-DD>.json` (`-quick` suffix for quick) and `.md`, rewritten after every section. Top level: `date, mode, complete, command, app_commit, app_dirty, device, hardware{os,cpu,ram_gb,gpu}, versions{python,faster_whisper,ctranslate2,sherpa_onnx,whisper_model,whisper_revision,speaker_models{file: sha256[:12]}}, settings{languages,chinese_script}, sections{...}`.

**Produces:** `report.markdown(results: dict) -> str` (header line with date, hardware, versions; one table per present section, each with its sample size; a "QUICK RUN: too small to quote" banner for quick runs, "INCOMPLETE" when `complete` is false) and `report.update_readme(readme: str, table: str) -> str`, replacing what is between `<!-- evals:start -->` and `<!-- evals:end -->`; `ValueError` if the markers are missing. `--update-readme` is refused for a quick or incomplete run.

- [ ] **Step 1: Write the failing tests:** `markdown` on a hand-made full results dict contains the date, the GPU name, `100 clips` and both pass names; a quick dict contains `QUICK RUN`; a section that is absent makes no table; `update_readme` replaces only between the markers and raises without them.
- [ ] **Step 2: Run** — fail. **Step 3: Implement both files.** **Step 4: Run** `python -m pytest -q` — all pass. **Commit** `feat(evals): runner and report`.
- [ ] **Step 5: Verify for real:** `python evals/run.py --quick --device cpu` exits 0, and the Markdown has all five sections. Cross-check `diarization_error` against `pyannote.metrics` on the quick run's meetings in a throwaway environment.

### Task 5: README and pull request

**Files:** Modify `README.md`.

- [ ] Add "Quality, measured": method in a few lines, what each number means, the limits of the sample, and `<!-- evals:start -->` … `<!-- evals:end -->` holding a clearly marked **PENDING** placeholder.
- [ ] Add "Security design" from the code: the CLI engines' empty temporary folder and per-tool switches, the Cursor/Antigravity caveat, the local server's `Host`/`Origin` check, no shell when starting tools, the kill job, secrets kept in `config.json`; and what leaves the PC, including the model downloads and Hugging Face check at model load.
- [ ] Add the owner's PowerShell steps to the PR description and to the README.
- [ ] Check the diff for secrets, audio, personal paths. Commit, push the branch, open the PR. Never push to `main`.
