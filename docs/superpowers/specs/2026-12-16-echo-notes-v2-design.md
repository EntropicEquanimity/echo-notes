# Echo Notes v2: design

Date: 2026-12-16
Status: approved 2026-12-16

## Why

Echo Notes is a Windows desktop note taker that records computer audio and the
microphone, transcribes on this PC and writes meeting notes. The owner wants a
record of calls they can trust, look back at and share. Today it mishears, does
not know who is speaking, cannot export a transcript, and its summaries fail.

## Current state

- Python 3.14, FastAPI backend, plain HTML/JS frontend shown in an Edge app
  window. `launch.py` starts it; `pythonw` keeps it running in the background.
- Meetings are Markdown files in `Documents\EchoNotes`. Existing files must keep
  opening.
- Speech is `faster-whisper` with `small.en` (English only). Calls can
  mix English, Tagalog and Chinese.
- Audio is cut by a volume threshold with a hard 14 s limit, each 100 ms packet
  is resampled on its own, and decoding runs at temperature 0 with no fallback,
  which allows repeat loops.
- Summaries use Ollama, which has no models installed, so every request returns
  404.
- There is no transcript download. Closing the window does not stop the app.
- The server accepts requests from any origin with no check.
- The project is not a git repository.

Hardware: RTX 3060 Ti, 8 GB.

## Goals

1. Noticeably better transcription of English, Tagalog and Mandarin Chinese,
   including calls that mix them.
2. Recognize speakers, let the owner name them once, remember them.
3. Download transcripts and notes, and share them three ways.
4. All AI runs on this PC or through an installed AI command-line tool.
   Translation is the one exception and uses Google Translate.
5. Public GitHub repository under the MIT license.
6. Translate a transcript into other languages.

## Non-goals

- macOS, Linux, mobile, or an installer.
- Accurate speaker names while a call is still going.
- Translation during a call. The transcript itself stays as spoken.
- Screen or slide capture (keep the existing placeholder field).

## Anti-goals (any of these is a failure)

- Losing a recording or transcript.
- Anything leaving the PC without the owner choosing it.
- Putting the wrong name on a voice with no sign of doubt.
- Private recordings, notes, settings, logs or voice data in the public repo.

## Approaches

**Accuracy**

| | Trade-off |
|---|---|
| A. Rough text live, accurate redo after Stop (**chosen**) | Better words and speakers; a wait after each call; audio must be kept until the redo succeeds |
| B. Best possible live only | No wait, no audio saved; more mix-ups that cannot be redone |

**Speakers**

| | Trade-off |
|---|---|
| 1. sherpa-onnx with small speaker models (**chosen**) | About 55 MB, no account, fits the current app; weaker on overlapping voices |
| 2. pyannote on PyTorch | Probably better on overlaps; several GB, Hugging Face account and terms |
| 3. Match a voice to each text line | Smallest; two people in one line get one name |

The owner approved downloading the speaker models and the large-v3-turbo speech
model (about 1.6 GB).

**Translation**

| | Trade-off |
|---|---|
| Official Cloud Translation API with the user's own key | Reliable; needs a Google Cloud account and billing |
| Free unofficial Google endpoint | No setup; unsupported, can break, may breach Google's terms |
| Both (**chosen**) | Works out of the box; the key is used when set |

**Shape of the app:** extend the current app. A native window or a rewrite would
add dependencies without serving any goal.

## Design

### Recording and transcription

- One speech model, `large-v3-turbo`, for both passes. Both handle speakers
  switching between English, Tagalog and Mandarin, including mid-call, without
  translating.
- Chinese is written in Traditional characters (Taiwan) by default, with a
  setting for Simplified.
- Speaker models must work on Chinese as well as English.
- Live pass: rough lines as now, with the chunking and resampling faults fixed.
- Accurate pass: starts after Stop, redoes each channel from the saved audio
  with whole-call context, repeat-loop protection, speaker separation and name
  matching, then replaces the rough transcript. Progress is shown. The summary
  runs after it.
- The owner takes calls on headphones, so there is no echo removal. Settings
  and README say headphones are expected.
- Audio is kept per channel (about 115 MB per hour each) so it can be saved as
  an MP3. With "Keep audio" off (it is on by default, changed 2026-12-17) it is
  deleted after the accurate pass succeeds. If the pass fails or the app
  closes first, the rough transcript and audio stay, and the pass can be retried
  or resumes at next launch.
- Imported audio files get the same accurate pass.

### Speakers

- Separation runs on both channels, so people sharing the owner's microphone are
  separated too.
- A single microphone voice is shown as "You" until the owner sets a name. With
  several microphone voices and the owner's voice not yet known, they are all
  "Speaker N" with a "This is me" action. Never guess which one is the owner.
- Unknown voices appear as "Speaker 1", "Speaker 2". Clicking a label names it
  and updates that meeting; the voice is recognized in later meetings.
- When a match is doubtful, keep "Speaker N" and suggest the name instead of
  applying it.
- A Speakers screen renames and forgets people. Voice fingerprints are stored
  only on this PC, in the notes folder, never in the repo.
- Meetings saved without audio can have labels renamed by hand but cannot teach
  a voice.
- Renaming must not lose whether a line came from the microphone or computer.

### Translation

- A Translate action on a saved transcript, with a choice of target language from
  those Google Translate supports.
- The original is never overwritten. The translation shows alongside it, is saved
  with the meeting, and can be chosen for download and sharing (original,
  translation or both).
- Without a key it uses the free unofficial endpoint; with a Google Cloud API key
  in Settings it uses the official API. If either fails, say why; do not switch
  routes silently. The key stays in local settings, never in the repo.
- Settings and the Translate action say that the text is sent to Google. Nothing
  is translated automatically.

### AI engine

- One setting chooses the engine for summaries, titles and questions: Local,
  Claude, Cursor, Grok or Antigravity. Only installed tools are listed.
- Local is the default: any OpenAI-compatible server. By default Echo Notes
  manages llama.cpp running Qwen 4, with the start command configurable. Ollama
  users can point at its OpenAI-compatible address. The Ollama-specific code is
  removed.
- Qwen starts when the app opens, sized to leave graphics memory for the speech
  model. It stops when the app closes. A server that was already running is
  reused and left running.
- Command-line engines are labelled "sends your transcript to <company>". Never
  fall back from Local to one of them automatically.
- Transcripts are untrusted text. Each tool runs in an empty temporary folder
  with every tool disabled where it allows that (Claude, Grok), otherwise in its
  strictest read-only or deny-all mode (Cursor, Antigravity). Block web access,
  connectors and MCP servers wherever a tool allows it. A tool that cannot even
  be held to read-only is not offered.
- The owner accepts offering Cursor and Antigravity although a hostile line in a
  transcript could trick them into reading a local file, which would then reach
  that company. Settings shows that warning when either is chosen.
- Long transcripts are summarized in parts, within Qwen's 16k context.

### Closing

Closing the window ends the app and the servers it started, after a short grace
period so a page reload does not quit. Closing during a recording warns first;
if closed anyway, the recording is saved and the accurate pass runs next launch.

### Download and share

- Download transcript as TXT, Markdown, Word, PDF or SRT. Download notes as
  Markdown, Word, PDF or TXT. Accented and Chinese characters must survive in every format.
- Email and chat: open an email draft, or copy formatted notes. If the notes are
  too long for a draft link, copy them and say to paste.
- Discord: post to a webhook set in Settings; long content goes as an attached
  file.
- Private link: upload to a secret GitHub Gist with the signed-in `gh` tool.
  Show the links created, with delete. Unavailable without `gh`.
- Before Discord or Gist, show what will be sent and ask. Choose notes,
  transcript or both; default notes.

### Safety

The server listens on this PC only and rejects requests that do not come from
its own window.

### Publishing

- Repository `echo-notes`, public, under the GitHub account
  `EntropicEquanimity`, MIT license with that name.
- Commit with the account's GitHub no-reply email.
- Exclude settings, logs, audio, notes, voice data and the virtual environment.
  Check the files for personal paths and data before the first push.
- README covers setup for someone else: Python, the local engine, first-run
  model downloads and the AI tool options.
- Make a baseline commit before changing code, so every change can be undone.

## Done when

- A fresh launch produces a summary with Qwen.
- Closing the window leaves no Echo Notes or app-started Qwen process.
- Each download format opens with the right content.
- On a short test call mixing English, Tagalog and Mandarin, the new transcript
  is clearly better than the old pipeline's, and a speaker named once is recognized in a
  second recording.
- Each installed AI tool produces a summary.
- A transcript translates into another language and downloads correctly.
- The public repo contains no private data.

## Checkpoint

Build the transcription and speaker work first. The owner then records a short
test call with "Keep audio" on, compares old and new text, and judges the
Tagalog and Chinese before the rest is built. If the result is not good enough, any other
model download needs the owner's approval.

## Left to the builder

Libraries for Word and PDF, chunking and matching thresholds, module layout,
screen layout within the current visual style, tests.
