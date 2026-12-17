# Echo Notes

A desktop meeting note taker for Windows. It records what you hear (Zoom, Teams, Meet, Discord, videos) and your microphone, transcribes on your PC, works out who said what, and writes Markdown notes with a local AI model.

## Features

- **Records any audio you hear**, using Windows loopback capture. No virtual cable needed.
- **Two passes.** Rough text while you talk; after you press Stop, the whole call is transcribed again more carefully.
- **Mixed languages.** English, Tagalog and Mandarin Chinese by default, including calls that switch between them. Chinese is written in Traditional or Simplified characters.
- **Remembers speakers.** Name a voice once and later meetings recognize it. When the match is doubtful it asks instead of guessing.
- **Your choice of AI** for summaries, titles and questions: a local model, or an installed Claude, Cursor, Grok or Antigravity command-line tool.
- **Download** as text, Markdown, Word, PDF or subtitles, and **Save Audio** as MP3.
- **Redo Speakers**: say how many people were there and the transcript is redone from the saved audio.
- **Share** by email draft, formatted copy, Discord webhook or a secret GitHub Gist.
- **Translate** a transcript with Google Translate.
- **Plain files.** Each meeting is a Markdown file in `Documents\EchoNotes` that opens in Obsidian or any editor.

## Requirements

- Windows 10 or 11
- Python 3.14 (the version it is tested on)
- An NVIDIA GPU is strongly recommended. Without one, speech recognition runs on the CPU and is much slower.
- Headphones. There is no echo removal, so speakers would be picked up again by your microphone.

## Setup

```powershell
git clone https://github.com/EntropicEquanimity/echo-notes.git
```

```powershell
cd echo-notes; python -m venv .venv; .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
.\.venv\Scripts\python.exe scripts\download_models.py
```

The last command downloads about 1.6 GB: Whisper `large-v3-turbo` and two small speaker models.

Then start it with `start_echo_notes.bat`, or:

```powershell
.\.venv\Scripts\python.exe launch.py
```

Closing the window quits the app, including any AI server it started.

## The AI engine

**Local (default).** Any OpenAI-compatible server. In Settings, set:

- **Server URL**, by default `http://127.0.0.1:8080/v1` (llama.cpp's `llama-server`)
- **Model name**
- **Server start command** (optional): a `.cmd`, `.bat` or program that starts your server. Echo Notes runs it on launch and stops it on exit. A server that is already running is used and left alone.

Ollama users can set the URL to `http://127.0.0.1:11434/v1` and the model to one they have pulled.

**Command-line tools.** Pick Claude, Cursor, Grok or Antigravity if it is installed and signed in. Your transcript is then sent to that company. Each tool runs in an empty temporary folder with its tools switched off or denied. Claude and Grok allow this fully. **Cursor and Antigravity can only be restricted, so a sentence spoken in a call could still trick them into reading a file on your PC.** Antigravity's restrictions have not been tested.

## What leaves your PC

Recording, transcription and speaker recognition never do. These do, and only when you choose them:

| You do this | Goes to |
|---|---|
| Pick a command-line AI engine | That tool's company |
| Press Translate | Google |
| Share to Discord | Your webhook's channel |
| Create a GitHub link | GitHub (anyone with the link can read it) |
| Email draft or copy | Wherever you send or paste it |

Translation uses Google's free web address out of the box. It is unofficial, can stop working, and may not be allowed by Google's terms. Add your own Cloud Translation API key in Settings to use the official API.

## Your data

- Notes and transcripts: `Documents\EchoNotes` (change it in Settings)
- Voice fingerprints: `speakers.json` in the same folder. Rename or forget people in Settings.
- Audio: kept in the `audio` folder there (about 230 MB per hour). **Save Audio** on a meeting gives one MP3. Untick **Keep audio** in Settings to delete it after the second pass
- Settings, including any API key or webhook: `config.json` next to the app, which Git ignores

Tell people when you are recording them. The law where you are may require their consent.

## Limits

- Similar-sounding voices, and people talking over each other, can be counted as one person.
- Accuracy on mixed Tagalog and Mandarin has not been measured.

## Development

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt; .\.venv\Scripts\python.exe -m pytest -q
```

Design and plan are in `docs/superpowers/`.

## Credits

Speech: [faster-whisper](https://github.com/SYSTRAN/faster-whisper). Speaker separation: [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) with [pyannote segmentation](https://huggingface.co/pyannote/segmentation-3.0) and [3D-Speaker](https://github.com/modelscope/3D-Speaker) models.

## License

[MIT](LICENSE)
