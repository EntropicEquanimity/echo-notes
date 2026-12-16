from __future__ import annotations

import hashlib
import html
import time

import httpx

LANGUAGES: dict[str, str] = {
    "en": "English",
    "zh-TW": "Chinese (Traditional)",
    "zh-CN": "Chinese (Simplified)",
    "tl": "Tagalog (Filipino)",
    "ja": "Japanese",
    "ko": "Korean",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "vi": "Vietnamese",
    "th": "Thai",
    "id": "Indonesian",
    "ms": "Malay",
    "hi": "Hindi",
    "ar": "Arabic",
    "nl": "Dutch",
    "pl": "Polish",
    "tr": "Turkish",
    "uk": "Ukrainian",
}


class TranslateError(Exception):
    def __init__(self, message: str, done: dict[int, str] | None = None) -> None:
        super().__init__(message)
        self.done: dict[int, str] = done if done is not None else {}


def text_key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _err(exc: BaseException, done: dict[int, str]) -> TranslateError:
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status == 429:
            return TranslateError("Google is rate limiting requests (429)", done)
        return TranslateError(f"Translation request failed (HTTP {status})", done)
    if isinstance(exc, httpx.HTTPError):
        return TranslateError("Translation request failed", done)
    if isinstance(exc, (ValueError, KeyError, IndexError, TypeError)):
        return TranslateError("Unexpected translation response", done)
    raise exc


def _official(
    texts: list[str],
    target: str,
    api_key: str,
    client: httpx.Client,
    done: dict[int, str],
) -> list[str]:
    try:
        resp = client.post(
            "https://translation.googleapis.com/language/translate/v2",
            headers={"X-goog-api-key": api_key},
            json={"q": texts, "target": target, "format": "text"},
        )
        resp.raise_for_status()
        data = resp.json()["data"]["translations"]
        if len(data) != len(texts):
            raise ValueError("translation count mismatch")
        return [html.unescape(t["translatedText"]) for t in data]
    except Exception as exc:
        raise _err(exc, done) from exc


def _free(
    client: httpx.Client,
    sl: str,
    target: str,
    q: str,
    done: dict[int, str],
) -> str:
    try:
        resp = client.post(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": sl, "tl": target, "dt": "t"},
            data={"q": q},
        )
        resp.raise_for_status()
        body = resp.json()
        return "".join(part[0] for part in body[0] if part[0])
    except Exception as exc:
        raise _err(exc, done) from exc


def translate_texts(
    items: list[tuple[str, str]],
    target: str,
    api_key: str = "",
    client: httpx.Client | None = None,
    pause: float = 0.3,
) -> list[str]:
    if target not in LANGUAGES:
        raise ValueError(f"Unknown target language: {target}")

    results: list[str | None] = [None] * len(items)
    done: dict[int, str] = {}
    own_client = client is None
    client = client or httpx.Client()

    try:
        if api_key:
            batch: list[tuple[int, str]] = []
            batch_chars = 0

            def flush() -> None:
                if not batch:
                    return
                idxs = [i for i, _ in batch]
                out = _official(
                    [t for _, t in batch], target, api_key, client, done
                )
                for i, t in zip(idxs, out):
                    results[i] = t
                    done[i] = t
                batch.clear()

            for i, (text, source) in enumerate(items):
                text = text.replace("\n", " ")
                if not text.strip() or source == target:
                    results[i] = text
                    continue
                if len(batch) >= 128 or (batch and batch_chars + len(text) > 5000):
                    flush()
                    batch_chars = 0
                    time.sleep(pause)
                batch.append((i, text))
                batch_chars += len(text)
            flush()
        else:
            groups: dict[str, list[tuple[int, str]]] = {}
            for i, (text, source) in enumerate(items):
                text = text.replace("\n", " ")
                if not text.strip() or source == target:
                    results[i] = text
                    continue
                groups.setdefault(source, []).append((i, text))

            for source, group in groups.items():
                if source == "":
                    for i, text in group:
                        results[i] = _free(client, "auto", target, text, done)
                        done[i] = results[i]  # type: ignore[assignment]
                        time.sleep(pause)
                else:
                    sl = "zh-CN" if source == "zh" else source
                    batch: list[tuple[int, str]] = []
                    batch_chars = 0
                    for i, text in group:
                        if batch and batch_chars + len(text) + 1 > 4000:
                            _free_batch(client, sl, target, batch, results, done, pause)
                            batch = []
                            batch_chars = 0
                        batch.append((i, text))
                        batch_chars += len(text) + 1
                    if batch:
                        _free_batch(client, sl, target, batch, results, done, pause)
    finally:
        if own_client:
            client.close()

    return [r if r is not None else "" for r in results]


def _free_batch(
    client: httpx.Client,
    sl: str,
    target: str,
    batch: list[tuple[int, str]],
    results: list[str | None],
    done: dict[int, str],
    pause: float,
) -> None:
    idxs = [i for i, _ in batch]
    joined = "\n".join(t for _, t in batch)
    out = _free(client, sl, target, joined, done)
    time.sleep(pause)
    lines = out.split("\n")
    if len(lines) == len(batch):
        for i, t in zip(idxs, lines):
            results[i] = t
            done[i] = t
    else:
        for i, text in batch:
            results[i] = _free(client, sl, target, text, done)
            done[i] = results[i]  # type: ignore[assignment]
            time.sleep(pause)
