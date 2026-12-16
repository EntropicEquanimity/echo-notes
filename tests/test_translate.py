from __future__ import annotations

import json
import pytest
import httpx

from backend.translate import translate_texts, TranslateError


def _make_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_unknown_target_raises_value_error():
    with pytest.raises(ValueError, match="Unknown target language"):
        translate_texts([("hello", "en")], "xx", pause=0)


def test_blank_and_same_language_items_unchanged():
    def handler(request):
        raise AssertionError("should not make HTTP requests")

    client = _make_client(handler)
    items = [("salut", "fr"), ("", "en"), ("   ", "en"), ("bonjour", "fr")]
    result = translate_texts(items, "fr", client=client, pause=0)
    assert result == ["salut", "", "   ", "bonjour"]


def test_order_kept_with_interleaved_languages():
    call_count = 0

    def handler(request):
        nonlocal call_count
        call_count += 1
        q = json.loads(request.content)
        translations = [{"translatedText": f"translated_{i}"} for i in range(len(q["q"]))]
        return httpx.Response(200, json={"data": {"translations": translations}})

    client = _make_client(handler)
    items = [("hello", "en"), ("bonjour", "fr"), ("hola", "es"), ("ciao", "it")]
    result = translate_texts(items, "ja", api_key="key", client=client, pause=0)
    assert result == ["translated_0", "translated_1", "translated_2", "translated_3"]


def test_api_key_in_header_not_url():
    captured_headers = {}
    captured_url = {}

    def handler(request):
        captured_headers.update(dict(request.headers))
        captured_url["url"] = str(request.url)
        q = json.loads(request.content)
        translations = [{"translatedText": "ok"} for _ in q["q"]]
        return httpx.Response(200, json={"data": {"translations": translations}})

    client = _make_client(handler)
    translate_texts([("hello", "en")], "ja", api_key="SECRET123", client=client, pause=0)
    assert captured_headers.get("x-goog-api-key") == "SECRET123"
    assert "SECRET123" not in captured_url["url"]


def test_official_route_splits_into_max_128_batches():
    batch_sizes = []

    def handler(request):
        q = json.loads(request.content)
        batch_sizes.append(len(q["q"]))
        translations = [{"translatedText": f"t{i}"} for i in range(len(q["q"]))]
        return httpx.Response(200, json={"data": {"translations": translations}})

    client = _make_client(handler)
    items = [(f"text{i}", "en") for i in range(300)]
    result = translate_texts(items, "ja", api_key="key", client=client, pause=0)
    assert len(batch_sizes) == 3
    assert batch_sizes == [128, 128, 44]
    assert len(result) == 300
    assert result[0] == "t0"
    assert result[299] == "t43"  # the fake numbers each request from 0


def test_failure_on_second_batch_gives_translate_error_with_done():
    call_count = 0

    def handler(request):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            q = json.loads(request.content)
            translations = [{"translatedText": f"ok{i}"} for i in range(len(q["q"]))]
            return httpx.Response(200, json={"data": {"translations": translations}})
        return httpx.Response(500, text="Server Error")

    client = _make_client(handler)
    items = [(f"text{i}", "en") for i in range(200)]
    with pytest.raises(TranslateError) as exc_info:
        translate_texts(items, "ja", api_key="key", client=client, pause=0)
    assert len(exc_info.value.done) == 128
    assert exc_info.value.done[0] == "ok0"


def test_free_batch_line_count_mismatch_falls_back_to_one_at_a_time():
    call_count = 0

    def handler(request):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            # Return fewer lines than expected to trigger fallback
            return httpx.Response(200, json=[[["only_one_line", "x"]], None, "en"])
        # Individual calls return single-line results
        return httpx.Response(200, json=[[[f"single_{call_count}", "x"]], None, "en"])

    client = _make_client(handler)
    items = [("hello", "en"), ("world", "en")]
    result = translate_texts(items, "ja", client=client, pause=0)
    assert len(result) == 2
    # First call returned 1 line for 2 items, so fallback to one-at-a-time
    assert call_count == 3  # 1 batch + 2 individual


def test_free_batch_matching_lines_used_directly():
    call_count = 0

    def handler(request):
        nonlocal call_count
        call_count += 1
        return httpx.Response(200, json=[[["line1\n", "hello\n"], ["line2", "world"]], None, "en"])

    client = _make_client(handler)
    items = [("hello", "en"), ("world", "en")]
    result = translate_texts(items, "ja", client=client, pause=0)
    assert result == ["line1", "line2"]
    assert call_count == 1  # Only one batch call, no fallback


def test_official_route_newlines_replaced_with_spaces():
    captured_body = {}

    def handler(request):
        captured_body.update(json.loads(request.content))
        translations = [{"translatedText": "result"} for _ in captured_body["q"]]
        return httpx.Response(200, json={"data": {"translations": translations}})

    client = _make_client(handler)
    translate_texts([("hello\nworld", "en")], "ja", api_key="key", client=client, pause=0)
    assert captured_body["q"] == ["hello world"]


def test_free_route_auto_source_uses_auto_sl():
    captured_params = {}

    def handler(request):
        captured_params.update(dict(request.url.params))
        return httpx.Response(200, json=[[["translated", "hello"]], None, "en"])

    client = _make_client(handler)
    result = translate_texts([("hello", "")], "ja", client=client, pause=0)
    assert captured_params["sl"] == "auto"
    assert result == ["translated"]


def test_free_route_zh_source_maps_to_zh_cn():
    captured_params = {}

    def handler(request):
        captured_params.update(dict(request.url.params))
        return httpx.Response(200, json=[[["translated", "hello"]], None, "en"])

    client = _make_client(handler)
    result = translate_texts([("hello", "zh")], "ja", client=client, pause=0)
    assert captured_params["sl"] == "zh-CN"
    assert result == ["translated"]


def test_official_route_html_unescape():
    def handler(request):
        return httpx.Response(200, json={"data": {"translations": [{"translatedText": "a&amp;b"}]}})

    client = _make_client(handler)
    result = translate_texts([("hello", "en")], "ja", api_key="key", client=client, pause=0)
    assert result == ["a&b"]


def test_official_route_count_mismatch_raises_translate_error():
    def handler(request):
        return httpx.Response(200, json={"data": {"translations": [{"translatedText": "only_one"}]}})

    client = _make_client(handler)
    items = [("hello", "en"), ("world", "en")]
    with pytest.raises(TranslateError, match="Unexpected translation response"):
        translate_texts(items, "ja", api_key="key", client=client, pause=0)


def test_free_route_429_raises_rate_limit_error():
    def handler(request):
        return httpx.Response(429, text="Too Many Requests")

    client = _make_client(handler)
    with pytest.raises(TranslateError, match="rate limiting"):
        translate_texts([("hello", "en")], "ja", client=client, pause=0)
