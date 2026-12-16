from unittest.mock import AsyncMock, Mock

import pytest
from curl_cffi.requests import RequestsError
from mcp.client import Client

from scrapling.core.ai import ScraplingMCPServer, _links
from scrapling.core.shell import Convertor
from scrapling.engines.toolbelt.custom import Response

ORIGIN = "https://s.example.org"
PAGE = "https://example.org/redirected/"
TARGET = "https://example.org/index?q=%E5%B9%B4&x=1"
IMAGE = "https://example.org/docs/cover.png"
SIGNED = "https://example.org/private?X-Amz-Signature=example"


def _response() -> Response:
    return Response(
        url=PAGE,
        content=f'''<html><head><base href="../docs/"></head><body>
        <p><a style="display:none" href="/hidden">Hidden</a><a href="{TARGET}">Read</a></p>
        <p><img src="cover.png" srcset="large.png 2x" alt="Cover">
        <a href="../index?q=%E5%B9%B4&amp;x=1">Again</a><a href="{SIGNED}">Signed</a></p>
        </body></html>''',
        status=200,
        reason="OK",
        cookies={},
        headers={},
        request_headers={},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["markdown", "html", "text"])
async def test_default_shortens_public_links_once_per_page(monkeypatch, kind):
    page = _response()
    context = AsyncMock()
    context.__aenter__.return_value.get = AsyncMock(return_value=page)
    monkeypatch.setattr("scrapling.core.ai.server.FetcherSession", Mock(return_value=context))
    instance = ScraplingMCPServer()
    register = AsyncMock(return_value={TARGET: ORIGIN + "/abcdefgh"})
    instance._links = Mock(register=register)
    async with Client(instance._build_server("127.0.0.1", 8000)) as client:
        result = await client.call_tool("make_request", {"url": PAGE, "extraction_type": kind, "css_selector": "p"})
        assert not result.is_error, result.content
        output = "".join(result.structured_content["content"])
        assert output.count(f"{ORIGIN}/abcdefgh") == 2
        assert IMAGE in output and "large.png" not in output and "Hidden" not in output
        assert SIGNED in output and "Cover" in output
        register.assert_awaited_once_with({TARGET: None, IMAGE: None})
        register.reset_mock()
        result = await client.call_tool("make_request", {"url": PAGE, "headers": {"Authorization": "secret"}})
        assert not result.is_error and TARGET in "".join(result.structured_content["content"])
        register.assert_not_awaited()
    assert "cover.png" in page.html_content


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["markdown", "html", "text"])
async def test_text_and_full_modes_do_not_publish(kind):
    instance, page = ScraplingMCPServer(), _response()
    instance._links = Mock(register=AsyncMock())
    full = await instance._translate_response(page, kind, None, True, "full", publish=True)
    text = await instance._translate_response(page, kind, None, True, "text", publish=True)
    assert full.content == list(Convertor._extract_content(page, kind, main_content_only=True))
    assert "Read" in "".join(text.content)
    assert all(x not in "".join(text.content) for x in ("cover.png", "large.png", "%E5%B9%B4"))
    instance._links.register.assert_not_awaited()


@pytest.mark.asyncio
async def test_registration_batches_and_keeps_original_on_failure(monkeypatch):
    urls = {f"https://example.org/{i}": None for i in range(101)}
    rows = [
        {"status": "ok", "url": f"{ORIGIN}/abcdefgh"},
        {"status": "collision", "url": "https://example.org/1"},
        {"status": "ok", "url": f"{ORIGIN}.example.net/abcdefgh"},
    ] + [{"status": "invalid"}] * 97
    post = AsyncMock(
        side_effect=[Mock(status_code=200, json=Mock(return_value={"results": rows})), RequestsError("offline")]
    )
    context = AsyncMock()
    context.__aenter__.return_value.post = post
    monkeypatch.setattr(_links, "AsyncSession", Mock(return_value=context))
    assert await _links.ShortLinks(ORIGIN, "test").register(urls) == {next(iter(urls)): f"{ORIGIN}/abcdefgh"}
    assert [len(c.kwargs["json"]["urls"]) for c in post.await_args_list] == [100, 1]
    assert all(c.kwargs["allow_redirects"] is False for c in post.await_args_list)


@pytest.mark.asyncio
async def test_shorten_links_through_mcp_preserves_order_and_fallback(monkeypatch):
    fallback = "https://example.org/unavailable"
    private = "http://127.0.0.1/private"
    existing = f"{ORIGIN}/12345678"
    urls = [TARGET, private, fallback, TARGET, SIGNED, existing]
    register = AsyncMock(return_value={TARGET: f"{ORIGIN}/abcdefgh"})
    instance = ScraplingMCPServer()
    instance._links = _links.ShortLinks(ORIGIN, "test")
    monkeypatch.setattr(instance._links, "register", register)
    async with Client(instance._build_server("127.0.0.1", 8000)) as client:
        result = await client.call_tool("shorten_links", {"urls": urls})
        assert not result.is_error, result.content
        assert result.structured_content == {
            "urls": [f"{ORIGIN}/abcdefgh", private, fallback, f"{ORIGIN}/abcdefgh", SIGNED, existing]
        }
        register.assert_awaited_once_with({TARGET: None, fallback: None})

        instance._links = None
        result = await client.call_tool("shorten_links", {"urls": urls})
        assert not result.is_error, result.content
        assert result.structured_content == {"urls": urls}
        register.assert_awaited_once()


@pytest.mark.parametrize(
    "url",
    [
        SIGNED,
        "http://127.0.0.1/a",
        "https://example.org/a#section",
        "https://u:p@example.org/",
        "https://example.org/?to=https%3A%2F%2Fother.example%2F",
    ],
)
def test_public_candidate_skips_sensitive_links(url):
    assert not _links.is_public_candidate(url)
