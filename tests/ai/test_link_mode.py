from unittest.mock import AsyncMock, Mock

import pytest
from mcp.client import Client
from mcp.types import TextContent

from scrapling.core.ai import ScraplingMCPServer
from scrapling.core.ai import _links
from scrapling.core.shell import Convertor
from scrapling.engines.toolbelt.custom import Response


def _response() -> Response:
    return Response(
        url="https://example.com/redirected/",
        content="""<html><head><base href="../docs/"></head><body>
        <p><a style="display:none" href="/hidden">Hidden</a><a href="../index?q=%E5%B9%B4&amp;x=1">Read</a></p>
        <p><img src="cover.png" srcset="large.png 2x" alt="Cover">
        <a href="../index?q=%E5%B9%B4&amp;x=1">Again</a><a href="javascript:alert(1)">Invalid</a></p>
        </body></html>""",
        status=200,
        reason="OK",
        cookies={},
        headers={},
        request_headers={},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["markdown", "html", "text"])
async def test_default_references_are_deduplicated_across_matches(monkeypatch, kind):
    page = _response()
    get = AsyncMock(return_value=page)
    context = AsyncMock()
    context.__aenter__.return_value.get = get
    monkeypatch.setattr("scrapling.core.ai.server.FetcherSession", Mock(return_value=context))
    async with Client(ScraplingMCPServer()._build_server("127.0.0.1", 8000)) as client:
        result = await client.call_tool(
            "make_request", {"url": "https://example.com/", "extraction_type": kind, "css_selector": "p"}
        )
        assert not result.is_error, result.content
        data = result.structured_content
        output = "".join(data["content"])
        assert output.count("[L1]") == 2 and output.count("[L2]") == 1
        assert "[L3]" not in output and "Hidden" not in output
        assert "Cover" in output and "Invalid" in output
        for value in ("javascript:", "cover.png", "large.png", "%E5%B9%B4"):
            assert value not in output
        for number, expected in (
            (1, "https://example.com/index?q=%E5%B9%B4&x=1"),
            (2, "https://example.com/docs/cover.png"),
        ):
            resolved = await client.call_tool("resolve_link", {"link_batch": data["link_batch"], "number": number})
            assert not resolved.is_error and resolved.content == [TextContent(type="text", text=expected)]
        get.assert_awaited_once()
        assert "cover.png" in page.html_content


@pytest.mark.parametrize("kind", ["markdown", "html", "text"])
def test_text_and_full_modes(kind):
    server, page = ScraplingMCPServer(), _response()
    full = server._translate_response(page, kind, None, True, "full")
    text = server._translate_response(page, kind, None, True, "text")
    assert full.content == list(Convertor._extract_content(page, kind, main_content_only=True))
    assert full.link_batch is None and text.link_batch is None
    assert all(x not in "".join(text.content) for x in ("[L1]", "cover.png", "large.png", "%E5%B9%B4"))
    assert "Read" in "".join(text.content)


def test_cache_age_capacity_and_scope(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(_links, "monotonic", lambda: clock[0])
    monkeypatch.setattr(_links, "_MAX_BATCHES", 1)
    cache = _links.LinkCache()
    refs = _links.LinkReferences("https://example.com/", "ref")
    refs.transform(_response())
    first = cache.save(refs)
    second = cache.save(refs)
    assert first and second and first != second
    for store, key, number in ((cache, first, 1), (_links.LinkCache(), second, 1), (cache, second, 999)):
        with pytest.raises(ValueError, match="unknown or expired"):
            store.resolve(key, number)
    assert cache.resolve(second, 1).startswith("https://example.com/")
    clock[0] += 600
    with pytest.raises(ValueError, match="unknown or expired"):
        cache.resolve(second, 1)
