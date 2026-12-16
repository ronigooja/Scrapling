from copy import deepcopy
from ipaddress import ip_address
from os import environ
from re import IGNORECASE, compile
from urllib.parse import parse_qsl, urljoin, urlsplit

from anyio import fail_after
from curl_cffi.requests import AsyncSession, RequestsError
from pydantic import Field

from scrapling import Selector
from scrapling.core._types import Annotated, Literal

LinkMode = Annotated[
    Literal["ref", "text", "full"],
    Field(
        description="Use ref (default) for direct output, full for intermediate Code Mode processing or original URLs, and text to omit URLs. Ignored for snapshots."
    ),
]
_BATCH_SIZE = 100
_MAX_LINKS = 500
_SHORT_CODE = compile(r"/[A-Za-z0-9_-]{8}")
_SENSITIVE_KEY = compile(
    r"token|signature|credential|password|secret|auth|session|(?:^|[-_])(?:sig|key|code)(?:$|[-_])", IGNORECASE
)


def is_public_candidate(raw: str) -> bool:
    """Screen obvious private and credential-bearing targets; never resolve or visit destinations."""
    if len(raw) > 4096 or not raw.isascii() or any(ord(c) < 33 or ord(c) == 127 or c == "\\" for c in raw):
        return False
    try:
        url = urlsplit(raw)
        host = (url.hostname or "").rstrip(".")
        if url.scheme not in ("http", "https") or not host or url.username is not None or url.fragment:
            return False
        try:
            ip = ip_address(host)
        except ValueError:
            if "." not in host or host.endswith((".local", ".internal", ".localhost", ".lan", ".home.arpa")):
                return False
        else:
            if not ip.is_global or ip.is_multicast:
                return False
        # Nested URLs may carry credentials of their own. Do not publish these wrappers.
        return all(
            not _SENSITIVE_KEY.search(key) and "://" not in value
            for key, value in parse_qsl(url.query, keep_blank_values=True)
        )
    except ValueError:
        return False


class ShortLinks:
    def __init__(self, base: str, api_key: str):
        self.base = base.rstrip("/")
        self.api_key = api_key
        origin = urlsplit(self.base)
        if (
            origin.scheme != "https"
            or not origin.hostname
            or origin.username is not None
            or self.base != f"https://{origin.netloc}"
        ):
            raise ValueError("SCRAPLING_SHORTLINK_ORIGIN must be an HTTPS origin.")

    @classmethod
    def from_environment(cls) -> "ShortLinks | None":
        base, key = environ.get("SCRAPLING_SHORTLINK_ORIGIN"), environ.get("SCRAPLING_SHORTLINK_API_KEY")
        return cls(base, key) if base and key else None

    def _is_short_link(self, url: str) -> bool:
        return url.startswith(self.base) and _SHORT_CODE.fullmatch(url[len(self.base) :]) is not None

    async def shorten(self, urls: list[str]) -> list[str]:
        unique = dict.fromkeys(url for url in urls if is_public_candidate(url) and not self._is_short_link(url))
        links = await self.register(unique)
        return [links.get(url, url) for url in urls]

    async def register(self, urls: dict[str, None]) -> dict[str, str]:
        unique = list(urls)
        links: dict[str, str] = {}
        if not unique:
            return links
        try:
            with fail_after(4):
                async with AsyncSession(trust_env=False) as client:
                    for start in range(0, len(unique), _BATCH_SIZE):
                        batch = unique[start : start + _BATCH_SIZE]
                        response = await client.post(
                            f"{self.base}/links",
                            headers={"Authorization": f"Bearer {self.api_key}"},
                            json={"urls": batch},
                            allow_redirects=False,
                            timeout=2,
                        )
                        if response.status_code != 200:
                            break
                        data = response.json()
                        rows = data.get("results") if isinstance(data, dict) else None
                        if not isinstance(rows, list) or len(rows) != len(batch):
                            break
                        for raw, row in zip(batch, rows):
                            if isinstance(row, dict) and row.get("status") == "ok":
                                url = row.get("url")
                                if isinstance(url, str) and self._is_short_link(url):
                                    links[raw] = url
        except (RequestsError, ValueError, TimeoutError):
            pass  # Keep the originals for entries that did not receive a valid short URL.
        return links


def _target(base: str, raw: str) -> str:
    try:
        return urljoin(base, raw)
    except ValueError:
        return raw


def collect_links(pages: list[Selector], base: str) -> dict[str, None]:
    urls: dict[str, None] = {}
    for page in pages:
        if page.tag == "#text":
            continue
        for element in page._root.iter("a", "area", "img"):
            raw = element.get("src" if element.tag == "img" else "href", "").strip()
            if raw and is_public_candidate(url := _target(base, raw)):
                urls[url] = None
                if len(urls) >= _MAX_LINKS:
                    return urls
    return urls


def transform_links(page: Selector, base: str, kind: str, mode: LinkMode, links: dict[str, str]) -> Selector:
    if page.tag == "#text":
        return page
    root = deepcopy(page._root)
    for element in root.iter("a", "area", "img", "source"):
        if element.tag == "source":
            if element.getparent() is not None and element.getparent().tag == "picture":
                element.attrib.pop("srcset", None)
                element.attrib.pop("src", None)
            continue
        raw = element.attrib.pop("src" if element.tag == "img" else "href", "").strip()
        image = element.tag in ("img", "area")
        if image:
            label = element.get("alt", "")
            element.attrib.clear()
            element.tag = "span"
            element.text = label
        if mode != "ref" or not raw:
            continue
        absolute = _target(base, raw)
        url = links.get(absolute, absolute)
        try:
            if urlsplit(url).scheme.lower() not in ("http", "https"):
                continue
        except ValueError:
            continue
        if kind == "text":
            if len(element):
                last = element[-1]
                last.tail = f"{last.tail or ''} {url}"
            else:
                element.text = f"{element.text or ''} {url}"
        else:
            if image and any(parent.tag == "a" for parent in element.iterancestors()):
                element.tag = "img"
                element.set("alt", element.text or "")
                element.text = None
                element.set("src", url)
                continue
            element.tag = "a"
            element.set("href", url)
            if not len(element) and not (element.text or "").strip():
                element.text = "Image" if image else "Link"
    return Selector(root=root, url=page.url, encoding=page.encoding)
