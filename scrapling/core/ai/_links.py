from collections import OrderedDict
from copy import deepcopy
from time import monotonic
from urllib.parse import urljoin, urlsplit
from uuid import uuid4

from pydantic import Field

from scrapling import Selector
from scrapling.core._types import Annotated, Literal

LinkMode = Annotated[
    Literal["ref", "text", "full"],
    Field(
        description="Use link and image references (ref), omit URLs (text), or keep original output (full). Ignored for snapshots."
    ),
]
_MAX_BATCHES = 64
_MAX_LINKS = 512
_MAX_URL_LENGTH = 4096
_TTL = 600


class LinkReferences:
    def __init__(self, base_url: str, mode: LinkMode):
        self.base_url = base_url
        self.mode = mode
        self.numbers: dict[str, int] = {}

    def _marker(self, raw: str) -> str:
        if self.mode != "ref" or not raw or len(raw) > _MAX_URL_LENGTH:
            return ""
        try:
            url = urljoin(self.base_url, raw)
            parsed = urlsplit(url)
            if parsed.scheme not in ("https", "http") or not parsed.hostname or parsed.username is not None:
                return ""
        except ValueError:
            return ""
        if len(url) > _MAX_URL_LENGTH:
            return ""
        number = self.numbers.get(url)
        if number is None:
            if len(self.numbers) >= _MAX_LINKS:
                return ""
            number = self.numbers[url] = len(self.numbers) + 1
        return f"[L{number}]"

    def transform(self, page: Selector) -> Selector:
        if page.tag == "#text":
            return page
        root = deepcopy(page._root)
        for element in root.iter("a", "area", "img", "source"):
            if element.tag in ("a", "area"):
                marker = self._marker(element.attrib.pop("href", "").strip())
                if element.tag == "area":
                    element.tag = "span"
                    element.text = element.attrib.pop("alt", "")
                if marker and len(element):
                    last = element[-1]
                    last.tail = f"{last.tail or ''} {marker}"
                elif marker:
                    element.text = f"{element.text or ''} {marker}"
            elif element.tag == "img":
                marker = self._marker(element.get("src", "").strip())
                label = element.get("alt", "")
                element.attrib.clear()
                element.tag = "span"
                element.text = " ".join(filter(None, (label, marker)))
            elif element.getparent() is not None and element.getparent().tag == "picture":
                element.attrib.pop("srcset", None)
                element.attrib.pop("src", None)
        return Selector(root=root, url=page.url, encoding=page.encoding)


class LinkCache:
    def __init__(self) -> None:
        self._batches: OrderedDict[str, tuple[float, tuple[str, ...]]] = OrderedDict()

    def _expire(self, now: float) -> None:
        while self._batches and next(iter(self._batches.values()))[0] <= now:
            self._batches.popitem(last=False)

    def save(self, refs: LinkReferences | None) -> str | None:
        if refs is None or not refs.numbers:
            return None
        now = monotonic()
        self._expire(now)
        if len(self._batches) >= _MAX_BATCHES:
            self._batches.popitem(last=False)
        batch_id = uuid4().hex
        self._batches[batch_id] = (now + _TTL, tuple(refs.numbers))
        return batch_id

    def resolve(self, batch_id: str, number: int) -> str:
        self._expire(monotonic())
        batch = self._batches.get(batch_id)
        if batch is None or not 1 <= number <= len(batch[1]):
            raise ValueError("Link reference is unknown or expired.")
        return batch[1][number - 1]
