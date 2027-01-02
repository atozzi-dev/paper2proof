"""Rasterize selected PDF pages for the Vision role (pypdfium2, Apache-2.0/BSD)."""

import io
import math
from dataclasses import dataclass

import pypdfium2 as pdfium

MAX_PAGES = 20
DPI = 150
MAX_PIXELS = 16_000_000  # a page of 200 inches would take 3 GB; letter size has 2 million


@dataclass(frozen=True)
class RenderedPage:
    page: int  # 1-based
    png: bytes


def rasterize_pages(pdf: bytes, pages: list[int], dpi: int = DPI) -> list[RenderedPage]:
    document = pdfium.PdfDocument(pdf)
    try:
        rendered = []
        for number in sorted(set(pages))[:MAX_PAGES]:
            if not 1 <= number <= len(document):
                continue
            page = document[number - 1]
            width, height = page.get_size()
            scale = min(dpi / 72, math.sqrt(MAX_PIXELS / max(width * height, 1)))
            image = page.render(scale=scale).to_pil()
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            rendered.append(RenderedPage(page=number, png=buffer.getvalue()))
        return rendered
    finally:
        document.close()
