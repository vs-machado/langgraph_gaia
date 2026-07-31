"""Read-only, bounded tools available to the GAIA agent."""

import ast
import csv
import html
import json
import math
import operator
import os
import re
import socket
import xml.etree.ElementTree as ET
import zipfile
from functools import lru_cache
from html.parser import HTMLParser
from ipaddress import ip_address
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urljoin, urlsplit

import httpx
import yaml
from docx import Document
from langchain_core.tools import BaseTool, StructuredTool, tool
from openpyxl import load_workbook
from PIL import Image
from pydantic import BaseModel, Field
from pypdf import PdfReader
from pypdf.errors import PdfReadError, PdfStreamError

MAX_READ_BYTES = 1_048_576
MAX_ATTACHMENT_BYTES = 10 * 1_048_576
MAX_ARCHIVE_BYTES = 40 * 1_048_576
MAX_EXTRACTED_CHARS = 100_000
MAX_PDF_PAGES = 50
MAX_PRESENTATION_SLIDES = 200
MAX_SPREADSHEET_ROWS = 2_000
MAX_SPREADSHEET_COLUMNS = 100
MAX_IMAGE_PIXELS = 40_000_000
MAX_AUDIO_SECONDS = 600
MAX_WEB_RESPONSE_BYTES = 2 * 1_048_576
MAX_WEB_OUTPUT_CHARS = 20_000
MAX_WEB_REDIRECTS = 3
WEB_TIMEOUT_SECONDS = 10.0
SERPER_SEARCH_URL = "https://google.serper.dev/search"


def _attachment_path(file_path: str | Path) -> tuple[Path | None, str | None]:
    """Return a local, regular attachment file within a fixed size bound."""
    try:
        path = Path(file_path)
    except (TypeError, ValueError):
        return None, "invalid path"

    try:
        if not path.is_file():
            return None, "file not found"
        if path.stat().st_size > MAX_ATTACHMENT_BYTES:
            return None, "file is too large"
    except OSError:
        return None, "file is unreadable"

    return path, None


def _bounded_text(text: str) -> str:
    if len(text) <= MAX_EXTRACTED_CHARS:
        return text
    return f"{text[:MAX_EXTRACTED_CHARS]}\n[Output truncated.]"


def _bounded_web_text(text: str) -> str:
    if len(text) <= MAX_WEB_OUTPUT_CHARS:
        return text
    return f"{text[:MAX_WEB_OUTPUT_CHARS]}\n[Output truncated.]"


def _read_utf8_attachment(path: Path) -> tuple[str | None, str | None]:
    """Read a bounded UTF-8 local attachment for structured text parsers."""
    try:
        if path.stat().st_size > MAX_READ_BYTES:
            return None, "file is too large"
        return path.read_text(encoding="utf-8"), None
    except UnicodeDecodeError:
        return None, "file is not valid UTF-8 text"
    except OSError:
        return None, "file is unreadable"


def _check_zip_file(path: Path) -> str | None:
    """Reject encrypted or implausibly expanded OOXML archives before parsing."""
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
    except (OSError, zipfile.BadZipFile):
        return "file is malformed or encrypted"

    if any(entry.flag_bits & 0x1 for entry in entries):
        return "encrypted files are not supported"
    if sum(entry.file_size for entry in entries) > MAX_ARCHIVE_BYTES:
        return "file expands beyond the resource limit"
    return None


def read_file(file_path: str | Path) -> str:
    """Read UTF-8 text or extract slide text from a local PPTX attachment."""
    try:
        path = Path(file_path)
    except (TypeError, ValueError):
        return "Unable to read file: invalid path."

    if path.suffix.lower() == ".pptx":
        return _read_pptx_path(path)

    try:
        if not path.is_file():
            return "Unable to read file: file not found."
        if path.stat().st_size > MAX_READ_BYTES:
            return "Unable to read file: file is too large."
        content = path.read_bytes()
    except (OSError, UnicodeError):
        return "Unable to read file: file is unreadable."

    if b"\x00" in content:
        return "Unable to read file: binary files are not supported."

    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return "Unable to read file: binary files are not supported."


@tool
def read_json(file_path: str) -> str:
    """Validate and normalize a bounded local JSON attachment."""
    path, error = _attachment_path(file_path)
    if error:
        return f"Unable to read JSON: {error}."
    if path is None or path.suffix.lower() != ".json":
        return "Unable to read JSON: unsupported file type."
    content, read_error = _read_utf8_attachment(path)
    if read_error:
        return f"Unable to read JSON: {read_error}."

    try:
        normalized = json.dumps(
            json.loads(content or ""), ensure_ascii=False, indent=2, sort_keys=True
        )
    except (TypeError, ValueError):
        return "Unable to read JSON: file is malformed."
    return _bounded_text(normalized)


@tool
def read_yaml(file_path: str) -> str:
    """Validate and normalize a bounded local YAML attachment using safe parsing."""
    path, error = _attachment_path(file_path)
    if error:
        return f"Unable to read YAML: {error}."
    if path is None or path.suffix.lower() not in {".yaml", ".yml"}:
        return "Unable to read YAML: unsupported file type."
    content, read_error = _read_utf8_attachment(path)
    if read_error:
        return f"Unable to read YAML: {read_error}."
    if (content or "").count("&") + (content or "").count("*") > 100:
        return "Unable to read YAML: aliases exceed the resource limit."

    try:
        normalized = yaml.safe_dump(
            yaml.safe_load(content), allow_unicode=True, sort_keys=True
        ).strip()
    except (TypeError, ValueError, yaml.YAMLError):
        return "Unable to read YAML: file is malformed."
    return _bounded_text(normalized) if normalized else "YAML contains no data."


@tool
def read_html(file_path: str) -> str:
    """Extract a title and readable text from a bounded local HTML attachment."""
    path, error = _attachment_path(file_path)
    if error:
        return f"Unable to read HTML: {error}."
    if path is None or path.suffix.lower() not in {".html", ".htm"}:
        return "Unable to read HTML: unsupported file type."
    content, read_error = _read_utf8_attachment(path)
    if read_error:
        return f"Unable to read HTML: {read_error}."

    title, text = _extract_readable_html(content or "")
    if not text:
        return f"Title: {title or 'Untitled'}\nNo readable text found."
    return _bounded_text(f"Title: {title or 'Untitled'}\n\n{text}")


@tool
def read_pdf(file_path: str) -> str:
    """Extract text from a local, non-encrypted PDF attachment."""
    path, error = _attachment_path(file_path)
    if error:
        return f"Unable to read PDF: {error}."
    if path is None or path.suffix.lower() != ".pdf":
        return "Unable to read PDF: unsupported file type."

    try:
        reader = PdfReader(path)
        if reader.is_encrypted:
            return "Unable to read PDF: encrypted files are not supported."
        if len(reader.pages) > MAX_PDF_PAGES:
            return "Unable to read PDF: too many pages."
        text = "\n".join((page.extract_text() or "") for page in reader.pages).strip()
    except (OSError, PdfReadError, PdfStreamError, ValueError, TypeError):
        return "Unable to read PDF: file is malformed or unreadable."

    return _bounded_text(text) if text else "PDF contains no extractable text."


@tool
def read_docx(file_path: str) -> str:
    """Extract paragraphs and table rows from a local, non-encrypted DOCX file."""
    path, error = _attachment_path(file_path)
    if error:
        return f"Unable to read DOCX: {error}."
    if path is None or path.suffix.lower() != ".docx":
        return "Unable to read DOCX: unsupported file type."

    archive_error = _check_zip_file(path)
    if archive_error:
        return f"Unable to read DOCX: {archive_error}."

    try:
        document = Document(path)
        lines = [paragraph.text for paragraph in document.paragraphs if paragraph.text]
        for table in document.tables:
            lines.extend(
                " | ".join(cell.text.strip() for cell in row.cells)
                for row in table.rows
            )
    except (OSError, ValueError, TypeError, zipfile.BadZipFile):
        return "Unable to read DOCX: file is malformed or unreadable."

    text = "\n".join(line for line in lines if line).strip()
    return _bounded_text(text) if text else "DOCX contains no extractable text."


@tool
def read_pptx(file_path: str) -> str:
    """Extract visible text by slide from a local, non-encrypted PPTX file."""
    try:
        path = Path(file_path)
    except (TypeError, ValueError):
        return "Unable to read PPTX: invalid path."
    return _read_pptx_path(path)


def _read_pptx_path(path: Path) -> str:
    checked_path, error = _attachment_path(path)
    if error:
        return f"Unable to read PPTX: {error}."
    if checked_path is None or checked_path.suffix.lower() != ".pptx":
        return "Unable to read PPTX: unsupported file type."

    archive_error = _check_zip_file(checked_path)
    if archive_error:
        return f"Unable to read PPTX: {archive_error}."

    try:
        with zipfile.ZipFile(checked_path) as archive:
            slides = sorted(
                (
                    (int(match.group(1)), name)
                    for name in archive.namelist()
                    if (match := re.fullmatch(r"ppt/slides/slide(\d+)\.xml", name))
                ),
                key=lambda item: item[0],
            )
            if len(slides) > MAX_PRESENTATION_SLIDES:
                return "Unable to read PPTX: too many slides."

            sections = []
            paragraph_tag = "{http://schemas.openxmlformats.org/drawingml/2006/main}p"
            text_tag = "{http://schemas.openxmlformats.org/drawingml/2006/main}t"
            for slide_number, name in slides:
                root = ET.fromstring(archive.read(name))
                lines = []
                for paragraph in root.iter(paragraph_tag):
                    text = "".join(node.text or "" for node in paragraph.iter(text_tag))
                    if normalized := " ".join(text.split()):
                        lines.append(normalized)
                section = f"[Slide {slide_number}]"
                if lines:
                    section += "\n" + "\n".join(lines)
                sections.append(section)
    except (OSError, KeyError, ValueError, zipfile.BadZipFile, ET.ParseError):
        return "Unable to read PPTX: file is malformed or unreadable."

    if not sections:
        return "PPTX contains no slides."
    return _bounded_text("\n\n".join(sections))


@tool
def read_spreadsheet(file_path: str) -> str:
    """Extract bounded cell content from a local CSV, TSV, or XLSX attachment."""
    path, error = _attachment_path(file_path)
    if error:
        return f"Unable to read spreadsheet: {error}."
    if path is None:
        return "Unable to read spreadsheet: invalid path."

    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        return _read_delimited_file(path, "\t" if suffix == ".tsv" else ",")
    if suffix == ".xlsx":
        return _read_xlsx_file(path)
    return "Unable to read spreadsheet: unsupported file type."


def _read_delimited_file(path: Path, delimiter: str) -> str:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.reader(stream, delimiter=delimiter))
    except (OSError, UnicodeError, csv.Error):
        return "Unable to read spreadsheet: file is malformed, binary, or unreadable."

    if len(rows) > MAX_SPREADSHEET_ROWS or any(
        len(row) > MAX_SPREADSHEET_COLUMNS for row in rows
    ):
        return "Unable to read spreadsheet: content exceeds the resource limit."
    text = "\n".join(" | ".join(row) for row in rows).strip()
    return _bounded_text(text) if text else "Spreadsheet contains no cells."


def _read_xlsx_file(path: Path) -> str:
    archive_error = _check_zip_file(path)
    if archive_error:
        return f"Unable to read spreadsheet: {archive_error}."

    try:
        workbook = load_workbook(path, read_only=False, data_only=False)
        lines: list[str] = []
        for worksheet in workbook.worksheets:
            if (
                worksheet.max_row > MAX_SPREADSHEET_ROWS
                or worksheet.max_column > MAX_SPREADSHEET_COLUMNS
            ):
                workbook.close()
                return "Unable to read spreadsheet: content exceeds the resource limit."
            lines.append(f"[{worksheet.title}]")
            for row in worksheet.iter_rows():
                values = [str(cell.value) for cell in row if cell.value is not None]
                if values:
                    lines.append(" | ".join(values))
            styled_cells = [
                f"{cell.coordinate}: value={cell.value if cell.value is not None else ''}; "
                f"fill={fill_color}"
                for row in worksheet.iter_rows()
                for cell in row
                if (fill_color := _cell_fill_color(cell)) is not None
            ]
            if styled_cells:
                lines.append(
                    "Cell styles (coordinate, value, 6-digit RGB fill):\n"
                    + "\n".join(styled_cells)
                )
        workbook.close()
    except (OSError, ValueError, TypeError, zipfile.BadZipFile):
        return "Unable to read spreadsheet: file is malformed or unreadable."

    text = "\n".join(lines).strip()
    return _bounded_text(text) if text else "Spreadsheet contains no cells."


def _cell_fill_color(cell: Any) -> str | None:
    """Return a solid cell fill as six-digit RGB when XLSX stores one."""
    if cell.fill.fill_type != "solid" or cell.fill.fgColor.type != "rgb":
        return None
    color = cell.fill.fgColor.rgb
    if not isinstance(color, str) or len(color) not in {6, 8}:
        return None
    return color[-6:].upper()


@tool
def inspect_image(file_path: str) -> str:
    """Return basic metadata for a local image and OCR text when Tesseract is available."""
    path, error = _attachment_path(file_path)
    if error:
        return f"Unable to inspect image: {error}."
    if path is None:
        return "Unable to inspect image: invalid path."

    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                return "Unable to inspect image: image exceeds the resource limit."
            metadata = (
                f"Image: format={image.format}, size={image.width}x{image.height}, "
                f"mode={image.mode}."
            )
            ocr_text = _extract_ocr_text(image)
    except (OSError, ValueError, SyntaxError):
        return "Unable to inspect image: file is unsupported, malformed, or unreadable."

    return f"{metadata}\n{ocr_text}" if ocr_text else metadata


@tool
def transcribe_audio(file_path: str, language: str = "en") -> str:
    """Transcribe a bounded local MP3, WAV, M4A, OGG, or FLAC audio attachment."""
    path, error = _attachment_path(file_path)
    if error:
        return f"Unable to transcribe audio: {error}."
    if path is None or path.suffix.lower() not in {
        ".flac",
        ".m4a",
        ".mp3",
        ".ogg",
        ".wav",
    }:
        return "Unable to transcribe audio: unsupported file type."
    if not isinstance(language, str) or not language.strip() or len(language) > 10:
        return "Unable to transcribe audio: language must be a short language code."

    duration = _audio_duration_seconds(path)
    if duration is None:
        return "Unable to transcribe audio: file is malformed or unreadable."
    if duration > MAX_AUDIO_SECONDS:
        return "Unable to transcribe audio: duration exceeds the resource limit."

    try:
        segments, _ = _audio_model(os.getenv("GAIA_AUDIO_MODEL", "base.en")).transcribe(
            str(path),
            language=language.strip(),
            beam_size=5,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        transcript = " ".join(
            segment.text.strip() for segment in segments if segment.text.strip()
        )
    except (ImportError, OSError, RuntimeError, ValueError):
        return "Unable to transcribe audio: transcription is unavailable or failed."

    return _bounded_text(transcript) if transcript else "Audio contains no speech."


def _audio_duration_seconds(path: Path) -> float | None:
    """Read audio duration before starting the bounded local transcription."""
    try:
        import av  # noqa: PLC0415 - audio decoding is loaded only for audio attachments.

        with av.open(str(path)) as container:
            if container.duration is None:
                return None
            return float(container.duration / av.time_base)
    except (ImportError, OSError, ValueError):
        return None


@lru_cache(maxsize=2)
def _audio_model(model_name: str):
    """Load and reuse the local Whisper model only when an audio tool is called."""
    from faster_whisper import WhisperModel  # noqa: PLC0415

    return WhisperModel(model_name, device="cpu", compute_type="int8")


def _extract_ocr_text(image: object) -> str:
    try:
        # OCR remains optional because the system Tesseract executable may be absent.
        import pytesseract  # noqa: PLC0415

        pytesseract.get_tesseract_version()
        text = pytesseract.image_to_string(image).strip()
    except (ImportError, OSError, RuntimeError):
        return "OCR unavailable."
    return _bounded_text(f"OCR text: {text}") if text else "OCR found no text."


_BINARY_OPERATORS: dict[type[ast.operator], Callable[[object, object], object]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[object], object]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


@tool
def calculate(expression: str) -> str:
    """Safely evaluate a basic arithmetic expression with no code execution."""
    if (
        not isinstance(expression, str)
        or not expression.strip()
        or len(expression) > 200
    ):
        return "Invalid expression."

    try:
        result = _evaluate_math(ast.parse(expression, mode="eval").body)
    except (ArithmeticError, SyntaxError, TypeError, ValueError):
        return "Invalid expression."

    if isinstance(result, bool) or not isinstance(result, (int, float)):
        return "Invalid expression."
    if isinstance(result, float) and not math.isfinite(result):
        return "Invalid expression."
    if isinstance(result, int) and result.bit_length() > 4_096:
        return "Invalid expression."
    return f"Result: {result}"


def _evaluate_math(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        if isinstance(node.value, bool) or not math.isfinite(float(node.value)):
            raise ValueError
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate_math(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate_math(node.left)
        right = _evaluate_math(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1_000:
            raise ValueError
        return _BINARY_OPERATORS[type(node.op)](left, right)
    raise ValueError


@tool
def reorder_list(list_text: str, mode: str, order: str) -> str:
    """Sort comma-separated items alphabetically or by finite numeric value."""
    if not isinstance(list_text, str):
        return "Unable to reorder list: list text must be a string."
    items = [item.strip() for item in list_text.split(",")]
    if not items or any(not item for item in items):
        return "Unable to reorder list: list items must be non-empty."
    if mode not in {"alphabetical", "numeric"}:
        return "Unable to reorder list: mode must be alphabetical or numeric."
    if order not in {"ascending", "descending"}:
        return "Unable to reorder list: order must be ascending or descending."

    reverse = order == "descending"
    if mode == "alphabetical":
        return ", ".join(sorted(items, key=str.casefold, reverse=reverse))

    try:
        numeric_items = [(float(item), item) for item in items]
    except ValueError:
        return "Unable to reorder list: numeric mode requires finite numbers."
    if any(not math.isfinite(value) for value, _ in numeric_items):
        return "Unable to reorder list: numeric mode requires finite numbers."
    return ", ".join(
        item
        for _, item in sorted(numeric_items, key=lambda pair: pair[0], reverse=reverse)
    )


@tool
def web_search(query: str) -> str:
    """Search Google results through Serper.dev for a short public-web query."""
    if not isinstance(query, str) or not query.strip() or len(query) > 500:
        return "Unable to search: invalid query."

    api_key = os.getenv("SERPER_API_KEY")
    if not api_key:
        return "Unable to search: SERPER_API_KEY is not configured."

    try:
        with httpx.stream(
            "POST",
            SERPER_SEARCH_URL,
            headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
            json={"q": query.strip(), "num": 5},
            timeout=WEB_TIMEOUT_SECONDS,
        ) as response:
            if response.status_code != 200:
                return "Unable to search: Serper request failed."
            payload = _read_bounded_response(response)
    except httpx.HTTPError:
        return "Unable to search: network request failed."

    if payload is None:
        return "Unable to search: response exceeds the resource limit."
    try:
        data = json.loads(payload)
    except (TypeError, ValueError):
        return "Unable to search: invalid response from Serper."

    results = data.get("organic")
    if not isinstance(results, list):
        return "Search returned no results."

    lines: list[str] = []
    for item in results[:5]:
        if not isinstance(item, dict):
            continue
        title = item.get("title")
        link = item.get("link")
        snippet = item.get("snippet")
        if not isinstance(title, str) or not isinstance(link, str):
            continue
        if urlsplit(link).scheme not in {"http", "https"}:
            continue
        lines.extend(
            [
                title.strip(),
                link.strip(),
                snippet.strip() if isinstance(snippet, str) else "",
                "",
            ]
        )

    return (
        _bounded_web_text("\n".join(lines).strip())
        if lines
        else "Search returned no results."
    )


@tool
def browse_web_page(url: str) -> str:
    """Fetch readable text from a public HTTP(S) page without executing JavaScript."""
    if not isinstance(url, str) or len(url) > 2_000:
        return "Unable to browse: invalid URL."

    current_url = url.strip()
    for _ in range(MAX_WEB_REDIRECTS + 1):
        url_error = _validate_public_url(current_url)
        if url_error:
            return f"Unable to browse: {url_error}."
        try:
            with httpx.stream(
                "GET",
                current_url,
                headers={"Accept": "text/html,application/xhtml+xml"},
                timeout=WEB_TIMEOUT_SECONDS,
                follow_redirects=False,
            ) as response:
                if 300 <= response.status_code < 400:
                    location = response.headers.get("location")
                    if not location:
                        return "Unable to browse: redirect has no destination."
                    current_url = urljoin(current_url, location)
                    continue
                if response.status_code != 200:
                    return (
                        f"Unable to browse: page returned HTTP {response.status_code}."
                    )
                content_type = response.headers.get("content-type", "").lower()
                if content_type and not (
                    content_type.startswith("text/html")
                    or content_type.startswith("application/xhtml+xml")
                ):
                    return "Unable to browse: unsupported response type."
                content = _read_bounded_response(response)
        except httpx.HTTPError:
            return "Unable to browse: network request failed."

        if content is None:
            return "Unable to browse: response exceeds the resource limit."
        try:
            document = content.decode("utf-8")
        except UnicodeDecodeError:
            return "Unable to browse: response is not UTF-8 HTML."
        title, text = _extract_readable_html(document)
        if not text:
            return f"URL: {current_url}\nTitle: {title or 'Untitled'}\nNo readable text found."
        return _bounded_web_text(
            f"URL: {current_url}\nTitle: {title or 'Untitled'}\n\n{text}"
        )

    return "Unable to browse: too many redirects."


def _read_bounded_response(response: httpx.Response) -> bytes | None:
    content_length = response.headers.get("content-length")
    if (
        content_length
        and content_length.isdigit()
        and int(content_length) > MAX_WEB_RESPONSE_BYTES
    ):
        return None

    chunks: list[bytes] = []
    total = 0
    for chunk in response.iter_bytes():
        total += len(chunk)
        if total > MAX_WEB_RESPONSE_BYTES:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


def _validate_public_url(url: str) -> str | None:
    try:
        parsed = urlsplit(url)
    except ValueError:
        return "invalid URL"
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return "only public HTTP(S) URLs are allowed"
    if parsed.username or parsed.password:
        return "URLs with credentials are not allowed"
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        return "invalid URL"
    return _resolve_public_host(parsed.hostname, port)


def _resolve_public_host(hostname: str, port: int) -> str | None:
    try:
        addresses = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return "hostname could not be resolved"
    if not addresses:
        return "hostname could not be resolved"

    for address in addresses:
        candidate = address[4][0]
        try:
            if not ip_address(candidate).is_global:
                return "private or reserved network destinations are not allowed"
        except ValueError:
            return "hostname resolved to an invalid address"
    return None


class _ReadableHTMLParser(HTMLParser):
    _SKIPPED_TAGS = {"script", "style", "noscript", "svg", "template"}
    _BLOCK_TAGS = {
        "article",
        "br",
        "div",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "li",
        "main",
        "p",
        "section",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._title_parts: list[str] = []
        self._text_parts: list[str] = []
        self._skipped_depth = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIPPED_TAGS:
            self._skipped_depth += 1
        if tag == "title":
            self._in_title = True
        if tag in self._BLOCK_TAGS:
            self._text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIPPED_TAGS and self._skipped_depth:
            self._skipped_depth -= 1
        if tag == "title":
            self._in_title = False
        if tag in self._BLOCK_TAGS:
            self._text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_parts.append(data)
        if not self._skipped_depth and not self._in_title:
            self._text_parts.append(data)

    def text(self) -> tuple[str, str]:
        title = " ".join("".join(self._title_parts).split())
        text = "\n".join(
            line
            for line in (
                " ".join(line.split())
                for line in "".join(self._text_parts).splitlines()
            )
            if line
        )
        return html.unescape(title), html.unescape(text)


def _extract_readable_html(document: str) -> tuple[str, str]:
    parser = _ReadableHTMLParser()
    try:
        parser.feed(document)
        parser.close()
    except ValueError:
        return "", ""
    return parser.text()


class ReadFileInput(BaseModel):
    file_path: str = Field(description="Path to the local attachment to read.")


read_file_tool = StructuredTool.from_function(
    func=read_file,
    name="read_file",
    description=read_file.__doc__,
    args_schema=ReadFileInput,
)

AGENT_TOOLS: list[BaseTool] = [
    read_file_tool,
    read_pdf,
    read_docx,
    read_pptx,
    read_spreadsheet,
    inspect_image,
    transcribe_audio,
    calculate,
    read_json,
    read_yaml,
    read_html,
    reorder_list,
    web_search,
    browse_web_page,
]


def openai_tool_definitions() -> list[dict[str, Any]]:
    """Return the agent's tools in the OpenAI function-calling format LiteLLM accepts."""
    return [
        {
            "type": "function",
            "function": {
                "name": agent_tool.name,
                "description": agent_tool.description,
                "parameters": agent_tool.get_input_schema().model_json_schema(),
            },
        }
        for agent_tool in AGENT_TOOLS
    ]
