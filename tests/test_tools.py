import zipfile
from pathlib import Path

from docx import Document
from openpyxl import Workbook
from openpyxl.styles import PatternFill
from PIL import Image
from pypdf import PdfWriter

from gaia_agent import tools as tools_module
from gaia_agent.tools import (
    browse_web_page,
    calculate,
    inspect_image,
    read_docx,
    read_file,
    read_html,
    read_json,
    read_pdf,
    read_pptx,
    read_spreadsheet,
    read_yaml,
    reorder_list,
    transcribe_audio,
    web_search,
)


class _FakeResponse:
    def __init__(self, status_code: int, headers: dict[str, str], content: bytes):
        self.status_code = status_code
        self.headers = headers
        self._content = content

    def iter_bytes(self):
        yield self._content


class _FakeStream:
    def __init__(self, response: _FakeResponse):
        self.response = response

    def __enter__(self) -> _FakeResponse:
        return self.response

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        return None


def test_read_file_returns_text(tmp_path: Path) -> None:
    attachment = tmp_path / "notes.txt"
    attachment.write_text("Question answer", encoding="utf-8")

    assert read_file(attachment) == "Question answer"


def test_read_file_reports_missing_file(tmp_path: Path) -> None:
    assert read_file(tmp_path / "missing.txt") == "Unable to read file: file not found."


def test_read_file_reports_binary_file(tmp_path: Path) -> None:
    attachment = tmp_path / "image.bin"
    attachment.write_bytes(b"\x89PNG\x00data")

    assert (
        read_file(attachment) == "Unable to read file: binary files are not supported."
    )


def test_read_file_reports_oversized_file(tmp_path: Path) -> None:
    attachment = tmp_path / "large.txt"
    attachment.write_bytes(b"a" * (1_048_576 + 1))

    assert read_file(attachment) == "Unable to read file: file is too large."


def test_read_json_normalizes_and_rejects_malformed_content(tmp_path: Path) -> None:
    attachment = tmp_path / "data.json"
    attachment.write_text('{"z": 1, "a": [true]}', encoding="utf-8")
    assert (
        read_json.invoke({"file_path": str(attachment)})
        == '{\n  "a": [\n    true\n  ],\n  "z": 1\n}'
    )

    attachment.write_text("{broken", encoding="utf-8")
    assert read_json.invoke({"file_path": str(attachment)}) == (
        "Unable to read JSON: file is malformed."
    )


def test_read_yaml_normalizes_and_rejects_malformed_content(tmp_path: Path) -> None:
    attachment = tmp_path / "data.yaml"
    attachment.write_text("z: 1\na:\n  - true\n", encoding="utf-8")
    assert read_yaml.invoke({"file_path": str(attachment)}) == "a:\n- true\nz: 1"

    attachment.write_text("a: [broken", encoding="utf-8")
    assert read_yaml.invoke({"file_path": str(attachment)}) == (
        "Unable to read YAML: file is malformed."
    )


def test_read_html_extracts_title_and_readable_text(tmp_path: Path) -> None:
    attachment = tmp_path / "page.html"
    attachment.write_text(
        "<title>Local page</title><script>ignore()</script><p>Readable text</p>",
        encoding="utf-8",
    )

    assert read_html.invoke({"file_path": str(attachment)}) == (
        "Title: Local page\n\nReadable text"
    )


def test_read_pdf_extracts_text(tmp_path: Path) -> None:
    attachment = tmp_path / "empty.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    with attachment.open("wb") as stream:
        writer.write(stream)

    assert (
        read_pdf.invoke({"file_path": str(attachment)})
        == "PDF contains no extractable text."
    )


def test_read_pdf_rejects_wrong_type(tmp_path: Path) -> None:
    attachment = tmp_path / "notes.txt"
    attachment.write_text("not a PDF", encoding="utf-8")

    assert read_pdf.invoke({"file_path": str(attachment)}) == (
        "Unable to read PDF: unsupported file type."
    )


def test_read_pdf_reports_malformed_file(tmp_path: Path) -> None:
    attachment = tmp_path / "broken.pdf"
    attachment.write_bytes(b"not a PDF")

    assert read_pdf.invoke({"file_path": str(attachment)}) == (
        "Unable to read PDF: file is malformed or unreadable."
    )


def test_read_docx_extracts_paragraphs_and_tables(tmp_path: Path) -> None:
    attachment = tmp_path / "notes.docx"
    document = Document()
    document.add_paragraph("Document text")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Left"
    table.cell(0, 1).text = "Right"
    document.save(attachment)

    assert (
        read_docx.invoke({"file_path": str(attachment)})
        == "Document text\nLeft | Right"
    )


def test_read_docx_reports_malformed_file(tmp_path: Path) -> None:
    attachment = tmp_path / "broken.docx"
    attachment.write_bytes(b"not an archive")

    assert read_docx.invoke({"file_path": str(attachment)}) == (
        "Unable to read DOCX: file is malformed or encrypted."
    )


def test_read_pptx_extracts_text_by_slide(tmp_path: Path) -> None:
    attachment = tmp_path / "slides.pptx"
    with zipfile.ZipFile(attachment, "w") as archive:
        archive.writestr(
            "ppt/slides/slide2.xml",
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            "<a:p><a:r><a:t>Second slide</a:t></a:r></a:p></p:sld>",
        )
        archive.writestr(
            "ppt/slides/slide1.xml",
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            "<a:p><a:r><a:t>Crustaceans</a:t></a:r></a:p></p:sld>",
        )

    expected = "[Slide 1]\nCrustaceans\n\n[Slide 2]\nSecond slide"
    assert read_pptx.invoke({"file_path": str(attachment)}) == expected
    assert read_file(attachment) == expected


def test_read_pptx_reports_malformed_file(tmp_path: Path) -> None:
    attachment = tmp_path / "broken.pptx"
    attachment.write_bytes(b"not an archive")

    assert read_pptx.invoke({"file_path": str(attachment)}) == (
        "Unable to read PPTX: file is malformed or encrypted."
    )


def test_read_spreadsheet_extracts_csv_and_xlsx(tmp_path: Path) -> None:
    csv_file = tmp_path / "values.csv"
    csv_file.write_text("name,value\nalpha,2\n", encoding="utf-8")
    assert read_spreadsheet.invoke({"file_path": str(csv_file)}) == (
        "name | value\nalpha | 2"
    )

    xlsx_file = tmp_path / "values.xlsx"
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "Values"
    worksheet.append(["name", "value"])
    worksheet.append(["beta", 3])
    workbook.save(xlsx_file)
    assert read_spreadsheet.invoke({"file_path": str(xlsx_file)}) == (
        "[Values]\nname | value\nbeta | 3"
    )


def test_read_spreadsheet_rejects_malformed_xlsx(tmp_path: Path) -> None:
    attachment = tmp_path / "broken.xlsx"
    attachment.write_text("not an archive", encoding="utf-8")

    assert read_spreadsheet.invoke({"file_path": str(attachment)}) == (
        "Unable to read spreadsheet: file is malformed or encrypted."
    )


def test_read_spreadsheet_extracts_xlsx_cell_coordinates_and_fill_colors(
    tmp_path: Path,
) -> None:
    attachment = tmp_path / "map.xlsx"
    workbook = Workbook()
    worksheet = workbook.active
    worksheet["A1"] = "START"
    worksheet["B1"].fill = PatternFill(fill_type="solid", fgColor="0099FF")
    workbook.save(attachment)

    result = read_spreadsheet.invoke({"file_path": str(attachment)})

    assert "START" in result
    assert "B1: value=; fill=0099FF" in result


def test_inspect_image_returns_metadata_without_ocr(tmp_path: Path) -> None:
    attachment = tmp_path / "tiny.png"
    Image.new("RGB", (2, 3), "white").save(attachment)

    result = inspect_image.invoke({"file_path": str(attachment)})
    assert result.startswith("Image: format=PNG, size=2x3, mode=RGB.")


def test_inspect_image_reports_malformed_file(tmp_path: Path) -> None:
    attachment = tmp_path / "broken.png"
    attachment.write_bytes(b"not an image")

    assert inspect_image.invoke({"file_path": str(attachment)}) == (
        "Unable to inspect image: file is unsupported, malformed, or unreadable."
    )


def test_transcribe_audio_returns_bounded_local_transcript(
    monkeypatch, tmp_path: Path
) -> None:
    attachment = tmp_path / "speech.mp3"
    attachment.write_bytes(b"audio")

    class FakeSegment:
        text = " Transcript text. "

    class FakeModel:
        def transcribe(self, *args, **kwargs):
            assert kwargs["language"] == "en"
            return iter([FakeSegment()]), object()

    monkeypatch.setattr(tools_module, "_audio_duration_seconds", lambda path: 4.0)
    monkeypatch.setattr(tools_module, "_audio_model", lambda model_name: FakeModel())

    assert transcribe_audio.invoke({"file_path": str(attachment)}) == "Transcript text."


def test_transcribe_audio_rejects_oversized_duration(
    monkeypatch, tmp_path: Path
) -> None:
    attachment = tmp_path / "speech.mp3"
    attachment.write_bytes(b"audio")
    monkeypatch.setattr(
        tools_module,
        "_audio_duration_seconds",
        lambda path: tools_module.MAX_AUDIO_SECONDS + 1,
    )

    assert transcribe_audio.invoke({"file_path": str(attachment)}) == (
        "Unable to transcribe audio: duration exceeds the resource limit."
    )


def test_calculate_allows_math_and_rejects_code() -> None:
    assert calculate.invoke({"expression": "(2 + 3) * 4"}) == "Result: 20"
    assert calculate.invoke({"expression": "__import__('os').system('whoami')"}) == (
        "Invalid expression."
    )


def test_reorder_list_supports_case_insensitive_and_numeric_sorting() -> None:
    assert (
        reorder_list.invoke(
            {
                "list_text": " beta,Alpha,apple ",
                "mode": "alphabetical",
                "order": "ascending",
            }
        )
        == "Alpha, apple, beta"
    )
    assert (
        reorder_list.invoke(
            {"list_text": "10, 2, -1", "mode": "numeric", "order": "descending"}
        )
        == "10, 2, -1"
    )
    assert (
        reorder_list.invoke(
            {"list_text": "1, no", "mode": "numeric", "order": "ascending"}
        )
        == "Unable to reorder list: numeric mode requires finite numbers."
    )


def test_web_search_requires_configured_key(monkeypatch) -> None:
    monkeypatch.delenv("SERPER_API_KEY", raising=False)

    assert web_search.invoke({"query": "GAIA benchmark"}) == (
        "Unable to search: SERPER_API_KEY is not configured."
    )


def test_web_search_formats_mocked_serper_results(monkeypatch) -> None:
    monkeypatch.setenv("SERPER_API_KEY", "test-key")
    response = _FakeResponse(
        200,
        {"content-type": "application/json"},
        b'{"organic":[{"title":"Result","link":"https://example.com",'
        b'"snippet":"Useful text"}]}',
    )
    monkeypatch.setattr(
        tools_module.httpx,
        "stream",
        lambda *args, **kwargs: _FakeStream(response),
    )

    assert web_search.invoke({"query": "GAIA benchmark"}) == (
        "Result\nhttps://example.com\nUseful text"
    )


def test_browse_web_page_extracts_readable_mocked_html(monkeypatch) -> None:
    response = _FakeResponse(
        200,
        {"content-type": "text/html; charset=utf-8"},
        b"<html><head><title>Example</title><script>ignore()</script></head>"
        b"<body><main><h1>Hello</h1><p>Readable page.</p></main></body></html>",
    )
    monkeypatch.setattr(tools_module, "_resolve_public_host", lambda host, port: None)
    monkeypatch.setattr(
        tools_module.httpx,
        "stream",
        lambda *args, **kwargs: _FakeStream(response),
    )

    assert browse_web_page.invoke({"url": "https://example.com/article"}) == (
        "URL: https://example.com/article\nTitle: Example\n\nHello\nReadable page."
    )


def test_browse_web_page_rejects_private_resolution(monkeypatch) -> None:
    monkeypatch.setattr(
        tools_module.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [(None, None, None, None, ("127.0.0.1", 80))],
    )

    assert browse_web_page.invoke({"url": "http://localhost/"}) == (
        "Unable to browse: private or reserved network destinations are not allowed."
    )
