import pathlib

from agent_bot_kit.agent import ToolOutput
from agent_bot_kit.tools import ExcelTool, PdfTool, ToolRegistry, build_excel, build_pdf, parse_table
from agent_bot_kit.tools.excel import read_excel_rows


def test_build_excel_roundtrip(tmp_path):
    path = build_excel([["Name", "Age"], ["Alice", 30], ["Bob", 25]], path=str(tmp_path / "t.xlsx"))
    assert pathlib.Path(path).exists()
    rows = read_excel_rows(path)
    assert rows[0] == ["Name", "Age"]
    assert rows[1] == ["Alice", 30]
    assert rows[2] == ["Bob", 25]


def test_parse_table():
    assert parse_table("A,B|1,2| 3 , 4 ") == [["A", "B"], ["1", "2"], ["3", "4"]]
    assert parse_table("") == []


def test_excel_tool_run(tmp_path):
    tool = ExcelTool(output_dir=str(tmp_path))
    out = tool.run("Item,Qty|Widget,3")
    assert out.text.startswith("Excel file created:")
    rows = read_excel_rows(out.artifacts[0])
    assert rows == [["Item", "Qty"], ["Widget", "3"]]


def test_excel_tool_run_usage_hint(tmp_path):
    tool = ExcelTool(output_dir=str(tmp_path))
    out = tool.run("")
    assert "Usage" in out.text
    assert out.artifacts == []


def test_build_pdf_produces_valid_pdf(tmp_path):
    path = build_pdf("Report", ["first line", "second line"], path=str(tmp_path / "r.pdf"))
    data = pathlib.Path(path).read_bytes()
    assert data.startswith(b"%PDF-")
    assert len(data) > 500


def test_pdf_tool_run(tmp_path):
    tool = PdfTool(output_dir=str(tmp_path))
    out = tool.run("Title|line one|line two")
    assert out.text.startswith("PDF file created:")
    data = pathlib.Path(out.artifacts[0]).read_bytes()
    assert data.startswith(b"%PDF-")


def test_pdf_tool_run_usage_hint(tmp_path):
    tool = PdfTool(output_dir=str(tmp_path))
    out = tool.run("")
    assert "Usage" in out.text


def test_programmatic_tool_calls_require_arguments(tmp_path):
    registry = ToolRegistry([ExcelTool(output_dir=str(tmp_path)), PdfTool(output_dir=str(tmp_path))])
    try:
        registry.get("pdf")(title=None)
    except ValueError as exc:
        assert "title" in str(exc)
    else:
        raise AssertionError("expected ValueError")
    assert ToolOutput().artifacts == []
