"""Excel generation tool (openpyxl)."""
import uuid
from pathlib import Path
from typing import Iterable, List, Optional

from openpyxl import Workbook, load_workbook

from agent_bot_kit.tools.base import Tool, ToolOutput


def build_excel(rows: Iterable[Iterable[object]], path: Optional[str] = None) -> str:
    """Write ``rows`` (list of row values) to an .xlsx file; returns the path."""
    out = Path(path) if path else Path("outputs") / f"excel_{uuid.uuid4().hex[:8]}.xlsx"
    out.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    for row in rows:
        ws.append(list(row))
    wb.save(out)
    return str(out)


def parse_table(raw_args: str) -> List[List[str]]:
    """Parse ``Header1,Header2|Row1C1,Row1C2|...`` into a table."""
    return [
        [cell.strip() for cell in row.split(",")]
        for row in (part.strip() for part in raw_args.split("|"))
        if row
    ]


class ExcelTool(Tool):
    """Build an .xlsx file from CSV text: ``/excel A,B|1,2|3,4``."""

    name = "excel"
    description = "Build an .xlsx file from CSV text: /excel Header1,Header2|Row1C1,Row1C2|..."

    def __init__(self, output_dir: str = "outputs"):
        self.output_dir = output_dir

    def __call__(self, rows=None, path=None) -> ToolOutput:
        if not rows:
            raise ValueError("excel tool needs rows (a list of row lists)")
        out = build_excel(rows, path=path or (str(Path(self.output_dir) / f"excel_{uuid.uuid4().hex[:8]}.xlsx")))
        return ToolOutput(text=f"Excel file created: {out}", artifacts=[out])

    def run(self, raw_args: str) -> ToolOutput:
        if not raw_args:
            return ToolOutput(text=f"Usage: /{self.name} Header1,Header2|Row1C1,Row1C2|...")
        rows = parse_table(raw_args)
        out = build_excel(rows, path=str(Path(self.output_dir) / f"excel_{uuid.uuid4().hex[:8]}.xlsx"))
        return ToolOutput(text=f"Excel file created: {out}", artifacts=[out])


def read_excel_rows(path: str) -> List[List[object]]:
    """Read all rows back from an .xlsx file (handy in tests and pipelines)."""
    ws = load_workbook(path).active
    return [list(row) for row in ws.iter_rows(values_only=True)]


__all__ = ["ExcelTool", "build_excel", "parse_table", "read_excel_rows"]
