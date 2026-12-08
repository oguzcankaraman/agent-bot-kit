"""PDF generation tool (reportlab)."""
import uuid
from pathlib import Path
from typing import Iterable, List, Optional

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from agent_bot_kit.tools.base import Tool, ToolOutput


def build_pdf(title: str, lines: Iterable[str], path: Optional[str] = None) -> str:
    """Write a simple one-page PDF (title + paragraphs); returns the path."""
    out = Path(path) if path else Path("outputs") / f"pdf_{uuid.uuid4().hex[:8]}.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    story = [Paragraph(title, styles["Title"]), Spacer(1, 12)]
    for line in lines:
        story.append(Paragraph(line, styles["BodyText"]))
        story.append(Spacer(1, 6))
    doc = SimpleDocTemplate(str(out), pagesize=A4)
    doc.build(story)
    return str(out)


class PdfTool(Tool):
    """Build a PDF from text: ``/pdf Title|first line|second line``."""

    name = "pdf"
    description = "Build a PDF from text: /pdf Title|first line|second line"

    def __init__(self, output_dir: str = "outputs"):
        self.output_dir = output_dir

    def __call__(self, title=None, lines=None, path=None) -> ToolOutput:
        if not title:
            raise ValueError("pdf tool needs a title")
        out = build_pdf(title, lines or [], path=path or (str(Path(self.output_dir) / f"pdf_{uuid.uuid4().hex[:8]}.pdf")))
        return ToolOutput(text=f"PDF file created: {out}", artifacts=[out])

    def run(self, raw_args: str) -> ToolOutput:
        parts = [p.strip() for p in raw_args.split("|")] if raw_args else []
        if not parts or not parts[0]:
            return ToolOutput(text=f"Usage: /{self.name} Title|first line|second line")
        title, lines = parts[0], parts[1:]
        out = build_pdf(title, lines, path=str(Path(self.output_dir) / f"pdf_{uuid.uuid4().hex[:8]}.pdf"))
        return ToolOutput(text=f"PDF file created: {out}", artifacts=[out])


__all__ = ["PdfTool", "build_pdf"]
