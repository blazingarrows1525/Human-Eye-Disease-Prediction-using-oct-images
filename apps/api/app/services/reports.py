"""One-page PDF of a scan's result."""

from __future__ import annotations

from datetime import datetime, timezone
from html import escape
from io import BytesIO

from app.schemas.contracts import ReportRequest
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Flowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

INK = colors.HexColor("#10252c")
RULE = colors.HexColor("#dbe4e7")
WARNING = colors.HexColor("#a8201a")


def build_research_pdf(payload: ReportRequest, disclaimer: str) -> bytes:
    base = getSampleStyleSheet()["Normal"]
    body = ParagraphStyle("Body", parent=base, fontSize=10.5, leading=15, textColor=INK)
    small = ParagraphStyle("Small", parent=body, fontSize=9, leading=13)
    title = ParagraphStyle("Title", parent=body, fontName="Helvetica-Bold", fontSize=20, leading=24, spaceAfter=4)
    answer = ParagraphStyle("Answer", parent=body, fontName="Helvetica-Bold", fontSize=15, leading=20, spaceAfter=10)
    warning = ParagraphStyle("Warning", parent=small, textColor=WARNING, spaceBefore=18)

    def line(style: ParagraphStyle, text: str) -> Paragraph:
        return Paragraph(escape(text, quote=False), style)  # Paragraph reads markup, and visitors type this text

    best = f"{payload.predicted_class} ({payload.confidence:.1%})"
    headline = f"The model was not sure. Its best guess: {best}" if payload.unsure else f"The model's answer: {best}"
    made = datetime.now(timezone.utc).strftime("%d %B %Y, %H:%M UTC")
    story: list[Flowable] = [
        line(title, "RetinaScope AI: OCT scan report"),
        line(small, f"Made on {made} by model {payload.model_id}"),
        Spacer(1, 16),
        line(body, payload.case_label),
        line(answer, headline),
    ]
    if payload.is_demo_preview:
        story.append(line(warning, "Demo only: these numbers did not come from the model."))

    rows = [["Condition", "Probability"]]
    for name, probability in sorted(payload.probabilities.items(), key=lambda item: item[1], reverse=True):
        rows.append([name, f"{probability:.1%}"])
    table = Table(rows, colWidths=[3.2 * inch, 1.6 * inch], hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("TEXTCOLOR", (0, 0), (-1, -1), INK),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("LINEBELOW", (0, 0), (-1, -1), 0.75, RULE),
                ("ALIGN", (1, 0), (1, -1), "RIGHT"),
                ("LEFTPADDING", (0, 0), (0, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(table)
    if payload.notes:
        story.extend([Spacer(1, 14), line(body, f"Notes: {payload.notes}")])
    story.append(line(warning, disclaimer))

    buf = BytesIO()
    margin = 0.9 * inch
    SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=margin,
        bottomMargin=margin,
        title="RetinaScope AI: OCT scan report",
    ).build(story)
    return buf.getvalue()
