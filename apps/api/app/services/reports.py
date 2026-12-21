"""ReportLab PDF research summary generator with persistent disclaimers."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO

from app.schemas.contracts import ReportRequest
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def build_research_pdf(payload: ReportRequest, disclaimer: str) -> bytes:
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title="RetinaScope AI Research Summary",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "RSTitle",
        parent=styles["Heading1"],
        fontSize=20,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=6,
    )
    meta_style = ParagraphStyle(
        "RSMeta",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#475569"),
        spaceAfter=14,
    )
    warn_style = ParagraphStyle(
        "RSWarn",
        parent=styles["Normal"],
        fontSize=8.5,
        textColor=colors.HexColor("#9f1239"),
        backColor=colors.HexColor("#fff1f2"),
        borderPadding=8,
        spaceBefore=12,
        spaceAfter=12,
    )

    story = [
        Paragraph("RetinaScope AI — Retinal OCT Research Summary", title_style),
        Paragraph(
            f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}  |  "
            f"Model: {payload.model_id}  |  Mode: "
            f"{'DEMO PREVIEW ONLY' if payload.is_demo_preview else 'MODEL INFERENCE'}",
            meta_style,
        ),
        Paragraph(f"<b>Case Label:</b> {payload.case_label}", styles["Normal"]),
        Spacer(1, 8),
        Paragraph(
            f"<b>Top Classification:</b> {payload.predicted_class} "
            f"({payload.confidence * 100:.1f}% calibrated confidence)",
            styles["Heading2"],
        ),
        Spacer(1, 8),
    ]

    table_data = [["Condition Class", "Probability"]]
    for cls, prob in sorted(payload.probabilities.items(), key=lambda item: item[1], reverse=True):
        table_data.append([cls, f"{prob * 100:.2f}%"])

    table = Table(table_data, colWidths=[3.2 * inch, 2.0 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("ALIGN", (1, 0), (1, -1), "RIGHT"),
                ("PADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(table)

    if payload.notes:
        story.extend([Spacer(1, 12), Paragraph(f"<b>Notes:</b> {payload.notes}", styles["Normal"])])

    story.append(Paragraph(f"<b>IMPORTANT DISCLAIMER:</b> {disclaimer}", warn_style))
    doc.build(story)
    return buf.getvalue()
