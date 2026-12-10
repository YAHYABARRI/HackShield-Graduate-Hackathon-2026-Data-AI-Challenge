from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

NAVY = colors.HexColor("#102743")
RED = colors.HexColor("#B72D42")
SLATE = colors.HexColor("#415875")
BODY = ParagraphStyle("Body", fontName="Helvetica", fontSize=10, leading=15, textColor=NAVY, spaceAfter=8, alignment=TA_LEFT)
HEADING = ParagraphStyle("Heading", parent=BODY, fontName="Helvetica-Bold", fontSize=13, leading=18, spaceBefore=13, spaceAfter=6, keepWithNext=True)
TITLE = ParagraphStyle("Title", parent=HEADING, fontSize=25, leading=29)
SMALL = ParagraphStyle("Small", parent=BODY, fontSize=8.5, leading=12, textColor=SLATE)
LABELS = {"covered": "Couvert", "not_covered": "Non couvert", "human_review": "Revue humaine"}


def p(text: str, style=BODY) -> Paragraph:
    return Paragraph(escape(text).replace("\n", "<br/>"), style)


def footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D9E2EF"))
    canvas.line(46, 48, A4[0] - 46, 48)
    canvas.setFillColor(SLATE)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(46, 34, "VERICLAIM AI   /   HACKSHIELD")
    canvas.drawRightString(A4[0] - 46, 34, str(doc.page))
    canvas.restoreState()


def claim_report(details: dict) -> bytes:
    output = BytesIO()
    result = details["result"]
    decision = result["decision"]
    evidence = result["evidence_store"]
    document = SimpleDocTemplate(output, pagesize=A4, title="VeriClaim AI - Rapport de sinistre",
                                 leftMargin=46, rightMargin=46, topMargin=50, bottomMargin=62)
    content = [
        p("Analyse de sinistre", TITLE), p(details["fixture_key"] or details["id"], SMALL),
        p(LABELS[decision["decision"]], HEADING),
        p(f"Risque {evidence['fraud']['score_100']}/100   |   Complétude {result['completeness']['percent']} %"),
        p(decision["explanation"]),
    ]
    if decision["eligible_amount_eur"] is not None:
        content.append(p(f"Montant éligible estimé {decision['eligible_amount_eur']:,.2f} EUR"))
    content.append(p("Motifs et preuves", HEADING))
    for reason in decision["reasons"]:
        content.extend([p(reason["text"]), p(" • ".join(reason["evidence_ids"]), SMALL)])
    by_id = {item["evidence_id"]: item for item in evidence["evidences"]}
    content.append(p("Sources citées", HEADING))
    for key in decision["citations"]:
        item = by_id[key]
        content.append(p(f"{key}  |  {item['source_file']}  |  {item['location']}", SMALL))
        if item["kind"] == "clause":
            content.append(p(f"{item['value']['clause_id']}  {item['value']['passage']}"))
    if details["reviews"]:
        content.append(p("Historique de revue", HEADING))
        for review in details["reviews"]:
            content.extend([
                p(f"{review['recorded_at'][:19]} UTC  |  {review['reviewer']}  |  {LABELS[review['decision']]}"),
                p(review["comment"]), p(" • ".join(review["evidence_ids"]), SMALL),
            ])
    document.build(content, onFirstPage=footer, onLaterPages=footer)
    return output.getvalue()
