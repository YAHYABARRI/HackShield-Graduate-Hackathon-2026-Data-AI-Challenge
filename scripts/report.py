"""Generate the hackathon report from measured results and browser screenshots."""
import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from vericlaim.pdf import BODY, HEADING, NAVY, RED, SLATE, SMALL, TITLE, footer, p
from vericlaim.settings import ROOT

PALE = colors.HexColor("#EAF0F8")
LINE = colors.HexColor("#D6E1EF")
SECTION = ParagraphStyle("Section", parent=TITLE, fontSize=24, leading=27, spaceBefore=3, spaceAfter=12)
KICKER = ParagraphStyle("Kicker", parent=SMALL, fontName="Helvetica-Bold", textColor=RED, fontSize=10, leading=12)
COVER = ParagraphStyle("Cover", parent=TITLE, fontSize=46, leading=49, spaceAfter=10)
TABLE_TEXT = ParagraphStyle("Table", parent=SMALL, textColor=NAVY, fontSize=9.4, leading=12.4, spaceAfter=0)
TABLE_HEAD = ParagraphStyle("TableHead", parent=TABLE_TEXT, fontName="Helvetica-Bold", textColor=colors.white)
LABELS = {
    "covered": "Couvert", "not_covered": "Non couvert", "human_review": "Revue humaine",
    "automatic": "Automatique", "fraud_review": "Revue fraude",
}
WIDTH = A4[0] - 104


def percentage(value):
    return f"{value:.0%}" if value is not None else "N/A"


def table(headers, rows, widths):
    data = [[p(str(item), TABLE_HEAD) for item in headers]]
    data.extend([p(str(cell), TABLE_TEXT) for cell in row] for row in rows)
    result = Table(data, colWidths=widths, hAlign="LEFT", repeatRows=1)
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7), ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("LINEBELOW", (0, -1), (-1, -1), 0.55, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return result


def page(tag, title):
    return [p(tag, KICKER), p(title, SECTION)]


def image(path, width=WIDTH):
    if not path.is_file():
        return p(f"Illustration indisponible dans ce rendu ({path.name}).", SMALL)
    element = Image(str(path), width=width, height=width, kind="proportional", hAlign="LEFT")
    return element


def ref(label, url):
    return Paragraph(f'<link href="{escape(url)}" color="#315883">{escape(label)}</link>', SMALL)


def generate(result_dir: Path, destination: Path, team: str, members: list[tuple[str, str]]) -> None:
    benchmark = json.loads((result_dir / "evaluation.json").read_text(encoding="utf-8"))
    annotation = json.loads((result_dir / "annotation-audit.json").read_text(encoding="utf-8"))
    metrics, cases = benchmark["metrics"], benchmark["cases"]
    match_count = sum(item["expected"] == item["actual"] for item in cases)
    review_count = sum(item["actual"] == "human_review" for item in cases)
    tests = benchmark["perturbations"]
    vision = benchmark.get("vision")
    destination.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(destination), pagesize=A4, title="VeriClaim AI - Rapport de soutenance",
        author=team, leftMargin=46, rightMargin=46, topMargin=48, bottomMargin=64,
    )
    elements = [
        Spacer(1, 66), p("HACKSHIELD GRADUATE HACKATHON E2  /  AXA", KICKER),
        p("VeriClaim AI", COVER), p("Analyse et triage de sinistres automobiles", SECTION),
        Spacer(1, 12),
        p("Rapport de soutenance", HEADING), p("9 décembre 2026 · Équipe " + team, SMALL),
    ]
    if members:
        elements.extend([
            Spacer(1, 25),
            table(["Équipe", "Membres", "Adresses électroniques"],
                  [(team, name, email) for name, email in members], [133, 168, WIDTH - 301]),
        ])
    elements.extend([
        Spacer(1, 22),
        p("Résumé exécutif", HEADING),
        p("VeriClaim rapproche la déclaration, le contrat, les justificatifs et les observations visuelles. "
          "Le moteur propose une décision explicable et oriente les cas insuffisamment étayés vers un gestionnaire."),
        p(f"Le pipeline local retrouve les décisions attendues pour {match_count}/{len(cases)} cas publics. "
          f"{review_count} dossiers passent en revue humaine. Chaque décision est reliée à des preuves et à des passages contractuels vérifiables."),
        p("Le banc d’évaluation mesure la conformité au jeu de développement des organisateurs. "
          "Il permet de reproduire le parcours et de localiser les écarts sans utiliser de dossiers clients."),
        PageBreak(),
    ])
    elements += page("SYSTÈME", "Du dossier à la décision")
    elements += [
        p("Objectif métier", HEADING),
        p("Réduire le temps nécessaire pour rapprocher les pièces d’un sinistre tout en permettant à un gestionnaire de vérifier les motifs."),
        table(["Étape", "Sortie vérifiable"], [
            ("1. Réception", "Fichiers validés, rôle, taille et empreinte SHA-256. Une pièce illisible alimente le suivi du dossier."),
            ("2. Spécialistes en parallèle", "PyMuPDF et OCR pour le document. NLP bilingue pour la déclaration. OpenCV et YOLO pour l’image."),
            ("3. EvidenceStore", "Preuves Pydantic associées au dossier, à une source, à un emplacement et à une confiance. Persistance dans SQLite."),
            ("4. Recherche et cohérence", "Clauses citées avec extrait exact. Comparaison des champs et des empreintes avec l’historique."),
            ("5. Arbitre aveugle", "Décision à partir de l’EvidenceStore validé. Priorité aux contradictions, aux informations manquantes et aux échecs critiques."),
            ("6. Restitution", "PDF par dossier, résultats Streamlit et revue humaine historisée sans effacer la décision automatique."),
        ], [159, WIDTH - 159]),
        p("Modifications apportées au starter", HEADING),
        p("Le kit contenait les consignes, la grille, le schéma et les données synthétiques. L’équipe a ajouté les agents, "
          "le moteur Python, l’API FastAPI, la persistance et l’interface, les tests, le banc de mesure et Docker Compose."),
        p("Traçabilité et contrôle", HEADING),
        p("L’arbitre se rejoue avec l’export de preuves seul. Chaque motif cite un identifiant de preuve validé. "
          "La justification déterministe prend le relais en cas d’indisponibilité du LLM ou de réponse invalide."),
        p("Recherche contractuelle", HEADING),
        p("Le découpage par article conserve la page et le passage source. Le classement BM25 est complété par LlamaIndex, "
          "Sentence Transformers et FAISS lorsqu’un modèle local est configuré. Les clauses ambiguës nécessitent une revue."),
        p("Priorité des règles", HEADING),
        p("Un risque élevé, une contradiction majeure ou des pièces insuffisantes conduisent à une revue. "
          "Une exclusion ou une période incompatible documente un refus de couverture. "
          "Une collision souscrite et documentée permet de calculer le montant après franchise."),
        PageBreak(),
    ]
    elements += page("DONNÉES ET MODÈLES", "Des sources contrôlables")
    counts = annotation["official_annotations"]
    elements += [
        p("Jeux utilisés", HEADING),
        p("Le pack officiel contient quatre déclarations, leurs polices JSON, un contrat Markdown, un devis texte et des illustrations SVG. "
          "Leurs légendes sont lues directement. Les photos raster passent par une analyse distincte."),
        p(f"VehiDE v1, licence affichée Apache 2.0, fournit {counts['train']['images']:,} images annotées d’entraînement "
          f"et {counts['official_validation']['images']:,} images annotées de validation officielle.".replace(",", " ")),
        table(["Libellé normalisé", "Instances entraînement", "Instances validation officielle"], [
            (label, counts["train"]["regions"][key], counts["official_validation"]["regions"][key])
            for key, label in annotation["converted_labels"].items()
        ], [WIDTH - 244, 112, 132]),
        p("Vision et transfert d’apprentissage", HEADING),
        p("Les régions VIA sont converties en polygones YOLO normalisés. La validation officielle est réservée au test. "
          "Les groupes de noms voisins et les doublons exacts sont séparés avant entraînement. Le modèle YOLO11n-seg "
          "part de poids préentraînés pour le transfert et peut être exécuté sur CPU ou GPU."),
    ]
    if vision:
        elements += [
            p(f"Test vision de faisabilité sur {vision['split_images']['test']} images, "
              f"après {vision['training_epochs']} époques sur {vision['split_images']['train']} images. "
              "La précision mesurée est trop faible pour activer ces poids dans la démonstration."),
            table(["Indicateur", "Boîtes", "Masques"], [(title,
                  f"{vision['metrics'][f'metrics/{key}(B)']:.4f}",
                  f"{vision['metrics'][f'metrics/{key}(M)']:.4f}")
                  for title, key in (("Précision", "precision"), ("Rappel", "recall"),
                                     ("mAP50", "mAP50"), ("mAP50–95", "mAP50-95"))],
                  [WIDTH - 160, 80, 80]),
        ]
    else:
        elements.append(p("Précision, rappel et mAP du détecteur sur test VehiDE • N/A dans ce rendu.", SMALL))
    elements += [
        ref("Données et licence sur Kaggle", "https://www.kaggle.com/datasets/hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection"),
        ref("Publication VehiDE", "https://doi.org/10.1080/24751839.2024.2367387"),
        PageBreak(),
    ]
    elements += page("ÉVALUATION", "Décisions et routage mesurés")
    elements += [
        p("Protocole", HEADING),
        p("L’ordre officiel est conservé et l’index d’images est alimenté après chaque dossier. Les étiquettes publiques sont utilisées pour la comparaison. "
          "Les scénarios perturbés sont mesurés à part. Le corpus n’inclut pas de partage indépendant des sinistres réels."),
        table(["Cas", "Décision", "Route", "Risque / 100", "Clauses citées"],
              [(row["claim_id"], LABELS[row["actual"]], LABELS[row["actual_route"]],
                "Indéterminé" if row["risk"] == "unknown" else row["risk_score"],
                ", ".join(row["cited_clauses"])) for row in cases],
              [102, 103, 86, 81, WIDTH - 372]),
        Spacer(1, 12),
        table(["Exactitude décision", "F1 macro", "Taux de revue", "Clauses exigées citées"],
              [[percentage(metrics[key]) for key in ("decision_accuracy", "macro_f1", "human_review_rate", "required_clause_citation_rate")]],
              [WIDTH / 4] * 4),
        Spacer(1, 12), image(result_dir / "confusion-matrix.png", width=365),
        p("Moyenne, P50 et P95", HEADING),
        p(f"Temps du pipeline par dossier • {metrics['mean_ms']:.1f} ms en moyenne, "
          f"{metrics['p50_ms']:.1f} ms au P50 et {metrics['p95_ms']:.1f} ms au P95. "
          f"Coût d’appels API externes • {metrics['estimated_external_cost_usd']:.2f} USD. Le coût du matériel est hors mesure."),
        p(f"Extraction documentaire exacte • {percentage(metrics['document_exact_match'])} sur {metrics['document_fields_checked']} valeurs du devis. "
          f"Rappel lexical des clauses à 3 • {percentage(metrics['rag_recall_at_3'])}. "
          f"Références absentes dans les citations • {percentage(metrics['invalid_citation_rate'])}.", SMALL),
        PageBreak(),
    ]
    elements += page("ROBUSTESSE", "Signaux de fraude et cas d’erreur")
    matrix = benchmark["fraud_route_confusion"]
    elements += [
        image(result_dir / "risk-scores.png", width=395),
        p("Un signal déclenche une investigation", HEADING),
        p("Le dossier 003 associe un écart entre le montant déclaré et le devis, une chronologie de devis incompatible "
          "et une correspondance d’image avec l’historique. Les règles d’un même groupe partagent un plafond de contribution."),
        p(f"Routage synthétique fraude • {matrix['tp']} vrai positif, {matrix['tn']} vrais négatifs, "
          f"{matrix['fp']} faux positif et {matrix['fn']} faux négatif. "
          f"Précision {percentage(metrics['fraud_route_precision'])}, rappel {percentage(metrics['fraud_route_recall'])}. "
          "Les métriques sur une fraude confirmée restent N/A."),
        table(["Perturbation", "Décision observée", "Vérification"], [
            (case["scenario"].replace("_", " "), LABELS[case["actual"]], "Conforme" if case["passed"] else "Écart")
            for case in tests
        ], [181, 157, WIDTH - 338]),
        p("Analyse des erreurs", HEADING),
        p("Le dossier couvert permet de vérifier le calcul du devis de 1 850 EUR moins la franchise de 300 EUR. "
          "La panne mécanique est exclue par C-02. La suppression du devis envoie le dossier en revue. "
          "Le faux positif le plus plausible en exploitation vient d’une image quasi identique ou d’un devis réémis. "
          "Une fraude sans incohérence observable peut rester sous le seuil. Ces risques restent à mesurer sur un corpus indépendant."),
        p("Le contrôle d’application Windows a bloqué la bibliothèque native de PaddlePaddle. "
          "Tesseract a extrait le montant et la date d’un devis synthétique scanné sur ce poste.", SMALL),
        PageBreak(),
    ]
    elements += page("APPLICATION ET SUITE", "Le parcours de gestion")
    elements += [
        image(result_dir / "screenshots/dashboard.png", width=355),
        p("Écran 1. Tableau de bord avec les quatre sinistres officiels analysés. La durée affichée provient de cette session.", SMALL),
        image(result_dir / "screenshots/decision.png", width=355),
        p("Écran 2. Dossier couvert et extrait contractuel cité dans l’application.", SMALL),
        p("Limites et perspectives", HEADING),
        p("Le jeu limité et la forte variabilité des performances du détecteur compliquent l’extrapolation. "
          "Avant une mise en service réelle, il reste à constituer une évaluation indépendante, valider les avenants "
          "sur un corpus annoté, renforcer la vision et authentifier les gestionnaires."),
        p("Conclusion", HEADING),
        p("Le parcours va de la réception du dossier à une décision vérifiable et à sa revue dans l’interface. "
          "Les mesures publiées portent sur les conditions reproductibles du hackathon."),
    ]
    document.build(elements, onFirstPage=footer, onLaterPages=footer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--team", default="SQUAD BANAKIL")
    cover = parser.add_mutually_exclusive_group()
    cover.add_argument("--public", action="store_true", help="Omet le tableau nominatif")
    cover.add_argument("--member", nargs=2, metavar=("NOM", "EMAIL"), action="append")
    args = parser.parse_args()
    filename = "vericlaim-rapport-public.pdf" if args.public else "vericlaim-rapport-hackshield.pdf"
    output = args.output or ROOT / "output/pdf" / filename
    members = [] if args.public else args.member or [("À compléter", "À compléter")]
    generate(args.results, output, args.team, members)


if __name__ == "__main__":
    main()
