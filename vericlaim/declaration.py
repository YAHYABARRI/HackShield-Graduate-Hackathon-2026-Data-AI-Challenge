import re

from .documents import folded
from .evidence import observed
from .schemas import Evidence

TYPES = {
    "collision": r"collision|impact|choc|rear.end|accrochage",
    "mechanical_failure": r"panne mecanique|mechanical failure|engine failure|panne moteur",
    "theft": r"vol|theft|stolen",
    "glass": r"bris de glace|broken glass|pare.brise fissure",
}
DAMAGE = {
    "scratch": r"rayur\w*|scratch\w*",
    "dent": r"boss\w*|dent\w*|enfonc\w*",
    "crack": r"fissur\w*|crack\w*",
    "broken_glass": r"vitre brisee|bris de glace|broken glass",
    "broken_light": r"phare casse|broken light\w*",
    "puncture": r"crevaison|puncture\w*|perforation",
    "missing_parts": r"piece manquante|missing parts",
    "paint_damage": r"peinture ecaillee|paint damage",
}
ALIASES = {
    "bosse": {"dent"}, "rayure": {"scratch"}, "rayure_peinture": {"scratch", "paint_damage"},
    "scratch_crack": {"scratch", "crack"}, "vitre_brisee": {"broken_glass"},
    "phare_casse": {"broken_light"}, "piece_manquante": {"missing_parts"}, "trou": {"puncture"},
}
ZONE = {
    "left": r"\bgauche\b|\bleft\b",
    "right": r"\bdroit\w*\b|\bright\b",
    "front": r"\bavant\b|\bfront\b",
    "rear": r"\barriere\b|\brear\b",
    "lateral": r"\blateral\w*\b|\bside\b",
}


def mentioned(patterns: dict[str, str], text: str) -> list[str]:
    # Ignore locally negated phrases such as "without a collision".
    return [
        key for key, pattern in patterns.items()
        if any(
            not re.search(r"\b(?:sans|aucun\w*|without|no|pas de)\s+(?:\w+\s+){0,2}$", text[:match.start()])
            for match in re.finditer(rf"\b(?:{pattern})\b", text)
        )
    ]


def declaration_agent(claim_id: str, evidence: list[Evidence]) -> list[Evidence]:
    output = []
    for item in evidence:
        if item.kind not in {"description", "declared_damage", "incident_type"}:
            continue
        value = item.value
        text = folded(" ".join(value) if isinstance(value, list) else str(value)).replace("_", " ")
        categories = mentioned(TYPES, text)
        if item.kind == "incident_type" and str(value) in TYPES:
            categories = [str(value)]
        damages = mentioned(DAMAGE, text)
        zones = mentioned(ZONE, text)
        vehicles = re.findall(r"\b(?:vehicule|vehicle|voiture|car|camion|truck|moto)\s+(?:[a-z0-9-]+)", text)
        chronology = list(dict.fromkeys(re.findall(
            r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}:\d{2}|overnight|pendant la nuit|ensuite|apres|before|after)\b", text
        )))
        ambiguity = mentioned({"uncertain": r"presume\w*|alleged|incertain\w*|inconnu\w*"}, text)
        narrative = observed(
            claim_id, "declaration", "narrative", {
                "types": categories, "damages": damages, "zones": zones, "vehicles": vehicles,
                "chronology_markers": chronology, "ambiguities": ambiguity,
            }, "Catégories et repères présents dans la déclaration.",
            filename=item.source_file, location=item.location,
            confidence=min(item.confidence, 0.9), origin_id=item.evidence_id,
        )
        output.append(narrative.model_copy(update={"source_type": item.source_type}))
    return output
