from collections import defaultdict
from pathlib import Path
from itertools import combinations
import re
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from .declaration import ALIASES, DAMAGE, ZONE, mentioned
from .documents import folded
from .evidence import observed
from .schemas import Consistency, Evidence, EvidenceStore, Fraud, Signal


class Rule(BaseModel):
    weight: int = Field(ge=0, le=100)
    severity: Literal["moderate", "high", "critical"]
    group: str


class RuleSet(BaseModel):
    moderate: int = Field(gt=0, le=100)
    high: int = Field(gt=0, le=100)
    estimate_relative_gap: float = Field(gt=0, le=1)
    estimate_minimum_gap_eur: float = Field(ge=0)
    photo_hash_distance: int = Field(ge=0, le=16)
    rules: dict[str, Rule]

    @model_validator(mode="after")
    def thresholds(self):
        if self.moderate >= self.high:
            raise ValueError("Seuils de risque invalides")
        required = {
            "plate_mismatch", "policy_mismatch", "incident_date_mismatch", "date_order",
            "before_coverage", "amount_mismatch", "quote_before_incident", "photo_reuse",
            "damage_mismatch", "estimate_damage_mismatch", "narrative_conflict", "same_claim_photo",
        }
        if not required <= self.rules.keys():
            raise ValueError("Configuration des règles incomplète")
        return self

    @classmethod
    def load(cls, path: Path) -> "RuleSet":
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


def key(value: object) -> str:
    return re.sub(r"\W", "", folded(str(value)))


def incident_types(store: EvidenceStore) -> set[str]:
    return {
        category for item in store.find("narrative") if item.confidence >= 0.75
        for category in item.value["types"]
    }


def first(store: EvidenceStore, kind: str, *, source_type: str | None = None) -> Evidence | None:
    return next((item for item in store.find(kind) if item.confidence >= 0.75
                 and (source_type is None or item.source_type == source_type)), None)


def fraud_agent(store: EvidenceStore, history: list[Evidence], rules: RuleSet) -> tuple[Fraud, Consistency]:
    findings: dict[str, Signal] = {}

    def flag(rule_id: str, description: str, *items: Evidence) -> None:
        rule = rules.rules[rule_id]
        ids = list(dict.fromkeys(item.evidence_id for item in items))
        if previous := findings.get(rule_id):
            previous.evidence_ids = list(dict.fromkeys(previous.evidence_ids + ids))
        else:
            findings[rule_id] = Signal(rule_id=rule_id, description=description, severity=rule.severity,
                                       weight=rule.weight, evidence_ids=ids, justification=description)

    for field, rule_id, message in (
        ("plate", "plate_mismatch", "Les immatriculations diffèrent entre les sources."),
        ("policy_id", "policy_mismatch", "Les références de police diffèrent entre les sources."),
        ("incident_date", "incident_date_mismatch", "Les dates de sinistre diffèrent entre les sources."),
    ):
        candidates = [item for item in store.find(field) if item.confidence >= 0.75]
        if len({key(item.value) for item in candidates}) > 1:
            flag(rule_id, message, *candidates)

    date = first(store, "incident_date")
    declared_at = first(store, "declaration_date")
    start = first(store, "effective_from", source_type="contract")
    if date and declared_at and str(declared_at.value) < str(date.value):
        flag("date_order", "La déclaration est antérieure au sinistre renseigné.", date, declared_at)
    if date and start and str(date.value) < str(start.value):
        flag("before_coverage", "Le sinistre précède la prise d’effet de la police.", date, start)

    types = incident_types(store)
    if {"collision", "mechanical_failure"} <= types:
        details = [item for item in store.find("narrative") if {"collision", "mechanical_failure"} & set(item.value["types"])]
        flag("narrative_conflict", "La déclaration mêle une collision et une panne. L’événement générateur doit être confirmé.", *details)
    if types != {"mechanical_failure"}:
        estimate, declared = first(store, "estimate_amount"), first(store, "estimated_amount_eur")
        quote_date = first(store, "quote_date")
        if estimate and declared:
            gap = abs(estimate.value - declared.value)
            if gap >= rules.estimate_minimum_gap_eur and gap / max(1.0, estimate.value, declared.value) >= rules.estimate_relative_gap:
                flag("amount_mismatch", "Le montant déclaré diffère sensiblement du devis fourni.", estimate, declared)
        if date and quote_date and str(quote_date.value) < str(date.value):
            flag("quote_before_incident", "Le devis est daté avant le sinistre déclaré.", date, quote_date)
        quote_amounts = [item for item in store.find("estimate_amount") if item.confidence >= 0.75]
        if len({item.value for item in quote_amounts}) > 1:
            flag("amount_mismatch", "Plusieurs devis indiquent des montants différents à rapprocher.", *quote_amounts)

    photos = store.find("photo_fingerprint")
    for a, b in combinations(photos, 2):
        if a.value["sha256"] == b.value["sha256"]:
            flag("same_claim_photo", "Une même image figure plusieurs fois dans ce dossier.", a, b)
    # Cross-claim comparisons stay within the same real or fixture population.
    for photo in photos:
        for earlier in history:
            if photo.value.keys() != earlier.value.keys():
                continue
            exact = photo.value["sha256"] == earlier.value["sha256"]
            a, b = photo.value.get("dhash"), earlier.value.get("dhash")
            distant = int(a, 16) ^ int(b, 16) if a and b else None
            if exact or (distant is not None and distant.bit_count() <= rules.photo_hash_distance):
                if "photo_reuse" not in findings:
                    match = observed(
                        store.claim_id, "consistency", "historical_match",
                        {"claim_id": earlier.claim_id, "evidence_id": earlier.evidence_id,
                         "method": "sha256" if exact else "dhash",
                         "distance": None if exact else distant.bit_count()},
                        "Empreinte concordante dans l’historique des dossiers analysés.",
                        filename=photo.source_file, location="historique des empreintes",
                        confidence=1 if exact else 0.8,
                    )
                    store.add(match)
                    flag("photo_reuse", "Correspondance d’image entre dossiers, à vérifier.", photo, match)
                break

    declarations = store.find("narrative")
    detected = [item for item in store.find("damage_detection") if item.confidence >= 0.75]
    visual = set()
    for item in detected:
        label = folded(item.value["label"]).replace(" ", "_")
        visual.update(ALIASES.get(label, {label} if label in DAMAGE else set()))
    for declaration in declarations:
        damages = set(declaration.value["damages"])
        if detected and visual and damages.isdisjoint(visual) and damages:
            flag("damage_mismatch", "Les types de dommages mentionnés et détectés diffèrent. Vérifier les vues fournies.",
                 declaration, *detected)
    for item in store.find("declared_damage"):
        if item.attributes.get("role") != "estimate":
            continue
        quote_damage = set(mentioned(DAMAGE, folded(" ".join(item.value))))
        if quote_damage and visual and quote_damage.isdisjoint(visual):
            flag("estimate_damage_mismatch", "Les dommages du devis et des détections nécessitent un rapprochement.",
                 item, *detected)
    # Synthetic legends can substantiate location differences without treating them as model output.
    for legend in store.find("fixture_legend"):
        if "zone a analyser" not in folded(str(legend.value)):
            continue
        zone = set(mentioned(ZONE, folded(str(legend.value))))
        for declaration in declarations:
            stated = set(declaration.value["zones"])
            if ({"left", "right"} & zone and {"left", "right"} & stated
                    and not ({"left", "right"} & zone & stated)):
                flag("damage_mismatch", "Le côté déclaré diffère de celui de la légende synthétique.", declaration, legend)

    groups: dict[str, int] = defaultdict(int)
    for finding in findings.values():
        group = rules.rules[finding.rule_id].group
        groups[group] = max(groups[group], finding.weight)
    score = min(100, sum(groups.values()))
    indicators = [item for item in findings.values() if item.weight > 0]
    risk = "high" if score >= rules.high else "moderate" if score >= rules.moderate else "low"
    fraud = Fraud(score=score / 100, score_100=score, risk=risk,
                  signals=[item.description for item in indicators], indicators=indicators)
    consistency = Consistency(
        status="inconsistent" if any(item.severity != "moderate" for item in findings.values())
        else "ambiguous" if findings else "consistent",
        issues=[item.description for item in findings.values()], findings=list(findings.values()),
    )
    return fraud, consistency
