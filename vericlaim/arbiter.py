from .fraud import first, incident_types
from .schemas import Decision, DecisionCode, Evidence, EvidenceStore, Reason


def arbitrate(store: EvidenceStore) -> Decision:
    """Decide from structured and validated evidence only."""
    reasons: list[Reason] = []

    def reason(code: str, text: str, *items: Evidence) -> None:
        reasons.append(Reason(code=code, text=text, evidence_ids=list(dict.fromkeys(item.evidence_id for item in items))))

    def clause(kind: str) -> Evidence | None:
        return next((item for item in store.find("clause") if item.value["kind"] == kind
                     and item.confidence >= 0.75), None)

    def decision(code: DecisionCode, *, fraud_review: bool = False, amount: float | None = None) -> Decision:
        ids = list(dict.fromkeys(eid for entry in reasons for eid in entry.evidence_ids))
        store.validate_refs(ids)
        clauses = list(dict.fromkeys(
            item.value["clause_id"] for item in store.find("clause")
            if item.evidence_id in ids and item.value["clause_id"]
        ))
        review = code == DecisionCode.HUMAN_REVIEW
        return Decision(
            claim_id=store.claim_id, decision=code,
            route="fraud_review" if fraud_review else "human_review" if review else "automatic",
            fraud_score=store.fraud.score, eligible_amount_eur=amount,
            citations=ids, clause_ids=clauses,
            confidence=min(store.get(eid).confidence for eid in ids),
            needs_human_review=review, reasons=reasons,
            actions=["Vérifier les éléments cités et consigner une décision humaine."] if review else [],
        )

    intake = first(store, "intake")
    assert intake is not None, "L’arbitre exige une preuve de réception validée"
    coverage = clause("collision")
    requirement = clause("evidence_requirement")
    exclusion = clause("mechanical_exclusion")
    types = incident_types(store)
    narrative = [item for item in store.find("narrative") if item.value["types"]]
    mechanical = types == {"mechanical_failure"} and exclusion and narrative
    critical = [item for item in store.find("agent_issue") if item.attributes.get("critical")]
    blockers = [
        issue for issue in store.consistency.findings if issue.severity in {"high", "critical"}
    ]
    if store.fraud.risk == "high" or blockers:
        for item in store.fraud.indicators if store.fraud.risk == "high" else blockers:
            reason(item.rule_id, item.justification, *(store.get(eid) for eid in item.evidence_ids))
        if coverage and "collision" in types:
            reason("coverage_context", "Vérifier les conditions de la garantie collision.", coverage)
        if fraud_clause := clause("fraud_review"):
            reason("fraud_procedure", "La clause prévoit une revue des contradictions matérielles.", fraud_clause)
        for item in critical:
            reason(str(item.value), item.claim, item)
        return decision(DecisionCode.HUMAN_REVIEW, fraud_review=store.fraud.risk == "high")

    date = first(store, "incident_date")
    start = first(store, "effective_from", source_type="contract")
    end = first(store, "effective_to", source_type="contract")
    scope = first(store, "coverage", source_type="contract")
    contract_id = first(store, "policy_id", source_type="contract")
    form_id = first(store, "policy_id", source_type="form")
    estimate = first(store, "estimate_amount")
    description = first(store, "description")
    photo = first(store, "damage_detection") or next(
        (item for item in store.find("fixture_legend") if "Zone a analyser" in str(item.value)), None,
    )
    deductible = first(store, "deductible_eur", source_type="contract")
    deductible_clause = clause("deductible")
    deadline = first(store, "declaration_days", source_type="contract")
    reported = first(store, "declaration_date")
    limit = first(store, "limit_eur", source_type="contract")
    linked_policy = contract_id and form_id
    documents = set(intake.value["roles"])
    gaps = [label for label, exists in [
        ("description du sinistre", description), ("date du sinistre", date),
        ("référence de police concordante", linked_policy),
        ("contrat lisible et clause applicable", mechanical or (types == {"collision"} and coverage)),
    ] if not exists]
    if not mechanical:
        gaps.extend(label for label, exists in [
            ("date de début de garantie", start), ("date de fin de garantie", end),
            ("garanties souscrites", scope), ("devis de réparation exploitable", estimate),
            ("photo probante", photo), ("franchise et clause de calcul", deductible and deductible_clause),
            ("constat amiable", intake.value["fixture"] or "accident_report" in documents),
            ("date de déclaration requise par la police", not deadline or reported),
        ] if not exists)
    elif not intake.value["fixture"] and "accident_report" not in documents:
        gaps.append("constat amiable ou justificatif de l’événement")
    if gaps:
        reason("invalid_input", "Éléments à compléter ou à vérifier : " + ", ".join(gaps) + ".",
               intake, *([requirement] if requirement else []))
    for item in critical:
        reason(str(item.value), item.claim, item)
    for item in store.find("narrative"):
        if item.value["ambiguities"]:
            reason("ambiguous_narrative", "Le récit contient une circonstance à confirmer.", item)
    for item in store.find("exclusion"):
        reason("review_exclusion", "Une exclusion particulière nécessite une vérification.", item)
    for item in store.find("special_conditions"):
        reason("review_special_conditions", "Une condition particulière nécessite une vérification.", item)
    for key in ("effective_from", "effective_to", "coverage", "deductible_eur", "limit_eur", "declaration_days"):
        competing = [item for item in store.find(key) if item.source_type == "contract" and item.confidence >= 0.75]
        if len({str(item.value) for item in competing}) > 1:
            reason("contract_conflict", "Des conditions de police contradictoires nécessitent une vérification.", *competing)
    if reasons:
        return decision(DecisionCode.HUMAN_REVIEW)
    if mechanical:
        reason("mechanical_exclusion", "La panne sans collision déclarée relève de l’exclusion mécanique.",
               exclusion, description, *narrative, contract_id, form_id)
        return decision(DecisionCode.NOT_COVERED)

    if start.value > end.value:
        reason("invalid_policy_period", "La période indiquée dans la police est incohérente.", start, end)
        return decision(DecisionCode.HUMAN_REVIEW)
    if not start.value <= date.value <= end.value:
        reason("outside_policy_period", "La date du sinistre est hors de la période de garantie.", coverage, date, start, end, contract_id, form_id)
        return decision(DecisionCode.NOT_COVERED)
    if "collision_damage" not in scope.value and any(
        category not in {"glass", "theft", "third_party_liability"} for category in scope.value
    ):
        reason("unknown_coverage", "Les libellés de garanties nécessitent une validation.", scope, contract_id, form_id)
        return decision(DecisionCode.HUMAN_REVIEW)
    if "collision_damage" not in scope.value:
        reason("coverage_not_subscribed", "La police fournie ne mentionne pas la garantie collision.", coverage, scope, contract_id, form_id)
        return decision(DecisionCode.NOT_COVERED)
    if deadline and reported:
        from datetime import date as calendar_date

        elapsed = (calendar_date.fromisoformat(reported.value) - calendar_date.fromisoformat(date.value)).days
        if elapsed > deadline.value:
            reason("review_deadline", "Le délai de déclaration indiqué dans la police paraît dépassé.",
                   date, reported, deadline)
            return decision(DecisionCode.HUMAN_REVIEW)
    if store.fraud.risk == "moderate":
        for item in store.fraud.indicators:
            reason(item.rule_id, item.justification, *(store.get(eid) for eid in item.evidence_ids))
        return decision(DecisionCode.HUMAN_REVIEW)
    reason("covered_collision", "La collision déclarée relève de la garantie souscrite et la date est dans la période de couverture.",
           coverage, scope, start, end, date, contract_id, form_id, description, photo, *narrative)
    amount = estimate.value
    if limit:
        amount = min(amount, limit.value)
        reason("coverage_limit", "Le plafond indiqué dans la police borne le montant retenu.", limit, estimate)
    reason("deductible", f"Devis de {estimate.value:g} EUR et franchise de {deductible.value:g} EUR.",
           estimate, deductible, deductible_clause)
    return decision(DecisionCode.COVERED, amount=round(max(0.0, amount - deductible.value), 2))
