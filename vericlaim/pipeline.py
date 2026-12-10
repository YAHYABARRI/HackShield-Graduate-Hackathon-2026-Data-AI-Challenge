import json
import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass
from typing import Callable

from .arbiter import arbitrate
from .contracts import contract_agent
from .declaration import declaration_agent
from .documents import document_agent, form_evidence
from .evidence import observed
from .explanation import explain
from .fixtures import fixture_form_source
from .fraud import RuleSet, fraud_agent
from .ingest import Attachment
from .schemas import ClaimForm, Decision, Evidence, EvidenceStore
from .settings import Settings
from .vision import annotate, vision_agent

LOGGER = logging.getLogger(__name__)
WORKERS = ThreadPoolExecutor(max_workers=8, thread_name_prefix="vericlaim-agent")


@dataclass
class Analysis:
    store: EvidenceStore
    decision: Decision
    telemetry: list[dict]
    duration_ms: float
    llm: dict
    completeness: dict
    annotations: dict[str, bytes]


def analyze(
    claim_id: str, form: ClaimForm, docs: list[Attachment], settings: Settings,
    *, fixture: bool = False, fixture_key: str | None = None, history: list[Evidence] | None = None,
    progress: Callable[[dict], None] | None = None, rejected: list[dict] | None = None,
) -> Analysis:
    start = time.perf_counter()
    telemetry: list[dict] = []
    store = EvidenceStore(claim_id=claim_id)
    roles = sorted({doc.role.value for doc in docs})
    intake = observed(claim_id, "intake", "intake", {"roles": roles, "fixture": fixture, "count": len(docs)},
                      "Inventaire des pièces acceptées.", location="inventaire")
    store.add(intake)
    for item in rejected or []:
        store.add(observed(claim_id, "intake", "upload_rejected", item["code"],
                           "Pièce rejetée à la validation.", location="upload",
                           critical=True, role=item["role"]))
    for doc in docs:
        store.add(observed(claim_id, "intake", "attachment", {"sha256": doc.sha256, "size": len(doc.content)},
                           "Fichier validé et empreinte calculée.", attachment=doc,
                           source_projection=doc.fixture and doc.name.endswith(".json")))
    filename, locations = fixture_form_source(fixture_key) if fixture_key else ("claim.json", {})
    store.add(*form_evidence(claim_id, form, filename=filename, locations=locations))

    def event(agent: str, state: str, began: float, attempt: int = 1) -> None:
        entry = {"agent": agent, "state": state, "attempt": attempt,
                 "duration_ms": round((time.perf_counter() - began) * 1000, 2)}
        telemetry.append(entry)
        LOGGER.info(json.dumps({"event": "pipeline", "claim_id": claim_id, **entry}))
        if progress:
            progress(entry)

    def submit(name: str, operation: Callable, *arguments) -> tuple[Future, float]:
        began = time.perf_counter()
        event(name, "running", began)

        def timed_call():
            value = operation(*arguments)
            return value, time.perf_counter()

        return WORKERS.submit(timed_call), began

    def collect(name: str, job: tuple[Future, float], operation: Callable, arguments: tuple, fallback):
        future, began = job
        for attempt in range(1, settings.agent_retries + 2):
            try:
                limit = settings.agent_timeout if name != "explanation" else min(10, settings.agent_timeout)
                elapsed = time.perf_counter() - began
                value, finished = future.result(timeout=max(0, limit - elapsed))
                if finished - began > limit:
                    raise TimeoutError
                evidence = value[0] if isinstance(value, tuple) else value
                if isinstance(evidence, list) and not all(
                    isinstance(item, Evidence) and item.claim_id == claim_id for item in evidence
                ):
                    raise ValueError("agent_output_invalid")
                event(name, "ok", began, attempt)
                return value
            except TimeoutError:
                future.cancel()
                state = "timeout"
                event(name, state, began, attempt)
                break
            except Exception:
                state = "extraction_failed"
                event(name, state, began, attempt)
                if attempt <= settings.agent_retries:
                    future, began = submit(name, operation, *arguments)
        store.add(observed(claim_id, name, "agent_issue", state,
                           "Échec du spécialiste après contrôle de l’exécution.",
                           critical=name != "explanation", location="journal d’exécution"))
        return fallback

    arguments = (claim_id, docs, settings)
    doc_job = submit("document", document_agent, *arguments)
    vision_job = submit("vision", vision_agent, *arguments)
    doc_evidence, contracts = collect("document", doc_job, document_agent, arguments, ([], []))
    store.add(*doc_evidence)
    args = (claim_id, list(store.evidences))
    store.add(*collect("declaration", submit("declaration", declaration_agent, *args), declaration_agent, args, []))
    args = (claim_id, contracts, list(store.evidences), settings)
    contract_job = submit("contract", contract_agent, *args)
    store.add(*collect("vision", vision_job, vision_agent, arguments, []))
    store.add(*collect("contract", contract_job, contract_agent, args, []))
    began = time.perf_counter()
    store.fraud, store.consistency = fraud_agent(store, history or [], RuleSet.load(settings.rules_path))
    # Revalidate the complete store before the blind arbiter can consume it.
    store = EvidenceStore.model_validate(store.model_dump(mode="python"))
    event("consistency_fraud", "ok", began)
    began = time.perf_counter()
    decision = arbitrate(store)
    if store.fraud.risk == "low" and any(
        reason.code in {"invalid_input", "extraction_failed", "model_unavailable", "low_quality", "timeout"}
        for reason in decision.reasons
    ):
        store.fraud.risk = "unknown"
    event("arbiter", "ok", began)
    # Work on a copy so a timed-out explanation cannot change a delivered decision.
    draft = decision.model_copy(deep=True)
    args = (draft, store, settings)
    llm = collect("explanation", submit("explanation", explain, *args), explain, args, None)
    if llm is None:
        llm = explain(decision, store, settings.model_copy(update={"llm_provider": "off"}))
    else:
        decision.explanation = draft.explanation
    readiness = {
        "déclaration": bool(store.find("description") and store.find("incident_date")),
        "contrat": bool(store.find("clause") and store.find("policy_id")),
        "réparation": bool(store.find("estimate_amount")),
        "image": bool(store.find("damage_detection") or store.find("fixture_legend")),
    }
    if not fixture:
        readiness["constat"] = "accident_report" in roles and not any(
            item.attributes.get("role") == "accident_report" for item in store.find("agent_issue")
        )
    annotations = {}
    for doc in docs:
        detections = [item.value for item in store.find("damage_detection")
                      if item.attributes["document_id"] == doc.document_id]
        if detections:
            try:
                annotations[doc.document_id] = annotate(doc, detections)
            except (ValueError, OSError, RuntimeError):
                event("annotation", "extraction_failed", time.perf_counter())
    return Analysis(
        store, decision, telemetry, round((time.perf_counter() - start) * 1000, 2), llm,
        {"percent": round(100 * sum(readiness.values()) / len(readiness)), "checks": readiness},
        annotations,
    )
