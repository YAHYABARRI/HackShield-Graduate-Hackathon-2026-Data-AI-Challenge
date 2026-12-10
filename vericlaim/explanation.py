import logging
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, Field

from .schemas import Decision, DecisionCode, EvidenceId, EvidenceStore
from .settings import Settings

LOGGER = logging.getLogger(__name__)

TITLES = {
    DecisionCode.COVERED: "Le dossier relève de la garantie analysée.",
    DecisionCode.NOT_COVERED: "Les éléments analysés établissent que la garantie ne s’applique pas.",
    DecisionCode.HUMAN_REVIEW: "Le dossier est transmis à un gestionnaire pour vérification.",
}


class Line(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    evidence_ids: list[EvidenceId] = Field(min_length=1)


class Draft(BaseModel):
    lines: list[Line] = Field(min_length=1, max_length=100)


def endpoint(settings: Settings) -> str:
    if settings.llm_provider == "local":
        url = urlsplit(settings.llm_url)
        if url.scheme not in {"http", "https"} or url.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("llm_local_endpoint_invalid")
        return settings.llm_url.rstrip("/") + "/chat/completions"
    return {
        "openai": "https://api.openai.com/v1/chat/completions",
        "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
    }[settings.llm_provider]


def verified_draft(raw: str, decision: Decision, store: EvidenceStore) -> list[str]:
    draft = Draft.model_validate_json(raw)
    approved = {
        (reason.text, tuple(sorted(reason.evidence_ids))) for reason in decision.reasons
    }
    supplied = [(line.text, tuple(sorted(line.evidence_ids))) for line in draft.lines]
    for line in draft.lines:
        store.validate_refs(line.evidence_ids)
    if len(supplied) != len(approved) or set(supplied) != approved:
        raise ValueError("llm_explanation_invalid")
    return [line.text for line in draft.lines]


def explain(decision: Decision, store: EvidenceStore, settings: Settings) -> dict:
    lines = [reason.text for reason in decision.reasons]
    labels = {
        item.evidence_id for item in store.evidences if item.kind in {"policy_id", "insured_name", "plate", "location"}
    }
    info = {"state": "local", "estimated_cost_usd": 0, "usage": None}
    if settings.llm_provider != "off" and settings.llm_model and (
        settings.llm_provider == "local" or settings.llm_allow_external
    ):
        info = {"state": "attempted", "estimated_cost_usd": None, "usage": None}
        try:
            # Only application-authored reasons and opaque IDs cross this boundary.
            # Reason messages that could contain case-specific values use the deterministic fallback.
            if any(reason.code in {"deductible", "invalid_input"} or labels.intersection(reason.evidence_ids)
                   for reason in decision.reasons):
                raise ValueError("llm_payload_not_anonymized")
            payload = Draft(lines=[Line(text=reason.text, evidence_ids=reason.evidence_ids) for reason in decision.reasons])
            headers = {}
            if secret := settings.llm_api_key.get_secret_value():
                headers["Authorization"] = f"Bearer {secret}"
            with httpx.Client(timeout=7, follow_redirects=False, trust_env=False) as client:
                response = client.post(endpoint(settings), headers=headers, json={
                    "model": settings.llm_model,
                    "messages": [
                        {"role": "system", "content": "Arrange the provided lines into a logical order. Return only a JSON object with lines. Copy each line and all evidence IDs exactly."},
                        {"role": "user", "content": payload.model_dump_json()},
                    ],
                    "response_format": {"type": "json_object"},
                })
                response.raise_for_status()
                data = response.json()
            lines = verified_draft(data["choices"][0]["message"]["content"], decision, store)
            usage = data.get("usage") or {}
            info["usage"] = {key: usage[key] for key in ("prompt_tokens", "completion_tokens")
                             if isinstance(usage.get(key), int) and usage[key] >= 0}
            info["state"] = "validated"
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            LOGGER.warning("explanation_fallback error_type=%s", type(exc).__name__)
            info["state"] = "attempt_failed"
    decision.explanation = " ".join([TITLES[decision.decision], *lines, *decision.actions])
    return info
