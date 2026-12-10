import json
from datetime import datetime
from pathlib import Path

from .ingest import Attachment, prepare
from .schemas import ClaimForm, Role
from .settings import ROOT, Settings

PACK = ROOT / "data/synthetic-dataset"
SAMPLE = ROOT / "data/sample-claim"


def records(filename: str) -> list[dict]:
    return json.loads((PACK / filename).read_text(encoding="utf-8"))


def fixture_ids() -> list[str]:
    return [item["claim_id"] for item in records("claims.json")] + ["CLM-DEMO-001"]


def fixture_form_source(fixture_id: str) -> tuple[str, dict[str, str]]:
    if fixture_id == "CLM-DEMO-001":
        return "claim.json", {
            "policy_id": "/policy/policy_id", "incident_date": "/incident/date",
            "description": "/incident/description", "location": "/incident/location",
            "estimated_amount_eur": "/incident/estimated_amount_eur", "declaration_date": "/declared_at",
        }
    index = next(i for i, item in enumerate(records("claims.json")) if item["claim_id"] == fixture_id)
    return "claims.json", {key: f"/{index}/{pointer}" for key, pointer in {
        "policy_id": "policy_id", "incident_date": "incident/date", "incident_type": "incident/type",
        "description": "incident/description", "estimated_amount_eur": "estimated_amount_eur",
    }.items()}


def fixture_claim(fixture_id: str, settings: Settings) -> tuple[ClaimForm, list[Attachment]]:
    claims = records("claims.json")
    if fixture_id == "CLM-DEMO-001":
        raw = json.loads((SAMPLE / "claim.json").read_text(encoding="utf-8"))
        policy = raw["policy"]
        policy["coverage"] = ["dommages collision"]
        entries = [item["path"] for item in raw["attachments"]]
        declaration_date = datetime.fromisoformat(raw["declared_at"]).date()
        policy_source = "claim.json"
        policy_pointer = "/policy"
    else:
        raw = next((item for item in claims if item["claim_id"] == fixture_id), None)
        if raw is None:
            raise KeyError(fixture_id)
        policy_index, policy = next((i, item) for i, item in enumerate(records("policies.json"))
                                    if item["policy_id"] == raw["policy_id"])
        entries = raw["attachments"]
        declaration_date = None
        policy_source = "policies.json"
        policy_pointer = f"/{policy_index}"
    incident = raw["incident"]
    form = ClaimForm(
        incident_date=incident["date"], declaration_date=declaration_date,
        incident_type=incident.get("type"), location=incident.get("location"),
        description=incident["description"], estimated_amount_eur=raw.get("estimated_amount_eur", incident.get("estimated_amount_eur")),
        policy_id=policy["policy_id"],
    )
    documents = [prepare(
        policy_source, Role.CONTRACT, json.dumps({**policy, "_source_pointer": policy_pointer}).encode(),
        settings.max_file_bytes, fixture=True,
    )]
    path = PACK / "contracts/auto-policy-synthetic.md"
    documents.append(prepare(path.name, Role.CONTRACT, path.read_bytes(), settings.max_file_bytes, fixture=True))
    for entry in entries:
        path = SAMPLE / Path(entry).name
        role = Role.PHOTO if path.suffix == ".svg" else Role.ESTIMATE
        documents.append(prepare(path.name, role, path.read_bytes(), settings.max_file_bytes, fixture=True))
    return form, documents
