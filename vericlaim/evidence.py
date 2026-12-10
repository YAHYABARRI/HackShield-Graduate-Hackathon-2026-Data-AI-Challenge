from .ingest import Attachment
from .schemas import Evidence, Role


def observed(
    claim_id: str, agent: str, kind: str, value: object, statement: str,
    *, attachment: Attachment | None = None, filename: str = "claim.json",
    location: str = "dossier", confidence: float = 1, **metadata: object,
) -> Evidence:
    source_type = "form"
    if attachment:
        source_type = {
            Role.CONTRACT: "contract", Role.PHOTO: "image", Role.FORM: "form",
        }.get(attachment.role, "pdf")
        filename = attachment.name
        metadata.update(document_id=attachment.document_id, role=attachment.role.value)
    return Evidence(
        claim_id=claim_id, agent=agent, kind=kind, source_type=source_type,
        source_file=filename, location=location, source_ref=f"{filename}#{location}",
        claim=statement, confidence=confidence, value=value, attributes=metadata,
    )
