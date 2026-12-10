import logging
import re
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .documents import Page, folded
from .evidence import observed
from .ingest import Attachment
from .schemas import Evidence
from .settings import Settings

LOGGER = logging.getLogger(__name__)
DENSE_LOCK = threading.Lock()

HEADING = re.compile(r"^\s*(?:#{1,6}\s*)?(?:clause|article)\s+([A-Z0-9]+(?:[.\-][A-Z0-9]+)*)(?:\s*[-–:.]\s*|\s+)?(.*)$", re.I)
TEMPLATES = {
    "collision": (
        "collision damage is covered when the incident occurs between the policy effective dates and the reported damage is consistent with the declared event.",
        "les dommages de collision sont couverts si le sinistre survient pendant la periode de validite du contrat et si les dommages correspondent a la declaration.",
    ),
    "mechanical_exclusion": (
        "mechanical failure without an insured collision is excluded from collision_damage coverage.",
        "la panne mecanique sans collision assuree est exclue de la garantie dommages collision.",
    ),
    "evidence_requirement": (
        "the claimant must provide a description of the incident and reasonable evidence of the damage.",
        "l'assure doit fournir une description du sinistre et une preuve des dommages.",
    ),
    "fraud_review": (
        "material contradictions between the declared date, the damage description, the repair estimate and available history require a fraud review.",
        "les contradictions importantes entre la declaration et les justificatifs exigent une revue fraude.",
    ),
    "deductible": (
        "when a covered claim is accepted, the deductible stated in the policy is subtracted from the eligible repair amount.",
        "la franchise indiquee dans la police est deduite du montant eligible des reparations.",
    ),
}
QUERIES = {
    "collision": "collision damage covered effective dates vehicle accident dommages garantie validite accident",
    "mechanical_exclusion": "mechanical failure engine excluded collision panne mecanique exclusion moteur",
    "evidence_requirement": "evidence requirement description damage claimant missing preuve dommages manque",
    "fraud_review": "fraud review contradictions date damage estimate history fraude incoherence",
    "deductible": "deductible repair amount coverage franchise montant reparation",
    "conditions": "reporting deadline ceiling limit condition amendment exclusions avenant plafond delai declaration contrat",
}


@dataclass(frozen=True)
class Clause:
    attachment: Attachment
    page: int
    end_page: int
    line: int
    identifier: str
    heading: str
    passage: str
    confidence: float


def split_contract(attachment: Attachment, pages: list[Page]) -> list[Clause]:
    sections = []
    lines = []
    start_page, start_line, identifier, heading, confidence = 1, 1, "", "", 1.0
    end_page = 1
    for page in pages:
        for number, line in enumerate(page.text.splitlines(), 1):
            if not line.strip() or line.startswith("# "):
                continue
            match = HEADING.fullmatch(line)
            if match:
                if lines:
                    sections.append(Clause(attachment, start_page, end_page, start_line,
                                           identifier, heading, "\n".join(lines), confidence))
                start_page, start_line, identifier, heading = page.number, number, match[1].upper(), match[2]
                end_page, confidence, lines = page.number, page.confidence, []
            elif len(lines) < 200:
                if not lines and not identifier:
                    start_page, start_line = page.number, number
                lines.append(line)
                end_page = page.number
                confidence = min(confidence, page.confidence)
        if not identifier and lines:
            sections.append(Clause(attachment, start_page, end_page, start_line, "", "", "\n".join(lines), confidence))
            confidence, lines = 1.0, []
    if lines:
        sections.append(Clause(attachment, start_page, end_page, start_line,
                               identifier, heading, "\n".join(lines), confidence))
    return sections


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]{2,}", folded(text))


def clause_kind(clause: Clause) -> str:
    # Business rules recognize controlled, complete clause text. Other text stays a reference for review.
    normalized = " ".join(folded(clause.passage).replace("`", "").replace("’", "'").split())
    for kind, patterns in TEMPLATES.items():
        if normalized in patterns:
            return kind
        if kind == "evidence_requirement" and normalized == patterns[0] + " missing evidence does not prove fraud; it requires human review.":
            return kind
        if kind == "fraud_review" and normalized == patterns[0] + " a fraud signal is not, by itself, proof of fraud.":
            return kind
    return "reference"


def dense_scores(clauses: list[Clause], queries: dict[str, str], model_path: Path) -> tuple[str, dict]:
    from llama_index.core.schema import TextNode

    nodes = [TextNode(text=f"{clause.heading}\n{clause.passage}", metadata={
        "source_file": clause.attachment.name, "page": clause.page, "clause_id": clause.identifier,
    }) for clause in clauses]
    with DENSE_LOCK:
        encoder = load_encoder(str(model_path.resolve()))
        vectors = encoder.encode(
            [node.text for node in nodes] + list(queries.values()),
            normalize_embeddings=True,
        ).astype(np.float32)
    embeddings, query_vectors = vectors[:len(nodes)], vectors[len(nodes):]
    try:
        import faiss
        from llama_index.core.vector_stores.types import VectorStoreQuery
        from llama_index.vector_stores.faiss import FaissVectorStore
    except (ImportError, OSError) as exc:
        LOGGER.warning("rag_faiss_fallback error_type=%s", type(exc).__name__)
        return "bm25+cosine", {
            name: {index: max(0.0, float(score)) for index, score in enumerate(embeddings @ vector)}
            for name, vector in zip(queries, query_vectors, strict=True)
        }
    index = FaissVectorStore(faiss_index=faiss.IndexFlatIP(vectors.shape[1]))
    for node, vector in zip(nodes, embeddings, strict=True):
        node.embedding = vector.tolist()
    index.add(nodes)
    scores = {}
    for name, vector in zip(queries, query_vectors, strict=True):
        result = index.query(VectorStoreQuery(query_embedding=vector.tolist(), similarity_top_k=min(len(nodes), 20)))
        scores[name] = {int(key): max(0.0, float(score))
                        for key, score in zip(result.ids or [], result.similarities or [], strict=True)}
    return "bm25+faiss", scores


@lru_cache(maxsize=1)
def load_encoder(path: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(path, local_files_only=True, trust_remote_code=False, device="cpu")


def contract_agent(
    claim_id: str, sources: list[tuple[Attachment, list[Page]]], evidence: list[Evidence], settings: Settings
) -> list[Evidence]:
    sections = [clause for attachment, pages in sources for clause in split_contract(attachment, pages)]
    if not sections:
        return []
    types = {
        category for item in evidence if item.kind == "narrative" for category in item.value["types"]
    }
    intents = {"evidence_requirement", "fraud_review", "conditions"}
    if "collision" in types:
        intents.update({"collision", "deductible"})
    if "mechanical_failure" in types:
        intents.add("mechanical_exclusion")
    corpus = [tokenize(clause.heading + " " + clause.passage) for clause in sections]
    bm25 = BM25Okapi(corpus)
    # The semantic layer is optional. Stable tie breaks preserve source ordering.
    ranks_by_section: dict[int, dict[str, int]] = {}
    queries = {intent: QUERIES[intent] for intent in sorted(intents)}
    backend, dense = "bm25", {}
    if settings.rag_model and settings.rag_model.is_dir():
        try:
            backend, dense = dense_scores(sections, queries, settings.rag_model)
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            LOGGER.warning("rag_dense_unavailable error_type=%s", type(exc).__name__)
    for intent, query in queries.items():
        tokens = tokenize(query)
        bm = bm25.get_scores(tokens).tolist()
        rank_by_index = dense.get(intent, {})
        ranks = [len(set(tokens) & set(document)) + 0.2 * bm[i] + rank_by_index.get(i, 0)
                 for i, document in enumerate(corpus)]
        best = sorted(
            (i for i, rank in enumerate(ranks) if rank > 0), key=lambda i: (-ranks[i], i)
        )[:3]
        for rank, index in enumerate(best, 1):
            ranks_by_section.setdefault(index, {})[intent] = rank
    output = []
    for index, clause in enumerate(sections):
        kind = clause_kind(clause) if clause.identifier else "reference"
        # Parse every explicit controlled clause and keep other retrieved passages for inspection.
        if kind == "reference" and index not in ranks_by_section:
            continue
        location = f"page {clause.page}" if clause.page == clause.end_page else f"pages {clause.page}-{clause.end_page}"
        output.append(observed(
            claim_id, "contract", "clause", {
                "clause_id": clause.identifier, "kind": kind, "page": clause.page,
                "end_page": clause.end_page, "title": clause.heading, "passage": clause.passage,
            }, f"Passage contractuel {clause.identifier or 'sans numéro'}.",
            attachment=clause.attachment, location=f"{location}, ligne {clause.line}",
            confidence=clause.confidence, retrieval_ranks=ranks_by_section.get(index, {}), retrieval_backend=backend,
        ))
    # Any unrecognized numbered section can modify a mapped clause.
    for attachment, _ in sources:
        parsed = [section for section in sections if section.attachment == attachment]
        if any(
            clause_kind(section) == "reference" and (
                section.identifier or re.search(r"avenant|amendment|sauf|exclu|unless|except|franchise|plafond|delai", folded(section.passage))
                and not all(line.partition(":")[0] in {
                    "franchise", "plafond", "delai de declaration",
                } for line in folded(section.passage).splitlines())
            )
            for section in parsed
        ):
            output.append(observed(
                claim_id, "contract", "agent_issue", "ambiguous_contract",
                "Une clause ou un avenant nécessite une interprétation humaine.",
                attachment=attachment, critical=True,
            ))
    return output
