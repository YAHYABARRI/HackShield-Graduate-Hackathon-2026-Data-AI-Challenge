import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .ingest import Attachment
from .pipeline import Analysis
from .schemas import ClaimForm, Evidence, Review, Role


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


class StoreError(ValueError):
    def __init__(self, code: str, status: int):
        super().__init__(code)
        self.status, self.code = status, code


class Database:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS claims (
                    id TEXT PRIMARY KEY, form TEXT NOT NULL, fixture_key TEXT, status TEXT NOT NULL,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, result TEXT,
                    error TEXT
                );
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY, claim_id TEXT NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
                    filename TEXT NOT NULL, role TEXT NOT NULL, sha256 TEXT NOT NULL,
                    size INTEGER NOT NULL, content BLOB, annotated BLOB
                );
                CREATE TABLE IF NOT EXISTS progress (
                    id INTEGER PRIMARY KEY, claim_id TEXT NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
                    event TEXT NOT NULL, recorded_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS reviews (
                    id TEXT PRIMARY KEY, claim_id TEXT NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
                    review TEXT NOT NULL, recorded_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS rejections (
                    claim_id TEXT NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
                    role TEXT NOT NULL, code TEXT NOT NULL, UNIQUE(claim_id, role, code)
                );
                CREATE TABLE IF NOT EXISTS photo_index (
                    claim_id TEXT NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
                    evidence_id TEXT PRIMARY KEY, sha256 TEXT NOT NULL, dhash TEXT, evidence TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS photo_index_sha256 ON photo_index(sha256);
                CREATE INDEX IF NOT EXISTS document_claim ON documents(claim_id);
            """)

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA secure_delete=ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    @staticmethod
    def require(connection, claim_id: str):
        row = connection.execute("SELECT * FROM claims WHERE id=?", (claim_id,)).fetchone()
        if row is None:
            raise StoreError("claim_not_found", 404)
        return row

    @staticmethod
    def insert_doc(connection, claim_id: str, doc: Attachment) -> None:
        connection.execute(
            "INSERT INTO documents(id,claim_id,filename,role,sha256,size,content) VALUES(?,?,?,?,?,?,?)",
            (doc.document_id, claim_id, doc.name, doc.role.value, doc.sha256, len(doc.content), doc.content),
        )

    def create(self, form: ClaimForm, docs: list[Attachment] | None = None, fixture_key: str | None = None) -> str:
        claim_id = str(uuid4())
        created = stamp()
        with self.connect() as connection:
            connection.execute("INSERT INTO claims VALUES(?,?,?,?,?,?,NULL,NULL)",
                               (claim_id, form.model_dump_json(), fixture_key, "draft", created, created))
            for doc in docs or []:
                self.insert_doc(connection, claim_id, doc)
        return claim_id

    def add_document(self, claim_id: str, doc: Attachment, max_documents: int) -> None:
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = self.require(connection, claim_id)
            if row["status"] != "draft" or row["fixture_key"]:
                raise StoreError("claim_locked", 409)
            count, total = connection.execute(
                "SELECT count(*),coalesce(sum(size),0) FROM documents WHERE claim_id=?", (claim_id,)
            ).fetchone()
            if count >= max_documents:
                raise StoreError("document_limit", 413)
            if total + len(doc.content) > 48 * 1024 * 1024:
                raise StoreError("claim_size_limit", 413)
            self.insert_doc(connection, claim_id, doc)
            connection.execute("UPDATE claims SET updated_at=? WHERE id=?", (stamp(), claim_id))

    def reject(self, claim_id: str, role: Role, code: str) -> None:
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = self.require(connection, claim_id)
            if row["status"] != "draft" or row["fixture_key"]:
                raise StoreError("claim_locked", 409)
            connection.execute("INSERT OR IGNORE INTO rejections VALUES (?,?,?)", (claim_id, role.value, code))

    def start(self, claim_id: str) -> bool:
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = self.require(connection, claim_id)
            if row["status"] not in {"draft", "failed"}:
                return False
            connection.execute("DELETE FROM progress WHERE claim_id=?", (claim_id,))
            connection.execute("UPDATE claims SET status='running',error=NULL,updated_at=? WHERE id=?", (stamp(), claim_id))
            return True

    def recover(self) -> None:
        # The supported API deployment runs one worker. Resume after a process restart on demand.
        with self.connect() as connection:
            connection.execute("UPDATE claims SET status='failed',error='interrupted',updated_at=? WHERE status='running'",
                               (stamp(),))

    def materials(self, claim_id: str) -> tuple[ClaimForm, list[Attachment], str | None, list[dict]]:
        with self.connect() as connection:
            row = self.require(connection, claim_id)
            fixture = row["fixture_key"]
            documents = connection.execute("SELECT * FROM documents WHERE claim_id=? ORDER BY rowid", (claim_id,)).fetchall()
            rejected = connection.execute("SELECT role,code FROM rejections WHERE claim_id=?", (claim_id,)).fetchall()
        return (
            ClaimForm.model_validate_json(row["form"]),
            [Attachment(doc["filename"], Role(doc["role"]), doc["content"], doc["sha256"], doc["id"], bool(fixture))
             for doc in documents if doc["content"] is not None],
            fixture,
            [dict(item) for item in rejected],
        )

    def history(self, claim_id: str, fixture: str | None, sha256: set[str]) -> list[Evidence]:
        common = """
            SELECT p.evidence FROM photo_index p JOIN claims c ON p.claim_id=c.id
            WHERE c.id!=? AND c.status='complete' AND
            ((? IS NULL AND c.fixture_key IS NULL) OR (? IS NOT NULL AND c.fixture_key!=?))
        """
        parameters = (claim_id, fixture, fixture, fixture)
        with self.connect() as connection:
            rows = connection.execute(common + " ORDER BY c.updated_at DESC LIMIT 1500", parameters).fetchall()
            exact = []
            for digest in sorted(sha256):
                exact.extend(connection.execute(
                    common + " AND p.sha256=? ORDER BY c.updated_at DESC LIMIT 1", (*parameters, digest)
                ).fetchall())
        return [Evidence.model_validate_json(row) for row in dict.fromkeys(item[0] for item in [*exact, *rows])]

    def progress(self, claim_id: str, event: dict) -> None:
        with self.connect() as connection:
            connection.execute("INSERT INTO progress(claim_id,event,recorded_at) VALUES(?,?,?)",
                               (claim_id, json.dumps(event), stamp()))

    def finish(self, claim_id: str, analysis: Analysis) -> None:
        result = {
            "evidence_store": analysis.store.model_dump(mode="json"),
            "decision": analysis.decision.model_dump(mode="json"),
            "duration_ms": analysis.duration_ms,
            "completeness": analysis.completeness,
            "llm": analysis.llm,
        }
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self.require(connection, claim_id)
            for evidence in analysis.store.find("photo_fingerprint"):
                connection.execute("INSERT INTO photo_index VALUES(?,?,?,?,?)", (
                    claim_id, evidence.evidence_id, evidence.value["sha256"], evidence.value["dhash"], evidence.model_dump_json(),
                ))
            for doc_id, image in analysis.annotations.items():
                connection.execute("UPDATE documents SET annotated=? WHERE id=? AND claim_id=?", (image, doc_id, claim_id))
            connection.execute("UPDATE documents SET content=NULL WHERE claim_id=?", (claim_id,))
            connection.execute("UPDATE claims SET status='complete',updated_at=?,result=? WHERE id=?",
                               (stamp(), json.dumps(result, allow_nan=False), claim_id))

    def fail(self, claim_id: str) -> None:
        with self.connect() as connection:
            connection.execute("UPDATE claims SET status='failed',updated_at=?,error='analysis_failed' WHERE id=? AND status='running'",
                               (stamp(), claim_id))

    def details(self, claim_id: str) -> dict:
        with self.connect() as connection:
            claim = self.require(connection, claim_id)
            progress = connection.execute("SELECT event,recorded_at FROM progress WHERE claim_id=? ORDER BY id", (claim_id,)).fetchall()
            docs = connection.execute("""
                SELECT id,filename,role,sha256,size, annotated IS NOT NULL AS has_annotation
                FROM documents WHERE claim_id=? ORDER BY rowid
            """, (claim_id,)).fetchall()
            reviews = connection.execute("SELECT * FROM reviews WHERE claim_id=? ORDER BY rowid", (claim_id,)).fetchall()
        return {
            "id": claim["id"], "status": claim["status"], "fixture_key": claim["fixture_key"],
            "created_at": claim["created_at"], "updated_at": claim["updated_at"], "error": claim["error"],
            "documents": [dict(doc) for doc in docs],
            "progress": [{**json.loads(item["event"]), "recorded_at": item["recorded_at"]} for item in progress],
            "result": json.loads(claim["result"]) if claim["result"] else None,
            "reviews": [{**json.loads(item["review"]), "id": item["id"], "recorded_at": item["recorded_at"]}
                        for item in reviews],
        }

    def review(self, claim_id: str, review: Review) -> str:
        from .schemas import EvidenceStore

        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            claim = self.require(connection, claim_id)
            if not claim["result"]:
                raise StoreError("analysis_pending", 409)
            store = EvidenceStore.model_validate(json.loads(claim["result"])["evidence_store"])
            try:
                store.validate_refs(review.evidence_ids)
            except ValueError as exc:
                raise StoreError("citation_invalid", 422) from exc
            review_id = uuid4().hex
            connection.execute("INSERT INTO reviews VALUES(?,?,?,?)", (review_id, claim_id, review.model_dump_json(), stamp()))
            connection.execute("UPDATE claims SET updated_at=? WHERE id=?", (stamp(), claim_id))
            return review_id

    def annotation(self, claim_id: str, doc_id: str) -> bytes:
        with self.connect() as connection:
            row = connection.execute("SELECT annotated FROM documents WHERE id=? AND claim_id=?", (doc_id, claim_id)).fetchone()
        if row is None or row["annotated"] is None:
            raise StoreError("annotation_not_found", 404)
        return row["annotated"]

    def delete(self, claim_id: str, document_id: str | None = None) -> None:
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            claim = self.require(connection, claim_id)
            if claim["status"] == "running":
                raise StoreError("claim_locked", 409)
            if document_id is None:
                connection.execute("DELETE FROM claims WHERE id=?", (claim_id,))
            elif claim["status"] in {"draft", "failed"}:
                removed = connection.execute("DELETE FROM documents WHERE id=? AND claim_id=?", (document_id, claim_id))
                if not removed.rowcount:
                    raise StoreError("document_not_found", 404)
            else:
                removed = connection.execute("UPDATE documents SET annotated=NULL WHERE id=? AND claim_id=?", (document_id, claim_id))
                if not removed.rowcount:
                    raise StoreError("document_not_found", 404)

    def list_claims(self, limit: int, offset: int = 0) -> list[dict]:
        with self.connect() as connection:
            rows = connection.execute("""
                SELECT c.id,c.status,c.fixture_key,c.created_at,c.updated_at,
                       json_extract(c.result,'$.decision.decision') AS decision,
                       json_extract(c.result,'$.decision.route') AS route,
                       json_extract(c.result,'$.evidence_store.fraud.score_100') AS score,
                       json_extract(c.result,'$.duration_ms') AS duration_ms,
                       (SELECT json_extract(review,'$.decision') FROM reviews r
                        WHERE r.claim_id=c.id ORDER BY r.rowid DESC LIMIT 1) AS reviewed_decision
                FROM claims c ORDER BY c.created_at DESC LIMIT ? OFFSET ?
            """, (limit, offset)).fetchall()
        return [dict(row) for row in rows]

    def overview(self) -> dict:
        with self.connect() as connection:
            rows = connection.execute("""
                SELECT status, count(*) AS total,
                       sum(CASE WHEN json_extract(result,'$.decision.decision')='covered' THEN 1 ELSE 0 END) AS covered,
                       sum(CASE WHEN json_extract(result,'$.decision.decision')='not_covered' THEN 1 ELSE 0 END) AS not_covered,
                       sum(CASE WHEN json_extract(result,'$.decision.decision')='human_review' THEN 1 ELSE 0 END) AS human_review,
                       avg(json_extract(result,'$.duration_ms')) AS mean_ms
                FROM claims GROUP BY status
            """).fetchall()
            histogram = connection.execute("""
                SELECT json_extract(result,'$.evidence_store.fraud.risk') AS risk,count(*) AS count
                FROM claims WHERE status='complete' GROUP BY risk ORDER BY risk
            """).fetchall()
        complete = next((dict(row) for row in rows if row["status"] == "complete"), {})
        return {
            "total": sum(row["total"] for row in rows),
            "counts": {key: complete.get(key, 0) for key in ("covered", "not_covered", "human_review")},
            "mean_ms": complete.get("mean_ms"),
            "risk_distribution": {row["risk"]: row["count"] for row in histogram},
        }
