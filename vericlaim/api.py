import json
import logging
import secrets
from contextlib import asynccontextmanager
from functools import partial
from threading import BoundedSemaphore
from typing import Annotated
from uuid import UUID

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from .fixtures import fixture_claim, fixture_ids
from .fraud import RuleSet
from .ingest import InvalidUpload, prepare
from .pdf import claim_report
from .pipeline import analyze
from .schemas import ClaimForm, Review, Role
from .settings import Settings
from .storage import Database, StoreError

LOGGER = logging.getLogger(__name__)
MAX_IN_FLIGHT = BoundedSemaphore(2)


class BodyLimit(Exception):
    pass


class RequestBoundary:
    def __init__(self, app, settings: Settings):
        self.app, self.settings = app, settings

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        path = scope["path"]
        token = self.settings.api_token.get_secret_value()
        if path != "/health" and token and not secrets.compare_digest(
            headers.get(b"authorization", b""), f"Bearer {token}".encode(),
        ):
            return await JSONResponse({"detail": "authentication_required"}, 401)(scope, receive, send)
        limit = self.settings.max_file_bytes + 64 * 1024
        size = 0

        async def bounded_receive():
            nonlocal size
            message = await receive()
            size += len(message.get("body", b""))
            if size > limit:
                raise BodyLimit
            return message

        length = headers.get(b"content-length", b"")
        if length.isdigit() and int(length) > limit:
            return await JSONResponse({"detail": "invalid_size"}, 413)(scope, receive, send)
        await self.app(scope, bounded_receive, send)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        RuleSet.load(settings.rules_path)
        database = Database(settings.database)
        database.recover()
        application.state.database = database
        yield

    application = FastAPI(title="VeriClaim AI", version="1.0.0", lifespan=lifespan)
    application.add_middleware(RequestBoundary, settings=settings)

    @application.exception_handler(StoreError)
    async def store_error(_request: Request, error: StoreError):
        return JSONResponse({"detail": error.code}, status_code=error.status)

    @application.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, error: RequestValidationError):
        return JSONResponse({"detail": "invalid_input", "fields": [list(e["loc"]) for e in error.errors()]}, 422)

    @application.exception_handler(BodyLimit)
    async def body_error(_request: Request, _error: BodyLimit):
        return JSONResponse({"detail": "invalid_size"}, 413)

    def execute(database: Database, claim_id: str) -> None:
        try:
            claim, attachments, fixture, rejected = database.materials(claim_id)
            history = database.history(claim_id, fixture, {doc.sha256 for doc in attachments if doc.role == Role.PHOTO})
            result = analyze(claim_id, claim, attachments, settings, fixture=bool(fixture), fixture_key=fixture, history=history,
                             rejected=rejected, progress=partial(database.progress, claim_id))
            database.finish(claim_id, result)
        except Exception as exc:
            LOGGER.error("analysis_failed claim_id=%s type=%s", claim_id, type(exc).__name__)
            database.fail(claim_id)
        finally:
            MAX_IN_FLIGHT.release()

    @application.get("/health")
    def health():
        return {"status": "ok", "vision_weights_present": bool(settings.vision_weights and settings.vision_weights.is_file()),
                "ocr_enabled": settings.ocr_enabled, "dense_rag_configured": bool(settings.rag_model and settings.rag_model.is_dir())}

    @application.get("/metrics")
    def metrics(request: Request):
        try:
            benchmark = json.loads(settings.evaluation.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            benchmark = None
        return {"operations": request.app.state.database.overview(), "benchmark": benchmark}

    @application.get("/claims")
    def claims(request: Request, limit: int = Query(50, ge=1, le=250), offset: int = Query(0, ge=0)):
        return request.app.state.database.list_claims(limit, offset)

    @application.post("/claims", status_code=201)
    def create_claim(form: ClaimForm, request: Request):
        return {"id": request.app.state.database.create(form), "status": "draft"}

    @application.get("/demo")
    def demo():
        return {"cases": fixture_ids() if settings.demo_enabled else []}

    @application.post("/demo/{fixture_id}", status_code=201)
    def create_demo(fixture_id: str, request: Request):
        if not settings.demo_enabled:
            raise HTTPException(404, "demo_disabled")
        try:
            form, docs = fixture_claim(fixture_id, settings)
        except KeyError as exc:
            raise HTTPException(404, "fixture_not_found") from exc
        return {"id": request.app.state.database.create(form, docs, fixture_id), "status": "draft"}

    @application.post("/claims/{claim_id}/documents", status_code=201)
    async def upload(claim_id: UUID, request: Request, file: Annotated[UploadFile, File()],
                     role: Annotated[Role, Form()]):
        database = request.app.state.database
        claim_key = str(claim_id)
        try:
            buffer = await file.read(settings.max_file_bytes + 1)
            document = await run_in_threadpool(prepare, file.filename or "", role, buffer, settings.max_file_bytes)
        except InvalidUpload as exc:
            await run_in_threadpool(database.reject, claim_key, role, exc.code)
            raise HTTPException(413 if exc.code == "invalid_size" else 422, exc.code) from exc
        finally:
            await file.close()
        await run_in_threadpool(database.add_document, claim_key, document, settings.max_documents)
        return {"id": document.document_id, "sha256": document.sha256, "filename": document.name, "role": role}

    @application.post("/claims/{claim_id}/analyze", status_code=202)
    def start(claim_id: UUID, request: Request, background: BackgroundTasks):
        database = request.app.state.database
        key = str(claim_id)
        current = database.details(key)["status"]
        if current in {"running", "complete"}:
            return {"id": key, "status": current}
        if not MAX_IN_FLIGHT.acquire(blocking=False):
            raise HTTPException(503, "analysis_capacity", headers={"Retry-After": "3"})
        try:
            started = database.start(key)
        except Exception:
            MAX_IN_FLIGHT.release()
            raise
        if not started:
            MAX_IN_FLIGHT.release()
            return {"id": key, "status": database.details(key)["status"]}
        background.add_task(execute, database, key)
        return {"id": key, "status": "running"}

    @application.get("/claims/{claim_id}")
    def claim(claim_id: UUID, request: Request):
        return request.app.state.database.details(str(claim_id))

    def analyzed(claim_id: UUID, request: Request) -> dict:
        details = claim(claim_id, request)
        if not details["result"]:
            raise HTTPException(409, "analysis_pending")
        return details

    @application.get("/claims/{claim_id}/evidence")
    def evidence(claim_id: UUID, request: Request):
        return analyzed(claim_id, request)["result"]["evidence_store"]

    @application.get("/claims/{claim_id}/fraud")
    def fraud(claim_id: UUID, request: Request):
        return evidence(claim_id, request)["fraud"]

    @application.get("/claims/{claim_id}/decision")
    def decision(claim_id: UUID, request: Request):
        return analyzed(claim_id, request)["result"]["decision"]

    @application.get("/claims/{claim_id}/report")
    def report(claim_id: UUID, request: Request):
        return Response(claim_report(analyzed(claim_id, request)), media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="vericlaim-{claim_id}.pdf"',
                                 "Cache-Control": "no-store"})

    @application.post("/claims/{claim_id}/review", status_code=201)
    def review(claim_id: UUID, review: Review, request: Request):
        return {"id": request.app.state.database.review(str(claim_id), review)}

    @application.get("/claims/{claim_id}/documents/{document_id}/annotation")
    def annotation(claim_id: UUID, document_id: str, request: Request):
        return Response(request.app.state.database.annotation(str(claim_id), document_id), media_type="image/jpeg",
                        headers={"Cache-Control": "no-store"})

    @application.delete("/claims/{claim_id}/documents/{document_id}", status_code=204)
    def delete_document(claim_id: UUID, document_id: str, request: Request):
        request.app.state.database.delete(str(claim_id), document_id)

    @application.delete("/claims/{claim_id}", status_code=204)
    def delete_claim(claim_id: UUID, request: Request):
        request.app.state.database.delete(str(claim_id))

    return application


app = create_app()
