"""FastAPI entry point for the single-ticket and batch workflows."""

import json
import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import joblib
from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

from .api_models import (
    AnalysisResponse, BatchResponse, BatchRow, CategoriesResponse, CategoryOption,
    HealthResponse, MetricsResponse, ResolveRequest, ResolveResponse, TicketRequest,
)
from .knowledge import KnowledgeBase
from .llm import provider_from_env
from .resolution import analyze_and_route, resolve_ticket
from .routing import RoutingRules
from .triage import PriorityContext
from .uploads import MAX_UPLOAD_BYTES, UploadError, read_upload

logger = logging.getLogger("uvicorn.error.tickets")
_BODY_LIMITS = {
    "/analyze": 128 * 1024,
    "/resolve": 128 * 1024,
    "/batch-analyze": MAX_UPLOAD_BYTES + 64 * 1024,
}


class RequestSizeLimit:
    """Bound uploads before multipart parsing, including chunked requests."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        maximum = _BODY_LIMITS.get(scope.get("path", "").rstrip("/"))
        if scope["type"] != "http" or scope["method"] != "POST" or maximum is None:
            await self.app(scope, receive, send)
            return
        headers = dict(scope["headers"])
        try:
            length = int(headers.get(b"content-length", b"0"))
            if length < 0:
                raise ValueError
        except ValueError:
            await JSONResponse({"detail": "Invalid content length."}, 400)(scope, receive, send)
            return
        too_large = JSONResponse({"detail": "Request exceeds the upload size limit."}, 413)
        if length > maximum:
            await too_large(scope, receive, send)
            return
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > maximum:
                await too_large(scope, receive, send)
                return
            body.extend(chunk)
            if not message.get("more_body"):
                break

        sent = False

        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


@dataclass(frozen=True)
class ApiSettings:
    model_path: Path = Path("category.joblib")
    metrics_dir: Path = Path("docs/optimization")
    knowledge_path: Path | None = None
    routing_path: Path | None = None
    llm_enabled: bool = False
    allowed_hosts: tuple[str, ...] = ("127.0.0.1", "localhost")

    @classmethod
    def from_environment(cls):
        knowledge = os.environ.get("TICKET_KNOWLEDGE_PATH")
        routing = os.environ.get("TICKET_ROUTING_PATH")
        hosts = os.environ.get("TICKET_ALLOWED_HOSTS", "127.0.0.1,localhost")
        return cls(
            model_path=Path(os.environ.get("TICKET_MODEL_PATH", "category.joblib")),
            metrics_dir=Path(os.environ.get("TICKET_METRICS_DIR", "docs/optimization")),
            knowledge_path=Path(knowledge) if knowledge else None,
            routing_path=Path(routing) if routing else None,
            llm_enabled=os.environ.get("TICKET_ENABLE_LLM", "").strip().lower() == "true",
            allowed_hosts=tuple(host.strip() for host in hosts.split(",") if host.strip()),
        )


@dataclass(frozen=True)
class Runtime:
    model: object
    knowledge: KnowledgeBase
    routing: RoutingRules

    def analyze(self, ticket: TicketRequest) -> AnalysisResponse:
        analysis, routing, _ = analyze_and_route(
            self.model, ticket.text, self.knowledge, self.routing,
            context=PriorityContext(**ticket.context.model_dump()),
        )
        return AnalysisResponse(analysis=analysis, routing=routing)


def _read_metrics(directory: Path) -> MetricsResponse:
    comparison = json.loads((directory / "model-comparison.json").read_text(encoding="utf-8"))
    quality = json.loads((directory / "quality-audit.json").read_text(encoding="utf-8"))
    if comparison["source"]["sha256"] != quality["source"]["sha256"]:
        raise ValueError("The benchmark and quality report refer to different workbooks.")
    return MetricsResponse(
        protocol=comparison["protocol"],
        evaluated_templates=comparison["evaluated_templates"],
        evaluated_groups=comparison["evaluated_groups"],
        outer_fold_count=len(comparison["outer_folds"]),
        categories=comparison["categories"],
        selected_model=comparison["selected_model"],
        models=comparison["models"],
        independent_test=comparison["independent_test"],
        source_workbook=comparison["source"]["filename"],
        dataset_quality=quality,
    )


def _runtime(request: Request) -> Runtime:
    runtime = request.app.state.runtime
    if runtime is None:
        raise HTTPException(503, "The ticket model is unavailable. Check the backend startup configuration.")
    return runtime


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    config = settings or ApiSettings.from_environment()
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.llm_enabled = config.llm_enabled
        app.state.runtime = None
        app.state.metrics = None
        try:
            model = joblib.load(config.model_path)
            if not callable(getattr(model, "predict", None)) or len(getattr(model, "classes_", ())) == 0:
                raise ValueError("Expected a fitted ticket classifier.")
            app.state.runtime = Runtime(
                model, KnowledgeBase.load(config.knowledge_path), RoutingRules.load(config.routing_path)
            )
            logger.info("Ticket inference artifacts loaded.")
        except Exception as error:
            logger.error("Ticket inference unavailable (%s). Check trusted artifacts and settings.", type(error).__name__)
        try:
            app.state.metrics = _read_metrics(config.metrics_dir)
        except (OSError, KeyError, TypeError, ValueError) as error:
            logger.warning("Workbook benchmark unavailable (%s). Check the metrics directory.", type(error).__name__)
        yield

    app = FastAPI(
        title="Support Ticket Intelligence API",
        description="Classify, assess urgency and tone, recommend queues, and draft reviewable resolutions.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(RequestSizeLimit)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(config.allowed_hosts), www_redirect=False)

    @app.middleware("http")
    async def log_request(request: Request, call_next):
        response = await call_next(request)
        route = request.scope.get("route")
        logger.info("%s %s %d", request.method, getattr(route, "path", "<unmatched>"), response.status_code)
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, error: RequestValidationError):
        return JSONResponse(
            {"detail": [
                {"location": item["loc"], "message": item["msg"]}
                for item in error.errors()
            ]},
            status_code=422,
        )

    @app.exception_handler(Exception)
    async def unexpected_error(_request: Request, error: Exception):
        logger.error("Ticket request failed (%s).", type(error).__name__)
        return JSONResponse({"detail": "The service could not complete the request."}, status_code=500)

    @app.get("/health", summary="Check inference readiness", responses={503: {"model": HealthResponse}})
    def health(request: Request, response: Response) -> HealthResponse:
        available = request.app.state.runtime is not None
        if not available:
            response.status_code = 503
        return HealthResponse(
            status="ready" if available else "unavailable",
            model_loaded=available,
            metrics_available=request.app.state.metrics is not None,
            llm_enabled=request.app.state.llm_enabled,
        )

    @app.post("/analyze", summary="Analyze and route a ticket")
    def analyze(ticket: TicketRequest, request: Request) -> AnalysisResponse:
        return _runtime(request).analyze(ticket)

    @app.post("/resolve", summary="Draft a grounded resolution")
    def resolve(ticket: ResolveRequest, request: Request) -> ResolveResponse:
        runtime = _runtime(request)
        if ticket.use_llm and not request.app.state.llm_enabled:
            raise HTTPException(403, "Live LLM calls are disabled on this backend. Request an offline draft.")
        result = resolve_ticket(
            runtime.model, ticket.text, runtime.knowledge, runtime.routing,
            context=PriorityContext(**ticket.context.model_dump()),
            provider_factory=provider_from_env if ticket.use_llm else None,
        )
        return ResolveResponse.model_validate(result)

    @app.post("/batch-analyze", summary="Analyze up to 500 CSV or XLSX tickets")
    def batch_analyze(request: Request, file: UploadFile = File(...)) -> BatchResponse:
        runtime = _runtime(request)
        try:
            tickets = read_upload(file.filename or "", file.file.read(MAX_UPLOAD_BYTES + 1))
        except UploadError as error:
            raise HTTPException(error.status, str(error)) from error
        rows = []
        for uploaded in tickets:
            result = None
            error = uploaded.error
            if error is None:
                try:
                    ticket = TicketRequest(text=uploaded.text)
                except ValidationError:
                    error = "Ticket text must contain words and be no longer than 8,000 characters."
                else:
                    result = runtime.analyze(ticket)
            rows.append(BatchRow(
                row_number=uploaded.row_number, ticket_id=uploaded.ticket_id,
                result=result, error=error,
            ))
        succeeded = sum(row.result is not None for row in rows)
        return BatchResponse(total=len(rows), succeeded=succeeded, failed=len(rows) - succeeded, rows=rows)

    @app.get("/model-metrics", summary="Read the recorded workbook benchmark")
    def model_metrics(request: Request) -> MetricsResponse:
        metrics = request.app.state.metrics
        if metrics is None:
            raise HTTPException(503, "The workbook benchmark is unavailable.")
        return metrics

    @app.get("/categories", summary="List categories supported by the loaded model")
    def categories(request: Request) -> CategoriesResponse:
        runtime = _runtime(request)
        return CategoriesResponse(categories=[
            CategoryOption(label=str(label), department=runtime.routing.departments.get(str(label)))
            for label in runtime.model.classes_
        ])

    return app


app = create_app()
