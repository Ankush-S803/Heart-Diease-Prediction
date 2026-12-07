"""
Heart Risk Check: API and web frontend in one FastAPI service.

    uvicorn app.main:app --reload            # development
    gunicorn app.main:app -c gunicorn.conf.py   # production (see Dockerfile)

Configuration (environment variables, all optional):
    ALLOWED_ORIGINS     comma-separated origins allowed to call the API from
                        another site. Empty (default) = same origin only.
    RATE_LIMIT          requests per minute per client IP on /predict (default 30)
    TRUST_PROXY         "1" to read the client IP from X-Forwarded-For (set on
                        Render / HF Spaces, which sit behind a proxy). Default 0.
    LOG_LEVEL           default INFO
"""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.predictor import get_predictor
from app.schemas import Health, PatientInput, PredictionResponse

__version__ = "2.0.0"

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "static"
REPORTS = ROOT / "reports"

ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]
RATE_LIMIT = int(os.getenv("RATE_LIMIT", "30"))
TRUST_PROXY = os.getenv("TRUST_PROXY", "0") == "1"

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("heart_risk")


# ── Rate limiting ─────────────────────────────────────────────────────────
class RateLimiter:
    """Sliding one-minute window per client. In-memory, so the limit applies
    per worker process; fine for a single small instance, use Redis beyond that."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.hits: dict[str, deque[float]] = defaultdict(deque)
        self.lock = Lock()

    def check(self, key: str) -> tuple[bool, int]:
        now = time.monotonic()
        with self.lock:
            q = self.hits[key]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return False, int(60 - (now - q[0])) + 1
            q.append(now)
            if len(self.hits) > 10_000:  # keep memory bounded
                for k in [k for k, v in self.hits.items() if not v or now - v[-1] > 60]:
                    del self.hits[k]
            return True, 0


limiter = RateLimiter(RATE_LIMIT)


def client_ip(request: Request) -> str:
    if TRUST_PROXY:
        fwd = request.headers.get("x-forwarded-for")
        if fwd:
            return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


# ── App ───────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(_app: FastAPI):
    predictor = get_predictor()  # load once at startup; fail fast if the model is broken
    log.info("startup model=%s trained_at=%s rate_limit=%s/min cors=%s",
             predictor.meta["model_name"], predictor.meta["trained_at"], RATE_LIMIT, ALLOWED_ORIGINS or "same-origin")
    yield


app = FastAPI(
    title="Heart Risk Check",
    version=__version__,
    description="Calibrated heart-disease risk estimate. Not a medical device; see /metrics-summary "
                "for how (un)reliable the model is.",
    lifespan=lifespan,
)

if ALLOWED_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        max_age=600,
    )

CSP = ("default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
       "font-src 'self'; connect-src 'self'; frame-ancestors 'self' https://huggingface.co; "
       "base-uri 'none'; form-action 'self'")


@app.middleware("http")
async def access_log_and_headers(request: Request, call_next):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    start = time.perf_counter()

    if request.url.path == "/predict" and request.method == "POST":
        ok, retry = limiter.check(client_ip(request))
        if not ok:
            log.warning("rate_limited rid=%s", rid)
            return JSONResponse(
                {"detail": f"Too many requests. Try again in {retry} seconds."},
                status_code=429, headers={"Retry-After": str(retry), "X-Request-ID": rid},
            )

    try:
        response = await call_next(request)
    except Exception:
        log.exception("unhandled rid=%s path=%s", rid, request.url.path)
        response = JSONResponse({"detail": "Internal error. Please try again."}, status_code=500)

    ms = (time.perf_counter() - start) * 1000
    if request.url.path != "/health":
        # Never log request bodies: they are health data.
        log.info("request rid=%s method=%s path=%s status=%s ms=%.1f",
                 rid, request.method, request.url.path, response.status_code, ms)
    response.headers["X-Request-ID"] = rid
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "same-origin"
    if not request.url.path.startswith(("/docs", "/redoc")):  # Swagger UI loads from a CDN
        response.headers["Content-Security-Policy"] = CSP
    return response


@app.exception_handler(RequestValidationError)
async def validation_error(_request: Request, exc: RequestValidationError):
    """Same shape as FastAPI's default (detail = list with loc/msg) plus a
    one-line summary. Input values are not echoed back."""
    errors = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
    fields = sorted({str(e["loc"][-1]) for e in errors if e["loc"]})
    return JSONResponse(
        {"message": f"Invalid input for: {', '.join(fields)}" if fields else "Invalid request body",
         "detail": errors},
        status_code=422,
    )


# ── API ───────────────────────────────────────────────────────────────────
@app.post("/predict", response_model=PredictionResponse, tags=["api"])
def predict(data: PatientInput) -> dict:
    return get_predictor().predict(data.model_dump())


@app.get("/health", response_model=Health, tags=["api"])
def health() -> dict:
    meta = get_predictor().meta
    return {"status": "ok", "model": meta["model_name"], "model_trained_at": meta["trained_at"],
            "version": __version__}


@lru_cache(maxsize=1)
def _metrics_summary() -> dict:
    m = json.loads((REPORTS / "metrics.json").read_text())
    meta = get_predictor().meta
    return {
        "generated_at": m["generated_at"],
        "chosen_model": m["selection"]["chosen"],
        "selection": m["selection"],
        "dataset": m["dataset"],
        "base_rate": meta["bands"]["base_rate"],
        "decision_rule_supported": meta.get("decision_rule_supported", False),
        "test": m["test"],
        "cv_results": {k: {kk: v[kk] for kk in ("cv_roc_auc_mean", "cv_roc_auc_std", "cv_pr_auc_mean")}
                       for k, v in m["cv_results"].items()},
        "test_scores_all_models": m["test_scores_all_models"],
        "training_ranges": meta.get("training_ranges", {}),
        "plots": sorted(p.name for p in REPORTS.glob("*.svg")),
    }


@app.get("/metrics-summary", tags=["api"])
def metrics_summary() -> dict:
    return _metrics_summary()


# ── Frontend ──────────────────────────────────────────────────────────────
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/performance", include_in_schema=False)
def performance():
    return FileResponse(STATIC / "performance.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.mount("/reports", StaticFiles(directory=REPORTS), name="reports")
