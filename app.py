"""Flask web app for the Nile Byte policy assistant.

Endpoints
---------
GET  /                 chat interface
POST /chat             {"question": "..."} -> answer + citations + snippets (JSON)
GET  /health           service status (JSON)
GET  /docs/<doc_id>    rendered source policy (citation links point here)
GET  /docs/<doc_id>/raw  original file (md / html / pdf)

Importing this module is cheap: models and the index load lazily on the first
/chat request, so `python -c "import app"` works in CI without an API key.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from threading import Lock

import markdown as md
from flask import Flask, abort, jsonify, render_template, request, send_file
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from werkzeug.middleware.proxy_fix import ProxyFix

from rag.config import get_settings
from rag.guardrails import InvalidQuestion
from rag.ingest import load_documents_cached
from rag.pipeline import IndexNotReady, LLMNotConfigured, PolicyRAG, index_size

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("policy_rag")
APP_VERSION = "1.0.0"


def llm_error(exc: Exception, settings) -> tuple[int, str]:
    """Map LLM/API exceptions to an HTTP status and a message the user can act on."""
    name = type(exc).__name__
    code = getattr(exc, "status_code", None)
    if code == 429 or "RateLimit" in name:
        return 429, "The AI service's free rate limit was reached. Please wait about a minute and try again."
    if code == 404 or "NotFound" in name:
        return 502, (f"The language model '{settings.llm_model}' is not available on the provider. "
                     "Set LLM_MODEL to a current model.")
    if code in (401, 403) or "Authentication" in name or "PermissionDenied" in name:
        return 502, "The AI service rejected the API key. Check GROQ_API_KEY."
    if "Timeout" in name:
        return 504, "The AI service took too long to respond. Please try again."
    return 502, "The language model request failed. Please try again shortly."


def create_app(pipeline: PolicyRAG | None = None, settings=None) -> Flask:
    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False
    settings = settings or (pipeline.settings if pipeline else get_settings())
    # Render puts a proxy in front of the app, so every request seems to come
    # from 127.0.0.1. ProxyFix trusts one X-Forwarded-For hop, so that
    # request.remote_addr is the visitor's real IP address. The rate limiter
    # needs that; otherwise all visitors would share a single limit.
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1)
    limiter = Limiter(
        get_remote_address,          # one counter per visitor IP address
        app=app,
        storage_uri="memory://",     # fine for a single Gunicorn worker
        headers_enabled=True,        # adds X-RateLimit-* and Retry-After headers
        enabled=settings.rate_limit_enabled,
    )
    # Keep a strong reference. Flask-Limiter's route decorator only holds a weak
    # one, so with RATE_LIMIT_ENABLED=false the limiter was garbage-collected
    # and every /chat request failed with HTTP 500.
    app.extensions["policy_rag_limiter"] = limiter
    # Per-process state. Gunicorn may import this module in its master process
    # and then fork the worker, so nothing heavy (threads, locks held, models)
    # may be created at import time. Everything below is (re)initialised lazily
    # in whichever process actually serves requests, keyed by its PID.
    state = {"pid": None, "pipeline": pipeline, "warmup": "n/a" if pipeline else "not started",
             "lock": None, "warm_started": False}
    warmup_enabled = pipeline is None and os.getenv("WARMUP_ON_START", "false").lower() == "true"

    def _ensure_process_state() -> None:
        pid = os.getpid()
        if state["pid"] != pid:  # first use in this process (or after a fork)
            state["pid"] = pid
            state["lock"] = Lock()
            state["warm_started"] = False
            if pipeline is None:
                state["pipeline"] = None
                state["warmup"] = "not started"

    def get_pipeline() -> PolicyRAG:
        _ensure_process_state()
        if state["pipeline"] is None:
            with state["lock"]:
                if state["pipeline"] is None:
                    state["pipeline"] = PolicyRAG.from_settings(settings)
        return state["pipeline"]

    def warm_up() -> None:
        """Load the index and model in the background so the first user
        question is fast (useful on Render after a cold start)."""
        state["warmup"] = "loading"
        log.info("Warm-up (pid %s): loading index and models", os.getpid())
        try:
            p = get_pipeline()
            p.retrieve("annual leave carryover")
            state["warmup"] = "done"
            log.info("Warm-up complete (pid %s)", os.getpid())
        except Exception as exc:  # pragma: no cover
            state["warmup"] = f"failed: {exc}"
            log.exception("Warm-up failed")

    @app.before_request
    def start_warm_up_in_this_process():
        # Runs inside the worker on its first request (Render's health check
        # arrives within seconds of boot), never in the gunicorn master.
        _ensure_process_state()
        if warmup_enabled and not state["warm_started"]:
            state["warm_started"] = True
            threading.Thread(target=warm_up, daemon=True).start()

    @app.get("/")
    def index():
        return render_template("index.html", company="Nile Byte Technologies")

    @app.errorhandler(429)
    def too_many_requests(exc):
        # Raised by Flask-Limiter when a visitor exceeds RATE_LIMIT.
        return jsonify(error=f"Too many questions from your address (limit: {exc.description}). "
                             "Please wait a moment and try again."), 429

    @app.post("/chat")
    @limiter.limit(lambda: settings.rate_limit)
    def chat():
        t0 = time.perf_counter()
        payload = request.get_json(silent=True) or {}
        question = payload.get("question")
        use_cache = not bool(payload.get("no_cache", False))
        log.info("/chat received (%d chars)", len(question) if isinstance(question, str) else 0)
        try:
            result = get_pipeline().answer(question, use_cache=use_cache)
        except InvalidQuestion as exc:
            return jsonify(error=str(exc)), 400
        except (IndexNotReady, LLMNotConfigured) as exc:
            log.error("chat unavailable: %s", exc)
            return jsonify(error=str(exc)), 503
        except Exception as exc:  # LLM/API problems, surfaced with a useful message
            status, message = llm_error(exc, settings)
            log.exception("chat failed (%s)", status)
            return jsonify(error=message), status
        result.pop("context", None)
        result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return jsonify(result)

    @app.get("/health")
    def health():
        p = state["pipeline"]
        chunks = p.vectorstore._collection.count() if p is not None else index_size(settings)
        pid = os.getpid()
        ok = bool(chunks) and settings.llm_configured
        return jsonify(
            status="ok" if ok else "degraded",
            version=APP_VERSION,
            pipeline_loaded=p is not None,
            warmup=state["warmup"],
            pid=pid,
            index_chunks=chunks,
            llm_configured=settings.llm_configured,
            model=settings.llm_model,
            embedding_model=settings.embed_model,
            reranker=settings.rerank_model if settings.use_reranker else None,
            top_k=settings.top_k,
        ), 200

    @app.get("/docs/<doc_id>")
    def show_doc(doc_id: str):
        doc = load_documents_cached(str(settings.data_dir)).get(doc_id)
        if doc is None:
            abort(404)
        html = md.markdown(doc.markdown, extensions=["tables", "toc"])
        return render_template("doc.html", doc=doc, body=html)

    @app.get("/docs/<doc_id>/raw")
    def raw_doc(doc_id: str):
        doc = load_documents_cached(str(settings.data_dir)).get(doc_id)
        if doc is None:
            abort(404)
        return send_file(doc.path)

    @app.get("/api/docs")
    def list_docs():
        docs = load_documents_cached(str(settings.data_dir)).values()
        return jsonify([{"doc_id": d.doc_id, "title": d.title, "format": d.kind,
                         "url": f"/docs/{d.doc_id}"} for d in docs])

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
