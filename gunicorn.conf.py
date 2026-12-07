"""Gunicorn settings. Everything can be overridden with environment variables."""
import os

bind = f"0.0.0.0:{os.getenv('PORT', '8000')}"
# One worker by default: Render's free plan has 0.1 CPU, so more workers add
# memory (~130 MB each) without adding throughput, and the in-memory rate limit
# is per worker (N workers => up to N x RATE_LIMIT). Raise WEB_CONCURRENCY on
# bigger instances and move rate limiting to Redis or the proxy if you do.
workers = int(os.getenv("WEB_CONCURRENCY", "1"))
worker_class = "uvicorn_worker.UvicornWorker"
timeout = int(os.getenv("TIMEOUT", "60"))
graceful_timeout = 20
keepalive = 5
max_requests = 2000          # recycle workers to cap any slow memory growth
max_requests_jitter = 200
accesslog = None             # the app logs requests itself (without bodies)
errorlog = "-"
loglevel = os.getenv("LOG_LEVEL", "info").lower()
forwarded_allow_ips = "*"
