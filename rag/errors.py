"""Application-level exceptions with safe user-facing messages."""

class RetrievalError(RuntimeError):
    """A dense or sparse retrieval operation failed."""


class GenerationError(RuntimeError):
    """The answer-generation provider failed."""


def is_rate_limit_error(exc: BaseException) -> bool:
    text = str(exc).upper()
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    return status == 429 or any(token in text for token in (
        "429", "RESOURCE_EXHAUSTED", "TOO MANY REQUESTS", "QUOTA EXCEEDED"
    ))


def is_transient_provider_error(exc: BaseException) -> bool:
    text = str(exc).upper()
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    return status in {429, 500, 502, 503, 504} or any(token in text for token in (
        "429", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "INTERNAL SERVER ERROR",
        "BAD GATEWAY", "SERVICE UNAVAILABLE", "GATEWAY TIMEOUT", "TIMED OUT",
        "CONNECTION RESET", "CONNECTION ERROR", "CONNECTION REFUSED",
        "TEMPORARILY UNAVAILABLE"
    ))
