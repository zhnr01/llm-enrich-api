"""
One error shape for the whole API: {"error": "...", "code": "..."}.

Carried over from Week 2's auth API, with one addition that matters this week:
FastAPI's own request-validation failure is 422 by default, and this week 422
means something specific and different - "the MODEL could not produce a valid
answer". Bad input from a caller is 400 and always names the offending field, so
the two failures can never be confused by whoever is reading the logs at 2am.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


class ApiError(HTTPException):
    """An HTTPException whose detail is always a plain human-readable string."""

    def __init__(
        self,
        status_code: int,
        message: str,
        code: str = "error",
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(status_code=status_code, detail=message, headers=headers)
        self.code = code


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(HTTPException)
    async def http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else "Request failed"
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": detail, "code": getattr(exc, "code", "error")},
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        """
        A malformed request body is the caller's fault: 400, naming the field.

        Every request rejected here is a model call I did not pay for, which is
        why input validation runs before anything else in the route.
        """
        errors = exc.errors()
        first = errors[0] if errors else {}
        field = next(
            (str(part) for part in reversed(first.get("loc", ())) if part not in ("body", "query")),
            None,
        )
        message = first.get("msg", "Invalid request body")
        error = f"{field}: {message}" if field else message
        if len(errors) > 1:
            error += f" (and {len(errors) - 1} more problem(s))"
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": error, "code": "invalid_input", "field": field},
        )
