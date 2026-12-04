"""HTTP middleware for browser-origin write protection and API cache control."""

from urllib.parse import urlsplit

from fastapi import Request
from fastapi.responses import JSONResponse


def _is_same_origin(origin: str, request: Request) -> bool:
    parsed = urlsplit(origin)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False
    if origin == str(request.base_url).rstrip("/"):
        return True
    host = (
        request.headers.get("x-forwarded-host")
        or request.headers.get("host")
        or ""
    ).split(",")[0].strip().lower()
    proto = (
        request.headers.get("x-forwarded-proto")
        or request.url.scheme
        or ""
    ).split(",")[0].strip().lower()
    return (
        bool(host)
        and parsed.netloc.lower() == host
        and (parsed.scheme.lower() == proto or parsed.scheme.lower() == "https")
    )


def install_browser_boundary(api, allowed: list[str]) -> None:
    @api.middleware("http")
    async def local_browser_boundary(request: Request, call_next):
        origin = request.headers.get("origin")
        if (
            request.method == "POST"
            and origin
            and origin not in allowed
            and not _is_same_origin(origin, request)
        ):
            return JSONResponse({"error": "此页面来源未获允许"}, status_code=403)
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response
