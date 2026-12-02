"""HTTP middleware for local browser-origin write protection and API cache control."""

from fastapi import Request
from fastapi.responses import JSONResponse


def install_browser_boundary(api, allowed: list[str]) -> None:
    @api.middleware("http")
    async def local_browser_boundary(request: Request, call_next):
        origin = request.headers.get("origin")
        local_same_origin = request.url.hostname in {
            "127.0.0.1",
            "localhost",
        } and origin == str(request.base_url).rstrip("/")
        if (
            request.method == "POST"
            and origin
            and origin not in allowed
            and not local_same_origin
        ):
            return JSONResponse({"error": "此页面来源未获允许"}, status_code=403)
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response
