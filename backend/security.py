"""Only Echo Notes' own window may talk to the server.

Listening on 127.0.0.1 keeps other PCs out, but not other web pages open in a browser here. Their
requests carry a foreign Origin, or (with DNS rebinding) a foreign Host.
"""
from __future__ import annotations

_OWN_NAMES = ("127.0.0.1", "localhost")


def is_own_request(scope) -> bool:
    server = scope.get("server")
    if not server:
        return False
    hosts = {f"{name}:{server[1]}" for name in _OWN_NAMES}
    headers = [(k.lower(), v.decode("latin-1").lower()) for k, v in scope.get("headers", [])]
    host = [v for k, v in headers if k == b"host"]
    if len(host) != 1 or host[0] not in hosts:
        return False
    # Browsers leave Origin out of plain page loads; when it is there it has to be ours
    own_origins = {f"http://{h}" for h in hosts}
    return all(v in own_origins for k, v in headers if k == b"origin")


class OwnWindowOnly:
    """ASGI middleware covering both HTTP and websocket requests."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket") or is_own_request(scope):
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        body = b'{"detail": "Request refused: it did not come from Echo Notes."}'
        await send(
            {
                "type": "http.response.start",
                "status": 403,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
