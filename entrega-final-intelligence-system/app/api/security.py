import hmac

from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def require_api_key(request: Request, key: str | None = Security(api_key_header)) -> None:
    """Exige el header X-API-Key, pero solo si la API se configuró con una clave (API_KEY)."""
    expected = request.app.state.services.api_key
    if expected is None:
        return
    if key is None or not hmac.compare_digest(key.encode(), expected.encode()):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "falta el header X-API-Key o no es válido",
            headers={"WWW-Authenticate": "ApiKey"},
        )
