"""Protected scrape endpoint. No database access or model calls on scrape."""
import hmac
from fastapi import APIRouter, Request, HTTPException, Response

router = APIRouter(tags=["monitoring"])


@router.get("/metrics", include_in_schema=False)
def scrape(request: Request):
    metrics = getattr(request.app.state, "metrics", None)
    if metrics is None:
        raise HTTPException(404, "Metrics disabled")
    expected = request.app.state.settings.metrics_token.get_secret_value()
    supplied = request.headers.get("Authorization", "")
    if not hmac.compare_digest(supplied.encode("utf-8"), ("Bearer "+expected).encode("utf-8")):
        raise HTTPException(401, "Invalid metrics credentials", headers={"WWW-Authenticate":"Bearer"})
    from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
    return Response(generate_latest(metrics.registry), headers={"Content-Type": CONTENT_TYPE_LATEST,
                                                               "Cache-Control":"no-store"})
