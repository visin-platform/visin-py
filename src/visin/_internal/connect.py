"""Opening a client for the commands that write one thing and leave, and asking a server about itself.

``GET /.well-known/visin`` says where the deployment's other services are. A script that exports only
``VISIN_URL`` and ``VISIN_TOKEN`` still finds the dataset service that way; the answer is kept for the life of
the process, so a script that opens many ``Datasets`` asks once.

The dataset address does not depend on the credential, so it is asked for without one: a revoked or
mistyped ``VISIN_TOKEN`` would otherwise be refused before the server answers, and hide a service whose
public datasets need no token at all. Only an answer is kept; a server that could not be reached is asked
again by the next ``Datasets``. The hosted Visin's dataset service is known without asking, as its web app is.
"""

from __future__ import annotations

from typing import Any

from ..errors import ConfigurationError, VisinError
from .config import HOSTED_DATASET_URL, HOSTED_URL, Settings
from .transport import HttpClient

_dataset_urls: dict[str, str | None] = {}


def connect(settings: Settings, what: str) -> HttpClient:
    """A client for ``settings``, or a ConfigurationError saying what could not be done without a server."""
    if not (settings.url and settings.token):
        raise ConfigurationError(
            f"nowhere to {what}: set VISIN_URL and VISIN_TOKEN, or pass url= and token= "
            f"(hosted Visin: {HOSTED_URL})"
        )
    return HttpClient(settings.url, settings.token, verify=settings.verify_ssl)


def discover(client: HttpClient) -> dict[str, Any]:
    """What the server says about itself and the credential it was sent: ``{}`` when it cannot say."""
    try:
        return dict(client.request("GET", "/.well-known/visin") or {})
    except VisinError:
        return {}


def dataset_url_of(settings: Settings) -> str | None:
    """The dataset service: ``settings.dataset_url``, else the one ``settings.url`` names, else None."""
    if settings.dataset_url:
        return settings.dataset_url
    if not settings.url:
        return None
    if settings.url.rstrip("/").removesuffix("/api") == HOSTED_URL:
        return HOSTED_DATASET_URL
    if settings.url not in _dataset_urls:
        client = HttpClient(settings.url, verify=settings.verify_ssl, retries=1)
        try:
            answer = dict(client.request("GET", "/.well-known/visin", anonymous=True) or {})
        except VisinError:
            return None
        finally:
            client.close()
        found = answer.get("datasetApiUrl")
        _dataset_urls[settings.url] = str(found).rstrip("/") if found else None
    return _dataset_urls[settings.url]
