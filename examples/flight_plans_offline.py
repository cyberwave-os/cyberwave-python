"""Exercise twin.flight_plans with generated REST serialization and fake HTTP."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

from urllib3.response import HTTPResponse

from cyberwave.rest import ApiClient, Configuration
from cyberwave.rest.rest import RESTResponse
from cyberwave.twin import FlyingTwin

if TYPE_CHECKING:
    from cyberwave import Cyberwave

if __name__ == "__main__":
    api_client = ApiClient(Configuration(host="http://offline.invalid"))
    response = RESTResponse(
        HTTPResponse(
            status=200,
            body=b'{"items": [], "total": 0, "limit": 10, "offset": 0, "has_more": false}',
            headers={"Content-Type": "application/json"},
        )
    )
    drone = FlyingTwin(
        cast("Cyberwave", SimpleNamespace(_api_client=api_client)),
        {"uuid": "11111111-1111-4111-8111-111111111111"},
    )
    with patch.object(api_client, "call_api", return_value=response):
        page = drone.flight_plans.list(limit=10)
    print(f"Offline plans: {page.total}; more pages: {page.has_more}")
