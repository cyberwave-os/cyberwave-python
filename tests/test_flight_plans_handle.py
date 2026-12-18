"""Exercise the real generated API serializers against an in-process fake HTTP client."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from urllib3.response import HTTPResponse

from cyberwave.exceptions import CyberwaveError
from cyberwave.flight_plans import TwinFlightPlansHandle
from cyberwave.rest import ApiClient, Configuration
from cyberwave.rest.exceptions import ApiException
from cyberwave.rest.rest import RESTResponse
from cyberwave.twin import FlyingTwin

TWIN = "11111111-1111-4111-8111-111111111111"
PLAN = "22222222-2222-4222-8222-222222222222"
SHA = "a" * 64


@pytest.fixture
def setup():
    api_client = ApiClient(Configuration(host="http://test.invalid"))
    # Keep generated serialization/auth and fake only the actual HTTP boundary.
    api_client.call_api = Mock(
        return_value=RESTResponse(
            HTTPResponse(
                body=b'{"items": [], "total": 21, "limit": 10, "offset": 20, "has_more": false}',
                status=200,
                headers={"Content-Type": "application/json"},
            )
        )
    )
    twin = SimpleNamespace(uuid=TWIN, client=SimpleNamespace(_api_client=api_client))
    return TwinFlightPlansHandle(twin), api_client


def test_list_preserves_page_metadata_and_query(setup):
    handle, client = setup
    page = handle.list(name="survey", status="released", limit=10, offset=20)
    assert page.total == 21 and page.offset == 20 and not page.has_more
    args, kwargs = client.call_api.call_args
    assert f"/twins/{TWIN}/flight-plans" in args[1]
    assert "offset=20" in args[1] and "limit=10" in args[1]
    assert kwargs["_request_timeout"] == 10.0


@pytest.mark.parametrize(
    "method,kwargs,suffix,body",
    [
        ("get", {}, "", None),
        ("approve", {"plan_sha256": SHA}, "/approve", {"plan_sha256": SHA}),
        ("mark_loaded", {"plan_sha256": SHA}, "/mark-loaded", {"plan_sha256": SHA}),
        ("archive", {}, "", None),
    ],
)
def test_generated_endpoint_paths_and_payloads(setup, method, kwargs, suffix, body):
    handle, client = setup
    # Inspect serialized calls; schema deserialization isn't needed for these empty bodies.
    client.response_deserialize = Mock(return_value=SimpleNamespace(data=None))
    getattr(handle, method)(PLAN, **kwargs)
    args, _ = client.call_api.call_args
    assert f"/twins/{TWIN}/flight-plans/{PLAN}{suffix}" in args[1]
    assert args[3] == body
    assert args[0] == (
        "DELETE" if method == "archive" else "GET" if method == "get" else "POST"
    )


def test_create_preserves_raw_mission_for_platform_validation(setup):
    handle, client = setup
    client.response_deserialize = Mock(
        return_value=SimpleNamespace(data=SimpleNamespace(status="rejected"))
    )
    mission = {"contract": "aerial.mission.v1", "future_field": {"x": 5}}
    assert handle.create(mission).status == "rejected"
    assert client.call_api.call_args.args[3] == {"mission": mission}


@pytest.mark.parametrize("fmt", ["plan", "kml", "json"])
def test_export_bytes_header_and_connection_cleanup(setup, fmt):
    handle, client = setup
    response = HTTPResponse(
        body=b"raw export", status=200, headers={"X-Plan-SHA256": SHA}
    )
    client.call_api.return_value = RESTResponse(response)
    assert handle.export(PLAN, fmt=fmt, plan_sha256=SHA) == b"raw export"
    assert f"export.{fmt}" in client.call_api.call_args.args[1]
    assert response.closed


@pytest.mark.parametrize("header", [None, "b" * 64])
def test_export_wrong_identity_fails_closed(setup, header):
    handle, client = setup
    response = HTTPResponse(
        body=b"wrong",
        status=200,
        headers={} if header is None else {"X-Plan-SHA256": header},
    )
    client.call_api.return_value = RESTResponse(response)
    with pytest.raises(CyberwaveError):
        handle.export(PLAN, plan_sha256=SHA)
    assert response.closed


@pytest.mark.parametrize("status", [403, 404, 409, 500])
def test_export_http_failure_is_not_returned_as_plan_bytes(setup, status):
    handle, client = setup
    response = HTTPResponse(body=b"error", status=status)
    client.call_api.return_value = RESTResponse(response)
    with pytest.raises(ApiException):
        handle.export(PLAN)
    assert response.closed


def test_rest_errors_propagate(setup):
    handle, client = setup
    client.call_api.side_effect = ApiException(status=403, reason="denied")
    with pytest.raises(ApiException):
        handle.approve(PLAN, plan_sha256=SHA)


def test_flying_twin_exposes_opt_in_handle_without_network():
    twin = FlyingTwin(
        SimpleNamespace(), {"uuid": TWIN, "capabilities": {"can_fly": True}}
    )
    assert isinstance(twin.flight_plans, TwinFlightPlansHandle)
    assert twin.flight is not None
    assert not hasattr(twin.flight_plans, "execute")


@pytest.mark.parametrize(
    ("method", "sha"),
    [
        (method, sha)
        for method in ("approve", "mark_loaded", "export")
        for sha in ("", "wrong", "A" * 64, None)
        if not (method == "export" and sha is None)
    ],
)
def test_expected_hash_cannot_be_empty_or_disable_identity_check(setup, method, sha):
    handle, client = setup
    with pytest.raises(ValueError):
        getattr(handle, method)(PLAN, plan_sha256=sha)
    client.call_api.assert_not_called()


def test_plan_handle_resolves_with_flight_capability_only():
    from cyberwave.twin import CameraTwin
    from cyberwave.twin.capability_resolve import resolve_handler_from_capabilities

    assert resolve_handler_from_capabilities(
        {"can_fly": True}, "flight_plans"
    ).available
    assert not resolve_handler_from_capabilities(
        {"can_fly": False}, "flight_plans"
    ).available
    camera = CameraTwin(SimpleNamespace(), {"uuid": TWIN})
    assert not hasattr(camera, "flight_plans")
