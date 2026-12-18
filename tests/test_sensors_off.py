"""SDK helpers for switching sensors off per mode (CYB-5141)."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cyberwave.resources import EnvironmentManager, TwinManager

ENVIRONMENT = "ba7e2341-b3a9-4fdf-97e9-808a234443a2"
TWIN = "0f3c6a2e-5b1d-4c7e-9a8f-1b2c3d4e5f60"


def transport(result):
    """A fake generated ApiClient: records param_serialize kwargs, answers ``result``."""
    api_client = Mock()
    api_client.param_serialize.return_value = ("serialized",)
    api_client.response_deserialize.return_value = SimpleNamespace(data=result)
    return api_client


def request_of(api_client):
    return api_client.param_serialize.call_args.kwargs


def twin_manager(metadata, report=None):
    api = Mock()
    api.src_app_api_twins_get_twin.return_value = SimpleNamespace(
        uuid=TWIN, metadata=metadata, environment_uuid=ENVIRONMENT
    )
    api.api_client = transport(report or {"twins": [], "changed": 0})
    return TwinManager(api), api


def test_environment_bulk_posts_the_contract_body():
    api_client = transport({"twins": [], "changed": 0})
    manager = EnvironmentManager(SimpleNamespace(api_client=api_client))

    manager.set_sensors_off(
        ENVIRONMENT,
        slots=["power", "inlet_temperature"],
        twin_ids=[SimpleNamespace(uuid=TWIN), "second"],
        modes="live",
        include_docked_children=True,
    )

    request = request_of(api_client)
    assert request["method"] == "POST"
    assert request["resource_path"] == "/api/v1/environments/{uuid}/sensors-off"
    assert request["path_params"] == {"uuid": ENVIRONMENT}
    assert request["body"] == {
        "off": True,
        "modes": ["live"],
        "include_docked_children": True,
        "slots": ["power", "inlet_temperature"],
        "twin_uuids": [TWIN, "second"],
    }


def test_environment_bulk_switches_on_and_omits_what_is_not_given():
    api_client = transport({})
    manager = EnvironmentManager(SimpleNamespace(api_client=api_client))

    manager.set_sensors_off(ENVIRONMENT, slots=["power"], off=False, modes=["simulation", "live", "live"])

    assert request_of(api_client)["body"] == {
        "off": False,
        "modes": ["simulation", "live"],
        "include_docked_children": False,
        "slots": ["power"],
    }


def test_environment_bulk_needs_twins_or_slots():
    manager = EnvironmentManager(SimpleNamespace(api_client=transport({})))
    with pytest.raises(ValueError, match="twin_ids"):
        manager.set_sensors_off(ENVIRONMENT)


@pytest.mark.parametrize("modes", ["replay", [], ["live", "playground"]])
def test_modes_are_checked_before_sending(modes):
    api_client = transport({})
    manager = EnvironmentManager(SimpleNamespace(api_client=api_client))
    with pytest.raises(ValueError, match="modes"):
        manager.set_sensors_off(ENVIRONMENT, slots=["power"], modes=modes)
    api_client.param_serialize.assert_not_called()


def test_twin_sensors_off_reads_the_key_and_drops_junk():
    manager, _ = twin_manager({"sensors_off": {"live": ["b", "a", "b"], "replay": ["c"]}})
    assert manager.sensors_off(TWIN) == {"live": ["a", "b"]}

    manager, _ = twin_manager({})
    assert manager.sensors_off(TWIN) == {}


def test_twin_set_sensors_off_goes_through_the_environment_route():
    report = {"twins": [{"twin_uuid": TWIN, "sensors_off": {"live": ["power"]}}], "changed": 1}
    manager, api = twin_manager({}, report)

    result = manager.set_sensors_off(TWIN, ["power"], include_docked_children=True)

    assert result == {"live": ["power"]}
    request = request_of(api.api_client)
    assert request["path_params"] == {"uuid": ENVIRONMENT}
    assert request["body"] == {
        "off": True,
        "modes": ["live"],
        "twin_uuids": [TWIN],
        "include_docked_children": True,
        "slots": ["power"],
    }


def test_twin_set_sensors_off_by_slug_sends_the_twin_uuid():
    report = {"twins": [{"twin_uuid": TWIN, "sensors_off": {"live": ["power"]}}], "changed": 1}
    manager, api = twin_manager({}, report)
    manager.get_by_slug = Mock(return_value=api.src_app_api_twins_get_twin.return_value)

    result = manager.set_sensors_off("acme/twins/cell-1-m7", ["power"])

    assert result == {"live": ["power"]}
    assert request_of(api.api_client)["body"]["twin_uuids"] == [TWIN]
