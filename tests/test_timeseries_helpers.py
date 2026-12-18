"""Hand-written time-series helpers: dataset channels and rows, twin bindings
(dataset column -> sensor slot) and thing_id, environment sensor sources and
auto-bind, data windows."""

import json
import warnings
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cyberwave.exceptions import (
    ConflictException,
    CyberwaveAPIError,
    CyberwaveError,
    ServiceException,
    UnprocessableEntityException,
)
from cyberwave.resources import DatasetManager, EnvironmentManager, TwinManager

DATASET = "a1985343-53c2-45b2-b366-09a0606dc649"
ENVIRONMENT = "ba7e2341-b3a9-4fdf-97e9-808a234443a2"
TWIN = "0f3c6a2e-5b1d-4c7e-9a8f-1b2c3d4e5f60"
AUTH = ["CustomTokenAuthentication"]


def transport(result):
    """A fake generated ApiClient: records param_serialize kwargs, answers ``result``."""
    api_client = Mock()
    api_client.param_serialize.return_value = ("serialized",)
    api_client.response_deserialize.return_value = SimpleNamespace(data=result)
    return api_client


def request_of(api_client):
    return api_client.param_serialize.call_args.kwargs


def dataset_manager(result):
    api_client = transport(result)
    return DatasetManager(SimpleNamespace(api_client=api_client)), api_client


def environment_manager(result):
    api_client = transport(result)
    return EnvironmentManager(SimpleNamespace(api_client=api_client)), api_client


# --- datasets --------------------------------------------------------------


def test_channels_sends_filters_through_the_session():
    page = {
        "items": [{"channel_id": "plc/motor_temp/machine=7"}],
        "total": 1,
        "limit": 20,
        "offset": 40,
    }
    manager, api_client = dataset_manager(page)

    result = manager.channels(
        DATASET, q="ambient node", type="temperature", limit=20, offset=40
    )

    assert result is page
    request = request_of(api_client)
    assert request["method"] == "GET"
    assert request["resource_path"] == "/api/v1/datasets/{uuid}/timeseries/channels"
    assert request["path_params"] == {"uuid": DATASET}
    assert request["auth_settings"] == AUTH
    assert request["header_params"]["Accept"] == "application/json"
    query = dict(request["query_params"])
    assert query == {
        "include_hidden": False,
        "limit": 20,
        "offset": 40,
        "q": "ambient node",
        "type": "temperature",
    }
    api_client.call_api.assert_called_once_with("serialized")
    assert (
        api_client.response_deserialize.call_args.kwargs["response_types_map"]["200"]
        == "object"
    )


def test_channels_defaults_match_the_contract():
    manager, api_client = dataset_manager({"items": []})

    manager.channels(
        DATASET, signal="plc/motor_temp", thing="machine=7", include_hidden=True
    )

    query = dict(request_of(api_client)["query_params"])
    assert query == {
        "include_hidden": True,
        "limit": 50,
        "offset": 0,
        "signal": "plc/motor_temp",
        "thing": "machine=7",
    }


def test_rows_repeats_channel_and_formats_times():
    rows = {"rows": [], "count": 0, "truncated": False}
    manager, api_client = dataset_manager(rows)
    channels = ["plc/motor_temp/machine=7", "plc/power/machine=7"]

    result = manager.rows(
        DATASET,
        channels,
        datetime(2022, 2, 8, 5, 0),
        datetime(
            2022, 2, 8, 7, 0, tzinfo=timezone(__import__("datetime").timedelta(hours=1))
        ),
        limit=5000,
    )

    assert result is rows
    request = request_of(api_client)
    assert request["method"] == "GET"
    assert request["resource_path"] == "/api/v1/datasets/{uuid}/timeseries/rows"
    assert request["path_params"] == {"uuid": DATASET}
    assert request["query_params"] == [
        ("channel", channels[0]),
        ("channel", channels[1]),
        ("start", "2022-02-08T05:00:00Z"),
        ("end", "2022-02-08T06:00:00Z"),
        ("limit", 5000),
    ]


def test_rows_accepts_one_channel_string_and_iso_text():
    manager, api_client = dataset_manager({"rows": []})

    manager.rows(
        DATASET, "weather/temp", "2022-02-01T00:00:00Z", "2022-02-02T00:00:00Z"
    )

    query = request_of(api_client)["query_params"]
    assert query[:3] == [
        ("channel", "weather/temp"),
        ("start", "2022-02-01T00:00:00Z"),
        ("end", "2022-02-02T00:00:00Z"),
    ]
    assert ("limit", 100000) in query


def test_rows_refuses_more_than_200_channels_before_sending():
    manager, api_client = dataset_manager({"rows": []})
    with pytest.raises(ValueError, match="1 to 200"):
        manager.rows(
            DATASET,
            [f"c{i}" for i in range(201)],
            "2022-02-01T00:00:00Z",
            "2022-02-02T00:00:00Z",
        )
    with pytest.raises(ValueError, match="1 to 200"):
        manager.rows(DATASET, [], "2022-02-01T00:00:00Z", "2022-02-02T00:00:00Z")
    api_client.call_api.assert_not_called()


def test_errors_carry_the_backend_detail():
    manager, api_client = dataset_manager(None)
    api_client.response_deserialize.side_effect = ConflictException(
        status=409,
        reason="Conflict",
        body=json.dumps({"detail": "Dataset has no time-series data"}),
    )

    with pytest.raises(CyberwaveAPIError) as excinfo:
        manager.channels(DATASET)

    error = excinfo.value
    assert error.status_code == 409
    assert error.response_data == {"detail": "Dataset has no time-series data"}
    assert error.operation == f"list channels of dataset {DATASET}"
    assert (
        str(error)
        == f"Failed to list channels of dataset {DATASET}: Dataset has no time-series data (HTTP 409)"
    )


def test_validation_error_lists_are_rendered():
    manager, api_client = dataset_manager(None)
    detail = [{"loc": ["query", "end"], "msg": "field required"}]
    api_client.response_deserialize.side_effect = UnprocessableEntityException(
        status=422, reason="Unprocessable Entity", body=json.dumps({"detail": detail})
    )

    with pytest.raises(CyberwaveAPIError) as excinfo:
        manager.rows(DATASET, ["c"], "2022-02-01T00:00:00Z", "2022-02-02T00:00:00Z")

    assert excinfo.value.status_code == 422
    assert "field required" in str(excinfo.value)


def test_error_without_json_body_still_raises_api_error():
    manager, api_client = dataset_manager(None)
    api_client.response_deserialize.side_effect = ServiceException(
        status=502, reason="Bad Gateway", body="<html>bad gateway</html>"
    )

    with pytest.raises(CyberwaveAPIError) as excinfo:
        manager.channels(DATASET)

    assert excinfo.value.status_code == 502
    assert str(excinfo.value).startswith(
        f"Failed to list channels of dataset {DATASET}: "
    )


# --- twins -----------------------------------------------------------------


def twin_manager(metadata, stored_metadata=None):
    api = Mock()
    api.src_app_api_twins_get_twin.return_value = SimpleNamespace(
        uuid=TWIN, metadata=metadata
    )
    api.src_app_api_twins_update_twin.return_value = SimpleNamespace(
        uuid=TWIN, metadata=stored_metadata if stored_metadata is not None else metadata
    )
    return TwinManager(api), api


def written_metadata(api):
    twin_id, schema = api.src_app_api_twins_update_twin.call_args.args
    assert twin_id == TWIN
    return schema.metadata


def test_data_sources_returns_bindings_with_legacy_keys_dropped():
    manager, api = twin_manager(
        {
            "thing_id": "machine=7",
            "data_sources": {
                "inlet_temperature": {
                    "dataset_uuid": DATASET,
                    "channel_id": "plc/motor_temp/machine=7",
                    "label": "Inlet air temperature",
                    "unit": "°C",
                    "type": "temperature",
                    "allow_type_mismatch": True,
                },
                # Stored by earlier releases: the switch and the per-mode
                # sources are no fields of a binding any more.
                "power": {
                    "dataset_uuid": DATASET,
                    "channel_id": "plc/power/machine=7",
                    "use_recorded": True,
                    "live_source": "recording",
                    "simulation_source": "published",
                },
                "cpu_temperature": {
                    "dataset_uuid": DATASET,
                    "channel_id": "plc/drive0_temp/machine=7",
                    "source": "replay",
                    "allow_type_mismatch": False,
                },
                "fan_speed": {"source": "environment"},
                "": {"dataset_uuid": DATASET, "channel_id": "x"},
                "broken": "not a dict",
            },
        }
    )

    sources = manager.data_sources(TWIN)

    assert sources == {
        "inlet_temperature": {
            "dataset_uuid": DATASET,
            "channel_id": "plc/motor_temp/machine=7",
            "label": "Inlet air temperature",
            "unit": "°C",
            "type": "temperature",
            "allow_type_mismatch": True,
            "use_recorded": False,
        },
        "power": {
            "dataset_uuid": DATASET,
            "channel_id": "plc/power/machine=7",
            "use_recorded": False,
        },
        "cpu_temperature": {
            "dataset_uuid": DATASET,
            "channel_id": "plc/drive0_temp/machine=7",
            "use_recorded": False,
        },
    }
    api.src_app_api_twins_get_twin.assert_called_once_with(TWIN)


def test_data_sources_entries_still_carry_use_recorded_always_false():
    """Code written for 0.7.5 reads ``entry["use_recorded"]``: deprecated, it
    is still there, always false (a stored true included), and is not written
    back by a bind."""
    stored = {
        "power": {
            "dataset_uuid": DATASET,
            "channel_id": "plc/power/machine=7",
            "use_recorded": True,
        }
    }
    manager, api = twin_manager({"data_sources": stored})

    assert manager.data_sources(TWIN)["power"]["use_recorded"] is False

    manager.bind_sensor(TWIN, "fan_speed", DATASET, "plc/fan/machine=7")
    written = written_metadata(api)["data_sources"]
    assert all("use_recorded" not in entry for entry in written.values())


def test_data_sources_is_empty_without_bindings():
    manager, _ = twin_manager({})
    assert manager.data_sources(TWIN) == {}
    manager, _ = twin_manager(None)
    assert manager.data_sources(TWIN) == {}


def test_bind_sensor_writes_the_whole_map_without_source_keys():
    existing = {
        "power": {
            "dataset_uuid": DATASET,
            "channel_id": "plc/power/machine=7",
            "use_recorded": True,
            "live_source": "recording",
            "simulation_source": "published",
        }
    }
    manager, api = twin_manager({"data_sources": existing})

    result = manager.bind_sensor(
        TWIN,
        "inlet_temperature",
        DATASET,
        "plc/motor_temp/machine=7",
        label="Inlet air temperature",
        unit="°C",
        type="temperature",
    )

    expected = {
        # The legacy keys of the entry kept are not written back.
        "power": {"dataset_uuid": DATASET, "channel_id": "plc/power/machine=7"},
        "inlet_temperature": {
            "dataset_uuid": DATASET,
            "channel_id": "plc/motor_temp/machine=7",
            "label": "Inlet air temperature",
            "unit": "°C",
            "type": "temperature",
        },
    }
    assert written_metadata(api) == {"data_sources": expected}
    # The returned map is the one the backend stored (here the fake echoes the
    # twin), in the shape data_sources() returns.
    assert result == {"power": {**expected["power"], "use_recorded": False}}


def test_bind_sensor_options_and_returned_map_from_response():
    stored = {
        "fan_speed": {
            "dataset_uuid": DATASET,
            "channel_id": "hvac/Fan_Speed",
            "type": "fan_speed",
            "allow_type_mismatch": True,
        }
    }
    manager, api = twin_manager(
        {"data_sources": {}}, stored_metadata={"data_sources": stored}
    )

    result = manager.bind_sensor(
        TWIN, "fan_speed", DATASET, "hvac/Fan_Speed", allow_type_mismatch=True
    )

    assert written_metadata(api) == {
        "data_sources": {
            "fan_speed": {
                "dataset_uuid": DATASET,
                "channel_id": "hvac/Fan_Speed",
                "allow_type_mismatch": True,
            }
        }
    }
    assert result == {"fan_speed": {**stored["fan_speed"], "use_recorded": False}}


def test_bind_and_unbind_return_the_bindings_as_data_sources_does():
    """One shape for the same map, the deprecated ``use_recorded`` included
    (always False, never written): code written for 0.7.5 that reads
    ``bind_sensor(...)[slot]["use_recorded"]`` keeps working."""
    kept = {"power": {"dataset_uuid": DATASET, "channel_id": "plc/power/machine=7"}}
    bound = {
        **kept,
        "motor_temperature": {
            "dataset_uuid": DATASET,
            "channel_id": "plc/motor_temp/machine=7",
            "unit": "°C",
        },
    }
    manager, api = twin_manager({"data_sources": kept}, stored_metadata={"data_sources": bound})

    result = manager.bind_sensor(TWIN, "motor_temperature", DATASET, "plc/motor_temp/machine=7", unit="°C")

    api.src_app_api_twins_get_twin.return_value = SimpleNamespace(
        uuid=TWIN, metadata={"data_sources": bound}
    )
    assert result == manager.data_sources(TWIN)
    assert result["motor_temperature"]["use_recorded"] is False
    assert all("use_recorded" not in entry for entry in written_metadata(api)["data_sources"].values())

    api.src_app_api_twins_update_twin.return_value = SimpleNamespace(
        uuid=TWIN, metadata={"data_sources": kept}
    )
    after = manager.unbind_sensor(TWIN, "motor_temperature")
    api.src_app_api_twins_get_twin.return_value = SimpleNamespace(
        uuid=TWIN, metadata={"data_sources": kept}
    )
    assert after == manager.data_sources(TWIN)
    assert after["power"]["use_recorded"] is False
    assert manager.unbind_sensor(TWIN, "missing") == manager.data_sources(TWIN)


@pytest.mark.parametrize(
    "removed",
    [
        {"live_source": "device"},
        {"simulation_source": "published"},
    ],
)
def test_bind_sensor_refuses_the_unreleased_source_parameters(removed):
    manager, api = twin_manager({"data_sources": {}})

    with pytest.raises(TypeError):
        manager.bind_sensor(TWIN, "power", DATASET, "c", **removed)

    api.src_app_api_twins_update_twin.assert_not_called()


@pytest.mark.parametrize("use_recorded", [True, False])
def test_bind_sensor_takes_use_recorded_as_a_deprecated_no_op(use_recorded):
    # Released up to 0.7.5: a caller passing it keeps working, with a warning
    # that points at its own line and says what replaced it.
    manager, api = twin_manager({"data_sources": {}})

    with pytest.warns(DeprecationWarning, match=r"use_recorded.*player\.py") as warned:
        manager.bind_sensor(
            TWIN, "power", DATASET, "c", use_recorded=use_recorded, unit="W"
        )

    assert [w.filename for w in warned] == [__file__]
    assert written_metadata(api) == {
        "data_sources": {
            "power": {"dataset_uuid": DATASET, "channel_id": "c", "unit": "W"}
        }
    }
    with warnings.catch_warnings(record=True) as unwarned:
        warnings.simplefilter("always")
        manager.bind_sensor(TWIN, "power", DATASET, "c")
    assert not [w for w in unwarned if "use_recorded" in str(w.message)]


@pytest.mark.parametrize(
    ("extra", "names_use_recorded"),
    [
        # 0.7.5's fifth parameter was use_recorded: True there must not turn
        # into allow_type_mismatch=True and skip the type gate.
        ((True,), True),
        ((False, True, "Inlet"), True),
        (("Inlet",), False),
    ],
)
def test_bind_sensor_refuses_options_by_position(extra, names_use_recorded):
    manager, api = twin_manager({"data_sources": {}})

    with pytest.raises(TypeError, match="options by keyword") as refused:
        manager.bind_sensor(TWIN, "power", DATASET, "c", *extra)

    assert ("looks like use_recorded" in str(refused.value)) is names_use_recorded
    api.src_app_api_twins_get_twin.assert_not_called()
    api.src_app_api_twins_update_twin.assert_not_called()


def test_bind_sensor_surfaces_the_type_gate_refusal():
    manager, api = twin_manager({"data_sources": {}})
    api.src_app_api_twins_update_twin.side_effect = UnprocessableEntityException(
        status=422,
        reason="Unprocessable Entity",
        body=json.dumps({"detail": "unknown channel"}),
    )

    with pytest.raises(CyberwaveAPIError) as excinfo:
        manager.bind_sensor(TWIN, "inlet_temperature", DATASET, "plc/nope/machine=7")

    assert excinfo.value.status_code == 422
    assert "unknown channel" in str(excinfo.value)


def test_unbind_sensor_omits_the_key_and_skips_unknown_slots():
    sources = {
        "inlet_temperature": {
            "dataset_uuid": DATASET,
            "channel_id": "plc/motor_temp/machine=7",
        },
        "power": {
            "dataset_uuid": DATASET,
            "channel_id": "plc/power/machine=7",
        },
    }
    manager, api = twin_manager({"data_sources": sources})

    manager.unbind_sensor(TWIN, "power")
    assert written_metadata(api) == {
        "data_sources": {"inlet_temperature": sources["inlet_temperature"]}
    }

    api.src_app_api_twins_update_twin.reset_mock()
    assert manager.unbind_sensor(TWIN, "missing") == {
        slot: {**entry, "use_recorded": False} for slot, entry in sources.items()
    }
    api.src_app_api_twins_update_twin.assert_not_called()


def test_set_thing_id_merges_one_metadata_key():
    manager, api = twin_manager({"data_sources": {"x": {}}})

    manager.set_thing_id(TWIN, "machine=7")

    assert written_metadata(api) == {"thing_id": "machine=7"}


# --- environments ----------------------------------------------------------


def test_sensor_sources_reads_the_environment_route():
    payload = {"twins": [], "datasets": []}
    manager, api_client = environment_manager(payload)

    assert manager.sensor_sources(ENVIRONMENT) is payload
    request = request_of(api_client)
    assert request["method"] == "GET"
    assert request["resource_path"] == "/api/v1/environments/{uuid}/sensor-sources"
    assert request["path_params"] == {"uuid": ENVIRONMENT}
    assert request["auth_settings"] == AUTH
    assert request["body"] is None


def test_auto_bind_posts_the_contract_body():
    report = {"twins": [], "bound": 0, "skipped": 0}
    manager, api_client = environment_manager(report)
    template = {"inlet_temperature": "plc/motor_temp"}

    result = manager.auto_bind(
        ENVIRONMENT,
        DATASET,
        twin_ids=[SimpleNamespace(uuid=TWIN), "second"],
        include_docked_children=True,
        template=template,
        overwrite=True,
    )

    assert result is report
    request = request_of(api_client)
    assert request["method"] == "POST"
    assert (
        request["resource_path"] == "/api/v1/environments/{uuid}/sensor-bindings/auto"
    )
    assert request["path_params"] == {"uuid": ENVIRONMENT}
    assert request["body"] == {
        "dataset_uuid": DATASET,
        "twin_uuids": [TWIN, "second"],
        "include_docked_children": True,
        "template": template,
        "overwrite": True,
    }
    assert request["body"]["template"] is not template


def test_auto_bind_omits_twins_and_template_when_not_given():
    manager, api_client = environment_manager({})

    manager.auto_bind(ENVIRONMENT, DATASET)

    assert request_of(api_client)["body"] == {
        "dataset_uuid": DATASET,
        "include_docked_children": False,
        "overwrite": False,
    }


@pytest.mark.parametrize(
    "removed",
    [
        {"live_source": "recording"},
        {"simulation_source": "simulated"},
    ],
)
def test_auto_bind_refuses_the_unreleased_source_parameters(removed):
    manager, api_client = environment_manager({})

    with pytest.raises(TypeError):
        manager.auto_bind(ENVIRONMENT, DATASET, **removed)

    api_client.call_api.assert_not_called()


def test_auto_bind_takes_use_recorded_as_a_deprecated_no_op():
    manager, api_client = environment_manager({})

    with pytest.warns(
        DeprecationWarning, match=r"auto_bind\(use_recorded=\.\.\.\) is deprecated"
    ) as warned:
        manager.auto_bind(ENVIRONMENT, DATASET, use_recorded=True)

    assert [w.filename for w in warned] == [__file__]
    assert request_of(api_client)["body"] == {
        "dataset_uuid": DATASET,
        "include_docked_children": False,
        "overwrite": False,
    }


def test_auto_bind_keeps_its_released_positions_and_refuses_the_rest():
    manager, api_client = environment_manager({})
    template = {"inlet_temperature": "plc/motor_temp"}

    # twin_ids, include_docked_children and template have their 0.7.5 places.
    manager.auto_bind(ENVIRONMENT, DATASET, [TWIN], True, template)
    assert request_of(api_client)["body"] == {
        "dataset_uuid": DATASET,
        "twin_uuids": [TWIN],
        "include_docked_children": True,
        "template": template,
        "overwrite": False,
    }

    # The sixth was use_recorded: True there must not turn into overwrite=True.
    api_client.reset_mock()
    with pytest.raises(TypeError, match="looks like use_recorded"):
        manager.auto_bind(ENVIRONMENT, DATASET, None, False, None, True)
    api_client.call_api.assert_not_called()


@pytest.mark.parametrize(
    ("method", "args"),
    [
        ("start", (ENVIRONMENT, "2022-02-08T05:00:00Z")),
        ("current", (ENVIRONMENT,)),
        ("get", (ENVIRONMENT, "feed")),
        ("pause", (ENVIRONMENT, "feed")),
        ("resume", (ENVIRONMENT, "feed")),
        ("stop", (ENVIRONMENT, "feed")),
    ],
)
def test_replay_feeds_say_what_replaced_them(method, args):
    from cyberwave import Cyberwave, ReplayFeedManager
    from cyberwave.managers import ReplayFeedManager as ManagersReplayFeedManager

    client = Cyberwave(base_url="http://localhost:8000", api_key="test_key")

    assert isinstance(client.replay_feeds, ReplayFeedManager)
    assert ManagersReplayFeedManager is ReplayFeedManager
    with pytest.raises(
        CyberwaveError,
        match=rf"cw\.replay_feeds\.{method}\(\) no longer works.*player\.py",
    ):
        getattr(client.replay_feeds, method)(*args)


def test_auto_bind_422_names_the_reason():
    manager, api_client = environment_manager(None)
    api_client.response_deserialize.side_effect = UnprocessableEntityException(
        status=422,
        reason="Unprocessable Entity",
        body=json.dumps({"detail": "dataset has no slot template"}),
    )

    with pytest.raises(CyberwaveAPIError, match="dataset has no slot template"):
        manager.auto_bind(ENVIRONMENT, DATASET)


# --- data windows ------------------------------------------------------------


def test_dataset_window_sends_the_selection_and_range():
    window = {"series": {"plc/motor_temp/machine=7": [24.1, 24.3]}, "complete": True}
    manager, api_client = dataset_manager(window)

    result = manager.window(
        DATASET,
        ["plc/motor_temp/machine=7", "plc/motor_temp/machine=8"],
        window_readings=60,
        end=datetime(2022, 2, 14, 10, tzinfo=timezone.utc),
    )

    assert result is window
    request = request_of(api_client)
    assert request["resource_path"] == "/api/v1/datasets/{uuid}/timeseries/window"
    assert request["path_params"] == {"uuid": DATASET}
    assert request["query_params"] == [
        ("channel", "plc/motor_temp/machine=7"),
        ("channel", "plc/motor_temp/machine=8"),
        ("range", "last_n"),
        ("window_readings", 60),
        ("end", "2022-02-14T10:00:00Z"),
    ]


def test_dataset_window_has_no_replay_feed_parameter():
    manager, api_client = dataset_manager({})

    with pytest.raises(TypeError):
        manager.window(DATASET, "c", range="since_last_run", replay_feed="feed")

    api_client.call_api.assert_not_called()


def test_dataset_window_can_match_channels_by_filter():
    manager, api_client = dataset_manager({})

    manager.window(
        DATASET,
        signal="plc/motor_temp",
        type="temperature",
        range="between",
        start="2022-02-14T09:00:00Z",
        end="2022-02-14T10:00:00Z",
    )

    assert dict(request_of(api_client)["query_params"]) == {
        "signal": "plc/motor_temp",
        "type": "temperature",
        "range": "between",
        "start": "2022-02-14T09:00:00Z",
        "end": "2022-02-14T10:00:00Z",
    }


def test_metrics_window_repeats_metrics_and_sends_presets():
    window = {"series": {"inlet_temp": [21.0]}, "sources": {"inlet_temp": "live"}}
    api_client = transport(window)
    manager = TwinManager(SimpleNamespace(api_client=api_client))

    result = manager.metrics_window(
        TWIN, ["inlet_temp", "cpu_temp"], window_readings=30, max_age_seconds=900
    )

    assert result is window
    request = request_of(api_client)
    assert request["resource_path"] == "/api/v1/twins/{uuid}/metrics/window"
    assert request["path_params"] == {"uuid": TWIN}
    assert request["query_params"] == [
        ("metrics", "inlet_temp"),
        ("metrics", "cpu_temp"),
        ("window_readings", 30),
        ("max_age_seconds", 900),
    ]


def test_metrics_window_reads_the_mode_given_or_the_clients_runtime_mode():
    api_client = transport({})
    manager = TwinManager(SimpleNamespace(api_client=api_client))
    manager.metrics_window(TWIN, "inlet_temp", mode="simulation")
    assert ("mode", "simulation") in request_of(api_client)["query_params"]

    # Without a mode it follows ``cw.affect(...)``; live is not sent.
    client = SimpleNamespace(config=SimpleNamespace(runtime_mode="simulation"))
    api_client = transport({})
    TwinManager(SimpleNamespace(api_client=api_client), client).metrics_window(
        TWIN, "inlet_temp"
    )
    assert ("mode", "simulation") in request_of(api_client)["query_params"]
    api_client = transport({})
    TwinManager(SimpleNamespace(api_client=api_client)).metrics_window(TWIN, "a")
    assert all(key != "mode" for key, _ in request_of(api_client)["query_params"])

    with pytest.raises(ValueError, match="mode must be one of live, simulation"):
        manager.metrics_window(TWIN, "inlet_temp", mode="replay")


def test_metrics_window_sends_a_fractional_size_for_the_platform_to_refuse():
    api_client = transport({})
    manager = TwinManager(SimpleNamespace(api_client=api_client))

    manager.metrics_window(TWIN, "inlet_temp", window_readings=12.5)

    assert ("window_readings", 12.5) in request_of(api_client)["query_params"]
def test_cursor_reads_send_the_node_and_execution():
    api_client = transport({})
    manager = TwinManager(SimpleNamespace(api_client=api_client))

    manager.metrics_window(
        TWIN,
        "inlet_temp",
        read="since_last_run",
        min_new_readings=60,
        node_uuid="node-1",
        execution_uuid="exec-1",
        activation_index=2,
    )

    assert dict(request_of(api_client)["query_params"]) == {
        "metrics": "inlet_temp",
        "read": "since_last_run",
        "min_new_readings": 60,
        "node_uuid": "node-1",
        "execution_uuid": "exec-1",
        "activation_index": 2,
    }


def test_dataset_step_sends_the_cursor_settings():
    manager, api_client = dataset_manager({})

    manager.window(
        DATASET,
        "plc/motor_temp/machine=7",
        range="step",
        step_seconds=600,
        start_at=datetime(2022, 2, 14, 10, 10, tzinfo=timezone.utc),
        at_end="loop",
        node_uuid="node-1",
        execution_uuid="exec-1",
    )

    assert dict(request_of(api_client)["query_params"]) == {
        "channel": "plc/motor_temp/machine=7",
        "range": "step",
        "step_seconds": 600,
        "at_end": "loop",
        "node_uuid": "node-1",
        "execution_uuid": "exec-1",
        "activation_index": 0,
        "start_at": "2022-02-14T10:10:00Z",
    }
