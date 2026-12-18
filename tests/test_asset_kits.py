import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cyberwave.exceptions import BadRequestException, CyberwaveAPIError, CyberwaveError
from cyberwave.resources import AssetKitManager, AssetManager


def manager_with_transport(result):
    client = Mock()
    client.param_serialize.return_value = ("serialized",)
    client.response_deserialize.return_value = SimpleNamespace(data=result)
    return AssetManager(SimpleNamespace(api_client=client)), client


def test_create_kit_preserves_order_and_docking_contract():
    manager, transport = manager_with_transport({"asset": {"uuid": "kit"}})
    components = [
        {"key": "base", "asset_uuid": "robot"},
        {
            "key": "camera",
            "asset_uuid": "sensor",
            "parent_key": "base",
            "position": [0, 0, 0.25],
        },
    ]
    result = manager.create_kit("Inspection", components, workspace_uuid="workspace")
    assert result["asset"]["uuid"] == "kit"
    params = transport.param_serialize.call_args.kwargs
    assert params["resource_path"] == "/api/v1/asset-kits"
    assert params["auth_settings"] == ["CustomTokenAuthentication"]
    assert params["body"]["components"] == components
    assert params["body"]["visibility"] == "private"


def test_deploy_returns_every_created_twin():
    manager, transport = manager_with_transport([{"uuid": "root"}, {"uuid": "child"}])
    assert len(manager.instantiate_kit("kit", "environment", position=[1, 2, 3])) == 2
    params = transport.param_serialize.call_args.kwargs
    assert params["resource_path"] == "/api/v1/asset-kits/kit/instantiate"
    assert params["body"] == {
        "environment_uuid": "environment",
        "position_x": 1,
        "position_y": 2,
        "position_z": 3,
    }


def test_bad_position_does_not_send_request():
    manager, transport = manager_with_transport([])
    with pytest.raises(ValueError, match="x, y, z"):
        manager.instantiate_kit("kit", "environment", position=[1, 2])
    transport.call_api.assert_not_called()


def test_read_and_update_use_kit_routes():
    manager, transport = manager_with_transport({})
    manager.get_kit("kit")
    assert transport.param_serialize.call_args.kwargs["method"] == "GET"
    manager.update_kit("kit", name="Revised", components=[], visibility="workspace")
    params = transport.param_serialize.call_args.kwargs
    assert params["method"] == "PUT"
    assert params["body"]["visibility"] == "workspace"


def test_update_kit_omits_unspecified_sharing_fields():
    manager, transport = manager_with_transport({})

    manager.update_kit("kit", name="Revised", components=[])

    body = transport.param_serialize.call_args.kwargs["body"]
    assert body == {"name": "Revised", "components": []}


# --- AssetKitManager (replay-feed README §13) --------------------------------

KIT = "cyberwave/workcell-2x-arm"
ASSETS = {
    "cyberwave/workcell-table": SimpleNamespace(uuid="table-asset"),
    "cyberwave/arm-6dof": SimpleNamespace(uuid="arm-asset"),
}


def kit_manager(result, workspace_id="ws-1"):
    api_client = Mock()
    api_client.param_serialize.return_value = ("serialized",)
    api_client.response_deserialize.return_value = SimpleNamespace(data=result)
    client = SimpleNamespace(
        assets=Mock(), config=SimpleNamespace(workspace_id=workspace_id)
    )
    client.assets.get_by_registry_id.side_effect = lambda registry_id: ASSETS.get(
        registry_id
    )
    return (
        AssetKitManager(SimpleNamespace(api_client=api_client), client=client),
        api_client,
        client,
    )


def test_kit_create_resolves_registry_ids_once_and_sets_the_kit_registry_id():
    manager, api_client, client = kit_manager(
        {"asset": {"uuid": "kit-uuid", "name": "Workcell"}, "components": []}
    )
    components = [
        {
            "key": "table",
            "asset_registry_id": "cyberwave/workcell-table",
            "name": "table",
        },
        {
            "key": "arm0",
            "asset_registry_id": "cyberwave/arm-6dof",
            "parent_key": "table",
            "attach_to_link": "workcell_table_link",
            "position": (0.105, 0, 0.14445),
            "rotation": (1, 0, 0, 0),
        },
        {
            "key": "arm1",
            "asset_uuid": "arm-asset",
            "parent_key": "table",
            "attach_to_link": "workcell_table_link",
            "position": [0.105, 0, 0.23335],
        },
    ]

    kit = manager.create("Workcell", KIT, components, description="table + arms")

    request = api_client.param_serialize.call_args.kwargs
    assert request["method"] == "POST"
    assert request["resource_path"] == "/api/v1/asset-kits"
    assert request["auth_settings"] == ["CustomTokenAuthentication"]
    assert request["body"] == {
        "name": "Workcell",
        "description": "table + arms",
        "workspace_uuid": "ws-1",
        "components": [
            {"key": "table", "asset_uuid": "table-asset", "name": "table"},
            {
                "key": "arm0",
                "asset_uuid": "arm-asset",
                "parent_key": "table",
                "attach_to_link": "workcell_table_link",
                "position": [0.105, 0.0, 0.14445],
                "rotation": [1.0, 0.0, 0.0, 0.0],
            },
            {
                "key": "arm1",
                "asset_uuid": "arm-asset",
                "parent_key": "table",
                "attach_to_link": "workcell_table_link",
                "position": [0.105, 0.0, 0.23335],
            },
        ],
    }
    assert client.assets.get_by_registry_id.call_count == 2
    client.assets.update.assert_called_once_with("kit-uuid", {"registry_id": KIT})
    assert kit["asset"]["registry_id"] == KIT


def test_kit_create_without_workspace_or_description():
    manager, api_client, client = kit_manager(
        {"asset": {"uuid": "kit-uuid"}, "components": []}, workspace_id=None
    )

    manager.create(
        "Kit",
        KIT,
        [
            {"key": "a", "asset_uuid": "x"},
            {"key": "b", "asset_uuid": "y", "parent_key": "a"},
        ],
    )

    body = api_client.param_serialize.call_args.kwargs["body"]
    assert body["description"] == ""
    assert "workspace_uuid" not in body


def test_kit_create_rejects_bad_components_before_sending():
    manager, api_client, _ = kit_manager({})
    with pytest.raises(ValueError, match="asset_uuid or asset_registry_id"):
        manager.create("Kit", KIT, [{"key": "table"}])
    with pytest.raises(ValueError, match="x, y, z"):
        manager.create(
            "Kit", KIT, [{"key": "table", "asset_uuid": "a", "position": [1, 2]}]
        )
    with pytest.raises(ValueError, match="w, x, y, z"):
        manager.create(
            "Kit", KIT, [{"key": "table", "asset_uuid": "a", "rotation": [1, 0, 0]}]
        )
    with pytest.raises(CyberwaveError, match="'acme/unknown' not found"):
        manager.create(
            "Kit", KIT, [{"key": "table", "asset_registry_id": "acme/unknown"}]
        )
    api_client.call_api.assert_not_called()


def test_kit_create_surfaces_backend_detail():
    manager, api_client, client = kit_manager(None)
    api_client.response_deserialize.side_effect = BadRequestException(
        status=400,
        reason="Bad Request",
        body=json.dumps({"detail": "A kit must have exactly one root component"}),
    )
    with pytest.raises(CyberwaveAPIError, match="exactly one root component"):
        manager.create("Kit", KIT, [{"key": "a", "asset_uuid": "x"}])
    client.assets.update.assert_not_called()


def test_kit_instantiate_accepts_registry_id_and_position():
    twins = [{"uuid": "root"}, {"uuid": "child"}]
    ASSETS[KIT] = SimpleNamespace(uuid="kit-uuid")
    try:
        manager, api_client, _ = kit_manager(twins)
        assert manager.instantiate(KIT, "env-1", position=[1, 2, 3]) == twins
    finally:
        del ASSETS[KIT]
    request = api_client.param_serialize.call_args.kwargs
    assert request["method"] == "POST"
    assert request["resource_path"] == "/api/v1/asset-kits/{uuid}/instantiate"
    assert request["path_params"] == {"uuid": "kit-uuid"}
    assert request["body"] == {
        "environment_uuid": "env-1",
        "position_x": 1.0,
        "position_y": 2.0,
        "position_z": 3.0,
    }


def test_kit_instantiate_uses_a_uuid_directly_and_checks_position():
    manager, api_client, client = kit_manager([])
    kit_uuid = "0f3c6a2e-5b1d-4c7e-9a8f-1b2c3d4e5f60"

    manager.instantiate(kit_uuid, "env-1")

    client.assets.get_by_registry_id.assert_not_called()
    request = api_client.param_serialize.call_args.kwargs
    assert request["path_params"] == {"uuid": kit_uuid}
    assert request["body"] == {"environment_uuid": "env-1"}
    with pytest.raises(ValueError, match="x, y, z"):
        manager.instantiate(kit_uuid, "env-1", position=[1])
    with pytest.raises(CyberwaveError, match="Asset kit 'acme/none' not found"):
        manager.instantiate("acme/none", "env-1")


def test_kit_manager_without_client_builds_its_own_asset_manager():
    manager = AssetKitManager(SimpleNamespace(api_client=Mock()))
    assert isinstance(manager._assets, AssetManager)


def test_client_exposes_the_asset_kit_manager():
    from cyberwave import Cyberwave

    client = Cyberwave(base_url="http://localhost:8000", api_key="test_key")

    assert isinstance(client.asset_kits, AssetKitManager)
    assert client.asset_kits._assets is client.assets
