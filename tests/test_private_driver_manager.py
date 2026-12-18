from unittest.mock import Mock, patch

from cyberwave.managers.private_drivers import PrivateDriverManager


def test_provision_posts_to_the_workspace_registry_route():
    manager = PrivateDriverManager(Mock())
    with patch(
        "cyberwave.managers.private_drivers._json_request",
        return_value={"registry": "dev.registry.cyberwave.com", "namespace": "ws"},
    ) as call:
        assert manager.provision("ws")["namespace"] == "ws"
        assert call.call_args.args[1:3] == (
            "POST",
            "/api/v1/workspaces/{uuid}/driver-registry",
        )
        assert call.call_args.kwargs["path_params"] == {"uuid": "ws"}
