"""Private driver images on the Cyberwave registry (``cw.private_drivers``)."""

from typing import Any

from ..resources import BaseResourceManager, _json_request


class PrivateDriverManager(BaseResourceManager):
    def provision(self, workspace_id: str) -> dict[str, Any]:
        """Create the workspace's private registry project; safe to call again.

        Returns ``{"registry": host, "namespace": workspace_uuid}``. Push images
        to ``<registry>/<namespace>/<repository>:<tag>``.
        """
        return _json_request(
            self,
            "POST",
            "/api/v1/workspaces/{uuid}/driver-registry",
            operation="provision private registry",
            path_params={"uuid": workspace_id},
        )
