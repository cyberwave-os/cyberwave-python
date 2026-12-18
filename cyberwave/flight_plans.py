"""Twin-scoped facade over the platform flight-plan API; no flight commands."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Literal

from .exceptions import CyberwaveError

if TYPE_CHECKING:
    from .rest.models.flight_plan_page_schema import FlightPlanPageSchema
    from .rest.models.flight_plan_schema import FlightPlanSchema
    from .twin.base import Twin


def _validate_plan_sha256(value: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("canonical plan sha256 required")


class TwinFlightPlansHandle:
    """Manage plans; approval and export never upload or execute a mission."""

    def __init__(self, twin: Twin) -> None:
        self._twin = twin

    @property
    def _api(self) -> Any:
        from .rest.api.flight_plans_api import FlightPlansApi

        return FlightPlansApi(self._twin.client._api_client)

    def list(
        self,
        *,
        name: str | None = None,
        status: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> FlightPlanPageSchema:
        """Return one page, including total/has_more; never hide pagination."""
        return self._api.src_app_api_flight_plans_list_flight_plans(
            uuid=str(self._twin.uuid),
            name=name,
            status=status,
            limit=limit,
            offset=offset,
            _request_timeout=10.0,
        )

    def get(self, plan_uuid: str) -> FlightPlanSchema:
        return self._api.src_app_api_flight_plans_get_flight_plan(
            uuid=str(self._twin.uuid),
            plan_uuid=plan_uuid,
            _request_timeout=10.0,
        )

    def create(self, mission: dict[str, Any]) -> FlightPlanSchema:
        """Return the platform result, including a rejected validation report."""
        from .rest.models.flight_plan_create_schema import FlightPlanCreateSchema

        return self._api.src_app_api_flight_plans_create_flight_plan(
            uuid=str(self._twin.uuid),
            flight_plan_create_schema=FlightPlanCreateSchema(mission=mission),
            _request_timeout=10.0,
        )

    def approve(self, plan_uuid: str, *, plan_sha256: str) -> FlightPlanSchema:
        """Approve the reviewed hash; platform authorization remains authoritative."""
        _validate_plan_sha256(plan_sha256)
        from .rest.models.flight_plan_approve_schema import FlightPlanApproveSchema

        return self._api.src_app_api_flight_plans_approve_flight_plan(
            uuid=str(self._twin.uuid),
            plan_uuid=plan_uuid,
            flight_plan_approve_schema=FlightPlanApproveSchema(plan_sha256=plan_sha256),
            _request_timeout=10.0,
        )

    def archive(self, plan_uuid: str) -> None:
        """Archive via the existing DELETE endpoint; history is preserved."""
        self._api.src_app_api_flight_plans_delete_flight_plan(
            uuid=str(self._twin.uuid),
            plan_uuid=plan_uuid,
            _request_timeout=10.0,
        )

    def mark_loaded(self, plan_uuid: str, *, plan_sha256: str) -> FlightPlanSchema:
        """Driver-only confirmation, after the aircraft acknowledges the upload."""
        _validate_plan_sha256(plan_sha256)
        from .rest.models.flight_plan_loaded_schema import FlightPlanLoadedSchema

        return self._api.src_app_api_flight_plans_mark_flight_plan_loaded(
            uuid=str(self._twin.uuid),
            plan_uuid=plan_uuid,
            flight_plan_loaded_schema=FlightPlanLoadedSchema(plan_sha256=plan_sha256),
            _request_timeout=10.0,
        )

    def export(
        self,
        plan_uuid: str,
        *,
        fmt: Literal["plan", "kml", "json"] = "plan",
        plan_sha256: str | None = None,
    ) -> bytes:
        """Read the authenticated export, optionally checking X-Plan-SHA256.

        This header identifies the canonical platform plan, not the export bytes.
        Generated REST errors propagate, just as for the other plan operations.
        """
        if plan_sha256 is not None:
            _validate_plan_sha256(plan_sha256)
        from .rest.exceptions import ApiException

        response = self._api.src_app_api_flight_plans_export_flight_plan_without_preload_content(
            uuid=str(self._twin.uuid),
            plan_uuid=plan_uuid,
            fmt=fmt,
            _request_timeout=10.0,
        )
        try:
            if response.status != 200:
                raise ApiException(status=response.status, reason=response.reason)
            if (
                plan_sha256 is not None
                and response.headers.get("X-Plan-SHA256") != plan_sha256
            ):
                raise CyberwaveError("Export does not match the reviewed plan hash")
            return bytes(response.data)
        finally:
            response.close()
            response.release_conn()
