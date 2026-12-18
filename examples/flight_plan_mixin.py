"""Offline composition: print a manifest; never connect, upload or fly."""

from pprint import pprint
from typing import TYPE_CHECKING

from drone_mixin import OfflineDrone

from cyberwave.driver import CommandOutcome, FlightPlanMixin, FlightPlanOperation

if TYPE_CHECKING:
    from cyberwave.rest.models.flight_plan_schema import FlightPlanSchema


class OfflineMissionDrone(FlightPlanMixin, OfflineDrone):
    FLIGHT_PLAN_OPERATIONS = frozenset({"load"})

    async def validate_flight_plan(
        self, plan: "FlightPlanSchema", *, operation: FlightPlanOperation
    ) -> CommandOutcome:
        return CommandOutcome.rejected(
            "Offline example has no aircraft or mission adapter"
        )

    async def execute_flight_plan(
        self, plan: "FlightPlanSchema", *, operation: FlightPlanOperation
    ) -> CommandOutcome:
        raise RuntimeError("Offline example cannot upload or execute a mission")


if __name__ == "__main__":
    pprint(OfflineMissionDrone.create().cw_driver)
