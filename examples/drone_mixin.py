"""Offline drone-mixin declaration example; prints a manifest, never flies."""

from pprint import pprint

from cyberwave.driver import (
    BaseDriver,
    CommandArgs,
    CommandOutcome,
    DroneCommand,
    DroneMixin,
)


class OfflineTransport(BaseDriver):
    """No network, device or worker is started by constructing this example."""

    REGISTRY_ID = "example/offline-drone"

    @classmethod
    def create(cls):
        return cls(None, auto_register_interface=False)

    async def on_configure(self):
        pass

    async def on_connect_to_device(self):
        pass

    async def on_register_callbacks(self):
        pass

    async def on_activate(self):
        pass

    async def on_shutdown(self):
        pass


class OfflineDrone(DroneMixin, OfflineTransport):
    DRONE_COMMANDS = (CommandArgs("takeoff"), CommandArgs("land"))

    async def validate_drone_command(self, command: DroneCommand) -> CommandOutcome:
        # A real adapter checks its link, measured flight state and permissions.
        return CommandOutcome.rejected("Offline example has no connected aircraft")

    async def execute_drone_command(self, command: DroneCommand) -> CommandOutcome:
        raise RuntimeError("Offline example cannot actuate a device")

    async def stop_drone(self, *, reason: str) -> CommandOutcome:
        return CommandOutcome.accept()  # Nothing is connected or moving.


if __name__ == "__main__":
    pprint(OfflineDrone.create().cw_driver)
