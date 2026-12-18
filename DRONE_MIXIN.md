# Drone driver interface

`DroneMixin` is an opt-in **driver SDK** component. It declares capabilities,
dispatches commands and publishes existing telemetry payloads. It contains no
Parrot, DJI, MAVLink or QGroundControl implementation. `twin.flight` is the
separate **client SDK** handle that sends requests to a driver.

Existing drivers and client methods are unchanged. Flight-plan management and
`FlightPlanMixin` are separate increments.

## Compose and declare

```python
from cyberwave.driver import CommandArg, CommandArgs, DroneMixin

class MyDrone(DroneMixin, MyDeviceTransport):
    DRONE_COMMANDS = (
        CommandArgs("takeoff"),  # Native takeoff; no altitude is promised.
        CommandArgs("land"),
        CommandArgs("move_forward", continuous=True, args=(
            CommandArg("linear_x", type="number", unit="m/s",
                       required=True, minimum=0, maximum=2),
        )),
    )
```

`MyDeviceTransport` supplies the normal `BaseDriver` lifecycle. Implement the
three required asynchronous hooks, each returning `CommandOutcome`:

| Hook | Responsibility |
|---|---|
| `validate_drone_command(command)` | Check the link, measured readiness, flight-transition rules, control ownership and operator permission. Return an explicit `CommandOutcome`: accepted allows execution; any other outcome refuses it. |
| `execute_drone_command(command)` | Translate the validated request to the device. Return its ACK as `CommandOutcome`; ACK does not mean that a flight manoeuvre has completed. |
| `stop_drone(reason=...)` | Cancel movement and place the aircraft in the appropriate safe hold. Preserve the manufacturer's handling of landing and other critical flight phases. Never implement ordinary stop as motor cutoff. |

All hooks must be nonblocking and cooperate with cancellation. A thread or native
SDK operation does not stop when its Python await is cancelled: the adapter must
join/cancel native work before returning, so it cannot actuate after stop or
device teardown. Device work must have its own bounded timeout.

Put `DroneMixin` before the transport/base in the MRO. It can also compose with
`CameraStreamMixin`. Overrides of `define_interface`, `on_tick`,
`on_exit_operation` and `on_shutdown` must call `super()`; run the cooperative
shutdown **before** destroying hardware resources. Partial startup and repeated
shutdown must remain safe.

Run `python examples/drone_mixin.py` for an offline manifest-only example. It
does not call `run()`, connect to Cyberwave, arm an aircraft or send flight commands.

## Capabilities and units

`DRONE_COMMANDS` uses the existing `CommandArgs`/`CommandArg` registry. There is
no parallel capability catalog or vendor selector. Only declared commands are
advertised. Arguments must have explicit types; physical numeric arguments
should declare their units and bounds. Unknown arguments are rejected. The
frontend's `client_request_id` is accepted as transport metadata and is not sent
to the device hook as an actuation argument.

`DroneCommand.spec` is the declared command, `data` is an isolated mapping of
validated arguments and `valid_until` is a **monotonic** deadline. Omitted
arguments remain omitted: the mixin does not manufacture defaults, altitude or
zero-axis values. The adapter may interpret its documented native defaults.

The mixin performs **no** conversion between stick percentage, normalized stick,
metres, m/s or radians. A stick-only adapter must declare its stick argument;
it must not accept `linear_x` in m/s and treat it as stick percentage. Similarly,
a distance request is not a velocity request. Use the existing coordinate and
geometry conventions for telemetry and any adapter-specific conversion.

`hover`, RTH, arming, gimbal or emergency commands exist only when explicitly
declared and implemented. A discrete flight transition must clear or supersede
active manual setpoints in the device adapter before it changes flight phase.
Declaring a name does not provide the device implementation.

## Operation, stop and timeout

- Commands require lifecycle `ACTIVE` and an SDK teleoperation mode. Telemetry
  remains available in `NO_OP`.
- `DRONE_SOURCE_TYPE` defaults to `edge`: only `source_type: tele` may actuate.
  An explicit `sim` driver accepts only `sim_tele`. Missing sources, feedback
  echoes and edit/simulation requests cannot actuate a hardware driver.
- Commands need a finite Unix timestamp, at most `DRONE_COMMAND_MAX_AGE_S`
  old (default 1 second), with at most 0.5 seconds of future clock skew.
- Device ACK waits are bounded by `DRONE_COMMAND_TIMEOUT_S` (default 5 seconds).
  Continuous-command waits are also bounded by their manual lease.
- Continuous requests carry a lease of at most `DRONE_MANUAL_TIMEOUT_S`
  (default 350 ms). **The adapter must enforce this deadline on the device**,
  including when the Python loop stalls or the process disappears. It must
  expire independent axes/setpoints independently when it combines requests.
- The SDK tick watchdog additionally holds when a continuous request expires.
  It clears all tracked manual requests; a still-held key must refresh them.
- Key-release `stop` holds without switching out of teleoperation. Control-mode
  exit and shutdown cancel pending requests and hold before parent cleanup.
  Requests already queued before a stop are rejected.
- A failed hold latches a control fault: further actuation is refused for that
  driver instance, while telemetry can continue. Recover the device and restart
  the driver; the mixin does not silently reset a fault.

The adapter's required validation hook owns aircraft-specific readiness,
authorization and safe flight transitions. The mixin's mode/source checks are
not a replacement for platform grants, command-signature policy or native
failsafes. Those policies are not changed by adopting the mixin.

Use `current_command()` inside hooks when the existing MQTT request context is
needed. The registry's MQTT v5 response mechanism publishes returned outcomes.
MQTT 3.1.1 requests remain fire-and-forget; no new status-echo protocol is added.

## Telemetry

Call `update_drone_telemetry(topic, payload)` with the platform's existing wire
payload. Pass `None` to clear a channel, including after link loss. Samples are
copied and published by the existing registry; no second MQTT client or polling
thread is created.

| Topic suffix | Publish cap | Maximum sample age |
|---|---:|---:|
| `flight_state` | 1 Hz | 2 s |
| `flight_controller` | 1 Hz | 2 s |
| `battery/status` | 0.1 Hz | 20 s |
| `gps` | 1 Hz | 2 s |
| `position` | 5 Hz | 1 s |
| `rotation` | 5 Hz | 1 s |

The effective rate cannot exceed `BaseDriver.TICK_RATE_HZ`. Missing channels
publish nothing. The mixin checks source, finite numeric values and measured
timestamps, and expires both old measurements and old cache entries without
restamping them. The adapter remains responsible for each topic's complete
payload contract, frame, units, origin/session and the validity of the measured
fields. No odometry, GPS fix or calibration is synthesized by the mixin.

```python
driver.update_drone_telemetry("battery/status", {
    "source_type": "edge",
    "timestamp": measured_at_unix_seconds,
    "percentage": measured_percentage,
})
driver.update_drone_telemetry("gps", None)  # Receiver/link unavailable.
```

The fake-device conformance tests cover stick and velocity profiles, sources,
mode/lifecycle gating, stop preemption, cancellation, watchdogs, timeout and
stale telemetry. These establish interface behaviour, not hardware support or
flight validation for a manufacturer.
