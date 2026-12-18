# Drone flight plans in the Python SDK

The SDK exposes two separate surfaces. `twin.flight_plans` manages platform
plans over the existing authenticated REST API. `FlightPlanMixin` provides
opt-in driver hooks for uploading and operating a native mission. Neither
surface implies that Parrot, DJI, PX4 or ArduPilot adapters have adopted it.
No driver is migrated by this SDK change.

## Client: manage platform plans

Flying twins expose `twin.flight_plans`. It uses the client's existing REST
configuration, authentication and generated models. REST exceptions propagate;
an HTTP failure is never returned as a valid plan or export.

```python
page = drone.flight_plans.list(status="released", limit=100, offset=0)
for summary in page.items:
    print(summary.uuid, summary.version, summary.status)
# Fetch the next page explicitly when page.has_more is true.
plan = drone.flight_plans.get(summary.uuid)
```

| Method | Return and semantics |
|---|---|
| `list(name=None, status=None, limit=100, offset=0)` | `FlightPlanPageSchema`, preserving `items`, `total`, `limit`, `offset`, `has_more`. |
| `get(plan_uuid)` | `FlightPlanSchema`, including mission, validation report, envelope and approval evidence. |
| `create(mission)` | Submit the unmodified `aerial.mission.v1` dict to platform validation. Returns the plan, including a possible `rejected` report. |
| `approve(plan_uuid, plan_sha256=...)` | Approve a reviewed identity. Backend permissions and independent approval rules apply. |
| `export(plan_uuid, fmt="plan", plan_sha256=None)` | Return bytes of an existing export: QGC `.plan`, KML or MAVLink mission-item JSON. When supplied, the hash must match `X-Plan-SHA256`. |
| `archive(plan_uuid)` | Archive through the existing DELETE endpoint; historical data is preserved. |
| `mark_loaded(plan_uuid, plan_sha256=...)` | Driver confirmation only, after a real aircraft upload ACK. It does not upload anything. |

There is no `execute()` client method or new mission command on MQTT. Approval,
export, reconnect and receipt of a retained announcement never start a mission.
`plan_sha256` identifies canonical mission + envelope + geofence, not the bytes
of an export. The SDK preserves the platform identity instead of reimplementing
its hash algorithm. REST calls have a 10-second network timeout.

Run `python examples/flight_plans_offline.py` to exercise the generated REST
serializer with fake HTTP; it makes no network requests.

## Driver: explicit native mission operations

```python
from cyberwave.driver import FlightPlanMixin, DroneMixin

class MyDrone(FlightPlanMixin, DroneMixin, MyTransport):
    FLIGHT_PLAN_OPERATIONS = frozenset({"load", "start", "pause", "resume", "cancel"})
    # Implement the required hooks from both mixins.
```

Place `FlightPlanMixin` **before** `DroneMixin`, and both before the transport
that supplies `BaseDriver`. The SDK rejects the reverse mixin order so an
ordinary stop cannot skip mission cancellation. Cooperative lifecycle overrides
must call `super()` before destroying hardware resources. Camera streaming can
be composed independently.

`FLIGHT_PLAN_OPERATIONS` is a local adapter capability set, not a second command
registry: there is no shared mission-execution wire contract to register yet.
It defaults to upload only (`{"load"}`). Execution requires `load`, `start` and
safe `cancel`; pause and resume are optional. Unsupported operations are refused
before device code. These hooks do not advertise remotely executable commands.

Two asynchronous hooks are required:

- `validate_flight_plan(plan, operation=...) -> CommandOutcome`: explicitly
  accept or refuse the full plan, including altitude reference, every item,
  optional actions, envelope and geofence constraints. Check measured link,
  flight readiness, operator permission, ownership and safe transition rules.
  Never silently drop unsupported content. Returning `None` cannot authorize
  an upload or a flight operation.
- `execute_flight_plan(plan, operation=...) -> CommandOutcome`: translate the
  original platform plan into native behavior and return the aircraft ACK.
  `load` must upload **without starting or arming**. `start`/`resume` must
  supersede competing manual setpoints safely. `cancel` must safely hold and
  tolerate control/link loss, never cut motors or depend on a REST lookup.

Hooks receive independent deep copies. They must be nonblocking, cooperate with
cancellation and finish/cancel/join native work before returning. Cancelling a
Python await does not stop a native thread or device command. The adapter needs
its own bounded native timeout, ownership arbitration and device failsafes.
`FLIGHT_PLAN_TIMEOUT_S` defaults to 30 seconds for each operation and safe cancel.
REST lookup failures, including the operation deadline expiring during a lookup,
refuse the operation without latching a control fault or cancelling an existing
mission. The lookup can be retried; manual control remains available. A failed
lookup does not authorize execution from a cached plan.
Failure to confirm `loaded` after the aircraft ACK still latches a control fault.
Timeout/adapter failure outside these lookups latches a control fault requiring
device recovery and a new driver instance. Invalid references and unsupported
requests are refusals.

### Upload and start are separate

The local API is:

```python
reference = FlightPlanReference.from_plan(approved_plan)
outcome = await driver.flight_plan_operation("load", reference)
# A separate explicitly authorized request may later call "start".
```

`FlightPlanReference` contains canonical twin/plan UUIDs, positive version and
canonical SHA256. Every non-cancel operation resolves the plan using the bound
twin's API and checks twin, ID, version, hash, approval evidence, status,
archival, current announcement selection, contract identity and finite numbers.
It rechecks the authoritative reference after asynchronous adapter validation.
It does not duplicate platform feasibility/geofence validation or compile QGC.

An aircraft upload ACK is required before `mark-loaded` is called. Confirmation
failure is returned as failure; it cannot enable start. Platform `loaded` alone
is insufficient: this driver session must have confirmed the upload. A restart
or control-mode exit clears that session proof. This is intentional because a
previous process or a manual UI confirmation cannot prove what this aircraft
currently contains. Recover/re-upload explicitly; never auto-load on reconnect.

Operations require lifecycle `ACTIVE` and a teleoperation mode. Safety cancel
can run in `NO_OP` for the locally loaded or pending reference. It interrupts
pending upload/start work instead of waiting behind its ACK and uses the cached
original plan for an engaged mission, even after supersession or REST loss.
A cancellation naming an old plan cannot interrupt work for a different plan. Stop, operation-mode exit
and shutdown cancel pending work and safely cancel an engaged mission before
parent cleanup. An ordinary stop starts manual and mission holds together;
neither waits for the other's ACK before beginning. New actuation is gated
throughout cooperative cleanup, and queued requests from the old control epoch
are rejected. Composed mixins share control faults: an unacknowledged hold in
either path prevents new manual and mission actuation. A failed mission hold
retains its identity for a safety-cancel retry, but successful retry does not
clear the latched fault. Successful explicit cancel clears the session upload
proof. Upload replacement is refused while a mission is engaged. The native adapter owns
phase-specific rules (for example whether a paused mission can resume).

The final REST recheck and device operation are not a distributed transaction.
If approval is revoked immediately afterward, the SDK cannot retroactively
prevent an aircraft action already in progress. Continuous authorization or
mission-revocation handling needs a shared backend/device contract; this patch
does not claim such a guarantee.

### Announcements and progress

The existing backend-owned `twin/{uuid}/flight_plan` topic is subscribed in all
operation modes, using the registry and configured topic prefix. A valid
announcement updates the read-only `flight_plan_reference`; malformed/cleared
state clears that advisory reference. The listener never resolves a plan,
confirms loading, uploads, arms or starts. Retained age/order is not used as
authorization; authoritative REST is checked on explicit operations.

The topic currently has no generated shared payload model. Its manifest marks
the payload as `object` and the listener parses only the existing reference
fields. No private versioned wire schema is invented here.

`read_flight_plan_progress()` is an optional local async hook, returning measured
native data or `None` for unknown. No progress publisher is registered without
a shared contract. An ACK, elapsed time and `loaded` are never flight completion.

Run `python examples/flight_plan_mixin.py` for an offline composition that only
prints the manifest. It refuses device operations and never connects or flies.

## Capability examples and compatibility

| Adapter profile | Common interface | Native responsibility |
|---|---|---|
| Stick-only drone | `DroneMixin`; omit `FlightPlanMixin` | Explicit stick units/limits and native control TTL. |
| Metric velocity drone | `DroneMixin` with metric argument specs | Frame conversion and native velocity lease. |
| Upload-only mission drone | `FlightPlanMixin`, `{"load"}` | Support or explicitly reject each item/altitude frame/constraint. |
| Native mission execution | Declare supported local operations, including safe cancel | Upload ACK, flight transitions, manual/mission arbitration and measured progress. |

QGC is a plan format/tool; MAVLink is a protocol, not a new drone subclass.
No Olympe, DJI, pymavlink or private planning dependency is added to the SDK.

Existing `FlyingTwin` methods and `twin.flight` payloads remain compatible.
Use `twin.driver.get_command_specs()` / `get_supported_commands()` for declared
commands and units, and existing `twin.telemetry` for observed state. A legacy
integration without a command catalog is not automatically disabled. Existing
`is_hovering()` reports cached operator intent, not measured flight state.
