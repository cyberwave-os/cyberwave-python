"""
Base class for Cyberwave edge nodes.

Provides common infrastructure for connecting to and communicating with the
Cyberwave platform via REST and MQTT. Extend this class to build specialized
edge nodes (AMR, video, sensor, etc.).

Example:
    from cyberwave.edge import BaseEdgeNode, EdgeNodeConfig

    class MyRobotNode(BaseEdgeNode):
        async def _setup(self) -> None:
            # Initialize your hardware
            pass

        async def _subscribe_to_commands(self) -> None:
            # Subscribe to command topics
            for twin_uuid in self._get_twin_uuids():
                self.subscribe_navigate_command(twin_uuid, self.handle_nav)

        async def _cleanup(self) -> None:
            # Release resources
            pass

        def _build_health_status(self) -> dict:
            return {"robot_status": "operational"}

    if __name__ == "__main__":
        import asyncio
        node = MyRobotNode(EdgeNodeConfig.from_env())
        asyncio.run(node.run())
"""

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional

from cyberwave.constants import (
    EDGE_STATE_SOURCE_TYPES,
    SOURCE_TYPE_EDGE,
    SOURCE_TYPE_EDIT,
    SOURCE_TYPE_TELE,
)
from cyberwave.edge.config import EdgeNodeConfig
from cyberwave.edge.health import known_source_type
from cyberwave.encoding_contracts import to_json
from cyberwave.telemetry_payloads_contracts import (
    NavigationStatusPayload,
    TwinEdgeHealthPayload,
    TwinJointStatesPayload,
    TwinPositionPayload,
    TwinRotationPayload,
)

# Command origins, not runtime states: the backend refuses either one on a
# physical navigation action and accepts no source at all, which is what a
# node configured this way sent before navigation status carried one. So its
# status goes out without a source rather than being dropped, and it still
# cannot move a simulated action, which needs ``sim``/``sim_tele``.
_NAV_STATUS_UNSTAMPED_SOURCE_TYPES = frozenset({SOURCE_TYPE_TELE, SOURCE_TYPE_EDIT})

logger = logging.getLogger(__name__)


class BaseEdgeNode(ABC):
    """
    Abstract base class for Cyberwave edge nodes.

    Provides:
    - Cyberwave client (REST + MQTT) connection
    - Twin discovery from edge device registration
    - Periodic health status publishing
    - MQTT publishing helpers (position, status, events)
    - Graceful shutdown handling

    Subclasses must implement:
    - _setup(): Node-specific initialization (hardware, sensors, etc.)
    - _subscribe_to_commands(): Subscribe to MQTT command topics
    - _cleanup(): Node-specific cleanup on shutdown
    - _build_health_status(): Return node-specific health data
    """

    def __init__(self, config: EdgeNodeConfig):
        """
        Initialize the edge node.

        Args:
            config: Configuration for the edge node (can load from env vars)
        """
        self.config = config
        self.running = False
        self.client: Optional[Any] = None  # Cyberwave client instance
        self._health_task: Optional[asyncio.Task] = None
        self._discovered_twins: List[Dict[str, Any]] = []
        self._start_time: float = 0

    # =========================================================================
    # Lifecycle
    # =========================================================================

    async def run(self) -> None:
        """
        Run the edge node (main entry point).

        Connects to Cyberwave, initializes the node, subscribes to commands,
        and runs until shutdown is requested.
        """
        self.config.validate()
        self.running = True
        self._start_time = time.time()

        try:
            await self._connect()
            await self._setup()
            await self._subscribe_to_commands()

            # Start health publishing
            self._health_task = asyncio.create_task(self._health_loop())

            logger.info(f"Edge node {self.config.edge_uuid} running")
            await self._main_loop()

        except Exception as e:
            logger.error(f"Edge node error: {e}", exc_info=True)
            raise
        finally:
            await self.shutdown()

    async def shutdown(self) -> None:
        """Gracefully shutdown the edge node."""
        logger.info(f"Shutting down edge node {self.config.edge_uuid}")
        self.running = False

        if self._health_task:
            self._health_task.cancel()
            try:
                await self._health_task
            except asyncio.CancelledError:
                pass

        await self._cleanup()

        if self.client:
            self.client.disconnect()

    async def _connect(self) -> None:
        """Connect to the Cyberwave backend (REST + MQTT)."""
        from cyberwave import Cyberwave

        self.client = Cyberwave(
            base_url=self.config.cyberwave_base_url,
            mqtt_host=self.config.mqtt_host,
            mqtt_port=self.config.mqtt_port,
            mqtt_username=self.config.mqtt_username,
            api_key=self.config.cyberwave_api_key,
            topic_prefix=self.config.topic_prefix,
            source_type=self.config.source_type,
        )
        self.client.mqtt.connect()
        logger.info(f"Connected to Cyberwave at {self.config.cyberwave_base_url}")

    async def _main_loop(self) -> None:
        """
        Main loop. Override for custom behavior.

        Default implementation runs until self.running is False.
        """
        while self.running:
            await asyncio.sleep(1)

    async def _health_loop(self) -> None:
        """Publish health status at configured interval."""
        while self.running:
            await asyncio.sleep(self.config.health_publish_interval)
            try:
                health = self._build_health_status()
                for twin_uuid in self._get_twin_uuids():
                    self.publish_health(twin_uuid, health)
            except Exception as e:
                logger.warning(f"Failed to publish health: {e}")

    # =========================================================================
    # Abstract methods - must be implemented by subclasses
    # =========================================================================

    @abstractmethod
    async def _setup(self) -> None:
        """
        Node-specific setup.

        Called after connecting to Cyberwave. Initialize hardware, load
        adapters, discover twins, etc.
        """
        pass

    @abstractmethod
    async def _subscribe_to_commands(self) -> None:
        """
        Subscribe to MQTT command topics.

        Use the helper methods like subscribe_navigate_command() or
        subscribe directly via self.client.mqtt.subscribe().
        """
        pass

    @abstractmethod
    async def _cleanup(self) -> None:
        """
        Node-specific cleanup on shutdown.

        Stop streams, release hardware, close connections.
        """
        pass

    @abstractmethod
    def _build_health_status(self) -> Dict[str, Any]:
        """
        Build node-specific health status.

        Returns:
            Dictionary with health information specific to this node type.
        """
        pass

    # =========================================================================
    # MQTT Publishing Helpers
    # =========================================================================

    def _configured_source_type(self) -> str:
        """The configured ``SOURCE_TYPE``, normalised for stamping.

        An unknown value (a typo in the env var) falls back to ``edge`` with a
        one-time warning, because provenance labelling must not stop this node
        publishing. Only the configured value goes through here: a
        ``source_type`` a caller passes explicitly is code, so the payload
        model validates it as given and a typo there raises.
        """
        return known_source_type(self.config.source_type)

    def publish_position(
        self,
        twin_uuid: str,
        position: Dict[str, float],
        rotation: Optional[Dict[str, float]] = None,
        source_type: Optional[str] = None,
    ) -> None:
        """
        Publish position update for a twin.

        Args:
            twin_uuid: UUID of the twin
            position: Position with x, y, z keys
            rotation: Optional quaternion with w, x, y, z keys
            source_type: Override source type. An explicit value is
                validated, not normalised, so an unknown one raises. Defaults
                to the configured SOURCE_TYPE, which is normalised: an unknown
                value falls back to "edge" with a warning.
        """
        if not self.client:
            return

        source = source_type or self._configured_source_type()
        prefix = self.client.mqtt.topic_prefix

        self.client.mqtt.publish(
            f"{prefix}cyberwave/twin/{twin_uuid}/position",
            to_json(
                TwinPositionPayload(
                    position=position, source_type=source, timestamp=time.time()
                )
            ),
        )

        if rotation:
            self.client.mqtt.publish(
                f"{prefix}cyberwave/twin/{twin_uuid}/rotation",
                to_json(
                    TwinRotationPayload(
                        rotation=rotation, source_type=source, timestamp=time.time()
                    )
                ),
            )

    def publish_joint_states(
        self,
        twin_uuid: str,
        joint_states: Dict[str, float],
        source_type: Optional[str] = None,
    ) -> None:
        """
        Publish joint states for a twin.

        Args:
            twin_uuid: UUID of the twin
            joint_states: Dict mapping joint names to positions (radians)
            source_type: Override source type. An explicit value is
                validated, not normalised, so an unknown one raises. Defaults
                to the configured SOURCE_TYPE, which is normalised: an unknown
                value falls back to "edge" with a warning.
        """
        if not self.client:
            return

        source = source_type or self._configured_source_type()
        prefix = self.client.mqtt.topic_prefix

        self.client.mqtt.publish(
            f"{prefix}cyberwave/twin/{twin_uuid}/joint_states",
            to_json(
                TwinJointStatesPayload(
                    joint_states=joint_states,
                    source_type=source,
                    timestamp=time.time(),
                )
            ),
        )

    def publish_nav_status(
        self,
        twin_uuid: str,
        action_id: str,
        status: str,
        message: Optional[str] = None,
        progress: Optional[float] = None,
    ) -> None:
        """
        Publish navigation status.

        Args:
            twin_uuid: UUID of the twin
            action_id: Action ID for tracking
            status: Status (queued, running, completed, failed, cancelled)
            message: Optional status message
            progress: Optional progress percentage (0-100)
        """
        if not self.client:
            return

        prefix = self.client.mqtt.topic_prefix
        # The backend lets only ``edge`` (or no source at all) move a physical
        # navigation action, and only ``sim``/``sim_tele`` move a simulated one.
        # So the leader/follower hardware roles report as ``edge``, and an
        # unknown value falls back to ``edge`` the way the heartbeat's does,
        # rather than getting this node's status silently dropped.
        source_type = self._configured_source_type()
        if source_type in EDGE_STATE_SOURCE_TYPES:
            source_type = SOURCE_TYPE_EDGE
        self.client.mqtt.publish(
            f"{prefix}cyberwave/twin/{twin_uuid}/navigate/status",
            to_json(
                NavigationStatusPayload(
                    action_id=action_id,
                    status=status,
                    timestamp=time.time(),
                    # Provenance, as on this node's pose and joint publishes:
                    # without it a consumer has to guess the origin from the topic.
                    source_type=(
                        None
                        if source_type in _NAV_STATUS_UNSTAMPED_SOURCE_TYPES
                        else source_type
                    ),
                    message=message or None,
                    progress=progress,
                )
            ),
        )

    def publish_health(self, twin_uuid: str, health_data: Dict[str, Any]) -> None:
        """
        Publish health status for a twin.

        Args:
            twin_uuid: UUID of the twin
            health_data: Health status data
        """
        if not self.client:
            return

        prefix = self.client.mqtt.topic_prefix
        now = time.time()
        # The field names ``EdgeHealthCheck.build_payload`` uses and the
        # backend's ``TwinEdgeHealthPayload`` declares. ``type`` above all: the
        # frontend's edge_health hooks drop a message without it.
        payload = to_json(
            TwinEdgeHealthPayload.model_validate(
                {
                    **health_data,
                    "type": "edge_health",
                    # Provenance of the heartbeat. The payload is stored as-is, so
                    # without this a stored edge_health row cannot tell a simulated
                    # node from hardware. After ``**health_data`` so the configured
                    # value wins (same rule as EdgeHealthCheck.build_payload).
                    "source_type": self._configured_source_type(),
                    "edge_id": self.config.edge_uuid,
                    "twin_uuid": twin_uuid,
                    "timestamp": now,
                    "uptime_seconds": round(now - self._start_time, 1),
                }
            )
        )

        self.client.mqtt.publish(
            f"{prefix}cyberwave/twin/{twin_uuid}/edge_health", payload
        )

    def publish_event(
        self, twin_uuid: str, event_type: str, data: Dict[str, Any]
    ) -> None:
        """
        Publish a business event.

        Args:
            twin_uuid: UUID of the twin
            event_type: Type of event (e.g., "object_detected", "task_completed")
            data: Event data
        """
        if not self.client:
            return

        prefix = self.client.mqtt.topic_prefix
        self.client.mqtt.publish(
            f"{prefix}cyberwave/twin/{twin_uuid}/event",
            {
                "event_type": event_type,
                "source": "edge_node",
                "data": data,
                "timestamp": time.time(),
            },
        )

    def publish_map_update(
        self,
        twin_uuid: str,
        pointcloud: List[List[float]],
        map_type: str = "point_cloud",
        resolution: float = 0.05,
    ) -> None:
        """
        Publish map update for a twin.

        Args:
            twin_uuid: UUID of the twin
            pointcloud: List of [x, y, z, r, g, b] points
            map_type: Type of map (point_cloud or occupancy_grid)
            resolution: Map resolution in meters
        """
        if not self.client:
            return

        prefix = self.client.mqtt.topic_prefix
        self.client.mqtt.publish(
            f"{prefix}cyberwave/twin/{twin_uuid}/map_update",
            {
                "pointcloud": pointcloud,
                "map_type": map_type,
                "resolution": resolution,
                "timestamp": time.time(),
            },
        )

    def publish_gps(
        self,
        twin_uuid: str,
        latitude: float,
        longitude: float,
        altitude: Optional[float] = None,
        *,
        satellite_count: Optional[int] = None,
        signal_level: Optional[int] = None,
        compass_heading: Optional[float] = None,
        horizontal_accuracy: Optional[float] = None,
        vertical_accuracy: Optional[float] = None,
        fix_type: Optional[str] = None,
    ) -> None:
        """
        Publish raw GPS data for a twin.

        Args:
            twin_uuid: UUID of the twin
            latitude: WGS-84 latitude in decimal degrees
            longitude: WGS-84 longitude in decimal degrees
            altitude: Altitude in meters; None, the default, when the receiver
                reports none. It is then left out: absent is not zero.
            satellite_count: Number of satellites used in fix
            signal_level: GPS signal quality level
            compass_heading: Compass heading in degrees (0-360)
            horizontal_accuracy: Horizontal accuracy estimate in meters
            vertical_accuracy: Vertical accuracy estimate in meters
            fix_type: Fix type (e.g. '3d', 'rtk_fixed')
        """
        if not self.client:
            return

        self.client.mqtt.update_twin_gps(
            twin_uuid,
            latitude=latitude,
            longitude=longitude,
            altitude=altitude,
            satellite_count=satellite_count,
            signal_level=signal_level,
            compass_heading=compass_heading,
            horizontal_accuracy=horizontal_accuracy,
            vertical_accuracy=vertical_accuracy,
            fix_type=fix_type,
            source_type=self._configured_source_type(),
        )

    def publish_telemetry(
        self,
        twin_uuid: str,
        telemetry_type: str,
        data: Dict[str, Any],
    ) -> None:
        """
        Publish telemetry data (battery, errors, diagnostics, etc.).

        Args:
            twin_uuid: UUID of the twin
            telemetry_type: Type of telemetry (battery, error, diagnostic, etc.)
            data: Telemetry payload
        """
        if not self.client:
            return

        prefix = self.client.mqtt.topic_prefix
        self.client.mqtt.publish(
            f"{prefix}cyberwave/twin/{twin_uuid}/telemetry",
            {
                "telemetry_type": telemetry_type,
                "data": data,
                "source_type": self._configured_source_type(),
                "timestamp": time.time(),
            },
        )

    def publish_mission_status(
        self,
        twin_uuid: str,
        mission_execution_uuid: str,
        status: str,
        current_step: int,
        message: Optional[str] = None,
        result: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Publish mission execution status update.

        Args:
            twin_uuid: UUID of the twin
            mission_execution_uuid: UUID of the mission execution
            status: Status (queued, running, completed, failed, cancelled)
            current_step: Current step index (0-indexed)
            message: Optional status message
            result: Optional result data
        """
        if not self.client:
            return

        prefix = self.client.mqtt.topic_prefix
        payload: Dict[str, Any] = {
            "mission_execution_uuid": mission_execution_uuid,
            "status": status,
            "current_step": current_step,
            "timestamp": time.time(),
        }
        if message:
            payload["message"] = message
        if result:
            payload["result"] = result

        self.client.mqtt.publish(
            f"{prefix}cyberwave/twin/{twin_uuid}/mission/status",
            payload,
        )

    # =========================================================================
    # MQTT Subscription Helpers
    # =========================================================================

    def subscribe_navigate_command(
        self, twin_uuid: str, handler: Callable[[Dict[str, Any]], None]
    ) -> None:
        """
        Subscribe to navigation commands for a twin.

        Args:
            twin_uuid: UUID of the twin
            handler: Callback function receiving command data
        """
        if not self.client:
            return

        prefix = self.client.mqtt.topic_prefix
        topic = f"{prefix}cyberwave/twin/{twin_uuid}/navigate/command"
        self.client.mqtt.subscribe(topic, handler)
        logger.info(f"Subscribed to navigate/command for twin {twin_uuid}")

    def subscribe_motion_command(
        self, twin_uuid: str, handler: Callable[[Dict[str, Any]], None]
    ) -> None:
        """
        Subscribe to motion commands for a twin.

        Args:
            twin_uuid: UUID of the twin
            handler: Callback function receiving command data
        """
        if not self.client:
            return

        prefix = self.client.mqtt.topic_prefix
        topic = f"{prefix}cyberwave/twin/{twin_uuid}/motion/command"
        self.client.mqtt.subscribe(topic, handler)
        logger.info(f"Subscribed to motion/command for twin {twin_uuid}")

    def subscribe_mission_command(
        self, twin_uuid: str, handler: Callable[[Dict[str, Any]], None]
    ) -> None:
        """
        Subscribe to mission commands for a twin.

        Args:
            twin_uuid: UUID of the twin
            handler: Callback function receiving mission command data
        """
        if not self.client:
            return

        prefix = self.client.mqtt.topic_prefix
        topic = f"{prefix}cyberwave/twin/{twin_uuid}/mission/command"
        self.client.mqtt.subscribe(topic, handler)
        logger.info(f"Subscribed to mission/command for twin {twin_uuid}")

    # =========================================================================
    # Twin Discovery
    # =========================================================================

    def _get_twin_uuids(self) -> List[str]:
        """
        Get list of twin UUIDs this node serves.

        Returns:
            List of twin UUIDs (from discovery or config)
        """
        uuids = [
            t.get("twin_uuid") for t in self._discovered_twins if t.get("twin_uuid")
        ]
        if not uuids and self.config.twin_uuid:
            uuids = [self.config.twin_uuid]
        return uuids

    async def _discover_twins(self) -> List[Dict[str, Any]]:
        """
        Discover twins paired to this edge device.

        Uses the REST API to find twins associated with this edge UUID.

        Returns:
            List of twin info dictionaries
        """
        if not self.client or not self.config.edge_uuid:
            return []

        try:
            # Query edge device to get paired twins
            edge = self.client.get_edge(self.config.edge_uuid)
            if edge and edge.get("twins"):
                self._discovered_twins = [
                    {"twin_uuid": t.get("uuid"), "name": t.get("name")}
                    for t in edge.get("twins", [])
                ]
            logger.info(f"Discovered {len(self._discovered_twins)} twins")
            return self._discovered_twins
        except Exception as e:
            logger.warning(f"Failed to discover twins: {e}")
            return []
