"""Cloud Playground client for the Cyberwave ``/api/v1/mlmodels`` API.

Exposed as ``cw.models.playground`` on the :class:`~cyberwave.client.Cyberwave`
client — a callable that returns a :class:`PlaygroundHandle` bound to a specific
model.

Example::

    import cyberwave as cw

    client = cw.Cyberwave(api_key="...")
    handle = client.models.playground("acme/models/gemini-robotics-er")

    result = handle.run(
        image="scene.jpg",
        prompt="cups",
        structured_task="detect_points",
    )
    handle.save_annotated_image("scene.jpg", "out.png")

The handle resolves the slug / UUID lazily on the first :meth:`PlaygroundHandle.run`
call so that constructing a handle carries zero network cost.

Types used
----------
All request/response types come from the generated ``cyberwave.rest`` layer:

* :class:`~cyberwave.rest.MLModelSchema` — catalog entry
* :class:`~cyberwave.rest.MLModelRunSchema` — run payload
* :class:`~cyberwave.rest.MLModelRunResultSchema` — synchronous result (HTTP 200)
* :class:`~cyberwave.rest.MLModelRunQueuedSchema` — async result (HTTP 202)

Structured actions
------------------
The local catalog of playground structured-task ids is defined here as
:data:`STRUCTURED_ACTIONS` and :class:`StructuredAction`. The authoritative list
lives on the backend; use :meth:`PlaygroundHandle.actions` to access the local
mirror without an API call.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import numbers
import os
import uuid as _uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from cyberwave.image import ImageSource
    from cyberwave.rest import (
        MLModelRunQueuedSchema,
        MLModelRunResultSchema,
        MLModelSchema,
    )
    from cyberwave.rest.api.default_api import DefaultApi

logger = logging.getLogger(__name__)

# Generated task-aware workers check this before attempting network execution.
TYPED_MODEL_RUN_VERSION = 1

#: Largest image the SDK uploads as-is. Bigger images it encodes (``image=`` and
#: ``frames``) are re-encoded as JPEG, then downscaled, until they fit.
MAX_IMAGE_BYTES = 1024 * 1024

#: Body cap of ``POST /mlmodels/{uuid}/run``: the 32 MiB Cloud Run request
#: ceiling, mirrored by the backend's ``DATA_UPLOAD_MAX_MEMORY_SIZE``.
MAX_RUN_REQUEST_BYTES = 32 * 1024 * 1024

# Never downscale below this longest side; a smaller image stops being useful.
_MIN_COMPRESSED_SIDE = 256

# Pillow modes of 8-bit colour / greyscale pictures, the only ones compressed.
_PICTURE_MODES = frozenset(
    {"RGB", "RGBA", "RGBX", "RGBa", "L", "LA", "La", "P", "PA", "CMYK", "YCbCr"}
)


# ---------------------------------------------------------------------------
# Structured-action catalog (local mirror)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StructuredAction:
    """Slim descriptor of a playground structured task.

    The authoritative list and prompt templates live on the backend.
    This local mirror exists for autocomplete and docstring help only.
    """

    id: str
    label: str
    description: str
    output_format: str
    requires_image: bool = True


STRUCTURED_ACTIONS: tuple[StructuredAction, ...] = (
    StructuredAction(
        id="free",
        label="Free prompt",
        description="Pass the user prompt through unchanged.",
        output_format="text",
        requires_image=False,
    ),
    StructuredAction(
        id="choose_embodied_action",
        label="Choose embodied action",
        description="Propose one available operation; execution requires runtime validation.",
        output_format="json",
    ),
    StructuredAction(
        id="caption",
        label="Caption / describe",
        description="Describe the input image in one concise sentence.",
        output_format="text",
    ),
    StructuredAction(
        id="detect_points",
        label="Detect points",
        description="Per-object 2D points ([y, x] normalized to 0-1000).",
        output_format="points",
    ),
    StructuredAction(
        id="detect_boxes",
        label="Detect bounding boxes",
        description="Per-object axis-aligned boxes ([ymin, xmin, ymax, xmax] normalized to 0-1000).",
        output_format="boxes",
    ),
    StructuredAction(
        id="segment",
        label="Segment",
        description="Per-object segmentation masks (box + base64 PNG cut-out).",
        output_format="masks",
    ),
    StructuredAction(
        id="point_trajectory",
        label="Predict image-plane trajectory",
        description="Ordered 2D waypoints matching the detect_points shape.",
        output_format="trajectory",
    ),
    StructuredAction(
        id="plan_steps",
        label="Plan steps",
        description="Decompose a goal into an ordered list of sub-tasks.",
        output_format="plan_steps",
        requires_image=False,
    ),
    StructuredAction(
        id="detect_objects_3d",
        label="Detect objects in 3D",
        description="Metric-3D detections (label + pose + size in the camera frame).",
        output_format="detections_3d",
    ),
    StructuredAction(
        id="predict_grasps",
        label="Predict grasps",
        description="Ranked parallel-jaw grasps (pose + width + score).",
        output_format="grasps",
    ),
    StructuredAction(
        id="detect_relations",
        label="Detect spatial relations (scene graph)",
        description="Scene graph of visible objects as subject / predicate / object triples.",
        output_format="relations",
    ),
)

_ACTIONS_BY_ID: dict[str, StructuredAction] = {a.id: a for a in STRUCTURED_ACTIONS}


def get_action(task_id: str) -> StructuredAction | None:
    """Return the catalog entry for ``task_id``, or ``None`` if unknown."""
    return _ACTIONS_BY_ID.get(task_id)


def list_actions() -> list[StructuredAction]:
    """Return the catalog in declaration order."""
    return list(STRUCTURED_ACTIONS)


# Retained so the deprecated ``cyberwave.mlmodels`` alias and existing imports
# keep resolving. Prefer the public names above.
_get_action = get_action
_list_actions = list_actions


# ---------------------------------------------------------------------------
# PlaygroundHandle
# ---------------------------------------------------------------------------


class PlaygroundHandle:
    """A handle bound to a single model for cloud playground inference.

    Constructed via :meth:`PlaygroundClient.__call__` — do not instantiate
    directly::

        handle = cw.models.playground("acme/models/gemini-robotics-er")
        result = handle.run(image="scene.jpg", prompt="cups")

    Resolution (slug/UUID → ``MLModelSchema``) is lazy: the first call to
    :meth:`run` or :meth:`resolve` performs the lookup and caches the result
    on the handle. Passing an ``MLModelSchema`` directly skips the round-trip.
    """

    def __init__(
        self,
        model_ref: str | MLModelSchema,
        api: DefaultApi,
    ) -> None:
        self._model_ref = model_ref
        self._api = api
        self._resolved: MLModelSchema | None = (
            model_ref if not isinstance(model_ref, str) else None
        )
        self._last_result: MLModelRunResultSchema | MLModelRunQueuedSchema | None = None

    # ------------------------------------------------------------------
    # Resolution
    # ------------------------------------------------------------------

    def resolve(self) -> MLModelSchema:
        """Resolve and return the :class:`~cyberwave.rest.MLModelSchema` entry.

        Cached after the first call — subsequent calls return the same object
        without a network round-trip.
        """
        if self._resolved is not None:
            return self._resolved
        ref = self._model_ref
        if not isinstance(ref, str) or not ref.strip():
            raise ValueError("model_ref must be a non-empty string or MLModelSchema")
        if _looks_like_uuid(ref):
            self._resolved = self._api.src_app_api_mlmodels_get_mlmodel(ref)
        else:
            self._resolved = self._api.src_app_api_mlmodels_get_mlmodel_by_slug(ref)
        return self._resolved

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    def actions(self) -> list[StructuredAction]:
        """Return the local mirror of the playground structured-action catalog.

        No API call — uses the bundled catalog. For the live server-side catalog
        call ``cw.api.src_app_api_mlmodels_list_structured_actions()`` directly.
        """
        return list_actions()

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def run(
        self,
        *,
        prompt: str | None = None,
        image: ImageSource | None = None,
        image_url: str | None = None,
        image_base64: str | None = None,
        audio_base64: str | None = None,
        audio_url: str | None = None,
        structured_task: str | None = None,
        task_contract: dict[str, Any] | None = None,
        expected_model_updated_at: str | None = None,
        twin_uuid: str | None = None,
        params: dict[str, Any] | None = None,
        frames: Sequence[Any] | None = None,
        depth_base64: str | None = None,
        camera_intrinsics: dict[str, Any] | None = None,
        camera_pose: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> MLModelRunResultSchema | MLModelRunQueuedSchema:
        """Execute a run against the bound model.

        Uses authenticated, credit-gated model execution: ``/run`` for ordinary
        calls, or ``/run-task`` when a reviewed task contract is supplied.

        ``POST /mlmodels/{uuid}/playground/run`` is deliberately not reachable
        from the SDK. It backs the in-app catalog try-it surface: unauthenticated,
        metered against playground quota rather than credits, and browser-only
        server-side (it rejects callers that send no ``Origin``). Routing SDK
        traffic there would bypass credit gating and 403 in any case.

        Note that no SDK release ever reached it: this function used to default
        to the playground path, but ``invoke_mlmodel_run`` was handed the
        ``DefaultApi`` facade rather than its ``ApiClient``, so every run raised
        ``AttributeError`` before the first byte went over the wire. See
        ``tests/test_playground_invoke_run.py``.

        Args:
            prompt: User-facing prompt.
            image: File path, bytes, file-like, or PIL image — encoded to
                base64 automatically. Images over 1 MiB are re-encoded as JPEG
                (and downscaled if needed) to fit, see :data:`MAX_IMAGE_BYTES`.
                This applies to every call, typed tasks included: Gemini's
                spatial outputs (points, boxes) are normalized to 0-1000 and
                unaffected, but any pixel-space output refers to the uploaded
                image. Pass ``image_base64`` to send exact bytes instead.
            image_url: URL the backend can fetch (alternative to ``image``).
            image_base64: Already-encoded base64 payload (rarely needed).
            audio_base64: Base64-encoded audio bytes (raw PCM or WAV).
            audio_url: URL the backend can fetch (alternative to ``audio_base64``).
            structured_task: Hint for provider-specific prompt building.
                See :data:`STRUCTURED_ACTIONS` for valid ids.
            task_contract: Reviewed native task requirement. Uses the authenticated
                ``/run-task`` operation and requires synchronous validated output.
            expected_model_updated_at: Exact catalog revision reviewed with the task.
            twin_uuid: Reserved for VLA playground runs.
            params: Extra provider-specific parameters forwarded verbatim.
            frames: Ordered images sent to the model in one request, after
                the primary image (or starting at ``frames[0]`` without one).
                Each item is a file path, bytes, file-like, PIL image, an
                ``http(s)``/``data:`` image URL, or a dict with one of
                ``image`` / ``image_url`` / ``image_base64`` plus optional
                ``camera_id`` and ``timestamp`` (integer ms on any epoch kept
                consistent within the call; the model sees each time as the
                offset from the first timestamped frame). Local images are encoded for you and, like
                ``image``, compressed to at most 1 MiB each; pre-encoded
                ``image_base64`` and URLs are sent as given. The whole request
                must stay under 32 MiB (:data:`MAX_RUN_REQUEST_BYTES`). The
                server caps a call at the model's ``max_input_images`` (at
                most 8 images in total); a model that declares none takes one
                image. Gemini, OpenAI and OpenRouter vision models can accept
                multiple images, other models reject them.
            depth_base64: Optional 16-bit PNG depth map aligned to the
                primary frame.
            camera_intrinsics: Pinhole intrinsics ``{fx, fy, cx, cy}``.
            camera_pose: Camera pose in world / twin frame.
            history: Ordered conversation / perception history.

        Returns:
            :class:`~cyberwave.rest.MLModelRunResultSchema` (HTTP 200) or
            :class:`~cyberwave.rest.MLModelRunQueuedSchema` (HTTP 202).

        Raises:
            ValueError: for invalid or missing inputs.
            :class:`~cyberwave.exceptions.CyberwaveAPIError`: for HTTP errors.
        """
        if (task_contract is None) != (expected_model_updated_at is None):
            raise ValueError("Provide both the task contract and model revision.")
        if task_contract is not None:
            if (
                not isinstance(expected_model_updated_at, str)
                or not expected_model_updated_at.strip()
            ):
                raise ValueError("The model revision must be a non-empty timestamp.")
            task_name = task_contract.get("task")
            if not isinstance(task_name, str) or not task_name:
                raise ValueError("The task contract must name a task.")
            if structured_task not in (None, task_name):
                raise ValueError("The selected task does not match its contract.")
            structured_task = task_name

        if sum(bool(x) for x in (image, image_url, image_base64)) > 1:
            raise ValueError("Pass at most one of image, image_url, image_base64.")

        if image is not None:
            image_base64 = encode_image_for_run(image)

        frame_payloads = encode_frames(frames) if frames is not None else None

        has_primary = any(
            x is not None
            for x in (
                prompt,
                image_base64,
                image_url,
                audio_base64,
                audio_url,
                frame_payloads,
            )
        )
        if not has_primary:
            raise ValueError(
                "Nothing to run: provide at least one of prompt, image, "
                "image_url, image_base64, audio_base64, audio_url, or frames."
            )

        entry = self.resolve()

        if (
            structured_task is not None
            and entry.allowed_structured_tasks
            and structured_task not in entry.allowed_structured_tasks
        ):
            raise ValueError(
                f"Model {entry.name!r} does not advertise structured_task="
                f"{structured_task!r}. Allowed: {entry.allowed_structured_tasks}"
            )

        from cyberwave.rest.models.ml_model_run_schema import MLModelRunSchema

        schema = MLModelRunSchema(
            prompt=prompt,
            image_base64=image_base64,
            image_url=image_url,
            audio_base64=audio_base64,
            audio_url=audio_url,
            structured_task=structured_task,
            twin_uuid=twin_uuid,
            params=params,
            depth_base64=depth_base64,
        )

        # frames / camera_intrinsics / camera_pose / history are typed
        # sub-schemas; pass through only when provided to avoid validation
        # errors on models that don't accept them.
        if frame_payloads is not None:
            schema.frames = frame_payloads  # type: ignore[assignment]
        if camera_intrinsics is not None:
            schema.camera_intrinsics = camera_intrinsics  # type: ignore[assignment]
        if camera_pose is not None:
            schema.camera_pose = camera_pose  # type: ignore[assignment]
        if history is not None:
            schema.history = history  # type: ignore[assignment]

        self._last_result = invoke_mlmodel_run(
            self._api,
            uuid=entry.uuid,
            schema=schema,
            **(
                {
                    "task_contract": task_contract,
                    "expected_model_updated_at": expected_model_updated_at,
                }
                if task_contract is not None
                else {}
            ),
        )
        return self._last_result

    # ------------------------------------------------------------------
    # Convenience exporters (stateful — use last result)
    # ------------------------------------------------------------------

    def save_annotated_image(
        self,
        source: Any,
        path: str,
        *,
        render: bool = True,
        embed_metadata: bool = True,
    ) -> str:
        """Save ``source`` to ``path`` with overlays from the last :meth:`run` result.

        Args:
            source: The image the model was run against (path / bytes / PIL).
            path: Destination PNG path.
            render: When ``True`` draw overlays (requires spatial output format).
                Set to ``False`` to just embed metadata without drawing.
            embed_metadata: Store result JSON in the PNG ``tEXt`` chunk.

        Returns:
            The resolved path string.

        Raises:
            RuntimeError: when called before :meth:`run` or on a queued result.
        """
        from cyberwave.rest.models.ml_model_run_queued_schema import MLModelRunQueuedSchema

        if self._last_result is None:
            raise RuntimeError("Call run() before save_annotated_image().")
        if isinstance(self._last_result, MLModelRunQueuedSchema):
            raise RuntimeError(
                "Cannot annotate image for a queued result. "
                f"Poll {self._last_result.poll_url} until completion first."
            )

        result = self._last_result
        output_format: str | None = getattr(result, "output_format", None)

        if render and output_format not in {"points", "boxes", "masks"}:
            raise RuntimeError(
                f"output_format={output_format!r} is not a spatial output. "
                "Pass render=False to archive the result without drawing."
            )

        from cyberwave.image import save_annotated_image

        # Prefer the provenance the server stamped on the result over what we
        # resolved locally: a cascade may have run a different model than the
        # one addressed, and only the response knows which. ``structured_task``
        # has no local equivalent at all — without it this method embeds less
        # than the module-level ``cw.save_annotated_image(source, result, path)``
        # does for the same run.
        payload: dict[str, Any] = {
            "output_format": output_format,
            "output": getattr(result, "output", None),
            "raw": getattr(result, "raw", None),
            "status": getattr(result, "status", "completed"),
            "workload_uuid": None,
            "model_uuid": getattr(result, "model_uuid", None)
            or (self._resolved.uuid if self._resolved else None),
            "structured_task": getattr(result, "structured_task", None),
        }
        extra: dict[str, Any] = {}
        model_slug = getattr(result, "model_slug", None) or (
            self._resolved.slug if self._resolved else None
        )
        if model_slug:
            extra["model_slug"] = model_slug

        result_path = save_annotated_image(
            source,
            payload,
            path,
            render=render,
            embed_metadata=embed_metadata,
            metadata_extra=extra,
        )
        return str(result_path)

    def __repr__(self) -> str:
        ref = (
            self._resolved.slug or self._resolved.uuid
            if self._resolved
            else repr(self._model_ref)
        )
        return f"PlaygroundHandle({ref})"


# ---------------------------------------------------------------------------
# PlaygroundClient  (assigned to ModelManager.playground)
# ---------------------------------------------------------------------------


class PlaygroundClient:
    """Factory assigned to :attr:`~cyberwave.models.ModelManager.playground`.

    Calling it returns a :class:`PlaygroundHandle` bound to the given model::

        handle = cw.models.playground("acme/models/gemini-robotics-er")

    Also satisfies the interface expected by
    :class:`~cyberwave.models.cloud.CloudLoadedModel` (``get``, ``run``,
    ``fetch_weights_url``) so ``ModelManager._mlmodels_client`` can point here
    without changes to ``cloud.py`` runtime logic.
    """

    def __init__(self, api: DefaultApi) -> None:
        self._api = api

    def __call__(
        self, model_ref: str | MLModelSchema
    ) -> PlaygroundHandle:
        """Return a :class:`PlaygroundHandle` bound to *model_ref*.

        No API call is made here — resolution is deferred to the first
        :meth:`PlaygroundHandle.run` or :meth:`PlaygroundHandle.resolve` call.
        """
        return PlaygroundHandle(model_ref=model_ref, api=self._api)

    # ------------------------------------------------------------------
    # CloudLoadedModel compatibility interface
    # ------------------------------------------------------------------

    def get(self, model_ref: str) -> MLModelSchema:
        """Resolve a catalog entry by slug or UUID.

        Used internally by :class:`~cyberwave.models.cloud.CloudLoadedModel`
        and :class:`~cyberwave.models.manager.ModelManager`.
        """
        return self(model_ref).resolve()

    def run(
        self,
        model: str | MLModelSchema,
        **kwargs: Any,
    ) -> MLModelRunResultSchema | MLModelRunQueuedSchema:
        """Run ``model`` via a transient :class:`PlaygroundHandle`.

        Thin convenience for ``CloudLoadedModel`` which calls
        ``self._client.run(self._summary, image=..., ...)``.
        """
        return self(model).run(**kwargs)

    def fetch_weights_url(self, model: str | MLModelSchema) -> dict[str, Any]:
        """Return the signed-URL payload for downloading model checkpoint weights.

        Raises:
            :class:`~cyberwave.exceptions.CyberwaveAPIError`: ``404`` when the
                backend does not host a checkpoint for this model.
        """
        if isinstance(model, str):
            entry = self.get(model)
        else:
            entry = model
        result = self._api.src_app_api_mlmodels_get_mlmodel_weights(entry.uuid)
        if isinstance(result, dict):
            return result
        # generated client may return the Pydantic model; normalise to dict
        return dict(result) if result is not None else {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_AUTH = ["CustomTokenAuthentication"]


class _RunTransport(Protocol):
    """The slice of the generated ``ApiClient`` that :func:`invoke_mlmodel_run` uses.

    Spelled as a Protocol rather than ``DefaultApi | Any`` because that union
    collapses to ``Any`` and type-checks nothing — which is how the facade was
    passed where a transport was required in the first place.
    """

    def param_serialize(self, **kwargs: Any) -> tuple[Any, ...]: ...

    def call_api(self, *args: Any) -> Any: ...

    def response_deserialize(self, **kwargs: Any) -> Any: ...


def invoke_mlmodel_run(
    api: DefaultApi | _RunTransport,
    *,
    uuid: str,
    schema: Any,
    task_contract: dict[str, Any] | None = None,
    expected_model_updated_at: str | None = None,
) -> MLModelRunResultSchema | MLModelRunQueuedSchema:
    """POST to the ML model run endpoint.

    Uses ``/run`` or explicit typed ``/run-task``, both authenticated and
    credit-gated. Old servers reject ``/run-task`` before inference. There is
    deliberately no switch for ``/playground/run``: that endpoint backs the
    in-app try-it surface and is browser-only server-side, so the SDK must
    never reach it. See :meth:`PlaygroundHandle.run`.
    """
    if (task_contract is None) != (expected_model_updated_at is None):
        raise ValueError("Provide both the task contract and model revision.")
    resource_path = (
        "/api/v1/mlmodels/{uuid}/run-task"
        if task_contract is not None
        else "/api/v1/mlmodels/{uuid}/run"
    )
    if hasattr(schema, "to_dict"):
        body: dict[str, Any] = schema.to_dict()
    elif hasattr(schema, "model_dump"):
        body = schema.model_dump(exclude_none=True)
    else:
        body = dict(schema)
    if task_contract is not None:
        body = {
            **body,
            "task_contract": task_contract,
            "expected_model_updated_at": expected_model_updated_at,
        }
    # ``param_serialize`` / ``call_api`` / ``response_deserialize`` live on the
    # generated ``ApiClient``, not on the ``DefaultApi`` operations facade that
    # merely holds one. Accept either so callers can pass whichever they have.
    body_bytes = len(json.dumps(body, default=str))
    if body_bytes > MAX_RUN_REQUEST_BYTES:
        # The server would refuse it anyway (HTTP 413); fail before uploading.
        raise ValueError(
            f"The run request is {body_bytes / 1024 / 1024:.1f} MiB, above the "
            f"{MAX_RUN_REQUEST_BYTES // 1024 // 1024} MiB limit of POST "
            "/mlmodels/{uuid}/run. Send fewer or smaller images, or pass them "
            "as image URLs."
        )
    transport = getattr(api, "api_client", api)
    _param = transport.param_serialize(
        method="POST",
        resource_path=resource_path,
        path_params={"uuid": uuid},
        body=body,
        auth_settings=_AUTH,
    )
    response = transport.call_api(*_param)
    response.read()
    return transport.response_deserialize(
        response_data=response,
        response_types_map=(
            {"200": "MLModelRunResultSchema"}
            if task_contract is not None
            else {"200": "MLModelRunResultSchema", "202": "MLModelRunQueuedSchema"}
        ),
    ).data


def compress_image_bytes(data: bytes, *, max_bytes: int = MAX_IMAGE_BYTES) -> bytes:
    """Return ``data`` unchanged when it fits ``max_bytes``, else a smaller JPEG.

    Re-encodes as JPEG (quality 85 down to 65), then shrinks the image by a
    quarter per step until it fits, never below a 256 px longest side. EXIF
    orientation is applied first, since the re-encode drops the tag. Bytes that
    Pillow cannot decode, images that are not 8-bit pictures (a 16-bit or float
    depth map would be flattened into a meaningless picture), or a missing
    Pillow are returned unchanged: the server decides, as it did before
    compression existed (it rejects such images as ``frames``).
    """
    if len(data) <= max_bytes:
        return data
    try:
        from PIL import Image, ImageOps
    except ImportError:
        logger.warning(
            "Image is %d bytes; install Pillow so the SDK can compress it to "
            "%d bytes before upload.",
            len(data),
            max_bytes,
        )
        return data
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    except Exception:  # noqa: BLE001 - undecodable input is the server's call
        return data
    if image.mode not in _PICTURE_MODES:
        return data
    if image.mode in {"RGBA", "LA"} or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        background.alpha_composite(rgba)
        image = background.convert("RGB")
    elif image.mode not in {"RGB", "L"}:
        image = image.convert("RGB")

    quality = 85
    while True:
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=quality, optimize=True)
        encoded = buf.getvalue()
        if len(encoded) <= max_bytes:
            return encoded
        if quality > 65:
            quality -= 10
            continue
        width, height = image.size
        if max(width, height) <= _MIN_COMPRESSED_SIDE:
            return encoded
        scale = max(0.75, _MIN_COMPRESSED_SIDE / max(width, height))
        image = image.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))),
            Image.LANCZOS,
        )


def encode_image_for_run(source: ImageSource) -> str:
    """Base64 for ``/run``, compressed to at most :data:`MAX_IMAGE_BYTES`.

    Accepts the same sources as :func:`cyberwave.image.encode_image_base64`.
    """
    from cyberwave.image import _read_source_bytes

    data = compress_image_bytes(_read_source_bytes(source))
    return base64.b64encode(data).decode("ascii")


_FRAME_META_KEYS = ("camera_id", "timestamp")


def _encode_frame_source(source: Any, *, field: str) -> dict[str, Any]:
    if isinstance(source, str) and not os.path.exists(source):
        text = source.strip()
        if text.lower().startswith(("http://", "https://")):
            return {"image_url": text}
        if text.startswith("data:image/"):
            return {"image_base64": text}
        raise ValueError(
            f"{field} is neither an existing file nor an http(s)/data: image URL: "
            f"{source[:80]!r}"
        )
    try:
        return {"image_base64": encode_image_for_run(source)}
    except TypeError as exc:
        raise ValueError(f"{field}: {exc}") from exc


def encode_frames(frames: Sequence[Any]) -> list[dict[str, Any]]:
    """Normalize ``frames`` to the ``MLModelFrameSchema`` wire shape, in order.

    Accepts the same image sources as ``image=`` (path, bytes, file-like, PIL
    image), image URLs (``http(s)://`` or ``data:image/...``), and dicts with
    one of ``image`` / ``image_url`` / ``image_base64`` plus optional
    ``camera_id`` / ``timestamp``.
    """
    if isinstance(frames, (str, bytes, bytearray, Mapping)) or not isinstance(
        frames, Sequence
    ):
        raise TypeError("frames must be a list of images.")
    encoded: list[dict[str, Any]] = []
    for index, frame in enumerate(frames):
        field = f"frames[{index}]"
        if not isinstance(frame, Mapping):
            encoded.append(_encode_frame_source(frame, field=field))
            continue
        sources = [
            key for key in ("image", "image_url", "image_base64") if frame.get(key)
        ]
        if len(sources) != 1:
            raise ValueError(
                f"{field} must set exactly one of image, image_url, image_base64."
            )
        key = sources[0]
        payload = (
            _encode_frame_source(frame[key], field=f"{field}.{key}")
            if key == "image"
            else {key: frame[key]}
        )
        for meta in _FRAME_META_KEYS:
            if frame.get(meta) is not None:
                payload[meta] = frame[meta]
        if "timestamp" in payload:
            payload["timestamp"] = _frame_timestamp(
                payload["timestamp"], field=f"{field}.timestamp"
            )
        encoded.append(payload)
    return encoded


def _frame_timestamp(value: Any, *, field: str) -> int:
    """Milliseconds as an int; rejects booleans, non-numbers, NaN and infinity."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{field} must be a number of milliseconds.")
    if not isinstance(value, numbers.Integral) and not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number of milliseconds.")
    return int(value)


def _looks_like_uuid(value: str) -> bool:
    try:
        _uuid.UUID(value)
        return True
    except (ValueError, AttributeError):
        return False


__all__ = [
    "PlaygroundClient",
    "PlaygroundHandle",
    "STRUCTURED_ACTIONS",
    "StructuredAction",
]
