#!/usr/bin/env python3
"""Live check that N ordered frames reach a cloud VLM in ONE call (CYB-4679).

Not a pytest module (no ``test_`` prefix, so it is never collected): it calls a
real backend and a real provider, which costs credits. Run it by hand.

Generates N solid-color images (default 8) and sends them through the Python
SDK to ``POST /api/v1/mlmodels/{uuid}/run``:

1. ``cw.models.run(model, frames=[<local file paths>])``: colors come back in order.
2. ``cw.models.load(model).predict(frames=[{image, camera_id, timestamp}])``:
   the model counts N images.
3. 9 images when N == 8 (over the cap): rejected with the limit in the message.
4. N large noisy 2400x2400 PNGs (~50 MB together, far over the 32 MiB request
   cap): the SDK compresses each to <= 1 MiB and colors still come back in order.
5. An RGB frame followed by a 16-bit depth map: rejected; frames are RGB only.

Usage (from the monorepo root)::

    CYBERWAVE_API_KEY=... [CYBERWAVE_BASE_URL=http://localhost:8000] \\
        python cyberwave-sdks/cyberwave-python/tests/live/n_frames_cloud_vlm.py [--unit]

Environment:
    CYBERWAVE_API_KEY    required (an account with credits on that backend)
    CYBERWAVE_BASE_URL   backend to hit (SDK default when unset)
    CW_VLM_MODEL         model slug or UUID; default: the first model whose
                         model_external_id is CW_VLM_EXTERNAL_ID
    CW_VLM_EXTERNAL_ID   default gemini-3-flash-preview
    CW_N_FRAMES          number of frames, 2..8 (default 8)

``--unit`` first runs the offline provider-capture tests (no API keys needed):
the backend ones in the backend container (``make backend`` must be up) and the
SDK ones in this interpreter.

The backend must run this branch: an older one silently sends only the first
frame, which check 1 reports as a failure.
"""

from __future__ import annotations

import argparse
import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path

SDK_ROOT = Path(__file__).resolve().parents[2]
MONOREPO_ROOT = SDK_ROOT.parents[1]

COLORS = [
    ("red", (220, 20, 20)),
    ("green", (20, 170, 40)),
    ("blue", (20, 40, 220)),
    ("yellow", (250, 220, 0)),
    ("black", (0, 0, 0)),
    ("white", (255, 255, 255)),
    ("orange", (255, 130, 0)),
    ("purple", (130, 30, 170)),
]


def run_unit_tests() -> None:
    print("== Offline: provider-request capture tests (backend container) ==")
    subprocess.run(
        [
            "docker", "compose", "-f", "local.yml", "run", "--rm", "django",
            "pytest", "-p", "no:cacheprovider", "-q", "--tb=short",
            "src/app/tests/test_mlmodel_multi_image.py",
            "src/app/tests/test_mlmodel_single_image_regression.py",
        ],
        cwd=MONOREPO_ROOT / "cyberwave-backend",
        check=True,
    )  # fmt: skip
    print("== Offline: SDK frames encoding tests ==")
    subprocess.run(
        [
            sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q",
            "--tb=short", str(SDK_ROOT / "tests" / "test_playground_frames.py"),
        ],
        cwd=SDK_ROOT,
        check=True,
    )  # fmt: skip


def frame_png(index: int, *, size: int = 256, noisy: bool = False) -> bytes:
    """A solid-color frame with its 1-based number drawn on it.

    ``noisy`` blends in noise so the PNG cannot compress, for the size check.
    """
    from PIL import Image, ImageDraw

    _, rgb = COLORS[index % len(COLORS)]
    image = Image.new("RGB", (size, size), rgb)
    if noisy:
        noise = Image.effect_noise((size, size), 40).convert("RGB")
        image = Image.blend(image, noise, 0.15)
    ink = (255, 255, 255) if sum(rgb) < 380 else (0, 0, 0)
    ImageDraw.Draw(image).text((16, 16), str(index + 1), fill=ink)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def depth_png() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("I;16", (256, 256), 1500).save(buf, format="PNG")
    return buf.getvalue()


def color_prompt(n: int) -> str:
    return (
        f"You are given {n} images in order. For each image, in order, reply "
        "with the single dominant color name, one per line, lowercase, no "
        "numbering and no other text. Use only these names: "
        + ", ".join(name for name, _ in COLORS)
        + "."
    )


def answer_lines(result: object) -> list[str]:
    text = str(getattr(result, "output", "") or "")
    return [line.strip(" -*.\t").lower() for line in text.splitlines() if line.strip()]


def error_text(exc: Exception) -> str:
    # The generated client keeps the server's JSON detail on ``body``.
    return str(getattr(exc, "body", None) or exc)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument(
        "--unit", action="store_true", help="also run the offline tests first"
    )
    args = parser.parse_args()

    if args.unit:
        run_unit_tests()
    if not os.getenv("CYBERWAVE_API_KEY"):
        print("Set CYBERWAVE_API_KEY to run the live SDK check.", file=sys.stderr)
        return 1
    if not (
        SDK_ROOT / "cyberwave" / "rest" / "models" / "ml_model_run_schema.py"
    ).exists():
        print(
            "Generate the Python REST client with cyberwave-sdks/python-sdk-gen.sh first.",
            file=sys.stderr,
        )
        return 1
    sys.path.insert(0, str(SDK_ROOT))

    import cyberwave as cw
    from cyberwave.exceptions import CyberwaveAPIError
    from cyberwave.models.playground import MAX_IMAGE_BYTES, encode_frames
    from cyberwave.rest.exceptions import ApiException

    # The generated client raises ``ApiException`` subclasses on 4xx.
    API_ERRORS = (ApiException, CyberwaveAPIError)

    n = int(os.getenv("CW_N_FRAMES", "8"))
    if not 2 <= n <= len(COLORS):
        print(f"CW_N_FRAMES must be 2..{len(COLORS)}", file=sys.stderr)
        return 1
    print(f"== Live: {n} frames -> cloud VLM via the Python SDK ==")

    client = cw.Cyberwave()
    model_ref = os.getenv("CW_VLM_MODEL")
    if not model_ref:
        external_id = os.getenv("CW_VLM_EXTERNAL_ID", "gemini-3-flash-preview")
        matches = client.models.list(model_external_id=external_id)
        if not matches:
            print(
                f"No model with model_external_id={external_id!r}; set CW_VLM_MODEL.",
                file=sys.stderr,
            )
            return 1
        model_ref = matches[0].uuid
        print(f"Model: {matches[0].name} ({model_ref})")

    failures: list[str] = []
    expected = [COLORS[i][0] for i in range(n)]

    def check_colors(label: str, result: object) -> None:
        lines = answer_lines(result)
        print(f"{label} model answered: {lines}")
        if len(lines) != n:
            failures.append(f"{label} expected {n} colors, got {len(lines)}: {lines}")
        for index, (want, got) in enumerate(zip(expected, lines, strict=False)):
            if want not in got:
                failures.append(
                    f"{label} frame {index + 1}: expected {want!r}, got {got!r}"
                )

    # 1. Local file paths: the SDK encodes each one; colors come back in order.
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for index in range(n):
            path = Path(tmp) / f"frame_{index + 1}.png"
            path.write_bytes(frame_png(index))
            paths.append(str(path))
        check_colors(
            "[1]", client.models.run(model_ref, prompt=color_prompt(n), frames=paths)
        )

    # 2. Bytes plus camera/timing metadata through cw.models.load(...).predict(...).
    prediction = client.models.load(model_ref).predict(
        prompt="How many images did you receive? Answer with a single integer only.",
        frames=[
            {"image": frame_png(i), "camera_id": f"cam{i % 2}", "timestamp": i * 100}
            for i in range(n)
        ],
    )
    count_text = str(getattr(prediction, "text", "") or getattr(prediction, "raw", ""))
    print(f"[2] model answered: {count_text!r}")
    if str(n) not in count_text:
        failures.append(
            f"[2] expected the model to count {n} images, got {count_text!r}"
        )

    # 3. Over the cap: 9 images are rejected before the provider is called.
    if n == 8:
        try:
            client.models.run(
                model_ref,
                prompt="x",
                image=frame_png(0),
                frames=[frame_png(i) for i in range(8)],
            )
            failures.append("[3] 9 images were accepted; expected a 400 naming the cap")
        except API_ERRORS as exc:
            message = error_text(exc)
            print(f"[3] rejected as expected: {message[:300]}")
            if "at most 8" not in message:
                failures.append(f"[3] rejection does not name the limit: {message!r}")

    # 4. Large frames fit the 32 MiB request only because the SDK compresses them.
    large = [frame_png(i, size=2400, noisy=True) for i in range(n)]
    raw_mb = sum(len(frame) for frame in large) / 1024 / 1024
    sent_kib = [len(f["image_base64"]) * 3 // 4 // 1024 for f in encode_frames(large)]
    print(f"[4] {raw_mb:.0f} MB of PNG frames -> uploaded sizes (KiB): {sent_kib}")
    if max(sent_kib) * 1024 > MAX_IMAGE_BYTES:
        failures.append(f"[4] a frame was uploaded above 1 MiB: {sent_kib}")
    check_colors(
        "[4]", client.models.run(model_ref, prompt=color_prompt(n), frames=large)
    )

    # 5. Frames are RGB pictures only: a depth map is rejected, not sent.
    try:
        client.models.run(model_ref, prompt="x", frames=[frame_png(0), depth_png()])
        failures.append("[5] a 16-bit depth map was accepted as a frame")
    except API_ERRORS as exc:
        message = error_text(exc)
        print(f"[5] rejected as expected: {message[:300]}")
        if "depth_base64" not in message:
            failures.append(
                f"[5] rejection does not point at depth_base64: {message!r}"
            )

    if failures:
        print("\nFAIL")
        for failure in failures:
            print("  " + failure)
        return 1
    print(f"\nPASS: {n} ordered frames reached the model in one call each.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
