# !! GENERATED — do not edit directly. Run python-sdk-gen.sh to regenerate.

"""Encode a contracts payload as the JSON object it is sent as."""

from typing import Any

from pydantic import BaseModel


def to_json(payload: BaseModel) -> dict[str, Any]:
    """A contracts payload as the JSON object it is sent as.

    The one encoder every publisher goes through, so the rule lives here once:
    JSON values (``mode="json"``) and the fields that are ``None`` left out.
    """
    return payload.model_dump(mode="json", exclude_none=True)
