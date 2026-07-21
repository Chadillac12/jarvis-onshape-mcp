"""Regression coverage for parameters rejected by current Onshape."""

from typing import Any

import pytest

from onshape_mcp.builders.boolean import BooleanBuilder
from onshape_mcp.builders.chamfer import ChamferBuilder
from onshape_mcp.builders.extrude import ExtrudeBuilder
from onshape_mcp.builders.fillet import FilletBuilder
from onshape_mcp.builders.offset_plane import OffsetPlaneBuilder
from onshape_mcp.builders.pattern import CircularPatternBuilder, LinearPatternBuilder
from onshape_mcp.builders.revolve import RevolveBuilder
from onshape_mcp.builders.shell import ShellBuilder
from onshape_mcp.builders.sketch_constraints import serialize


def _contains_key(value: Any, rejected_key: str) -> bool:
    if isinstance(value, dict):
        return rejected_key in value or any(
            _contains_key(item, rejected_key) for item in value.values()
        )
    if isinstance(value, list):
        return any(_contains_key(item, rejected_key) for item in value)
    return False


def _payloads() -> list[tuple[str, dict[str, Any]]]:
    boolean = BooleanBuilder().add_tool_body("body1").build()
    chamfer = ChamferBuilder(distance="1 mm").add_edge("edge1").build()
    extrude = ExtrudeBuilder(sketch_feature_id="sketch1", depth="10 mm").build()
    fillet = FilletBuilder(radius="2 mm").add_edge("edge1").build()
    offset_plane = OffsetPlaneBuilder(reference_id="plane1", offset="5 mm").build()
    linear_pattern = (
        LinearPatternBuilder(direction_edge_id="edge1")
        .add_feature("feature1")
        .build()
    )
    circular_pattern = CircularPatternBuilder().add_feature("feature1").build()
    revolve = RevolveBuilder(sketch_feature_id="sketch1").build()
    shell = ShellBuilder(thickness="1 mm").add_face("face1").build()
    distance_constraint = serialize(
        "DISTANCE",
        entities=["line1.start", "line1.end"],
        value="40 mm",
    )
    return [
        ("boolean", boolean),
        ("chamfer", chamfer),
        ("extrude", extrude),
        ("fillet", fillet),
        ("offset_plane", offset_plane),
        ("linear_pattern", linear_pattern),
        ("circular_pattern", circular_pattern),
        ("revolve", revolve),
        ("shell", shell),
        ("sketch_constraint", distance_constraint),
    ]


@pytest.mark.parametrize(("builder_name", "payload"), _payloads())
def test_builder_payload_omits_rejected_library_relation_type(
    builder_name: str, payload: dict[str, Any]
) -> None:
    assert not _contains_key(payload, "libraryRelationType"), builder_name
