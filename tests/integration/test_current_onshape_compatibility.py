"""Opt-in native-feature acceptance test against a disposable Onshape document."""

from __future__ import annotations

import os
from datetime import date
from typing import Any

import pytest
from loguru import logger

from onshape_mcp.api.client import OnshapeClient, OnshapeCredentials
from onshape_mcp.api.documents import DocumentManager
from onshape_mcp.api.entities import EntityManager
from onshape_mcp.api.feature_apply import apply_feature_and_check
from onshape_mcp.api.partstudio import PartStudioManager
from onshape_mcp.api.sketch_edit import edit_sketch
from onshape_mcp.builders.boolean import BooleanBuilder, BooleanType
from onshape_mcp.builders.extrude import ExtrudeBuilder, ExtrudeType
from onshape_mcp.builders.fillet import FilletBuilder
from onshape_mcp.builders.sketch import SketchBuilder, SketchPlane


_LIVE_ENABLED = os.environ.get("JARVIS_ONSHAPE_LIVE_TESTS") == "1"
_ACCESS_KEY = os.environ.get("ONSHAPE_API_KEY")
_SECRET_KEY = os.environ.get("ONSHAPE_API_SECRET")

# Live test output must never expose private disposable document identifiers.
logger.remove()

pytestmark = [
    pytest.mark.integration,
    pytest.mark.onshape_live,
    pytest.mark.skipif(
        not (_LIVE_ENABLED and _ACCESS_KEY and _SECRET_KEY),
        reason=(
            "set JARVIS_ONSHAPE_LIVE_TESTS=1 plus ONSHAPE_API_KEY and "
            "ONSHAPE_API_SECRET to run disposable live tests"
        ),
    ),
]


def _build_constrained_rectangle(plane_id: str) -> SketchBuilder:
    sketch = SketchBuilder(
        name="Compatibility constrained rectangle",
        plane=SketchPlane.TOP,
        plane_id=plane_id,
    )
    for spec in [
        {"type": "point", "id": "origin", "at": [0, 0]},
        {"type": "line", "id": "bottom", "start": [0, 0], "end": [40, 0]},
        {"type": "line", "id": "right", "start": [40, 0], "end": [40, 25]},
        {"type": "line", "id": "top", "start": [40, 25], "end": [0, 25]},
        {"type": "line", "id": "left", "start": [0, 25], "end": [0, 0]},
    ]:
        sketch.add_entity_spec(spec)
    for constraint in [
        {"type": "HORIZONTAL", "entity": "bottom", "id": "h_bottom"},
        {"type": "HORIZONTAL", "entity": "top", "id": "h_top"},
        {"type": "VERTICAL", "entity": "left", "id": "v_left"},
        {"type": "VERTICAL", "entity": "right", "id": "v_right"},
        {"type": "COINCIDENT", "entities": ["bottom.start", "origin"], "id": "at_origin"},
        {"type": "COINCIDENT", "entities": ["bottom.end", "right.start"], "id": "corner_1"},
        {"type": "COINCIDENT", "entities": ["right.end", "top.start"], "id": "corner_2"},
        {"type": "COINCIDENT", "entities": ["top.end", "left.start"], "id": "corner_3"},
        {"type": "COINCIDENT", "entities": ["left.end", "bottom.start"], "id": "corner_4"},
        {
            "type": "DISTANCE",
            "entities": ["bottom.start", "bottom.end"],
            "direction": "MINIMUM",
            "value": "40 mm",
            "id": "width",
        },
        {
            "type": "DISTANCE",
            "entities": ["left.start", "left.end"],
            "direction": "MINIMUM",
            "value": "25 mm",
            "id": "height",
        },
    ]:
        sketch.add_constraint_spec(constraint)
    return sketch


def _axis_span_mm(snapshot: dict[str, Any], axis: int) -> float:
    coordinates = [
        vertex["point"][axis]
        for body in snapshot["bodies"]
        for vertex in body.get("vertices", [])
        if vertex.get("point") is not None
    ]
    return (max(coordinates) - min(coordinates)) * 1000


@pytest.mark.asyncio
async def test_native_constraint_extrude_edit_fillet_boolean_round_trip() -> None:
    assert _ACCESS_KEY and _SECRET_KEY
    credentials = OnshapeCredentials(access_key=_ACCESS_KEY, secret_key=_SECRET_KEY)
    async with OnshapeClient(credentials) as client:
        documents = DocumentManager(client)
        partstudios = PartStudioManager(client)
        entities = EntityManager(client)
        document = await documents.create_document(
            name=f"Jarvis MCP compatibility test {date.today().isoformat()} pytest"
        )
        try:
            summary = await documents.get_document_summary(document.id)
            workspace_id = summary["workspaces"][0].id
            element_id = (
                await documents.find_part_studios(document.id, workspace_id)
            )[0].id
            plane_id = await partstudios.get_plane_id(
                document.id, workspace_id, element_id, "Top"
            )

            sketch_result = await apply_feature_and_check(
                client,
                document.id,
                workspace_id,
                element_id,
                _build_constrained_rectangle(plane_id).build(),
            )
            assert sketch_result.ok, sketch_result.error_message

            extrude = ExtrudeBuilder(
                name="Compatibility blind extrude",
                sketch_feature_id=sketch_result.feature_id,
                depth="10 mm",
                operation_type=ExtrudeType.NEW,
            )
            extrude_result = await apply_feature_and_check(
                client, document.id, workspace_id, element_id, extrude.build()
            )
            assert extrude_result.ok, extrude_result.error_message

            edit_result = await edit_sketch(
                client,
                document.id,
                workspace_id,
                element_id,
                sketch_result.feature_id,
                remove_ids=["width"],
                add_constraints=[
                    {
                        "type": "DISTANCE",
                        "entities": ["bottom.start", "bottom.end"],
                        "direction": "MINIMUM",
                        "value": "50 mm",
                        "id": "width",
                    }
                ],
            )
            assert edit_result.apply.ok, edit_result.apply.error_message
            vertices = await entities.list_entities(
                document.id,
                workspace_id,
                element_id,
                kinds=["vertices"],
                body_index=0,
            )
            assert _axis_span_mm(vertices, 0) == pytest.approx(50.0, abs=0.01)

            edges = await entities.list_entities(
                document.id,
                workspace_id,
                element_id,
                kinds=["edges"],
                body_index=0,
            )
            longest_edge = max(
                edges["bodies"][0]["edges"],
                key=lambda edge: edge.get("length") or 0.0,
            )["id"]
            fillet_result = await apply_feature_and_check(
                client,
                document.id,
                workspace_id,
                element_id,
                FilletBuilder(radius="2 mm").add_edge(longest_edge).build(),
            )
            assert fillet_result.ok, fillet_result.error_message

            overlap = SketchBuilder(
                name="Compatibility Boolean source",
                plane=SketchPlane.TOP,
                plane_id=plane_id,
            )
            overlap.add_rectangle([20, 10], [60, 30])
            overlap_sketch_result = await apply_feature_and_check(
                client, document.id, workspace_id, element_id, overlap.build()
            )
            overlap_extrude = ExtrudeBuilder(
                name="Compatibility Boolean tool",
                sketch_feature_id=overlap_sketch_result.feature_id,
                depth="8 mm",
                operation_type=ExtrudeType.NEW,
            )
            overlap_result = await apply_feature_and_check(
                client, document.id, workspace_id, element_id, overlap_extrude.build()
            )
            assert overlap_result.ok, overlap_result.error_message

            bodies = await client.get(
                f"/api/v9/partstudios/d/{document.id}/w/{workspace_id}"
                f"/e/{element_id}/bodydetails"
            )
            body_ids = [body["id"] for body in bodies["bodies"]]
            boolean = BooleanBuilder(
                name="Compatibility Boolean union", boolean_type=BooleanType.UNION
            )
            boolean.add_tool_body(body_ids[0]).add_tool_body(body_ids[-1])
            boolean_result = await apply_feature_and_check(
                client, document.id, workspace_id, element_id, boolean.build()
            )
            assert boolean_result.ok, boolean_result.error_message
            assert boolean_result.feature_type == "booleanBodies"

            feature_tree = await client.get(
                f"/api/v9/partstudios/d/{document.id}/w/{workspace_id}"
                f"/e/{element_id}/features"
            )
            states = feature_tree.get("featureStates") or {}
            for feature_id in (
                sketch_result.feature_id,
                extrude_result.feature_id,
                fillet_result.feature_id,
                overlap_result.feature_id,
                boolean_result.feature_id,
            ):
                assert states[feature_id]["featureStatus"] == "OK"
        finally:
            await documents.delete_document(document.id)
