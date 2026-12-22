from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, Dict, List, Sequence, Tuple

from .protocol import DEFAULT_IPC_BOUNDARY, HELPER_NAME, HELPER_VERSION, LICENSE_STATUS, PROTOCOL_VERSION
from .renderer import _RENDER_LOCK, _apply_params, _coerce_param_vector
from .vocal_tract.geometry import VocalTract
from .vocal_tract import params as tract_params

_CACHED_3D_VOCAL_TRACT: VocalTract | None = None

ACTIVE_ANATOMICAL_SURFACE_INDICES: frozenset[int] = frozenset(
    {16, 17, 18, 19, 20, 21, 22, 23, 24, 27, 30}
)


def _get_cached_3d_vocal_tract() -> VocalTract:
    global _CACHED_3D_VOCAL_TRACT
    if _CACHED_3D_VOCAL_TRACT is None:
        _CACHED_3D_VOCAL_TRACT = VocalTract()
    return _CACHED_3D_VOCAL_TRACT


@lru_cache(maxsize=64)
def _cached_surface_indices(num_ribs: int, num_points: int, orientation_swapped: bool) -> Tuple[int, ...]:
    indices: List[int] = []
    for rib in range(max(0, num_ribs - 1)):
        base0 = rib * num_points
        base1 = (rib + 1) * num_points
        for point_index in range(max(0, num_points - 1)):
            p00 = base0 + point_index
            p01 = p00 + 1
            p10 = base1 + point_index
            p11 = p10 + 1
            if orientation_swapped:
                indices.extend([p00, p10, p01, p10, p11, p01])
            else:
                indices.extend([p00, p01, p10, p10, p01, p11])
    return tuple(indices)


@dataclass
class Mesh3DDiagnostics:
    parameter_space: str
    surface_count: int
    triangle_count: int
    path_count: int
    automatic_tongue_root: bool
    requested_params: List[float]
    limited_params: List[float]


def _surface_name_from_index(surface_index: int) -> str:
    try:
        return tract_params.SurfaceIndex(surface_index).name.lower()
    except ValueError:
        return f"surface_{surface_index}"


def _round_coord(value: float, round_decimals: int | None) -> float:
    fval = float(value)
    if round_decimals is None:
        return fval
    rval = round(fval, round_decimals)
    return 0.0 if rval == 0.0 else rval


def _validate_round_decimals(round_decimals: int | None) -> int | None:
    if round_decimals is None:
        return None
    if isinstance(round_decimals, bool) or not isinstance(round_decimals, int):
        raise ValueError("round_decimals must be an integer or None")
    if round_decimals < 0 or round_decimals > 9:
        raise ValueError("round_decimals must be between 0 and 9")
    return round_decimals


def _serialize_surface_mesh(
    surface_index: int,
    surface: Any,
    *,
    omit_indices: bool = False,
    round_decimals: int | None = None,
) -> Dict[str, Any] | None:
    if surface is None:
        return None
    num_ribs = int(getattr(surface, "num_ribs", 0))
    num_points = int(getattr(surface, "num_points", 0))
    if num_ribs <= 0 or num_points <= 0:
        return None

    positions: List[float] = []
    vertices = getattr(surface, "vertices", None)
    if isinstance(vertices, list) and len(vertices) >= num_ribs:
        if round_decimals is None:
            for rib in range(num_ribs):
                row = vertices[rib]
                for point_index in range(num_points):
                    vertex = row[point_index]
                    positions.extend((float(vertex.x), float(vertex.y), float(vertex.z)))
        else:
            for rib in range(num_ribs):
                row = vertices[rib]
                for point_index in range(num_points):
                    vertex = row[point_index]
                    positions.extend((
                        _round_coord(vertex.x, round_decimals),
                        _round_coord(vertex.y, round_decimals),
                        _round_coord(vertex.z, round_decimals),
                    ))
    else:
        for rib in range(num_ribs):
            for point_index in range(num_points):
                vertex = surface.get_vertex(rib, point_index)
                positions.extend((
                    _round_coord(vertex.x, round_decimals),
                    _round_coord(vertex.y, round_decimals),
                    _round_coord(vertex.z, round_decimals),
                ))

    orientation_swapped = bool(getattr(surface, "_orientation_swapped", False))
    indices_tuple = _cached_surface_indices(num_ribs, num_points, orientation_swapped)

    payload: Dict[str, Any] = {
        "surface_index": int(surface_index),
        "surface_name": _surface_name_from_index(surface_index),
        "num_ribs": num_ribs,
        "num_points": num_points,
        "num_vertices": num_ribs * num_points,
        "num_triangles": len(indices_tuple) // 3,
        "positions": positions,
    }
    if not omit_indices:
        payload["indices"] = list(indices_tuple)
    return payload


def _serialize_polyline_3d(
    path_name: str,
    line_strip: Any,
    *,
    round_decimals: int | None = None,
) -> Dict[str, Any]:
    positions: List[float] = []
    for point in getattr(line_strip, "p", []) or []:
        positions.extend([
            _round_coord(point.x, round_decimals),
            _round_coord(point.y, round_decimals),
            _round_coord(getattr(point, "z", 0.0), round_decimals),
        ])
    return {"name": path_name, "positions": positions}


def build_tract_mesh3d_payload(
    tract_params_vector: Sequence[float],
    *,
    parameter_schema: str | None = None,
    tongue_root_mode: str = "automatic",
    active_only: bool = False,
    omit_indices: bool = False,
    round_decimals: int | None = None,
) -> Dict[str, Any]:
    vector = _coerce_param_vector(tract_params_vector)
    if not isinstance(active_only, bool):
        raise ValueError("active_only must be a boolean")
    if not isinstance(omit_indices, bool):
        raise ValueError("omit_indices must be a boolean")
    validated_round = _validate_round_decimals(round_decimals)
    is_compact = bool(active_only or omit_indices or validated_round is not None)

    with _RENDER_LOCK:
        vocal_tract = _get_cached_3d_vocal_tract()
        parameter_space, _resolved_vector = _apply_params(
            vocal_tract,
            vector,
            parameter_schema,
            geometry_mode="2d",
            tongue_root_mode=tongue_root_mode,
        )

        surfaces: List[Dict[str, Any]] = []
        for surface_index, surface in enumerate(getattr(vocal_tract, "surfaces_list", [])):
            if active_only and surface_index not in ACTIVE_ANATOMICAL_SURFACE_INDICES:
                continue
            payload = _serialize_surface_mesh(
                surface_index,
                surface,
                omit_indices=omit_indices,
                round_decimals=validated_round,
            )
            if payload is not None:
                surfaces.append(payload)

        paths = [
            _serialize_polyline_3d("wide_lip_corner_path", getattr(vocal_tract, "wide_lip_corner_path", None), round_decimals=validated_round),
            _serialize_polyline_3d("narrow_lip_corner_path", getattr(vocal_tract, "narrow_lip_corner_path", None), round_decimals=validated_round),
            _serialize_polyline_3d("lip_corner_path", getattr(vocal_tract, "lip_corner_path", None), round_decimals=validated_round),
        ]
        diagnostics = Mesh3DDiagnostics(
            parameter_space=parameter_space,
            surface_count=len(surfaces),
            triangle_count=sum(int(surface["num_triangles"]) for surface in surfaces),
            path_count=sum(1 for path in paths if len(path["positions"]) > 0),
            automatic_tongue_root=bool(vocal_tract.anatomy.automatic_tongue_root_calc),
            requested_params=list(vector),
            limited_params=[float(p.limited_value) for p in vocal_tract.params],
        )
    return {
        "return_code": 0,
        "compact": is_compact,
        "active_only": active_only,
        "indices_omitted": omit_indices,
        "surfaces": surfaces,
        "paths": paths,
        "geometry_provenance": {
            "runtime": "tract_reference_renderer_ipc",
            "lineage": "standalone_vtl_reference_renderer_ipc_3d",
            "helper_name": HELPER_NAME,
            "helper_version": HELPER_VERSION,
            "protocol_version": PROTOCOL_VERSION,
            "parameter_schema": parameter_space,
            "ipc_boundary": DEFAULT_IPC_BOUNDARY,
            "external_reference_helper": True,
            "vtl_lineage": True,
            "fallback_allowed": False,
            "clinical_truth_claim_allowed": False,
        },
        "license_status": "external_reference_renderer_ipc",
        "helper_license_status": LICENSE_STATUS,
        "truth_tier": "reference_visualization_not_patient_truth",
        "clinical_truth_claim_allowed": False,
        "medical_anatomy_product_allowed": False,
        "medical_anatomy_gate": {
            "schema_version": "coach.reference_renderer.geometry_3d.v1",
            "status": "reference_only",
            "medical_anatomy_product_allowed": False,
            "clinical_truth_claim_allowed": False,
            "blockers": ["external_reference_visualization_only"],
        },
        "fem_case_handoff_manifest": {"schema_version": "coach.reference_renderer.geometry_3d.v1", "status": "not_applicable"},
        "fem_transfer_manifest": {"schema_version": "coach.reference_renderer.geometry_3d.v1", "status": "not_applicable"},
        "surrogate_manifest": {"schema_version": "coach.reference_renderer.geometry_3d.v1", "status": "not_applicable"},
        "reference_renderer_diagnostics": asdict(diagnostics),
    }


__all__ = ["ACTIVE_ANATOMICAL_SURFACE_INDICES", "build_tract_mesh3d_payload"]
