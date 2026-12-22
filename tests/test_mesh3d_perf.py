from __future__ import annotations

import concurrent.futures
import json
import time
from typing import Any, Dict, List

import pytest

from tract_reference_renderer.mesh3d import (
    ACTIVE_ANATOMICAL_SURFACE_INDICES,
    _serialize_polyline_3d,
    _serialize_surface_mesh,
    build_tract_mesh3d_payload,
)
from tract_reference_renderer.renderer import _apply_params, _coerce_param_vector, neutral_param_vector
from tract_reference_renderer.server import _handle_payload
from tract_reference_renderer.vocal_tract.geometry import VocalTract


def _build_uncached_reference(vector: List[float], *, parameter_schema: str | None = None, tongue_root_mode: str = "automatic") -> Dict[str, Any]:
    coerced = _coerce_param_vector(vector)
    vt = VocalTract()
    _apply_params(vt, coerced, parameter_schema, geometry_mode="full", tongue_root_mode=tongue_root_mode)
    surfaces = [
        payload
        for idx, surface in enumerate(vt.surfaces_list)
        if (payload := _serialize_surface_mesh(idx, surface)) is not None
    ]
    paths = [
        _serialize_polyline_3d("wide_lip_corner_path", vt.wide_lip_corner_path),
        _serialize_polyline_3d("narrow_lip_corner_path", vt.narrow_lip_corner_path),
        _serialize_polyline_3d("lip_corner_path", vt.lip_corner_path),
    ]
    return {
        "surfaces": surfaces,
        "paths": paths,
        "limited_params": [float(p.limited_value) for p in vt.params],
        "automatic_tongue_root": bool(vt.anatomy.automatic_tongue_root_calc),
    }


def _dynamic_frames() -> List[List[float]]:
    base = neutral_param_vector()
    frames: List[List[float]] = []
    for step in range(10):
        frac = step / 9.0
        v = list(base)
        v[1] = -4.75 + 0.4 * (frac - 0.5)   # HY
        v[3] = -2.0 - 3.0 * frac            # JA
        v[4] = -0.07 + 0.5 * (frac - 0.5)   # LP
        v[5] = 0.95 + 1.1 * (frac - 0.5)    # LD
        v[7] = -0.1 + 0.6 * frac            # VO
        v[8] = -0.4 + 1.6 * (frac - 0.5)    # TCX
        v[9] = -1.46 + 1.1 * (frac - 0.5)   # TCY
        v[10] = 3.5 + 0.9 * (frac - 0.5)    # TTX
        v[11] = -1.0 + 1.4 * (frac - 0.5)   # TTY
        v[12] = 2.0 + 0.8 * (frac - 0.5)    # TBX
        v[13] = 0.5 + 1.2 * (frac - 0.5)    # TBY
        v[16] = 0.4 * frac                  # TS1
        v[17] = 0.3 * frac                  # TS2
        frames.append(v)
    return frames


def test_mesh3d_cached_matches_uncached_reference_and_topology() -> None:
    frames = _dynamic_frames()
    # Warm up cache first
    build_tract_mesh3d_payload(frames[0], parameter_schema="vtl_physical_19d", tongue_root_mode="automatic")

    max_vertex_delta = 0.0
    for idx, vec in enumerate(frames):
        mode = "automatic" if idx % 2 == 0 else "explicit"
        cached = build_tract_mesh3d_payload(vec, parameter_schema="vtl_physical_19d", tongue_root_mode=mode)
        ref = _build_uncached_reference(vec, parameter_schema="vtl_physical_19d", tongue_root_mode=mode)

        assert cached["return_code"] == 0
        diag = cached["reference_renderer_diagnostics"]
        assert diag["surface_count"] == 32
        assert diag["triangle_count"] == 4854
        assert diag["automatic_tongue_root"] is (mode == "automatic")
        assert len(cached["surfaces"]) == 32
        assert len(ref["surfaces"]) == 32

        for s_cached, s_ref in zip(cached["surfaces"], ref["surfaces"]):
            assert s_cached["surface_index"] == s_ref["surface_index"]
            assert s_cached["surface_name"] == s_ref["surface_name"]
            assert s_cached["num_vertices"] == s_ref["num_vertices"]
            assert s_cached["num_triangles"] == s_ref["num_triangles"]
            assert s_cached["indices"] == s_ref["indices"]
            for p_c, p_r in zip(s_cached["positions"], s_ref["positions"]):
                delta = abs(p_c - p_r)
                if delta > max_vertex_delta:
                    max_vertex_delta = delta

        for p_cached, p_ref in zip(cached["paths"], ref["paths"]):
            assert p_cached["name"] == p_ref["name"]
            for v_c, v_r in zip(p_cached["positions"], p_ref["positions"]):
                max_vertex_delta = max(max_vertex_delta, abs(v_c - v_r))

        assert diag["limited_params"] == ref["limited_params"]

    assert max_vertex_delta < 1.0e-6, f"vertex delta {max_vertex_delta} exceeded 1e-6"


def test_mesh3d_hot_frame_average_latency_under_25ms() -> None:
    frames = _dynamic_frames()
    # Cold warmup (outside timed hot loop)
    build_tract_mesh3d_payload(frames[0], parameter_schema="vtl_physical_19d", tongue_root_mode="explicit")

    t_start = time.perf_counter()
    for vec in frames:
        res = build_tract_mesh3d_payload(vec, parameter_schema="vtl_physical_19d", tongue_root_mode="explicit")
        assert res["reference_renderer_diagnostics"]["surface_count"] == 32
        assert res["reference_renderer_diagnostics"]["triangle_count"] == 4854
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    avg_ms = elapsed_ms / len(frames)
    assert avg_ms < 25.0, f"hot-frame average latency {avg_ms:.2f} ms >= 25.0 ms"


def test_mesh3d_thread_safety_concurrent_calls() -> None:
    frames = _dynamic_frames()[:4]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(
                lambda v: build_tract_mesh3d_payload(v, parameter_schema="vtl_physical_19d", tongue_root_mode="explicit"),
                frames * 2,
            )
        )
    for res in results:
        assert res["reference_renderer_diagnostics"]["surface_count"] == 32
        assert res["reference_renderer_diagnostics"]["triangle_count"] == 4854


def test_mesh3d_compact_active_only_omit_indices_and_rounding() -> None:
    vec = _dynamic_frames()[4]
    full = build_tract_mesh3d_payload(vec, parameter_schema="vtl_physical_19d", tongue_root_mode="explicit")
    compact_first = build_tract_mesh3d_payload(
        vec,
        parameter_schema="vtl_physical_19d",
        tongue_root_mode="explicit",
        active_only=True,
        omit_indices=False,
        round_decimals=3,
    )
    compact_hot = build_tract_mesh3d_payload(
        vec,
        parameter_schema="vtl_physical_19d",
        tongue_root_mode="explicit",
        active_only=True,
        omit_indices=True,
        round_decimals=3,
    )

    assert full["compact"] is False
    assert full["active_only"] is False
    assert full["indices_omitted"] is False
    assert len(full["surfaces"]) == 32

    assert compact_first["compact"] is True
    assert compact_first["active_only"] is True
    assert compact_first["indices_omitted"] is False
    assert {s["surface_index"] for s in compact_first["surfaces"]} == ACTIVE_ANATOMICAL_SURFACE_INDICES
    assert compact_first["reference_renderer_diagnostics"]["surface_count"] == 11

    assert compact_hot["compact"] is True
    assert compact_hot["active_only"] is True
    assert compact_hot["indices_omitted"] is True
    assert {s["surface_index"] for s in compact_hot["surfaces"]} == ACTIVE_ANATOMICAL_SURFACE_INDICES

    full_by_idx = {s["surface_index"]: s for s in full["surfaces"]}
    for s_first, s_hot in zip(compact_first["surfaces"], compact_hot["surfaces"]):
        s_full = full_by_idx[s_first["surface_index"]]
        assert "indices" in s_first
        assert s_first["indices"] == s_full["indices"]
        assert "indices" not in s_hot
        assert s_hot["num_triangles"] == s_full["num_triangles"]
        assert len(s_hot["positions"]) == len(s_full["positions"])
        for p_full, p_round in zip(s_full["positions"], s_hot["positions"]):
            assert abs(p_full - p_round) <= 0.00051

    full_bytes = len(json.dumps(full, separators=(",", ":")).encode("utf-8"))
    first_bytes = len(json.dumps(compact_first, separators=(",", ":")).encode("utf-8"))
    hot_bytes = len(json.dumps(compact_hot, separators=(",", ":")).encode("utf-8"))
    assert first_bytes < full_bytes * 0.5
    assert hot_bytes < first_bytes


def test_server_geometry_3d_compact_flags_and_validation() -> None:
    vec = _dynamic_frames()[2]
    resp = _handle_payload(
        {
            "request_id": "compact-test-1",
            "type": "geometry_3d",
            "current_tract_params": vec,
            "parameter_schema": "vtl_physical_19d",
            "tongue_root_mode": "explicit",
            "active_only": True,
            "omit_indices": True,
            "round_decimals": 3,
        }
    )
    assert resp["status"] == "ok"
    assert resp["compact"] is True
    assert resp["active_only"] is True
    assert resp["indices_omitted"] is True
    assert len(resp["surfaces"]) == 11
    assert all("indices" not in s for s in resp["surfaces"])

    bad_round = _handle_payload(
        {
            "request_id": "compact-test-2",
            "type": "geometry_3d",
            "current_tract_params": vec,
            "round_decimals": True,
        }
    )
    assert bad_round["status"] == "error"

    bad_active = _handle_payload(
        {
            "request_id": "compact-test-3",
            "type": "geometry_3d",
            "current_tract_params": vec,
            "active_only": "yes",
        }
    )
    assert bad_active["status"] == "error"

    with pytest.raises(ValueError):
        build_tract_mesh3d_payload(vec, round_decimals=-1)
