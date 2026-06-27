from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from html import escape
from typing import Any, Dict, List, Optional, Sequence

from .vocal_tract.dynamic_geometry import calc_surfaces
from .vocal_tract.geometry import VocalTract
from .vocal_tract.params import ParamIndex

DEFAULT_WIDTH_PX = 640
DEFAULT_HEIGHT_PX = 640
_SVG_PADDING_X_PX = 80.0
_SVG_PADDING_Y_PX = 56.0


@dataclass
class RenderDiagnostics:
    render_target: str
    camera_mode: str
    view_scale: float
    param_count: int
    neutral_param_count: int
    parameter_space: str
    primary_boundary_source: str
    upper_outline_points: int
    lower_outline_points: int
    tongue_outline_points: int
    epiglottis_outline_points: int


@dataclass
class RenderResult:
    svg: str
    width_px: int
    height_px: int
    diagnostics: RenderDiagnostics


@dataclass(frozen=True)
class AirwayDisplayPaths:
    lumen: str
    upper: str
    lower: str
    tongue: str
    epiglottis: str


def _coerce_param_vector(values: Sequence[float]) -> List[float]:
    try:
        vector = [float(value) for value in values]
    except (TypeError, ValueError) as exc:
        raise ValueError("tract params must be numeric") from exc
    expected = int(ParamIndex.NUM_PARAMS)
    if len(vector) != expected:
        raise ValueError(f"tract params must have length {expected}")
    return vector


def _looks_like_owned_normalized_vector(vector: Sequence[float]) -> bool:
    if len(vector) != int(ParamIndex.NUM_PARAMS):
        return False
    for index, value in enumerate(vector):
        if index in (int(ParamIndex.TS1), int(ParamIndex.TS2), int(ParamIndex.TS3)):
            if not -1.0 <= float(value) <= 1.0:
                return False
        elif not 0.0 <= float(value) <= 1.0:
            return False
    return True


def _decode_owned_normalized_vector(vocal_tract: VocalTract, vector: Sequence[float]) -> List[float]:
    decoded: List[float] = []
    for index, value in enumerate(vector):
        param = vocal_tract.params[index]
        lo = float(param.min_val)
        neutral = float(param.neutral_val)
        hi = float(param.max_val)
        normalized = min(max(float(value), 0.0), 1.0)
        if normalized <= 0.5:
            decoded.append(lo + (normalized / 0.5) * (neutral - lo))
        else:
            decoded.append(neutral + ((normalized - 0.5) / 0.5) * (hi - neutral))
    return decoded


def _resolve_parameter_space(
    vocal_tract: VocalTract,
    vector: Sequence[float],
    parameter_schema: str | None = None,
) -> tuple[List[float], str]:
    schema = str(parameter_schema or "").strip()
    if schema in {"owned_product_normalized_19d", "owned_normalized_19d"}:
        return _decode_owned_normalized_vector(vocal_tract, vector), "owned_product_normalized_19d"
    if schema in {"vtl_physical_19d", "physical_19d"}:
        return list(vector), "vtl_physical_19d"
    if schema not in {"", "auto"}:
        raise ValueError(f"unsupported parameter_schema: {schema}")
    if _looks_like_owned_normalized_vector(vector):
        return _decode_owned_normalized_vector(vocal_tract, vector), "owned_product_normalized_19d_auto"
    return list(vector), "vtl_physical_19d"


def _iter_outline_points(vocal_tract: VocalTract) -> List[Any]:
    return [
        *vocal_tract.upper_outline.p,
        *vocal_tract.lower_outline.p,
        *vocal_tract.tongue_outline.p,
        *vocal_tract.epiglottis_outline.p,
    ]


def _primary_airway_boundaries(vocal_tract: VocalTract) -> tuple[List[Any], List[Any]]:
    upper: List[Any] = []
    lower: List[Any] = []
    for center_point in getattr(vocal_tract, "center_line", []):
        point = getattr(center_point, "point", None)
        normal = getattr(center_point, "normal", None)
        if point is None or normal is None:
            continue
        max_v = float(getattr(center_point, "max_v", 0.0))
        min_v = float(getattr(center_point, "min_v", 0.0))
        if max_v < min_v:
            max_v, min_v = min_v, max_v
        upper.append(type(point)(float(point.x) + float(normal.x) * max_v, float(point.y) + float(normal.y) * max_v))
        lower.append(type(point)(float(point.x) + float(normal.x) * min_v, float(point.y) + float(normal.y) * min_v))
    if len(upper) >= 8 and len(lower) >= 8:
        return _thin_display_points(_without_display_spikes(upper)), _thin_display_points(_without_display_spikes(lower))
    return list(vocal_tract.upper_outline.p), list(vocal_tract.lower_outline.p)


def _build_view_transform(vocal_tract: VocalTract, width_px: int, height_px: int) -> tuple[float, float, float]:
    return _build_view_transform_from_points(_primary_airway_boundaries(vocal_tract), vocal_tract, width_px, height_px)


def _build_view_transform_from_points(
    primary_boundaries: tuple[List[Any], List[Any]],
    vocal_tract: VocalTract,
    width_px: int,
    height_px: int,
) -> tuple[float, float, float]:
    upper, lower = primary_boundaries
    points = [*upper, *lower, *vocal_tract.tongue_outline.p, *vocal_tract.epiglottis_outline.p]
    if not points:
        return 1.0, width_px * 0.5, height_px * 0.5
    min_x = min(float(point.x) for point in points)
    max_x = max(float(point.x) for point in points)
    min_y = min(float(point.y) for point in points)
    max_y = max(float(point.y) for point in points)
    span_x = max(max_x - min_x, 1.0e-6)
    span_y = max(max_y - min_y, 1.0e-6)
    drawable_width = max(float(width_px) - 2.0 * _SVG_PADDING_X_PX, 1.0)
    drawable_height = max(float(height_px) - 2.0 * _SVG_PADDING_Y_PX, 1.0)
    scale = min(drawable_width / span_x, drawable_height / span_y)
    offset_x = (float(width_px) - span_x * scale) * 0.5 - min_x * scale
    offset_y = (float(height_px) - span_y * scale) * 0.5 + max_y * scale
    return scale, offset_x, offset_y


@lru_cache(maxsize=16)
def _neutral_view_transform(width_px: int, height_px: int) -> tuple[float, float, float]:
    vocal_tract = VocalTract()
    neutral_vector = neutral_param_vector()
    _apply_params(vocal_tract, neutral_vector, "vtl_physical_19d", geometry_mode="2d")
    return _build_view_transform_from_points(_primary_airway_boundaries(vocal_tract), vocal_tract, width_px, height_px)


def _path_commands(points: Sequence[Any], scale: float, offset_x: float, offset_y: float) -> str:
    commands: List[str] = []
    for index, point in enumerate(points):
        command = "M" if index == 0 else "L"
        commands.append(f"{command} {point.x * scale + offset_x:.2f} {offset_y - point.y * scale:.2f}")
    return " ".join(commands)


def _point_distance(left: Any, right: Any) -> float:
    dx = float(left.x) - float(right.x)
    dy = float(left.y) - float(right.y)
    return (dx * dx + dy * dy) ** 0.5


def _without_display_spikes(points: Sequence[Any]) -> List[Any]:
    cleaned = list(points)
    changed = True
    while changed and len(cleaned) >= 3:
        changed = False
        next_points: List[Any] = [cleaned[0]]
        for index in range(1, len(cleaned) - 1):
            previous = next_points[-1]
            current = cleaned[index]
            following = cleaned[index + 1]
            incoming = _point_distance(previous, current)
            outgoing = _point_distance(current, following)
            chord = _point_distance(previous, following)
            detour = incoming + outgoing
            is_local_spike = (
                incoming > 0.75
                and outgoing > 0.75
                and chord > 1.0e-6
                and detour > max(1.5, chord * 4.0)
            )
            if is_local_spike:
                changed = True
                continue
            next_points.append(current)
        next_points.append(cleaned[-1])
        cleaned = next_points
    return cleaned


def _thin_display_points(points: Sequence[Any], max_points: int = 56) -> List[Any]:
    cleaned = list(points)
    if len(cleaned) <= max_points:
        return cleaned
    last_index = len(cleaned) - 1
    keep_indexes = {
        0,
        last_index,
        *(
            round(index * last_index / float(max_points - 1))
            for index in range(1, max_points - 1)
        ),
    }
    return [point for index, point in enumerate(cleaned) if index in keep_indexes]


def _closed_path(points: Sequence[Any], scale: float, offset_x: float, offset_y: float) -> str:
    path = _path_commands(points, scale, offset_x, offset_y)
    return f"{path} Z" if path else ""


def _airway_path(vocal_tract: VocalTract, scale: float, offset_x: float, offset_y: float) -> str:
    upper = list(vocal_tract.upper_outline.p)
    lower = list(vocal_tract.lower_outline.p)
    if not upper or not lower:
        return ""
    return f"{_path_commands(upper, scale, offset_x, offset_y)} {_path_commands(list(reversed(lower)), scale, offset_x, offset_y).replace('M', 'L', 1)} Z"


def _airway_path_from_boundaries(
    upper: Sequence[Any],
    lower: Sequence[Any],
    scale: float,
    offset_x: float,
    offset_y: float,
) -> str:
    if not upper or not lower:
        return ""
    lower_reversed = _path_commands(list(reversed(lower)), scale, offset_x, offset_y)
    return f"{_path_commands(upper, scale, offset_x, offset_y)} {lower_reversed.replace('M', 'L', 1)} Z"


def _build_airway_display_paths(
    vocal_tract: VocalTract,
    scale: float,
    offset_x: float,
    offset_y: float,
) -> AirwayDisplayPaths:
    upper, lower = _primary_airway_boundaries(vocal_tract)
    tongue_outline = _without_display_spikes(vocal_tract.tongue_outline.p)
    return AirwayDisplayPaths(
        lumen=_airway_path_from_boundaries(upper, lower, scale, offset_x, offset_y),
        upper=_path_commands(upper, scale, offset_x, offset_y),
        lower=_path_commands(lower, scale, offset_x, offset_y),
        tongue=_path_commands(tongue_outline, scale, offset_x, offset_y),
        epiglottis=_closed_path(vocal_tract.epiglottis_outline.p, scale, offset_x, offset_y),
    )


def _svg_path_element(
    *,
    d: str,
    css_class: str,
    fill: str = "none",
    stroke: str = "none",
    stroke_width: float = 0.0,
    opacity: float | None = None,
    extra: str = "",
) -> str:
    if not d:
        return ""
    opacity_attr = "" if opacity is None else f" opacity='{opacity:.3f}'"
    stroke_width_attr = "" if stroke_width <= 0.0 else f" stroke-width='{stroke_width:g}'"
    extra_attr = f" {extra.strip()}" if extra.strip() else ""
    return (
        f"<path class='{escape(css_class)}' d='{escape(d, quote=True)}' fill='{fill}' "
        f"stroke='{stroke}'{stroke_width_attr}{opacity_attr}{extra_attr}/>"
    )


def _build_svg(vocal_tract: VocalTract, width_px: int, height_px: int) -> str:
    scale, offset_x, offset_y = _build_view_transform(vocal_tract, width_px, height_px)
    return _build_svg_with_transform(vocal_tract, width_px, height_px, scale, offset_x, offset_y)


def _build_svg_with_transform(
    vocal_tract: VocalTract,
    width_px: int,
    height_px: int,
    scale: float,
    offset_x: float,
    offset_y: float,
) -> str:
    paths = _build_airway_display_paths(vocal_tract, scale, offset_x, offset_y)
    rounded_join = "stroke-linejoin='round'"
    rounded_line = "stroke-linecap='round' stroke-linejoin='round'"
    airway_style = f"{rounded_join} data-role='product-2d-airway'"
    upper_style = f"{rounded_line} data-role='product-2d-upper-boundary'"
    lower_style = f"{rounded_line} data-role='product-2d-lower-boundary'"
    tongue_style = f"{rounded_line} data-role='product-2d-tongue'"
    epiglottis_style = f"{rounded_join} data-role='product-2d-epiglottis'"
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width_px}' height='{height_px}' "
        f"viewBox='0 0 {width_px} {height_px}' data-helper='tract-reference-renderer' "
        "data-coordinate-frame='midsagittal-product-2d-v1' data-role='product-2d-vocal-tract'>"
        "<defs>"
        "<linearGradient id='airway-fill' x1='0' x2='1' y1='0' y2='1'>"
        "<stop offset='0%' stop-color='#E0F2FE'/>"
        "<stop offset='100%' stop-color='#F8FAFC'/>"
        "</linearGradient>"
        "<filter id='soft-shadow' x='-20%' y='-20%' width='140%' height='140%'>"
        "<feDropShadow dx='0' dy='3' stdDeviation='5' flood-color='#0f172a' flood-opacity='0.12'/>"
        "</filter>"
        "</defs>"
        f"<rect x='0' y='0' width='{width_px}' height='{height_px}' rx='18' fill='#FBFDFF'/>"
        f"{_svg_path_element(d=paths.lumen, css_class='product-airway-lumen', fill='url(#airway-fill)', stroke='#BAE6FD', stroke_width=0.9, opacity=0.34, extra=airway_style)}"
        f"{_svg_path_element(d=paths.epiglottis, css_class='product-epiglottis-outline', fill='none', stroke='#7C3AED', stroke_width=0.8, opacity=0.14, extra=epiglottis_style)}"
        f"{_svg_path_element(d=paths.upper, css_class='product-upper-boundary', stroke='#0F5E9C', stroke_width=2.6, opacity=0.96, extra=upper_style)}"
        f"{_svg_path_element(d=paths.lower, css_class='product-lower-boundary', stroke='#0F766E', stroke_width=2.6, opacity=0.94, extra=lower_style)}"
        f"{_svg_path_element(d=paths.tongue, css_class='product-tongue-outline', stroke='#BE123C', stroke_width=1.3, opacity=0.32, extra=tongue_style)}"
        "</svg>"
    )


def _apply_params(
    vocal_tract: VocalTract,
    vector: Sequence[float],
    parameter_schema: str | None = None,
    geometry_mode: str = "full",
) -> tuple[str, List[float]]:
    resolved_vector, parameter_space = _resolve_parameter_space(vocal_tract, vector, parameter_schema)
    for index, value in enumerate(vector):
        param = vocal_tract.params[index]
        bounded = min(max(float(resolved_vector[index]), float(param.min_val)), float(param.max_val))
        param.value = bounded
        param.limited_value = bounded
    normalized_mode = str(geometry_mode or "full").strip().lower()
    if normalized_mode == "2d":
        calc_surfaces(vocal_tract)
        vocal_tract.center_line = []
        vocal_tract.center_line_points = []
        vocal_tract.center_line_normals = []
        vocal_tract.rough_center_line = []
        vocal_tract.cross_sections = []
        vocal_tract.center_line_length = 0.0
    else:
        vocal_tract.calculate_all()
    return parameter_space, resolved_vector


def neutral_param_vector() -> List[float]:
    vocal_tract = VocalTract()
    return [float(param.neutral_val) for param in vocal_tract.params]


_CACHED_2D_VOCAL_TRACT: VocalTract | None = None


def _get_cached_2d_vocal_tract() -> VocalTract:
    global _CACHED_2D_VOCAL_TRACT
    if _CACHED_2D_VOCAL_TRACT is None:
        _CACHED_2D_VOCAL_TRACT = VocalTract()
    return _CACHED_2D_VOCAL_TRACT


def render_tract_svg(
    tract_params: Sequence[float],
    *,
    width_px: int = DEFAULT_WIDTH_PX,
    height_px: int = DEFAULT_HEIGHT_PX,
    render_target: str = "current",
    parameter_schema: str | None = None,
    geometry_mode: str = "full",
    camera_mode: str | None = None,
) -> RenderResult:
    vector = _coerce_param_vector(tract_params)
    normalized_mode = str(geometry_mode or "full").strip().lower()
    vocal_tract = _get_cached_2d_vocal_tract() if normalized_mode == "2d" else VocalTract()
    parameter_space, resolved_vector = _apply_params(vocal_tract, vector, parameter_schema, geometry_mode=normalized_mode)
    upper_boundary, lower_boundary = _primary_airway_boundaries(vocal_tract)
    normalized_camera_mode = str(camera_mode or "auto").strip().lower()
    if normalized_camera_mode in {"neutral", "neutral_locked", "fixed", "fixed_camera"}:
        scale, offset_x, offset_y = _neutral_view_transform(width_px, height_px)
        svg = _build_svg_with_transform(vocal_tract, width_px, height_px, scale, offset_x, offset_y)
        camera_label = "neutral_locked"
    else:
        scale, offset_x, offset_y = _build_view_transform(vocal_tract, width_px, height_px)
        svg = _build_svg_with_transform(vocal_tract, width_px, height_px, scale, offset_x, offset_y)
        camera_label = "auto_fit"
    diagnostics = RenderDiagnostics(
        render_target=render_target,
        camera_mode=camera_label,
        view_scale=float(scale),
        param_count=len(vector),
        neutral_param_count=sum(
            1
            for index, value in enumerate(resolved_vector)
            if abs(float(value) - float(vocal_tract.params[index].neutral_val)) <= 1.0e-9
        ),
        parameter_space=parameter_space,
        primary_boundary_source="centerline_profile_boundaries" if normalized_mode != "2d" else "outline_fallback_2d_only",
        upper_outline_points=len(upper_boundary),
        lower_outline_points=len(lower_boundary),
        tongue_outline_points=len(vocal_tract.tongue_outline.p),
        epiglottis_outline_points=len(vocal_tract.epiglottis_outline.p),
    )
    return RenderResult(
        svg=svg,
        width_px=width_px,
        height_px=height_px,
        diagnostics=diagnostics,
    )


def render_svg_pair(
    *,
    current_tract_params: Sequence[float],
    target_tract_params: Optional[Sequence[float]] = None,
    render_target: str = "current",
    width_px: int = DEFAULT_WIDTH_PX,
    height_px: int = DEFAULT_HEIGHT_PX,
    parameter_schema: str | None = None,
    geometry_mode: str = "full",
    camera_mode: str | None = None,
) -> Dict[str, Any]:
    if render_target not in {"current", "target", "both"}:
        raise ValueError("render_target must be one of: current, target, both")
    current_result: Optional[RenderResult] = None
    target_result: Optional[RenderResult] = None
    if render_target in {"current", "both"}:
        current_result = render_tract_svg(
            current_tract_params,
            width_px=width_px,
            height_px=height_px,
            render_target="current",
            parameter_schema=parameter_schema,
            geometry_mode=geometry_mode,
            camera_mode=camera_mode,
        )
    if render_target in {"target", "both"}:
        if target_tract_params is None:
            raise ValueError("target_tract_params is required when render_target is 'target' or 'both'")
        target_result = render_tract_svg(
            target_tract_params,
            width_px=width_px,
            height_px=height_px,
            render_target="target",
            parameter_schema=parameter_schema,
            geometry_mode=geometry_mode,
            camera_mode=camera_mode,
        )
    diagnostics: Dict[str, Any] = {"render_target": render_target}
    if current_result is not None:
        diagnostics["current"] = asdict(current_result.diagnostics)
    if target_result is not None:
        diagnostics["target"] = asdict(target_result.diagnostics)
    return {
        "current_svg": current_result.svg if current_result is not None else None,
        "target_svg": target_result.svg if target_result is not None else None,
        "width_px": width_px,
        "height_px": height_px,
        "diagnostics": diagnostics,
    }
