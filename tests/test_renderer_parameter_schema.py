from tract_reference_renderer.renderer import render_tract_svg
from tract_reference_renderer.drag_solver import solve_drag
import re


def _path_bbox(svg: str, css_class: str) -> tuple[float, float, float, float]:
    match = re.search(r"class='" + re.escape(css_class) + r"' d='([^']+)'", svg)
    assert match is not None
    values = [float(value) for value in re.findall(r"-?\d+(?:\.\d+)?", match.group(1))]
    points = list(zip(values[0::2], values[1::2]))
    assert points
    return (
        min(x for x, _y in points),
        min(y for _x, y in points),
        max(x for x, _y in points),
        max(y for _x, y in points),
    )


def _path_d(svg: str, css_class: str) -> str:
    match = re.search(r"class='" + re.escape(css_class) + r"' d='([^']+)'", svg)
    assert match is not None
    return match.group(1)


def _path_points(svg: str, css_class: str) -> list[tuple[float, float]]:
    d = _path_d(svg, css_class)
    values = [float(value) for value in re.findall(r"-?\d+(?:\.\d+)?", d)]
    return list(zip(values[0::2], values[1::2]))


def test_owned_normalized_midpoint_is_neutral_for_all_parameters() -> None:
    result = render_tract_svg(
        [0.5] * 19,
        parameter_schema="owned_product_normalized_19d",
    )

    assert result.diagnostics.parameter_space == "owned_product_normalized_19d"
    assert result.diagnostics.neutral_param_count == 19


def test_vtl_physical_neutral_vector_reports_all_parameters_neutral() -> None:
    result = render_tract_svg(
        [
            1.0,
            -4.75,
            0.0,
            -2.0,
            -0.07,
            0.95,
            0.0,
            -0.1,
            -0.4,
            -1.46,
            3.5,
            -1.0,
            2.0,
            0.5,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        parameter_schema="vtl_physical_19d",
    )

    assert result.diagnostics.parameter_space == "vtl_physical_19d"
    assert result.diagnostics.neutral_param_count == 19


def test_owned_normalized_drag_solve_clamps_tongue_side_to_unit_range() -> None:
    result = solve_drag(
        control_id="tongue_side_handle",
        target_xyz_cm=(-0.4, -0.2, -0.7),
        tract_params=[0.5] * 19,
        parameter_schema="owned_product_normalized_19d",
    )

    assert result["blocked"] is False
    assert result["parameter_vector"][16:19] == [0.0, 0.0, 0.0]


def test_svg_omits_articulator_debug_layers_from_product_2d_contour() -> None:
    result = render_tract_svg(
        [0.5] * 16 + [0.0, 0.0, 0.0],
        parameter_schema="owned_product_normalized_19d",
    )

    assert "class='tract-tongue-body'" not in result.svg
    assert "class='tract-tongue-boundary'" not in result.svg
    assert "class='tract-epiglottis'" not in result.svg
    assert "data-role='helper-tongue-boundary'" not in result.svg
    assert "data-role='secondary-articulator-guide'" not in result.svg
    assert "stroke-width='9'" not in result.svg
    assert "stroke='#F3A9BE'" not in result.svg


def test_neutral_svg_keeps_product_2d_contour_readable_inside_square_canvas() -> None:
    result = render_tract_svg(
        [0.5] * 19,
        parameter_schema="owned_product_normalized_19d",
    )

    airway_bbox = _path_bbox(result.svg, "product-airway-lumen")
    upper_bbox = _path_bbox(result.svg, "product-upper-boundary")
    lower_bbox = _path_bbox(result.svg, "product-lower-boundary")

    assert result.width_px == result.height_px == 640
    assert airway_bbox[0] >= 56
    assert airway_bbox[2] <= 584
    assert airway_bbox[1] >= 58
    assert airway_bbox[3] <= 582
    assert 0.32 <= (airway_bbox[2] - airway_bbox[0]) / result.width_px <= 0.76
    assert 0.20 <= (airway_bbox[3] - airway_bbox[1]) / result.height_px <= 0.80
    assert upper_bbox[1] <= airway_bbox[1] + 20
    assert lower_bbox[3] >= airway_bbox[3] - 20
    assert upper_bbox[2] > upper_bbox[0]
    assert lower_bbox[2] > lower_bbox[0]
    assert (airway_bbox[2] - airway_bbox[0]) > 280
    assert (airway_bbox[3] - airway_bbox[1]) > 260


def test_neutral_svg_prioritizes_complete_contours_over_filled_display_mass() -> None:
    result = render_tract_svg(
        [0.5] * 19,
        parameter_schema="owned_product_normalized_19d",
    )

    airway_element = next(
        part for part in result.svg.split("/>") if "class='product-airway-lumen'" in part
    )
    upper_element = next(
        part for part in result.svg.split("/>") if "class='product-upper-boundary'" in part
    )
    lower_element = next(
        part for part in result.svg.split("/>") if "class='product-lower-boundary'" in part
    )

    assert "opacity='0.340'" in airway_element
    assert "filter='url(#soft-shadow)'" not in airway_element
    assert "data-role='product-2d-airway'" in airway_element
    assert "stroke-width='2.6'" in upper_element
    assert "opacity='0.960'" in upper_element
    assert "stroke-width='2.6'" in lower_element
    assert "opacity='0.940'" in lower_element
    assert "tract-midsagittal-context" not in result.svg
    assert "data-role='midsagittal-outline-context'" not in result.svg
    assert "data-role='vtl-midsagittal-reference'" not in result.svg


def test_neutral_svg_exposes_current_contour_without_reference_context() -> None:
    result = render_tract_svg(
        [0.5] * 19,
        parameter_schema="owned_product_normalized_19d",
    )

    airway_bbox = _path_bbox(result.svg, "product-airway-lumen")
    upper_bbox = _path_bbox(result.svg, "product-upper-boundary")
    lower_bbox = _path_bbox(result.svg, "product-lower-boundary")

    assert "data-helper='tract-reference-renderer'" in result.svg
    assert "data-role='product-2d-vocal-tract'" in result.svg
    assert "data-role='product-2d-airway'" in result.svg
    assert "data-role='midsagittal-outline-context'" not in result.svg
    assert "data-role='vtl-midsagittal-reference'" not in result.svg
    assert "data-role='secondary-articulator-guide'" not in result.svg
    assert upper_bbox[0] <= airway_bbox[2]
    assert lower_bbox[0] <= airway_bbox[2]
    assert lower_bbox[3] >= upper_bbox[1]


def test_neutral_svg_uses_centerline_airway_as_primary_2d_shape() -> None:
    result = render_tract_svg(
        [0.5] * 19,
        parameter_schema="owned_product_normalized_19d",
    )

    airway_bbox = _path_bbox(result.svg, "product-airway-lumen")
    upper_bbox = _path_bbox(result.svg, "product-upper-boundary")
    lower_bbox = _path_bbox(result.svg, "product-lower-boundary")

    assert result.diagnostics.primary_boundary_source == "centerline_profile_boundaries"
    assert "data-role='product-2d-airway'" in result.svg
    assert airway_bbox[2] > airway_bbox[0]
    assert airway_bbox[3] > airway_bbox[1]
    assert abs(airway_bbox[0] - min(upper_bbox[0], lower_bbox[0])) <= 1.0
    assert abs(airway_bbox[1] - min(upper_bbox[1], lower_bbox[1])) <= 1.0
    assert abs(airway_bbox[2] - max(upper_bbox[2], lower_bbox[2])) <= 1.0
    assert abs(airway_bbox[3] - max(upper_bbox[3], lower_bbox[3])) <= 1.0
    airway_points = _path_points(result.svg, "product-airway-lumen")
    upper_points = _path_points(result.svg, "product-upper-boundary")
    lower_points = _path_points(result.svg, "product-lower-boundary")
    assert airway_points[: len(upper_points)] == upper_points
    assert airway_points[len(upper_points) :] == list(reversed(lower_points))
    assert len(upper_points) == result.diagnostics.upper_outline_points
    assert len(lower_points) == result.diagnostics.lower_outline_points
    assert 24 <= len(upper_points) <= 56
    assert 24 <= len(lower_points) <= 56


def test_neutral_svg_primary_outlines_use_complete_product_2d_without_debug_roles() -> None:
    result = render_tract_svg(
        [0.5] * 19,
        parameter_schema="owned_product_normalized_19d",
    )

    upper_element = next(
        part for part in result.svg.split("/>") if "class='product-upper-boundary'" in part
    )
    lower_element = next(
        part for part in result.svg.split("/>") if "class='product-lower-boundary'" in part
    )
    upper_line_commands = re.findall(r"[ML] ", upper_element)
    lower_line_commands = re.findall(r"[ML] ", lower_element)
    upper_points = _path_points(result.svg, "product-upper-boundary")
    lower_points = _path_points(result.svg, "product-lower-boundary")

    assert len(upper_line_commands) >= 18
    assert len(lower_line_commands) >= 18
    assert min(x for x, _y in upper_points) >= 80.0
    assert max(x for x, _y in lower_points) <= 560.0
    assert min(y for _x, y in lower_points) >= min(y for _x, y in upper_points) - 1.0
    assert max(y for _x, y in lower_points) >= max(y for _x, y in upper_points) - 1.0
    assert lower_points[-1][0] > lower_points[0][0]
    assert "data-role='helper-tongue-boundary'" not in result.svg
    assert "class='tract-tongue-boundary'" not in result.svg


def test_neutral_svg_primary_airway_is_helper_computed_section_not_raw_outer_outline() -> None:
    result = render_tract_svg(
        [0.5] * 19,
        parameter_schema="owned_product_normalized_19d",
    )

    upper_points = _path_points(result.svg, "product-upper-boundary")
    lower_points = _path_points(result.svg, "product-lower-boundary")

    assert result.diagnostics.primary_boundary_source == "centerline_profile_boundaries"
    assert len(upper_points) == len(lower_points)
    assert len(upper_points) != 34
    assert len(lower_points) != 28
    assert len(upper_points) < 64
    assert len(lower_points) < 64


def test_neutral_svg_exports_airway_contour_without_articulator_debug_layers() -> None:
    result = render_tract_svg(
        [0.5] * 19,
        parameter_schema="owned_product_normalized_19d",
    )

    lower_element = next(
        part for part in result.svg.split("/>") if "class='product-lower-boundary'" in part
    )

    assert "data-role='product-2d-lower-boundary'" in lower_element
    assert "data-coordinate-frame='midsagittal-product-2d-v1'" in result.svg
    assert "class='tract-tongue-body'" not in result.svg
    assert "class='tract-tongue-boundary'" not in result.svg
    assert "class='tract-epiglottis'" not in result.svg
    assert "data-role='helper-tongue-boundary'" not in result.svg
    assert "data-role='secondary-articulator-guide'" not in result.svg


def test_neutral_svg_exposes_complete_product_2d_from_helper_not_section_only() -> None:
    result = render_tract_svg(
        [0.5] * 19,
        parameter_schema="owned_product_normalized_19d",
    )

    assert "data-helper='tract-reference-renderer'" in result.svg
    assert "data-coordinate-frame='midsagittal-product-2d-v1'" in result.svg
    assert "data-role='product-2d-vocal-tract'" in result.svg
    assert "data-role='product-2d-airway'" in result.svg
    assert "data-role='product-2d-tongue'" in result.svg
    assert "class='product-tongue-outline'" in result.svg
    assert "data-role='helper-tongue-boundary'" not in result.svg
    assert "class='tract-tongue-boundary'" not in result.svg


def test_default_svg_keeps_primary_airway_contours_clear() -> None:
    result = render_tract_svg(
        [0.5] * 19,
        parameter_schema="owned_product_normalized_19d",
    )

    upper_element = next(
        part for part in result.svg.split("/>") if "class='product-upper-boundary'" in part
    )
    lower_element = next(
        part for part in result.svg.split("/>") if "class='product-lower-boundary'" in part
    )

    assert "stroke-width='2.6'" in upper_element
    assert "stroke-width='2.6'" in lower_element
    assert "tract-midsagittal-context" not in result.svg
    assert "data-role='secondary-articulator-guide'" not in result.svg


def test_lateral_view_hides_debug_annotations_by_default() -> None:
    clean = render_tract_svg(
        [0.5] * 19,
        parameter_schema="owned_product_normalized_19d",
        lateral_view=True,
        show_debug_annotations=False,
    )
    assert "TRX / TRY：显式输入" not in clean.svg
    assert "TS1 " not in clean.svg
    assert "解剖参考图例" in clean.svg

    debug = render_tract_svg(
        [0.5] * 19,
        parameter_schema="owned_product_normalized_19d",
        lateral_view=True,
        show_debug_annotations=True,
    )
    assert "TRX / TRY：显式输入" in debug.svg
    assert "TS1 " in debug.svg
