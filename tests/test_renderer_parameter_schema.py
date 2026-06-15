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


def test_svg_tongue_layer_is_light_open_curve_not_filled_display_mass() -> None:
    result = render_tract_svg(
        [0.5] * 16 + [0.0, 0.0, 0.0],
        parameter_schema="owned_product_normalized_19d",
    )

    tongue_element = next(
        part for part in result.svg.split("/>") if "class='tract-tongue-body'" in part
    )

    assert "fill='none'" in tongue_element
    assert " Z'" not in tongue_element
    assert "stroke-width='9'" not in tongue_element
    assert "stroke='#F3A9BE'" not in tongue_element


def test_neutral_svg_keeps_product_section_readable_inside_square_canvas() -> None:
    result = render_tract_svg(
        [0.5] * 19,
        parameter_schema="owned_product_normalized_19d",
    )

    airway_bbox = _path_bbox(result.svg, "tract-airway-lumen")
    tongue_bbox = _path_bbox(result.svg, "tract-tongue-body")
    upper_bbox = _path_bbox(result.svg, "tract-upper-boundary")
    lower_bbox = _path_bbox(result.svg, "tract-lower-boundary")

    assert result.width_px == result.height_px == 640
    assert airway_bbox[0] >= 56
    assert airway_bbox[2] <= 584
    assert airway_bbox[1] >= 58
    assert airway_bbox[3] <= 582
    assert 0.32 <= (airway_bbox[2] - airway_bbox[0]) / result.width_px <= 0.76
    assert 0.40 <= (airway_bbox[3] - airway_bbox[1]) / result.height_px <= 0.82
    assert tongue_bbox[1] > upper_bbox[1] + 24
    assert tongue_bbox[3] < lower_bbox[3] - 24


def test_neutral_svg_prioritizes_reference_contours_over_filled_display_mass() -> None:
    result = render_tract_svg(
        [0.5] * 19,
        parameter_schema="owned_product_normalized_19d",
    )

    airway_element = next(
        part for part in result.svg.split("/>") if "class='tract-airway-lumen'" in part
    )
    upper_element = next(
        part for part in result.svg.split("/>") if "class='tract-upper-boundary'" in part
    )
    lower_element = next(
        part for part in result.svg.split("/>") if "class='tract-lower-boundary'" in part
    )
    envelope_element = next(
        part for part in result.svg.split("/>") if "class='tract-midsagittal-context'" in part
    )

    assert "opacity='0.720'" in airway_element
    assert "filter='url(#soft-shadow)'" in airway_element
    assert "data-role='centerline-section-airway'" in airway_element
    assert "stroke-width='3.1'" in upper_element
    assert "stroke-width='3'" in lower_element
    assert "fill='#E8F6FB'" in envelope_element
    assert "stroke='#94A3B8'" in envelope_element
    assert "opacity='0.180'" in envelope_element
    assert "data-role='vtl-midsagittal-reference'" in envelope_element


def test_neutral_svg_exposes_complete_section_envelope_from_helper() -> None:
    result = render_tract_svg(
        [0.5] * 19,
        parameter_schema="owned_product_normalized_19d",
    )

    airway_bbox = _path_bbox(result.svg, "tract-airway-lumen")
    envelope_bbox = _path_bbox(result.svg, "tract-midsagittal-context")
    upper_bbox = _path_bbox(result.svg, "tract-upper-boundary")
    lower_bbox = _path_bbox(result.svg, "tract-lower-boundary")

    assert "class='tract-midsagittal-context'" in result.svg
    assert "data-helper='tract-reference-renderer'" in result.svg
    assert airway_bbox[0] >= envelope_bbox[0]
    assert airway_bbox[2] <= envelope_bbox[2]
    assert airway_bbox[3] <= envelope_bbox[3]
    assert upper_bbox[0] >= envelope_bbox[0]
    assert lower_bbox[1] >= envelope_bbox[1]
    assert "data-role='centerline-section-airway'" in result.svg
    assert "data-role='vtl-midsagittal-reference'" in result.svg


def test_neutral_svg_uses_centerline_section_as_primary_2d_shape() -> None:
    result = render_tract_svg(
        [0.5] * 19,
        parameter_schema="owned_product_normalized_19d",
    )

    airway_bbox = _path_bbox(result.svg, "tract-airway-lumen")
    envelope_bbox = _path_bbox(result.svg, "tract-midsagittal-context")
    upper_element = next(
        part for part in result.svg.split("/>") if "class='tract-upper-boundary'" in part
    )

    assert "data-role='centerline-section-airway'" in result.svg
    assert "data-role='centerline-section-upper'" in upper_element
    assert airway_bbox[0] >= envelope_bbox[0]
    assert airway_bbox[2] <= envelope_bbox[2]
    assert airway_bbox[3] <= envelope_bbox[3]


def test_neutral_svg_keeps_tongue_as_secondary_guide_not_airway_boundary() -> None:
    result = render_tract_svg(
        [0.5] * 19,
        parameter_schema="owned_product_normalized_19d",
    )

    lower_element = next(
        part for part in result.svg.split("/>") if "class='tract-lower-boundary'" in part
    )
    tongue_element = next(
        part for part in result.svg.split("/>") if "class='tract-tongue-body'" in part
    )
    lower_bbox = _path_bbox(result.svg, "tract-lower-boundary")
    tongue_bbox = _path_bbox(result.svg, "tract-tongue-body")

    assert "data-role='centerline-section-lower'" in lower_element
    assert lower_bbox[3] > tongue_bbox[3] + 24
    assert "data-role='secondary-articulator-guide'" in tongue_element
    assert "stroke-dasharray='5 9'" in tongue_element
    assert "stroke-width='0.9'" in tongue_element
    assert "opacity='0.140'" in tongue_element


def test_tongue_shadow_is_subordinate_to_primary_airway_contours() -> None:
    result = render_tract_svg(
        [0.5] * 19,
        parameter_schema="owned_product_normalized_19d",
    )

    upper_element = next(
        part for part in result.svg.split("/>") if "class='tract-upper-boundary'" in part
    )
    lower_element = next(
        part for part in result.svg.split("/>") if "class='tract-lower-boundary'" in part
    )
    tongue_shadow_element = next(
        part for part in result.svg.split("/>") if "class='tract-tongue-boundary'" in part
    )

    assert "stroke-width='3.1'" in upper_element
    assert "stroke-width='3'" in lower_element
    assert "data-role='secondary-articulator-guide'" in tongue_shadow_element
    assert "stroke-width='0.55'" in tongue_shadow_element
    assert "opacity='0.080'" in tongue_shadow_element
