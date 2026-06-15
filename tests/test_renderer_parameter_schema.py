from tract_reference_renderer.renderer import render_tract_svg
from tract_reference_renderer.drag_solver import solve_drag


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
