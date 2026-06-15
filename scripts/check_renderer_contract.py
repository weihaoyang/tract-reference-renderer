from __future__ import annotations

from tract_reference_renderer.renderer import render_tract_svg


def main() -> None:
    result = render_tract_svg(
        [0.5] * 16 + [0.0, 0.0, 0.0],
        parameter_schema="owned_product_normalized_19d",
    )
    svg = result.svg
    required_tokens = [
        "data-helper='tract-reference-renderer'",
        "data-coordinate-frame='centerline-section-airway-v1'",
        "tract-airway-lumen",
        "tract-upper-boundary",
        "tract-lower-boundary",
        "data-role='centerline-section-airway'",
    ]
    missing = [token for token in required_tokens if token not in svg]
    forbidden = [
        token
        for token in [
            "<polyline",
            "<script",
            "<foreignObject",
            "tract-midsagittal-context",
            "data-role='midsagittal-outline-context'",
            "data-role='vtl-midsagittal-reference'",
            "data-role='secondary-articulator-guide'",
            "tract-tongue-body",
            "tract-tongue-boundary",
            "tract-epiglottis",
            "data-role='helper-tongue-boundary'",
            "data-coordinate-frame='midsagittal-reference-v1'",
        ]
        if token in svg
    ]
    if missing or forbidden:
        details = []
        if missing:
            details.append("missing: " + ", ".join(missing))
        if forbidden:
            details.append("forbidden: " + ", ".join(forbidden))
        raise SystemExit("; ".join(details))
    print("renderer_contract=ok")


if __name__ == "__main__":
    main()
