from __future__ import annotations

import re

from tract_reference_renderer.renderer import render_tract_svg


def main() -> None:
    result = render_tract_svg(
        [0.5] * 16 + [0.0, 0.0, 0.0],
        parameter_schema="owned_product_normalized_19d",
    )
    svg = result.svg
    required_tokens = [
        "data-helper='tract-reference-renderer'",
        "data-coordinate-frame='midsagittal-reference-v1'",
        "tract-airway-lumen",
        "tract-tongue-body",
        "tract-epiglottis",
        "tract-upper-boundary",
        "tract-lower-boundary",
        "tract-tongue-boundary",
    ]
    missing = [token for token in required_tokens if token not in svg]
    forbidden = [token for token in ["<polyline", "<script", "<foreignObject"] if token in svg]
    tongue_match = re.search(r"<path class='tract-tongue-body'[^>]+>", svg)
    tongue_element = tongue_match.group(0) if tongue_match else ""
    if "fill='none'" not in tongue_element or " Z'" in tongue_element:
        raise SystemExit("tract-tongue-body must render as an open helper curve, not a closed filled blob")
    if "stroke-width='9'" in tongue_element or "stroke='#F3A9BE'" in tongue_element:
        raise SystemExit("tract-tongue-body must stay a light reference curve, not a heavy display mass")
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
