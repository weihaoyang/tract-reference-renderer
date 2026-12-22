# tract-reference-renderer

Small standalone Python helper package and localhost WebSocket service for rendering helper-owned 2D vocal-tract contour SVGs and 3D tract meshes from 19D tract parameter vectors.

## Scope

This repository contains GPL research/helper code, including copied or transliterated VocalTractLab-style geometry and rendering logic under `src/tract_reference_renderer/`. Treat it as a local research/helper service, not product-runtime code.

## What It Does

- exposes a Python API for rendering a complete helper-owned 2D vocal-tract contour SVG from a 19-parameter vector
- exposes helper-owned Lab control drag solve requests for interactive 2D fitting workflows
- exposes `geometry_3d` WebSocket responses with surface meshes and lip paths for product UIs that must not use an internal geometry fallback
- runs a local WebSocket server on `127.0.0.1:8076` by default
- accepts JSON requests with:
  - `type?: "geometry_3d" | "health"`
  - `request_id: string`
  - `type?: "geometry_2d" | "geometry_3d" | "health" | "list_controls" | "drag_solve" | "multi_drag_solve"`
  - `current_tract_params: array[19]`
  - `target_tract_params?: array[19]`
  - `parameter_schema?: "owned_product_normalized_19d" | "vtl_physical_19d" | "auto"`
  - `render_target?: "current" | "target" | "both"`
- returns JSON with:
  - `request_id`
  - `status: "ok" | "error"`
  - `current_svg?`
  - `target_svg?`
  - `surfaces?` and `paths?` for `type: "geometry_3d"`
  - `width_px`
  - `height_px`
  - `diagnostics?`
  - `solve?`
  - `controls?`
  - `error?`

## Install

```powershell
cd F:\tract-reference-renderer
py -3 -m pip install -e .
```

## Run The Server

```powershell
cd F:\tract-reference-renderer
py -3 -m tract_reference_renderer
```

Windows helper script:

```powershell
.\scripts\start_renderer.ps1 -HostName 127.0.0.1 -Port 8076
```

The startup script also writes the resolved WebSocket URL to:

```text
F:\vocal-app-v3-authoritative\data\tmp\tract-reference-renderer-ws-target.txt
```

The product runtime can read that file when `DVTS_COACH_REFERENCE_RENDERER_WS_URL`
is not explicitly set, which avoids hard-binding the workstation to one blocked
localhost port.

Optional host/port override:

```powershell
$env:TRACT_RENDERER_HOST = "127.0.0.1"
$env:TRACT_RENDERER_PORT = "8876"
py -3 -m tract_reference_renderer
```

## Example Request

The local Helper service now defaults to explicit `TRX`/`TRY` controls and a
same-frame lateral tongue view. Native geometric limits still apply; inspect
`diagnostics.current.requested_params` and `limited_params` for the difference.
The right-hand view projects ribs 8, 16 and 24 of the complete collision-limited
tongue mesh into YZ, using one shared equal-axis scale for all three sections.
Its width is added to `width_px`; use the returned SVG viewBox and dimensions.
To request the previous display explicitly, set `tongue_root_mode` to
`"automatic"` and `lateral_view` to `false`. The Python rendering API preserves
its legacy defaults; live product workers explicitly select the new mode.

```json
{
  "type": "geometry_2d",
  "request_id": "demo-1",
  "current_tract_params": [1.0, -4.75, 0.0, -2.0, -0.07, 0.95, 0.0, -0.1, -0.4, -1.46, 3.5, -1.0, 2.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
  "parameter_schema": "vtl_physical_19d",
  "render_target": "current"
}
```

## Smoke Test

```powershell
cd F:\tract-reference-renderer
py -3 scripts/smoke_render.py
```

## Health Request

Send this JSON over the local WebSocket:

```json
{"type": "health", "request_id": "health-1"}
```

The response includes helper version, protocol version, license status, IPC boundary, and truth-tier fields. The renderer is a reference visualization helper only; it does not release clinical or patient-truth claims.

## Drag Solve Request

Send this JSON over the local WebSocket:

```json
{
  "type": "drag_solve",
  "request_id": "drag-1",
  "current_tract_params": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0],
  "parameter_schema": "owned_product_normalized_19d",
  "control_id": "tongue_body_handle",
  "x_cm": 0.52,
  "y_cm": 0.62,
  "z_cm": 0.0
}
```

The response returns `solve.parameter_values` keyed by the 19D parameter names (`HX`, `HY`, `JX`, ...), a `current_svg`, helper provenance, and `truth_tier: reference_interaction_not_patient_truth`. The solve is an interactive reference-helper projection, not patient anatomy, clinical truth, or a robot execution release.

## Release Package

```powershell
py -3 scripts/build_release_package.py --version 0.1.0
```

Artifacts are written under `dist/` and are intended for the helper repository GitHub release, not for bundling into the product runtime.

## Provenance And Licensing

See [LICENSE](LICENSE), [NOTICE.md](NOTICE.md), and [UPSTREAM_PROVENANCE.md](UPSTREAM_PROVENANCE.md).

Legal posture adopted for this repository:

- This repository is distributed under a conservative GPL helper-repository posture.
- The full text currently shipped in `LICENSE` is the GNU General Public License, Version 3.
- The repository's own evidence supports treating the code as GPL-derived helper code, but it does **not** prove that the exact upstream source-version mapping for every copied or transliterated segment has already been fully reconstructed.
- Until a more complete provenance review is documented, treat this repository as GPL-governed helper code for local research or tooling workflows, not as commercially cleared product-runtime code.
- The neutral runtime name does not change the underlying provenance or license obligations.
# Full tongue collision acceleration

Install the performance extra with `pip install -e ".[performance]"` to use the
cached Numba float64 kernels. The worker reports `collision_backend` as
`numba-float64` or `python-float64`; `VTL_COLLISION_ACCELERATION=python` selects
the reference path for differential audits. No fast-math, reduced mesh, omitted
collision surfaces or interpolated geometry is used. Service owners should
warm a complete render before accepting live audio. The Python reference path
remains available when Numba is absent; it does not promise 50 Hz throughput.
