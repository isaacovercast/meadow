from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from rasterio.crs import CRS
from shapely.geometry import MultiPolygon, Polygon, box, shape
from shapely.ops import unary_union

from meadow import graph


@pytest.mark.parametrize("offset,expected_nodes,expected_components", [(8e-10, 4, 1), (1e-5, 6, 2)])
def test_quad_boundary_vertices_preserve_adjacency(offset, expected_nodes, expected_components):
    import geopandas as gpd
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    cells = gpd.GeoDataFrame(geometry=[
        Polygon([(-85, 30), (-84, 30), (-85, 31)]),
        Polygon([(-85 + offset, 30), (-84 + offset, 30), (-84, 29)]),
    ], crs=4326)
    coords, edges = graph._graph_from_cell_polygons(cells)
    assert len(coords) == expected_nodes
    adjacency = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
                           shape=(len(coords), len(coords)))
    assert connected_components(adjacency, directed=False)[0] == expected_components
    assert np.all(edges[:, 0] != edges[:, 1])


@pytest.mark.parametrize(
    "region",
    [
        box(-174, 45, -55, 81),
        MultiPolygon([box(-150, 50, -125, 65), box(-100, 60, -80, 78)]),
        Polygon([(-125, 45), (-120, 45), (-120, 50), (-125, 50)],
                holes=[[(-124, 46), (-121, 46), (-121, 49), (-124, 49)]]),
    ],
)
def test_clipping_pieces_preserve_region(tmp_path: Path, region) -> None:
    path = tmp_path / "region.geojson"
    graph._write_geojson_region(region, CRS.from_epsg(4326), path)
    pieces = [shape(f["geometry"]) for f in json.loads(path.read_text())["features"]]

    assert pieces
    assert unary_union(pieces).symmetric_difference(region).area < 1e-9
    assert all(piece.is_valid for piece in pieces)


def test_arctic_buffer_outside_projection_has_actionable_error(tmp_path: Path) -> None:
    import geopandas as gpd

    crs = CRS.from_string("ESRI:102008")
    region = gpd.GeoSeries([box(-95, 79, -80, 81)], crs=4326).to_crs(crs).iloc[0]
    path = tmp_path / "region.geojson"

    with pytest.raises(ValueError, match="valid domain") as error:
        graph._write_geojson_region(region.buffer(400_000), crs, path)

    assert "buffer_km=0" in str(error.value)
    assert not path.exists()

    graph._write_geojson_region(region, crs, path)
    pieces = [shape(f["geometry"]) for f in json.loads(path.read_text())["features"]]
    assert pieces and all(piece.is_valid for piece in pieces)


def test_dggrid_failure_preserves_original_diagnostics(monkeypatch, tmp_path: Path) -> None:
    calls = []

    def fail(cmd, **kwargs):
        calls.append(cmd)
        raise subprocess.CalledProcessError(
            1, cmd, output="building clipping regions", stderr="FATAL ERROR: break-up polygon or reorient grid"
        )

    monkeypatch.setattr(graph.subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="break-up polygon or reorient grid") as error:
        graph._run_dggrid_metafile(tmp_path / "dggrid.meta", tmp_path)

    assert "building clipping regions" in str(error.value)
    assert len(calls) == 1  # Invalid flag retries must not hide the first failure.


def test_missing_output_includes_dggrid_diagnostics(monkeypatch) -> None:
    def no_output(meta_path, workdir):
        return subprocess.CompletedProcess(["dggrid", str(meta_path)], 0, "usage information", "driver warning")

    monkeypatch.setattr(graph, "_run_dggrid_metafile", no_output)
    with pytest.raises(RuntimeError, match="no readable vector output") as error:
        graph.build_dggrid_mesh_graph(
            [np.array([[55.0, -120.0], [60.0, -110.0]])], buffer_km=10,
        )

    assert "usage information" in str(error.value)
    assert "driver warning" in str(error.value)


@pytest.mark.skipif(shutil.which("dggrid") is None, reason="DGGRID executable is not installed")
def test_dggrid_accepts_continental_region(tmp_path: Path) -> None:
    """A North America-sized polygon previously failed DGGRID's quad horizon check."""
    region = tmp_path / "region.geojson"
    output = tmp_path / "cells"
    meta = tmp_path / "dggrid.meta"
    graph._write_geojson_region(box(-174, 45, -55, 81), CRS.from_epsg(4326), region)
    graph._write_dggrid_metafile(meta, region, output, resolution=3)
    graph._run_dggrid_metafile(meta, tmp_path)

    path = graph._find_dggrid_output(output)
    assert path is not None
    import geopandas as gpd

    cells = gpd.read_file(path)
    assert not cells.empty
    coords, edges = graph._graph_from_cell_polygons(cells)
    assert len(coords) > 0 and len(edges) > 0
