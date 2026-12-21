"""Interactive Streamlit explorer for Meadow data QC, mesh exploration, and model fitting.

Install Streamlit in the meadow environment and run from the repository root::

    python -m pip install -e ".[explorer]"
    python -m streamlit run src/meadow/explore_meadow.py

The app provides three tabs:
1. Data load and QC: browse for a data directory, filter species/samples and
   missingness thresholds, and inspect interactive sample map and PCA plots
   colored by pre-imputation missingness with sample ID hover tooltips.
2. Plot samples and explore mesh_spacing: explore ``mesh_spacing_km`` and
   ``support_decay_km`` over a Natural Earth basemap with graph diagnostics,
   honoring the species/sample selections from Tab 1.
3. Fit meadow: configure ``train_model`` parameters, run live training with
   periodic visual updates, pause/resume with modified parameters, scrub
   through saved epoch snapshots, and inspect model fit summary statistics.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import fields
from functools import lru_cache
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import subprocess
import sys
from zipfile import BadZipFile

import numpy as np
import pandas as pd

from meadow.data import SpeciesData
from meadow.graph import (
    SpeciesGraph,
    build_edge_neighbor_pairs,
    compute_edge_support_weight,
    haversine_km,
    project_coords,
)
from meadow.io import list_species, load_species
from meadow.train import build_species_graphs, choose_mesh_spacing_km


_ARRAY_FIELDS = [
    field.name
    for field in fields(SpeciesGraph)
    if field.name not in {"name", "num_nodes"}
]


def save_explorer_input(
    path,
    graphs,
    *,
    mesh_spacing_km,
    species_list=None,
    graph_kwargs=None,
):
    """Save graphs and optional remeshing inputs as an object-free NPZ archive."""
    graphs = list(graphs)
    if not graphs:
        raise ValueError("Provide at least one SpeciesGraph.")
    spacing = float(mesh_spacing_km)
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("mesh_spacing_km must be finite and positive.")
    arrays = {}
    graph_meta = []
    for i, graph in enumerate(graphs):
        present = []
        for name in _ARRAY_FIELDS:
            value = getattr(graph, name)
            if value is not None:
                arrays[f"graph_{i}_{name}"] = np.asarray(value)
                present.append(name)
        graph_meta.append(
            dict(name=graph.name, num_nodes=int(graph.num_nodes), arrays=present)
        )
    species = list(species_list) if species_list is not None else []
    if species and [sp.name for sp in species] != [g.name for g in graphs]:
        raise ValueError("species_list must match graph species names and order.")
    for i, sp in enumerate(species):
        arrays[f"species_{i}_genotypes"] = np.asarray(sp.genotypes)
        arrays[f"species_{i}_sample_coords"] = np.asarray(sp.sample_coords)
    options = dict(graph_kwargs or {})
    if species:
        if any(
            options.get(key) is not None
            for key in ("input_graph", "mesh_env", "mesh_spacing_deg")
        ):
            raise ValueError(
                "Remeshing requires no input_graph, mesh_env, or mesh_spacing_deg."
            )
        if (
            options.get("coord_order", "latlon") != "latlon"
            or options.get("coords_crs", "EPSG:4326") != "EPSG:4326"
        ):
            raise ValueError(
                "Explorer inputs must use latlon coordinates in EPSG:4326."
            )
    if options.get("buffer_km") is None:
        options["buffer_km"] = spacing
    if options.get("raster_paths") is not None:
        options["raster_paths"] = [str(p) for p in options["raster_paths"]]
    metadata = dict(
        version=1,
        mesh_spacing_km=spacing,
        graphs=graph_meta,
        species=[sp.name for sp in species],
        graph_kwargs=options,
    )
    arrays["metadata"] = np.asarray(
        json.dumps(
            metadata,
            default=lambda value: str(value) if isinstance(value, Path) else value,
            allow_nan=False,
        )
    )
    if any(value.dtype.hasobject for value in arrays.values()):
        raise ValueError(
            "Explorer inputs must contain numeric arrays, not Python objects."
        )
    with open(path, "wb") as output:
        np.savez_compressed(output, **arrays)


def load_explorer_input(payload):
    """Read an archive produced by save_explorer_input without unpickling."""
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
        if metadata["version"] != 1:
            raise ValueError("Unsupported explorer archive version.")
        graphs = [
            SpeciesGraph(
                name=item["name"],
                num_nodes=item["num_nodes"],
                **{
                    name: archive[f"graph_{i}_{name}"].copy()
                    for name in item["arrays"]
                },
            )
            for i, item in enumerate(metadata["graphs"])
        ]
        species = [
            SpeciesData(
                name=name,
                genotypes=archive[f"species_{i}_genotypes"].copy(),
                sample_coords=archive[f"species_{i}_sample_coords"].copy(),
            )
            for i, name in enumerate(metadata["species"])
        ]
    if not graphs or len({g.name for g in graphs}) != len(graphs):
        raise ValueError("Provide nonempty graphs with unique species names.")
    spacing = float(metadata["mesh_spacing_km"])
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Invalid mesh spacing in archive.")
    return graphs, species, metadata


def prepare_graphs(graphs, decay_km, support_floor=0.01):
    """Return independent graphs with all targets and updated support/neighbors."""
    prepared = []
    for original in graphs:
        graph = deepcopy(original)
        if graph.val_pair_dist is not None:
            graph.pair_i = np.concatenate([graph.pair_i, graph.val_pair_i])
            graph.pair_j = np.concatenate([graph.pair_j, graph.val_pair_j])
            graph.pair_dist = np.concatenate([graph.pair_dist, graph.val_pair_dist])
        graph.val_pair_i = graph.val_pair_j = graph.val_pair_dist = None
        if not len(graph.pair_dist) or not np.all(np.isfinite(graph.pair_dist)):
            raise ValueError(f"{graph.name}: need finite pairwise training targets.")
        graph.edge_nbr_i, graph.edge_nbr_j = build_edge_neighbor_pairs(
            graph.edge_index, graph.num_nodes
        )
        occupied = np.unique(np.r_[graph.pair_i, graph.pair_j])
        if decay_km is None or decay_km <= 0:
            graph.edge_support_weight = None
        else:
            graph.edge_support_weight = compute_edge_support_weight(
                graph.node_coords, graph.edge_index, occupied, decay_km, support_floor
            )
        prepared.append(graph)
    return prepared


def graph_diagnostics(graphs):
    """Descriptive support and sample-aggregation diagnostics, not fit scores."""
    import networkx as nx
    from scipy.spatial import cKDTree

    rows = []
    for graph in graphs:
        network = nx.Graph()
        network.add_nodes_from(range(graph.num_nodes))
        network.add_edges_from(graph.edge_index)
        occupied = np.unique(np.r_[graph.pair_i, graph.pair_j])
        _, sites = cKDTree(graph.node_coords).query(graph.sample_coords)
        offsets = haversine_km(graph.sample_coords, graph.node_coords[sites])
        rows.append(
            dict(
                species=graph.name,
                nodes=graph.num_nodes,
                edges=len(graph.edge_index),
                components=nx.number_connected_components(network),
                median_edge_km=float(
                    np.median(
                        haversine_km(
                            graph.node_coords[graph.edge_index[:, 0]],
                            graph.node_coords[graph.edge_index[:, 1]],
                        )
                    )
                ),
                samples=len(graph.sample_coords),
                occupied_nodes=len(occupied),
                target_pairs=len(graph.pair_dist),
                mean_assignment_km=float(np.mean(offsets)) if len(offsets) else np.nan,
                mean_support=(
                    float(np.mean(graph.edge_support_weight))
                    if graph.edge_support_weight is not None
                    else 1.0
                ),
                edges_support_below_0_1=(
                    float(np.mean(graph.edge_support_weight < 0.1))
                    if graph.edge_support_weight is not None
                    else 0.0
                ),
            )
        )
    return pd.DataFrame(rows)


def discover_data_directories(base_dir: str | Path | None = None) -> list[str]:
    """Find directories containing paired coords/genos files under base_dir."""
    root = Path(base_dir) if base_dir is not None else Path.cwd()
    candidates: list[Path] = []
    seen: set[Path] = set()

    def _check(path: Path) -> None:
        resolved = path.resolve()
        if resolved in seen or not path.is_dir():
            return
        seen.add(resolved)
        if list_species(path):
            candidates.append(path)

    _check(root)
    examples_dir = root / "examples"
    if examples_dir.is_dir():
        for child in sorted(examples_dir.iterdir()):
            if child.is_dir() and not child.name.startswith("."):
                _check(child)
                for grandchild in sorted(child.iterdir()):
                    if grandchild.is_dir() and not grandchild.name.startswith("."):
                        _check(grandchild)
    return [str(p) for p in candidates]


def browse_directory_dialog(initial_dir: str | Path | None = None) -> str | None:
    """Open a native OS folder picker and return the selected directory path."""
    start = str(Path(initial_dir).expanduser()) if initial_dir else str(Path.cwd())
    if sys.platform == "darwin":
        script = (
            f'POSIX path of (choose folder with prompt "Select Meadow data directory" '
            f'default location POSIX file "{start}")'
        )
        try:
            res = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip().rstrip("/")
            return None
        except Exception:
            return None
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        chosen = filedialog.askdirectory(initialdir=start, title="Select Meadow data directory")
        root.destroy()
        return chosen or None
    except Exception:
        return None


def _demo_species() -> list[SpeciesData]:
    rng = np.random.default_rng(7)
    coords = np.column_stack([rng.uniform(38, 40, 24), rng.uniform(-102, -100, 24)])
    genotypes = rng.binomial(
        2,
        np.clip(0.3 + 0.2 * (coords[:, 1] + 101), 0.05, 0.95)[:, None],
        size=(24, 80),
    ).astype(float)
    sample_names = [f"sample_{i:02d}" for i in range(len(coords))]
    sample_missing = rng.uniform(0.0, 0.25, size=len(coords))
    return [
        SpeciesData(
            name="Synthetic species",
            genotypes=genotypes,
            sample_coords=coords,
            sample_names=sample_names,
            sample_missing_rate=sample_missing,
            snp_missing_rate=np.zeros(genotypes.shape[1], dtype=float),
        )
    ]


def _demo_input():
    species = _demo_species()
    options = dict(mesh_builder="geodesic", buffer_km=50)
    graphs, _ = build_species_graphs(species, mesh_spacing_km=50, **options)
    return graphs, species, dict(mesh_spacing_km=50.0, graph_kwargs=options)


def _sample_names_for_species(sp: SpeciesData) -> list[str]:
    if sp.sample_names is not None and len(sp.sample_names) == len(sp.sample_coords):
        return [str(n) for n in sp.sample_names]
    return [f"{sp.name}_{i}" for i in range(len(sp.sample_coords))]


def _sample_missing_pct(sp: SpeciesData) -> np.ndarray:
    """Return per-sample % missing prior to imputation (0-100)."""
    if (
        sp.sample_missing_rate is not None
        and len(sp.sample_missing_rate) == len(sp.sample_coords)
    ):
        return np.asarray(sp.sample_missing_rate, dtype=np.float64) * 100.0
    return np.zeros(len(sp.sample_coords), dtype=np.float64)


def thin_species_snps(
    sp: SpeciesData, max_snps: int | None
) -> tuple[SpeciesData, int]:
    """Uniformly stride-thin SNPs to at most max_snps, returning (species, total_snps)."""
    total_snps = int(sp.genotypes.shape[1])
    if max_snps is None or total_snps <= max_snps:
        return (
            SpeciesData(
                name=sp.name,
                genotypes=np.asarray(sp.genotypes),
                sample_coords=np.asarray(sp.sample_coords),
                sample_names=list(sp.sample_names) if sp.sample_names is not None else None,
                sample_missing_rate=(
                    np.asarray(sp.sample_missing_rate)
                    if sp.sample_missing_rate is not None
                    else None
                ),
                snp_missing_rate=(
                    np.asarray(sp.snp_missing_rate)
                    if sp.snp_missing_rate is not None
                    else None
                ),
            ),
            total_snps,
        )
    idx = np.linspace(0, total_snps - 1, int(max_snps), dtype=int)
    return (
        SpeciesData(
            name=sp.name,
            genotypes=np.asarray(sp.genotypes[:, idx]).copy(),
            sample_coords=np.asarray(sp.sample_coords).copy(),
            sample_names=list(sp.sample_names) if sp.sample_names is not None else None,
            sample_missing_rate=(
                np.asarray(sp.sample_missing_rate).copy()
                if sp.sample_missing_rate is not None
                else None
            ),
            snp_missing_rate=(
                np.asarray(sp.snp_missing_rate[idx]).copy()
                if sp.snp_missing_rate is not None
                else None
            ),
        ),
        total_snps,
    )


def filter_species_samples(
    sp: SpeciesData, excluded_names: set[str] | list[str]
) -> SpeciesData:
    """Return a copy of SpeciesData with excluded samples removed."""
    excluded = set(excluded_names)
    names = _sample_names_for_species(sp)
    keep_mask = np.array([n not in excluded for n in names], dtype=bool)
    return SpeciesData(
        name=sp.name,
        genotypes=sp.genotypes[keep_mask].copy(),
        sample_coords=sp.sample_coords[keep_mask].copy(),
        sample_names=[n for n, k in zip(names, keep_mask) if k],
        sample_missing_rate=(
            sp.sample_missing_rate[keep_mask].copy()
            if sp.sample_missing_rate is not None
            else None
        ),
        snp_missing_rate=(
            sp.snp_missing_rate.copy() if sp.snp_missing_rate is not None else None
        ),
    )


def compute_pca(genotypes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute 2D PCA coordinates and explained variance ratios for genotypes."""
    from sklearn.decomposition import PCA

    g = np.asarray(genotypes, dtype=np.float64)
    if g.ndim != 2 or g.shape[0] < 2 or g.shape[1] < 1:
        raise ValueError("Need at least 2 samples and 1 SNP for PCA.")
    if np.isnan(g).any():
        col_means = np.nanmean(g, axis=0)
        col_means = np.where(np.isfinite(col_means), col_means, 0.0)
        inds = np.where(np.isnan(g))
        g = g.copy()
        g[inds] = col_means[inds[1]]
    n_components = min(2, g.shape[0], g.shape[1])
    pca = PCA(n_components=n_components)
    coords = pca.fit_transform(g)
    ratios = pca.explained_variance_ratio_
    if n_components == 1:
        coords = np.column_stack([coords[:, 0], np.zeros(len(coords))])
        ratios = np.array([ratios[0], 0.0])
    return coords, ratios


@lru_cache(maxsize=1)
def _load_world_land():
    """Load Natural Earth land polygons once, returning None if unavailable."""
    try:
        import geopandas as gpd

        cached = Path.home() / "Library/Caches/geodatasets/ne_110m_land.zip"
        if cached.exists():
            return gpd.read_file(cached)
        import geodatasets

        return gpd.read_file(geodatasets.get_path("naturalearth land"))
    except Exception:
        return None


@lru_cache(maxsize=16)
def _clipped_land_cached(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    target_crs: str,
    pad_frac: float,
    min_pad_deg: float,
):
    world = _load_world_land()
    if world is None:
        return None
    try:
        from shapely.geometry import box

        pad_lon = max(min_pad_deg, pad_frac * (max_lon - min_lon))
        pad_lat = max(min_pad_deg, pad_frac * (max_lat - min_lat))
        bbox = box(
            max(-180.0, min_lon - pad_lon),
            max(-85.0, min_lat - pad_lat),
            min(180.0, max_lon + pad_lon),
            min(85.0, max_lat + pad_lat),
        )
        clipped = world.clip(bbox)
        if clipped.empty:
            return None
        return clipped.to_crs(target_crs) if target_crs != "EPSG:4326" else clipped
    except Exception:
        return None


def _clipped_land(
    lon: np.ndarray,
    lat: np.ndarray,
    target_crs: str = "EPSG:3857",
    pad_frac: float = 0.45,
    min_pad_deg: float = 3.0,
):
    return _clipped_land_cached(
        round(float(np.min(lon)), 2),
        round(float(np.min(lat)), 2),
        round(float(np.max(lon)), 2),
        round(float(np.max(lat)), 2),
        target_crs,
        pad_frac,
        min_pad_deg,
    )


def _build_qc_map_html(sp: SpeciesData, excluded_names: set[str] | list[str]) -> str:
    """Build an interactive light-mode Folium map with borders, rivers, water, and hover IDs."""
    import folium
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    names = _sample_names_for_species(sp)
    excluded = set(excluded_names)
    missing_pct = _sample_missing_pct(sp)
    lat = sp.sample_coords[:, 0]
    lon = sp.sample_coords[:, 1]

    pad_lon = max(2.5, 0.35 * float(np.ptp(lon)))
    pad_lat = max(2.5, 0.35 * float(np.ptp(lat)))
    min_lon = max(-180.0, float(np.min(lon)) - pad_lon)
    max_lon = min(180.0, float(np.max(lon)) + pad_lon)
    min_lat = max(-85.0, float(np.min(lat)) - pad_lat)
    max_lat = min(85.0, float(np.max(lat)) + pad_lat)

    center_lat = float(np.mean(lat))
    center_lon = float(np.mean(lon))
    m = folium.Map(
        location=[center_lat, center_lon],
        tiles=(
            "https://server.arcgisonline.com/ArcGIS/rest/services/"
            "Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}"
        ),
        attr="Tiles (C) Esri — Esri, DeLorme, NAVTEQ",
        control_scale=True,
    )
    folium.TileLayer(
        tiles=(
            "https://server.arcgisonline.com/ArcGIS/rest/services/"
            "Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}"
        ),
        attr="Tiles (C) Esri",
        overlay=True,
        control=False,
    ).add_to(m)
    m.fit_bounds([[min_lat, min_lon], [max_lat, max_lon]])

    vmin = float(np.min(missing_pct)) if len(missing_pct) else 0.0
    vmax = float(np.max(missing_pct)) if len(missing_pct) else 100.0
    if vmax <= vmin:
        vmax = vmin + 1.0
    cmap = plt.get_cmap("viridis")
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    for sample_id, la, lo, mp in zip(names, lat, lon, missing_pct):
        is_exc = sample_id in excluded
        status = "Excluded" if is_exc else "Included"
        tooltip_html = f"<b>{sample_id}</b><br>Status: {status}<br>% Missing: {mp:.1f}%"
        if is_exc:
            folium.CircleMarker(
                location=[float(la), float(lo)],
                radius=5,
                color="#666666",
                weight=1.5,
                fill=True,
                fill_color="#bbbbbb",
                fill_opacity=0.6,
                tooltip=folium.Tooltip(tooltip_html),
            ).add_to(m)
        else:
            hex_color = mcolors.to_hex(cmap(norm(mp)))
            folium.CircleMarker(
                location=[float(la), float(lo)],
                radius=6,
                color="#222222",
                weight=1.0,
                fill=True,
                fill_color=hex_color,
                fill_opacity=0.9,
                tooltip=folium.Tooltip(tooltip_html),
            ).add_to(m)

    # Compact light-mode colorbar legend
    grad_stops = ", ".join(
        mcolors.to_hex(cmap(t)) for t in np.linspace(0.0, 1.0, 9)
    )
    legend_html = f"""
    <div style="
        position: fixed; bottom: 18px; right: 18px; z-index: 9999;
        background: rgba(255, 255, 255, 0.92); color: #222222;
        padding: 8px 10px; border-radius: 6px; border: 1px solid #cccccc;
        font-family: system-ui, sans-serif; font-size: 11px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.18);
    ">
      <div style="font-weight: 600; margin-bottom: 4px;">% Missing</div>
      <div style="width: 120px; height: 10px; background: linear-gradient(to right, {grad_stops}); border-radius: 2px;"></div>
      <div style="display: flex; justify-content: space-between; margin-top: 2px;">
        <span>{vmin:.1f}%</span><span>{vmax:.1f}%</span>
      </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    return m._repr_html_()


def _build_qc_pca_chart(sp_filtered: SpeciesData):
    """Build an interactive light-mode Altair PCA plot colored by % missing."""
    import altair as alt

    coords_pca, ratios = compute_pca(sp_filtered.genotypes)
    names = _sample_names_for_species(sp_filtered)
    missing_pct = _sample_missing_pct(sp_filtered)
    df = pd.DataFrame(
        {
            "sample_id": names,
            "PC1": coords_pca[:, 0],
            "PC2": coords_pca[:, 1],
            "missing_pct": np.round(missing_pct, 2),
        }
    )
    vmin = float(np.min(missing_pct)) if len(missing_pct) else 0.0
    vmax = float(np.max(missing_pct)) if len(missing_pct) else 100.0
    if vmax <= vmin:
        vmax = vmin + 1.0
    chart = (
        alt.Chart(df)
        .mark_circle(size=70, stroke="#222222", strokeWidth=0.5)
        .encode(
            x=alt.X("PC1:Q", title=f"PC1 ({ratios[0] * 100:.1f}% variance)"),
            y=alt.Y("PC2:Q", title=f"PC2 ({ratios[1] * 100:.1f}% variance)"),
            color=alt.Color(
                "missing_pct:Q",
                scale=alt.Scale(scheme="viridis", domain=[vmin, vmax]),
                title="% Missing",
            ),
            tooltip=[
                alt.Tooltip("sample_id:N", title="Sample ID"),
                alt.Tooltip("missing_pct:Q", title="% Missing", format=".1f"),
            ],
        )
        .properties(
            title=(
                f"{sp_filtered.name} — PCA "
                f"({len(sp_filtered.sample_coords)} samples, {sp_filtered.genotypes.shape[1]} SNPs)"
            ),
            height=420,
            background="#ffffff",
        )
        .configure_title(color="#222222")
        .configure_axis(
            labelColor="#222222",
            titleColor="#222222",
            gridColor="#e0e0e0",
            domainColor="#888888",
            tickColor="#888888",
        )
        .configure_legend(labelColor="#222222", titleColor="#222222")
        .configure_view(stroke="#cccccc")
        .interactive()
    )
    return chart


def _plot_mesh_with_basemap(graph: SpeciesGraph, values: np.ndarray, label: str):
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure

    xy = project_coords(graph.node_coords, target_crs="EPSG:3857")
    sample_xy = project_coords(graph.sample_coords, target_crs="EPSG:3857")
    land = _clipped_land(
        graph.node_coords[:, 1],
        graph.node_coords[:, 0],
        target_crs="EPSG:3857",
        pad_frac=0.5,
        min_pad_deg=4.0,
    )

    fig = Figure(figsize=(8.5, 5.5), constrained_layout=True)
    ax = fig.subplots()
    ax.set_facecolor("#e4e5e8")
    if land is not None:
        land.plot(ax=ax, color="#f5f4f0", edgecolor="#c6c6c6", linewidth=0.5, zorder=0)
    lines = LineCollection(
        xy[graph.edge_index], cmap="viridis", linewidths=1.5, zorder=2
    )
    lines.set_array(np.asarray(values, dtype=np.float64).reshape(-1))
    ax.add_collection(lines)
    ax.scatter(
        sample_xy[:, 0],
        sample_xy[:, 1],
        s=18,
        c="#111111",
        alpha=0.8,
        label="Samples",
        zorder=3,
    )
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    span = np.maximum(hi - lo, 250_000.0)
    pad = span * 0.22
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
    ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(graph.name)
    ax.legend(loc="best", frameon=True, facecolor="white", framealpha=0.85)
    fig.colorbar(lines, ax=ax, shrink=0.8, label=label)
    return fig


def _evaluate_model_snapshot(model, graphs, epoch: int) -> dict:
    """Evaluate model resistances and summary statistics across all species."""
    import torch

    model.eval()
    values: list[np.ndarray] = []
    per_species: list[dict] = []
    train_mses: list[float] = []
    val_mses: list[float] = []
    gains: list[float] = []

    with torch.no_grad():
        g0 = graphs[0]
        feat0 = torch.from_numpy(g0.edge_features)
        shared_res = torch.exp(model.shared(feat0)).reshape(-1).numpy()
        values.append(shared_res)

        for s, g in enumerate(graphs):
            edge_feat = torch.from_numpy(g.edge_features)
            edge_index = torch.from_numpy(g.edge_index)
            support = (
                None
                if g.edge_support_weight is None
                else torch.from_numpy(g.edge_support_weight)
            )
            R, _, _ = model.resistance_matrix(
                s, edge_index, edge_feat, g.num_nodes, edge_support_weight=support
            )
            edge_res = (
                model.edge_resistance(s, edge_feat, edge_support_weight=support)[0]
                .reshape(-1)
                .numpy()
            )
            if (
                g.edge_support_weight is not None
                and getattr(model, "support_mode", "neutral") == "zero"
            ):
                edge_res = edge_res / np.asarray(g.edge_support_weight).reshape(-1)
            values.append(edge_res)

            train_pred = model.alpha[s] + model.beta[s] * R[g.pair_i, g.pair_j]
            train_target = torch.from_numpy(g.pair_dist)
            train_mse = float(torch.mean((train_pred - train_target) ** 2))
            train_mses.append(train_mse)

            val_mse = None
            constant_mse = None
            improvement_pct = None
            if (
                g.val_pair_i is not None
                and g.val_pair_j is not None
                and g.val_pair_dist is not None
                and len(g.val_pair_dist) > 0
            ):
                val_pred = model.alpha[s] + model.beta[s] * R[g.val_pair_i, g.val_pair_j]
                val_target = torch.from_numpy(g.val_pair_dist)
                val_mse = float(torch.mean((val_pred - val_target) ** 2))
                train_mean = float(np.mean(g.pair_dist))
                constant_mse = float(torch.mean((train_mean - val_target) ** 2))
                if constant_mse > 0.0:
                    improvement_pct = 100.0 * (1.0 - val_mse / constant_mse)
                    gains.append(improvement_pct)
                val_mses.append(val_mse)

            q10, q90 = np.quantile(edge_res, [0.1, 0.9])
            contrast = float(q90 / max(q10, 1e-12))
            per_species.append(
                dict(
                    species=g.name,
                    train_mse=train_mse,
                    val_mse=val_mse,
                    constant_mse=constant_mse,
                    improvement_pct=improvement_pct,
                    contrast_90_10=contrast,
                )
            )

    return dict(
        epoch=int(epoch),
        train_mse=float(np.mean(train_mses)) if train_mses else np.nan,
        val_mse=float(np.mean(val_mses)) if val_mses else None,
        gain_pct=float(np.mean(gains)) if gains else None,
        per_species=per_species,
        values=values,
    )


def _plot_training_overview(
    graphs: list[SpeciesGraph],
    snapshot: dict,
    scale_mode: str = "log2",
):
    """Multi-panel resistance map styled after the initialization evolution overview."""
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    from matplotlib.figure import Figure

    use_raw = scale_mode == "raw"
    values = snapshot["values"]
    cmap = "RdBu_r"

    xy = project_coords(graphs[0].node_coords, target_crs="EPSG:3857")
    segments = xy[graphs[0].edge_index]
    sites = [project_coords(g.sample_coords, target_crs="EPSG:3857") for g in graphs]
    land = _clipped_land(
        graphs[0].node_coords[:, 1],
        graphs[0].node_coords[:, 0],
        target_crs="EPSG:3857",
        pad_frac=0.45,
        min_pad_deg=3.5,
    )
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    span = np.maximum(hi - lo, 250_000.0)
    pad = span * 0.16

    names = ["Shared", *[g.name for g in graphs]]
    n_panels = len(names)
    ncols = min(5, n_panels)
    nrows = math.ceil(n_panels / ncols)

    fig = Figure(figsize=(3.8 * ncols, 3.8 * nrows + 0.9), constrained_layout=True)
    axes = np.atleast_1d(fig.subplots(nrows, ncols)).ravel()

    for i, (ax, name, vals) in enumerate(zip(axes, names, values)):
        vals_1d = np.asarray(vals, dtype=np.float64).reshape(-1)
        ax.set_facecolor("#e4e5e8")
        if land is not None:
            land.plot(
                ax=ax, color="#f5f4f0", edgecolor="#c6c6c6", linewidth=0.35, zorder=0
            )
        ax.add_collection(
            LineCollection(segments, colors="#a8a8a8", linewidths=1.1, alpha=0.25, zorder=1)
        )
        if use_raw:
            plot_vals = vals_1d
            vmin, vmax = float(np.quantile(plot_vals, 0.02)), float(np.quantile(plot_vals, 0.98))
            if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
                vmin, vmax = float(np.min(plot_vals)), float(np.max(plot_vals) + 1e-6)
            panel_norm = Normalize(vmin=vmin, vmax=vmax)
        else:
            med = max(float(np.median(vals_1d)), 1e-12)
            plot_vals = np.log2(np.maximum(vals_1d, 1e-12) / med)
            lim = float(np.quantile(np.abs(plot_vals), 0.98))
            if not np.isfinite(lim) or lim <= 1e-6:
                lim = max(float(np.max(np.abs(plot_vals))), 1e-6)
            panel_norm = Normalize(vmin=-lim, vmax=lim)
        collection = LineCollection(
            segments, cmap=cmap, norm=panel_norm, linewidths=0.9, alpha=0.88, zorder=2
        )
        collection.set_array(plot_vals)
        ax.add_collection(collection)
        pts = np.concatenate(sites) if i == 0 else sites[i - 1]
        ax.scatter(pts[:, 0], pts[:, 1], s=5, c="#222222", alpha=0.55, zorder=3)
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
        ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        q10, q90 = np.quantile(vals_1d, [0.1, 0.9])
        ratio = q90 / max(q10, 1e-12)
        ax.set_title(f"{name}\n90/10 contrast {ratio:.2f}×", fontsize=10)

    for ax in axes[n_panels:]:
        ax.set_visible(False)

    title_parts = [
        f"Epoch {snapshot['epoch']}",
        f"Train MSE {snapshot['train_mse']:.6g}",
    ]
    if snapshot["val_mse"] is not None:
        title_parts.append(f"Val MSE {snapshot['val_mse']:.6g}")
    if snapshot["gain_pct"] is not None:
        title_parts.append(f"Gain over constant baseline {snapshot['gain_pct']:+.1f}%")
    fig.suptitle(" | ".join(title_parts), fontsize=12)
    return fig


def _species_cache_key(species_list: list[SpeciesData]) -> str:
    h = hashlib.sha256()
    for sp in species_list:
        h.update(sp.name.encode("utf-8"))
        h.update(np.asarray(sp.sample_coords, dtype=np.float64).tobytes())
        h.update(np.asarray(sp.genotypes, dtype=np.float64).tobytes())
    return h.hexdigest()


def main():
    """Run the 3-tab Meadow Streamlit explorer."""
    import streamlit as st
    import torch
    from meadow.train import train_model

    st.set_page_config(page_title="Explore Meadow", layout="wide")
    st.markdown(
        "<style>[data-testid='stAppDeployButton'], .stDeployButton { display: none !important; }</style>",
        unsafe_allow_html=True,
    )
    title_col, shutdown_col = st.columns([8, 1])
    title_col.title("Explore Meadow")
    if shutdown_col.button("Shutdown", type="secondary", use_container_width=True):
        import os
        import signal
        import threading
        import time

        st.warning("Shutting down Explore Meadow server. You can close this tab.")

        def _stop_server():
            time.sleep(0.5)
            os.kill(os.getpid(), signal.SIGINT)

        threading.Thread(target=_stop_server, daemon=True).start()
        st.stop()

    tab_qc, tab_mesh, tab_fit = st.tabs(
        [
            "1. Data load & QC",
            "2. Configure Landscape",
            "3. Fit meadow",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Data load and QC
    # ------------------------------------------------------------------
    with tab_qc:
        discovered = discover_data_directories()
        custom_dirs: list[str] = st.session_state.setdefault("custom_data_dirs", [])
        dir_options = ["Synthetic demo", *custom_dirs, *[d for d in discovered if d not in custom_dirs]]

        col_dir, col_browse, col_order, col_max_snps, col_snp, col_samp = st.columns(
            [2.0, 0.7, 0.85, 1.0, 1.0, 1.0]
        )
        if col_browse.button("Browse...", help="Open native folder browser"):
            picked = browse_directory_dialog(
                st.session_state.get("selected_data_dir")
                if st.session_state.get("selected_data_dir") not in (None, "Synthetic demo")
                else Path.cwd()
            )
            if picked:
                if picked not in custom_dirs:
                    custom_dirs.insert(0, picked)
                st.session_state["selected_data_dir"] = picked
                st.rerun()

        default_dir = st.session_state.get("selected_data_dir", dir_options[0])
        if default_dir not in dir_options:
            dir_options.insert(1, default_dir)
        prev_dir = st.session_state.get("selected_data_dir")
        data_dir = col_dir.selectbox(
            "Data directory (coords & genos)",
            options=dir_options,
            index=dir_options.index(default_dir),
        )
        if prev_dir is not None and data_dir != prev_dir:
            for key in (
                "excluded_samples",
                "fit_running",
                "fit_model",
                "fit_graphs",
                "fit_epoch",
                "fit_target_epoch",
                "fit_snapshots",
                "fit_view_idx",
                "fit_signature",
                "fit_best_val",
                "fit_epochs_since_improve",
            ):
                st.session_state.pop(key, None)
        st.session_state["selected_data_dir"] = data_dir

        coords_order = col_order.selectbox(
            "Coord order",
            options=["latlon", "lonlat"],
            index=1,
            disabled=(data_dir == "Synthetic demo"),
        )
        max_snps_per_species = col_max_snps.selectbox(
            "Max SNPs per species",
            options=[10_000, 25_000, 50_000, 100_000, None],
            index=1,
            format_func=lambda v: "All" if v is None else f"{v:,}",
        )
        max_snp_missing = col_snp.slider(
            "max_snp_missing",
            min_value=0.0,
            max_value=1.0,
            value=1.0,
            step=0.05,
        )
        max_sample_missing = col_samp.slider(
            "max_sample_missing",
            min_value=0.0,
            max_value=1.0,
            value=1.0,
            step=0.05,
        )

        @st.cache_data(show_spinner=False)
        def _cached_load_one_species(
            root_str: str,
            species_name: str,
            order: str,
            max_samp: float,
            max_snp: float,
            max_snps: int | None,
        ) -> tuple[SpeciesData, int]:
            sp_raw = load_species(
                root_str,
                coords_order=order,
                species_names=[species_name],
                mmap_mode="r",
                impute_strategy="mean",
                max_sample_missing=None if max_samp >= 1.0 else max_samp,
                max_snp_missing=None if max_snp >= 1.0 else max_snp,
            )[0]
            return thin_species_snps(sp_raw, max_snps)

        try:
            total_snps_by_name: dict[str, int] = {}
            if data_dir == "Synthetic demo":
                loaded_species = []
                for sp_demo in _demo_species():
                    sp_thinned, n_tot = thin_species_snps(sp_demo, max_snps_per_species)
                    loaded_species.append(sp_thinned)
                    total_snps_by_name[sp_thinned.name] = n_tot
            else:
                sp_names = list_species(data_dir)
                if not sp_names:
                    st.warning(f"No valid species found in '{data_dir}'.")
                    return
                progress_bar = st.progress(
                    0.0, text=f"Loading species data (0 / {len(sp_names)})..."
                )
                loaded_species = []
                for idx, sp_name in enumerate(sp_names, start=1):
                    progress_bar.progress(
                        (idx - 1) / len(sp_names),
                        text=f"Loading species {idx}/{len(sp_names)}: {sp_name}...",
                    )
                    sp_thinned, n_tot = _cached_load_one_species(
                        data_dir,
                        sp_name,
                        coords_order,
                        max_sample_missing,
                        max_snp_missing,
                        max_snps_per_species,
                    )
                    loaded_species.append(sp_thinned)
                    total_snps_by_name[sp_thinned.name] = n_tot
                progress_bar.empty()
        except Exception as exc:
            st.error(f"Could not load species from '{data_dir}': {exc}")
            return

        if not loaded_species:
            st.warning(f"No valid species found in '{data_dir}'.")
            return

        all_species_names = [sp.name for sp in loaded_species]
        included_species_names = st.multiselect(
            "Included species",
            options=all_species_names,
            default=all_species_names,
        )
        if not included_species_names:
            st.info("Select at least one species to continue.")
            return

        species_by_name = {sp.name: sp for sp in loaded_species}
        excluded_map: dict[str, list[str]] = st.session_state.setdefault(
            "excluded_samples", {}
        )

        col_focal, col_excl = st.columns([1.2, 2.8])
        focal_name = col_focal.selectbox(
            "Focal species (for map, PCA & sample QC)",
            options=included_species_names,
        )
        focal_sp = species_by_name[focal_name]
        focal_sample_names = sorted(_sample_names_for_species(focal_sp))
        prev_excluded = [
            s for s in excluded_map.get(focal_name, []) if s in focal_sample_names
        ]
        excluded_focal = col_excl.multiselect(
            f"Exclude samples from {focal_name}",
            options=focal_sample_names,
            default=prev_excluded,
        )
        excluded_map[focal_name] = excluded_focal

        active_species: list[SpeciesData] = []
        for name in included_species_names:
            sp = species_by_name[name]
            filtered = filter_species_samples(sp, excluded_map.get(name, []))
            if len(filtered.sample_coords) >= 2:
                active_species.append(filtered)
            else:
                st.warning(
                    f"Skipping '{name}': fewer than 2 samples remain after exclusions."
                )

        if not active_species:
            st.error("No species have at least 2 retained samples.")
            return

        focal_filtered = filter_species_samples(focal_sp, excluded_focal)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Included species", len(active_species))
        m2.metric(
            f"{focal_name} samples",
            f"{len(focal_filtered.sample_coords)} / {len(focal_sp.sample_coords)}",
        )
        n_used_snps = focal_filtered.genotypes.shape[1]
        n_total_snps = total_snps_by_name.get(focal_name, n_used_snps)
        snp_label = (
            f"{n_used_snps:,} / {n_total_snps:,}"
            if n_used_snps < n_total_snps
            else f"{n_used_snps:,}"
        )
        m3.metric(f"{focal_name} SNPs", snp_label)
        m4.metric(
            "Unique sites",
            int(np.unique(focal_filtered.sample_coords, axis=0).shape[0]),
        )

        left_panel, right_panel = st.columns(2)
        with left_panel:
            st.caption(f"{focal_name} — Sample locations")
            map_html = _build_qc_map_html(focal_sp, excluded_focal)
            st.components.v1.html(map_html, height=430)
        with right_panel:
            if len(focal_filtered.sample_coords) >= 2:
                pca_chart = _build_qc_pca_chart(focal_filtered)
                st.altair_chart(pca_chart, use_container_width=True, theme=None)
            else:
                st.info("Retain at least 2 samples to display PCA.")

    # ------------------------------------------------------------------
    # TAB 2: Plot samples and explore mesh_spacing
    # ------------------------------------------------------------------
    species_key = _species_cache_key(active_species)

    @st.cache_resource(show_spinner="Building mesh...", max_entries=6)
    def _cached_build_graphs(
        species_key: str,
        spacing: float,
        builder: str,
        buf: float,
        coast: str | None,
        raster_root: str | None,
        _species_list: list[SpeciesData],
    ):
        graphs_out, _ = build_species_graphs(
            _species_list,
            mesh_spacing_km=spacing,
            mesh_builder=builder,
            buffer_km=buf,
            mask_coastline=coast,
            raster_root=raster_root,
            support_decay_km=None,
        )
        return graphs_out

    with tab_mesh:
        def _render_mesh_tab():
            try:
                default_spacing = float(round(choose_mesh_spacing_km(active_species), 0))
            except Exception:
                default_spacing = 50.0
            default_spacing = float(np.clip(default_spacing, 5.0, 500.0))

            raster_dirs: list[str] = st.session_state.setdefault("custom_raster_dirs", [])
            raster_options = ["None", *raster_dirs]

            c_sp, c_dec, c_rast, c_rast_btn = st.columns([1.4, 1.6, 2.2, 0.7])
            mesh_spacing_km = c_sp.number_input(
                "mesh_spacing_km",
                min_value=1.0,
                max_value=5000.0,
                value=default_spacing,
                step=5.0,
            )
            support_decay_input = c_dec.number_input(
                "support_decay_km (0 = None)",
                min_value=0.0,
                max_value=10000.0,
                value=150.0,
                step=10.0,
            )
            support_decay_km = (
                None if support_decay_input == 0.0 else float(support_decay_input)
            )
            if c_rast_btn.button(
                "Browse...",
                key="browse_raster_dir",
                help="Select environmental raster directory",
            ):
                picked_rast = browse_directory_dialog(
                    st.session_state.get("selected_raster_dir")
                    if st.session_state.get("selected_raster_dir") not in (None, "None")
                    else Path.cwd()
                )
                if picked_rast:
                    if picked_rast not in raster_dirs:
                        raster_dirs.insert(0, picked_rast)
                    st.session_state["selected_raster_dir"] = picked_rast
                    st.rerun(scope="fragment") if hasattr(st, "fragment") else st.rerun()

            default_rast = st.session_state.get("selected_raster_dir", "None")
            if default_rast not in raster_options:
                raster_options.insert(1, default_rast)
            selected_rast = c_rast.selectbox(
                "Environmental raster dir",
                options=raster_options,
                index=raster_options.index(default_rast),
            )
            st.session_state["selected_raster_dir"] = selected_rast
            raster_root = None if selected_rast == "None" else selected_rast

            with st.expander("Advanced mesh options"):
                adv1, adv2 = st.columns(2)
                buffer_km = adv1.number_input(
                    "buffer_km",
                    min_value=1.0,
                    max_value=1000.0,
                    value=float(mesh_spacing_km),
                    step=5.0,
                )
                mask_coastline = adv2.selectbox(
                    "mask_coastline",
                    options=[None, "terrestrial", "marine"],
                    index=0,
                )

            mesh_builder = "dggrid"
            try:
                try:
                    raw_graphs = _cached_build_graphs(
                        species_key,
                        mesh_spacing_km,
                        "dggrid",
                        buffer_km,
                        mask_coastline,
                        raster_root,
                        active_species,
                    )
                except (ImportError, FileNotFoundError, OSError, RuntimeError) as dg_exc:
                    if "dggrid" not in str(dg_exc).lower():
                        raise
                    mesh_builder = "geodesic"
                    st.info(
                        "dggrid is not available; falling back to geodesic mesh_builder."
                    )
                    raw_graphs = _cached_build_graphs(
                        species_key,
                        mesh_spacing_km,
                        "geodesic",
                        buffer_km,
                        mask_coastline,
                        raster_root,
                        active_species,
                    )
                graphs = prepare_graphs(
                    raw_graphs, support_decay_km, support_floor=0.01
                )
                diagnostics = graph_diagnostics(graphs)
            except Exception as exc:
                st.session_state["mesh_state"] = None
                st.error(f"Could not build mesh: {exc}")
                return

            st.session_state["mesh_state"] = dict(
                raw_graphs=raw_graphs,
                graphs=graphs,
                diagnostics=diagnostics,
                mesh_spacing_km=mesh_spacing_km,
                support_decay_km=support_decay_km,
                mesh_builder=mesh_builder,
                buffer_km=buffer_km,
                mask_coastline=mask_coastline,
                raster_root=raster_root,
                species_key=species_key,
            )

            if (diagnostics.components != 1).any():
                st.error(
                    "Disconnected graph detected. Adjust mesh_spacing_km or coastline masking."
                )
            if max(g.num_nodes for g in graphs) > 1500:
                st.warning(
                    "Large mesh (>1500 nodes): fitting uses dense matrix pseudoinverses and may be slow."
                )

            selected_mesh_idx = st.selectbox(
                "Species to display on mesh",
                options=range(len(graphs)),
                format_func=lambda i: graphs[i].name,
            )
            selected_graph = graphs[selected_mesh_idx]
            if selected_graph.edge_support_weight is not None:
                mesh_vals = selected_graph.edge_support_weight
                mesh_label = "Support weight (conductance multiplier)"
            else:
                mesh_vals = np.ones(len(selected_graph.edge_index), dtype=np.float64)
                mesh_label = "Support weight (disabled; uniform = 1)"
            mesh_fig = _plot_mesh_with_basemap(selected_graph, mesh_vals, mesh_label)
            st.pyplot(mesh_fig)
            mesh_fig.clear()
            st.dataframe(diagnostics, hide_index=True, use_container_width=True)
            st.caption(
                "Exploration only: reflects the included species and samples from Tab 1. "
                "Adjust mesh_spacing_km and support_decay_km before fitting in Tab 3."
            )

        if hasattr(st, "fragment"):
            st.fragment(_render_mesh_tab)()
        else:
            _render_mesh_tab()

    # ------------------------------------------------------------------
    # TAB 3: Fit meadow
    # ------------------------------------------------------------------
    with tab_fit:
        mesh_state = st.session_state.get("mesh_state")
        if mesh_state is None:
            st.error("Build a valid mesh in Tab 2 before fitting the Meadow model.")
            return
        raw_graphs = mesh_state["raw_graphs"]
        diagnostics = mesh_state["diagnostics"]
        mesh_spacing_km = mesh_state["mesh_spacing_km"]
        support_decay_km = mesh_state["support_decay_km"]
        mesh_builder = mesh_state["mesh_builder"]
        buffer_km = mesh_state["buffer_km"]
        mask_coastline = mesh_state["mask_coastline"]
        raster_root = mesh_state.get("raster_root")

        if (diagnostics.components != 1).any():
            st.error(
                "Repair disconnected graphs in Tab 2 before fitting the Meadow model."
            )
            return

        p1, p2, p3, p4, p5, p6 = st.columns(6)
        epochs_to_run = p1.number_input(
            "Epochs (per run / continue)",
            min_value=1,
            max_value=20000,
            value=500,
            step=25,
        )
        update_every = p2.number_input(
            "Update every N epochs",
            min_value=1,
            max_value=1000,
            value=25,
            step=5,
        )
        lr = p3.number_input(
            "Learning rate (lr)",
            min_value=1e-5,
            max_value=1.0,
            value=1e-2,
            format="%.5f",
        )
        patience = p4.number_input(
            "patience (0 = off)",
            min_value=0,
            max_value=5000,
            value=30,
            step=5,
        )
        min_delta = p5.number_input(
            "min_delta",
            min_value=0.0,
            max_value=1.0,
            value=1e-3,
            step=1e-4,
            format="%.6f",
        )
        edge_smoothing = p6.slider(
            "edge_smoothing",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.01,
        )

        with st.expander("More train_model parameters"):
            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            hidden_dim = m_col1.number_input(
                "hidden_dim", min_value=4, max_value=256, value=16, step=4
            )
            l2_shared = m_col2.number_input(
                "l2_shared",
                min_value=0.0,
                max_value=1.0,
                value=1e-3,
                format="%.6f",
            )
            l2_species = m_col3.number_input(
                "l2_species",
                min_value=0.0,
                max_value=1.0,
                value=5e-3,
                format="%.6f",
            )
            seed = m_col4.number_input(
                "seed", min_value=0, max_value=1_000_000, value=0, step=1
            )
            m_col5, m_col6, m_col7, m_col8 = st.columns(4)
            val_fraction = m_col5.slider(
                "val_fraction", min_value=0.0, max_value=0.5, value=0.2, step=0.05
            )
            val_strategy = m_col6.selectbox(
                "val_strategy", options=["site", "pair"], index=0
            )
            second_order_smoothing = m_col7.checkbox(
                "second_order_smoothing", value=False
            )
            use_zero_support = m_col8.checkbox(
                "support_mode = 'zero'",
                value=False,
                help="Unchecked uses support_mode='neutral'; checked uses support_mode='zero'.",
            )
            support_mode = "zero" if use_zero_support else "neutral"

        fit_data_signature = (
            species_key,
            mesh_spacing_km,
            support_decay_km,
            mesh_builder,
            buffer_km,
            mask_coastline,
            raster_root,
        )
        if (
            "fit_signature" in st.session_state
            and st.session_state["fit_signature"] != fit_data_signature
        ):
            for key in (
                "fit_running",
                "fit_model",
                "fit_graphs",
                "fit_epoch",
                "fit_target_epoch",
                "fit_snapshots",
                "fit_view_idx",
                "fit_signature",
                "fit_best_val",
                "fit_epochs_since_improve",
            ):
                st.session_state.pop(key, None)
            st.info(
                "Data or mesh settings changed in Tab 1/2 — reset model state to use the updated inputs."
            )

        b_start, b_pause, b_reset, b_status = st.columns([1.4, 1.0, 1.0, 2.6])
        is_running = st.session_state.get("fit_running", False)
        has_model = st.session_state.get("fit_model") is not None

        start_label = "Continue training" if has_model else "Start training"
        if b_start.button(start_label, type="primary", disabled=is_running):
            if not has_model:
                fit_graphs = prepare_graphs(
                    raw_graphs, support_decay_km, support_floor=0.01
                )
                with st.spinner("Initializing model and validation split..."), torch.random.fork_rng(devices=[]):
                    torch.manual_seed(int(seed))
                    init_model = train_model(
                        fit_graphs,
                        hidden_dim=int(hidden_dim),
                        lr=float(lr),
                        epochs=0,
                        l2_shared=float(l2_shared),
                        l2_species=float(l2_species),
                        edge_smoothing=float(edge_smoothing),
                        second_order_smoothing=bool(second_order_smoothing),
                        log_every=0,
                        val_fraction=float(val_fraction),
                        val_strategy=str(val_strategy),
                        patience=0,
                        restore_best=False,
                        seed=int(seed),
                        report_validation=False,
                        support_mode=support_mode,
                    )
                snap0 = _evaluate_model_snapshot(init_model, fit_graphs, epoch=0)
                st.session_state["fit_model"] = init_model
                st.session_state["fit_graphs"] = fit_graphs
                st.session_state["fit_epoch"] = 0
                st.session_state["fit_target_epoch"] = int(epochs_to_run)
                st.session_state["fit_snapshots"] = [snap0]
                st.session_state["fit_view_idx"] = 0
                st.session_state["fit_signature"] = fit_data_signature
                st.session_state["fit_best_val"] = (
                    snap0["val_mse"] if snap0["val_mse"] is not None else float("inf")
                )
                st.session_state["fit_epochs_since_improve"] = 0
            else:
                current_ep = int(st.session_state.get("fit_epoch", 0))
                target_ep = int(st.session_state.get("fit_target_epoch", 0))
                if current_ep >= target_ep:
                    st.session_state["fit_target_epoch"] = current_ep + int(epochs_to_run)
            st.session_state["fit_running"] = True
            st.rerun()

        if b_pause.button("Pause", disabled=not is_running):
            st.session_state["fit_running"] = False
            st.rerun()

        if b_reset.button("Reset"):
            for key in (
                "fit_running",
                "fit_model",
                "fit_graphs",
                "fit_epoch",
                "fit_target_epoch",
                "fit_snapshots",
                "fit_view_idx",
                "fit_signature",
                "fit_best_val",
                "fit_epochs_since_improve",
            ):
                st.session_state.pop(key, None)
            st.rerun()

        # Execute one training chunk if running, with visible progress & spinner
        if st.session_state.get("fit_running", False):
            current_ep = int(st.session_state["fit_epoch"])
            target_ep = int(st.session_state["fit_target_epoch"])
            step = min(int(update_every), max(0, target_ep - current_ep))
            if step > 0:
                b_status.info(
                    f"🔄 Training running: epochs {current_ep + 1}–{current_ep + step} of {target_ep}"
                )
                train_prog = st.progress(
                    min(1.0, current_ep / max(1, target_ep)),
                    text=f"Running epochs {current_ep + 1}–{current_ep + step} of {target_ep}...",
                )
                try:
                    model = st.session_state["fit_model"]
                    model.support_mode = support_mode
                    fit_graphs = st.session_state["fit_graphs"]
                    with st.spinner(
                        f"Training Meadow model (epochs {current_ep + 1}–{current_ep + step} of {target_ep})..."
                    ):
                        train_model(
                            fit_graphs,
                            lr=float(lr),
                            epochs=step,
                            l2_shared=float(l2_shared),
                            l2_species=float(l2_species),
                            edge_smoothing=float(edge_smoothing),
                            second_order_smoothing=bool(second_order_smoothing),
                            log_every=0,
                            patience=0,
                            restore_best=False,
                            report_validation=False,
                            model=model,
                        )
                    new_ep = current_ep + step
                    snap = _evaluate_model_snapshot(model, fit_graphs, epoch=new_ep)
                    st.session_state["fit_epoch"] = new_ep
                    st.session_state["fit_snapshots"].append(snap)
                    st.session_state["fit_view_idx"] = (
                        len(st.session_state["fit_snapshots"]) - 1
                    )
                    early_stopped = False
                    if int(patience) > 0 and snap["val_mse"] is not None:
                        best_val = float(st.session_state.get("fit_best_val", float("inf")))
                        if (
                            best_val == float("inf")
                            or snap["val_mse"] < best_val * (1.0 - float(min_delta))
                        ):
                            st.session_state["fit_best_val"] = snap["val_mse"]
                            st.session_state["fit_epochs_since_improve"] = 0
                        else:
                            since = int(st.session_state.get("fit_epochs_since_improve", 0)) + step
                            st.session_state["fit_epochs_since_improve"] = since
                            if since >= int(patience):
                                early_stopped = True
                    train_prog.progress(
                        min(1.0, new_ep / max(1, target_ep)),
                        text=f"Completed epoch {new_ep} of {target_ep}",
                    )
                    if early_stopped:
                        st.session_state["fit_running"] = False
                        b_status.warning(
                            f"Early stopped at epoch {new_ep} (no validation improvement for {patience} epochs)."
                        )
                    elif new_ep >= target_ep:
                        st.session_state["fit_running"] = False
                except Exception as exc:
                    st.session_state["fit_running"] = False
                    train_prog.empty()
                    st.error(f"Training failed: {exc}")
            else:
                st.session_state["fit_running"] = False
        elif has_model:
            b_status.success(
                f"Paused at epoch {st.session_state['fit_epoch']} / "
                f"{st.session_state['fit_target_epoch']}. "
                "Adjust parameters and click Continue training, or browse snapshots below."
            )

        snapshots = st.session_state.get("fit_snapshots", [])
        if snapshots:
            def _render_snapshot_viewer():
                snaps = st.session_state.get("fit_snapshots", [])
                if not snaps:
                    return
                n_snaps = len(snaps)
                view_idx = int(
                    np.clip(
                        st.session_state.get("fit_view_idx", n_snaps - 1),
                        0,
                        n_snaps - 1,
                    )
                )

                nav_prev, nav_slider, nav_next = st.columns([0.8, 5.0, 0.8])
                if nav_prev.button("◀ Prev", disabled=(view_idx <= 0)):
                    st.session_state["fit_view_idx"] = view_idx - 1
                    st.rerun(scope="fragment") if hasattr(st, "fragment") else st.rerun()
                if nav_next.button("Next ▶", disabled=(view_idx >= n_snaps - 1)):
                    st.session_state["fit_view_idx"] = view_idx + 1
                    st.rerun(scope="fragment") if hasattr(st, "fragment") else st.rerun()
                if n_snaps > 1:
                    chosen_idx = nav_slider.slider(
                        "Snapshot",
                        min_value=0,
                        max_value=n_snaps - 1,
                        value=view_idx,
                        format="Snapshot #%d",
                    )
                    if chosen_idx != view_idx:
                        st.session_state["fit_view_idx"] = chosen_idx
                        view_idx = chosen_idx
                else:
                    nav_slider.caption("Snapshot #0 (Epoch 0)")

                scale_choice = st.radio(
                    "Resistance display scale",
                    options=["log₂(resistance / median)", "Raw resistance"],
                    index=0,
                    horizontal=True,
                )
                scale_mode = "raw" if scale_choice == "Raw resistance" else "log2"

                active_snap = snaps[view_idx]
                fit_graphs = st.session_state["fit_graphs"]
                overview_fig = _plot_training_overview(
                    fit_graphs, active_snap, scale_mode=scale_mode
                )
                st.pyplot(overview_fig)
                overview_fig.clear()

                st.subheader(
                    f"Model fit summary statistics (Epoch {active_snap['epoch']})"
                )
                summary_df = pd.DataFrame(active_snap["per_species"])
                st.dataframe(summary_df, hide_index=True, use_container_width=True)

            if hasattr(st, "fragment") and not st.session_state.get("fit_running", False):
                st.fragment(_render_snapshot_viewer)()
            else:
                _render_snapshot_viewer()

            if st.session_state.get("fit_running", False):
                st.rerun()
        else:
            st.info(
                "Configure parameters above and click **Start training** to fit the Meadow model "
                "and watch the resistance surfaces evolve."
            )


if __name__ == "__main__":
    main()
