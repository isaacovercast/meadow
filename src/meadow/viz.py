from __future__ import annotations

from typing import Optional

import contextily as ctx
import numpy as np
import matplotlib.colors as clr
import math

from meadow._plotting import _hide_coordinate_ticks, _padded_map_extent

edge_cmap = "RdBu_r"

def _normalize_explore_kwargs(
    edge_values: np.ndarray,
    cmap,
    explore_kwargs: dict | None,
) -> dict:
    """Build safe default kwargs for GeoPandas `explore` edge rendering.

    Parameters
    ----------
    edge_values : np.ndarray
        Edge scalar values used for color scaling.
    cmap
        Matplotlib colormap or explore-compatible colormap object.
    explore_kwargs : dict | None
        User overrides for `GeoDataFrame.explore`.

    Returns
    -------
    dict
        Keyword arguments with robust `vmin`/`vmax` defaults.
    """
    values = np.asarray(edge_values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        vmin, vmax = 0.0, 1.0
    else:
        vmin = float(finite.min())
        vmax = float(finite.max())
        if vmax <= vmin:
            vmax = vmin + 1e-9

    cmap_for_explore = cmap
    if isinstance(cmap, clr.Colormap):
        cmap_for_explore = [clr.to_hex(cmap(i / 255.0)) for i in range(256)]

    kwargs = dict(
        column="edge_value",
        cmap=cmap_for_explore,
        tiles="CartoDB positron",
        vmin=vmin,
        vmax=vmax,
    )
    if explore_kwargs:
        kwargs.update(explore_kwargs)
    if kwargs.get("vmin") is None:
        kwargs["vmin"] = vmin
    if kwargs.get("vmax") is None:
        kwargs["vmax"] = vmax
    return kwargs


def _explore_safe(gdf, edge_values: np.ndarray, cmap, explore_kwargs: dict | None):
    """Render an interactive map with compatibility fallback for colormap issues.

    Parameters
    ----------
    gdf
        GeoDataFrame containing edge geometries and values.
    edge_values : np.ndarray
        Edge scalar values for color scaling.
    cmap
        Preferred colormap.
    explore_kwargs : dict | None
        User overrides for `GeoDataFrame.explore`.

    Returns
    -------
    Any
        Folium map object returned by `gdf.explore`.
    """
    kwargs = _normalize_explore_kwargs(edge_values, cmap, explore_kwargs)
    try:
        return gdf.explore(**kwargs)
    except TypeError:
        # Fallback for geopandas/folium versions that choke on colormap objects/lists.
        kwargs["cmap"] = "RdBu_r"
        if kwargs.get("vmin") is None or kwargs.get("vmax") is None:
            finite = np.asarray(edge_values, dtype=float)
            finite = finite[np.isfinite(finite)]
            if finite.size == 0:
                kwargs["vmin"], kwargs["vmax"] = 0.0, 1.0
            else:
                kwargs["vmin"] = float(finite.min())
                vmax = float(finite.max())
                kwargs["vmax"] = vmax if vmax > kwargs["vmin"] else kwargs["vmin"] + 1e-9
        return gdf.explore(**kwargs)


def plot_sites(
    site_coords: np.ndarray,
    ax=None,
    title: Optional[str] = None,
    alpha: float = 0.75,
):
    """Scatter-plot site coordinates in longitude/latitude space.

    Parameters
    ----------
    site_coords : np.ndarray
        `N x 2` coordinates in `lat, lon`.
    ax : matplotlib.axes.Axes | None, optional
        Existing axis; a new figure/axis is created when omitted.
    title : Optional[str], optional
        Plot title text.
    alpha : float, optional
        Marker transparency.

    Returns
    -------
    matplotlib.axes.Axes
        Axis containing the plotted points.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(site_coords[:, 1], site_coords[:, 0], s=15, c="black", alpha=alpha)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    if title:
        ax.set_title(title)
    return ax


def plot_samples(
    graphs,
    snap_to_graph: bool = False,
    sample_size: float = 12.0,
    **kwargs,
):
    """Plot the shared graph and samples from all taxa in one map.

    Parameters
    ----------
    graphs : sequence[SpeciesGraph]
        Graphs sharing the same node coordinates and edge scaffold.
    snap_to_graph : bool, optional
        If False (default), draw every sample at its observed coordinates.
        If True, draw one marker per occupied graph vertex, combining counts
        across taxa. Assignment follows the same nearest-neighbor rule in
        stored coordinates used by `build_species_graphs`.
    sample_size : float, optional
        Marker area in points squared for one sample; defaults to 12.
        In vertex mode, marker area is `sample_size * sample_count`.
    **kwargs
        Options forwarded to `SpeciesGraph.plot`, including `ax`, `basemap`,
        `figsize`, `map_padding`, `sample_color`, `sample_alpha`, `edge_color`,
        `edge_width`, `edge_alpha`, `edge_feature_idx`, and `add_colorbar`.
        The title defaults to "All samples". Support decay, when requested,
        uses combined sample support rather than only the first taxon's.

    Returns
    -------
    tuple
        `(ax, gdf_edges)`, matching `SpeciesGraph.plot`. Input graphs and their
        sample coordinates are not modified.
    """
    from dataclasses import replace
    from scipy.spatial import cKDTree

    graphs = list(graphs)
    if not graphs:
        raise ValueError("graphs is empty.")
    template = graphs[0]
    for graph in graphs[1:]:
        if (
            graph.node_coords.shape != template.node_coords.shape
            or not np.allclose(graph.node_coords, template.node_coords)
            or not np.array_equal(graph.edge_index, template.edge_index)
        ):
            raise ValueError("All graphs must share the same node coordinates and edge_index.")

    samples = np.concatenate([graph.sample_coords for graph in graphs], axis=0)
    occupied_nodes = np.empty(0, dtype=np.int64)
    counts = np.empty(0, dtype=np.int64)
    if (snap_to_graph or kwargs.get("show_support_decay", False)) and len(samples):
        assigned = cKDTree(template.node_coords).query(samples, k=1)[1]
        occupied_nodes, counts = np.unique(assigned, return_counts=True)

    combined = replace(
        template,
        name="All samples",
        sample_coords=template.node_coords[occupied_nodes] if snap_to_graph else samples,
    )
    if kwargs.get("show_support_decay", False):
        decay = kwargs.pop("support_decay_km", None)
        if decay is not None:
            from meadow.graph import compute_edge_support_weight

            combined.edge_support_weight = compute_edge_support_weight(
                template.node_coords, template.edge_index, occupied_nodes,
                support_decay_km=decay,
            )
        elif all(graph.edge_support_weight is not None for graph in graphs):
            combined.edge_support_weight = np.maximum.reduce(
                [graph.edge_support_weight for graph in graphs]
            )
        else:
            combined.edge_support_weight = None

    sizes = sample_size * counts if snap_to_graph else sample_size
    return combined.plot(sample_size=sizes, **kwargs)


def plot_species_resistance(
    site_coords: np.ndarray,
    edge_index: np.ndarray,
    edge_values: np.ndarray | None = None,
    ax=None,
    alpha=0.8,
    cmap=edge_cmap,
    basemap=True,
    basemap_crs: str = "EPSG:3857",
    coord_order: str = "latlon",
    coords_crs: str = "EPSG:4326",
    explore: bool = False,
    explore_kwargs: dict | None = None,
    model=None,
    edge_features: np.ndarray | None = None,
    species_idx: int = 0,
    show_sites: bool = False,
    show_support_decay: bool = False,
    edge_support_weight: np.ndarray | None = None,
    sample_coords: np.ndarray | None = None,
    value_label: str = "Edge resistance",
    figsize: tuple = (6, 5),
    outfile: str | None = None,
    linewidth: float = 0.8,
    map_padding: float = 0.1,
    show_colorbar: bool = True,
    extent: tuple[float, float, float, float] | None = None,
    show_ticks: bool = True,
    norm: clr.Normalize | None = None,
):
    """Plot one species graph with edges colored by resistance values.

    Parameters
    ----------
    site_coords : np.ndarray
        `S x 2` graph node coordinates.
    edge_index : np.ndarray
        `E x 2` edge list.
    edge_values : np.ndarray | None, optional
        Edge values to color. If omitted, values are computed from `model`.
    ax : matplotlib.axes.Axes | None, optional
        Existing axis; a new one is created when omitted.
    alpha : float
        Set the alpha level for drawing edges
    cmap : Any, optional
        Colormap used for edge coloring.
    basemap : Any, optional
        `True`/provider object for background basemap, or `False`/`None` to disable.
    basemap_crs : str, optional
        Projection CRS used with basemap rendering.
    coord_order : str, optional
        Coordinate order for `site_coords`.
    coords_crs : str, optional
        CRS of input coordinates.
    explore : bool, optional
        If `True`, also return an interactive folium map.
    explore_kwargs : dict | None, optional
        Extra kwargs passed to `GeoDataFrame.explore`.
    model : Any, optional
        Model used to compute edge values when `edge_values` is not provided.
    edge_features : np.ndarray | None, optional
        Edge feature matrix used with `model`.
    species_idx : int, optional
        Species index used with `model`.
    show_sites : bool, optional
        Whether to overlay sample/site points.
    show_support_decay : bool, optional
        Whether to attenuate plotted edge alpha by per-edge support weights.
    edge_support_weight : np.ndarray | None, optional
        Per-edge support weights used when `show_support_decay=True`.
    sample_coords : np.ndarray | None, optional
        Coordinates to plot when `show_sites=True`; defaults to `site_coords`.
    value_label : str, optional
        Colorbar label for the plotted edge values.
    linewidth : float, optional
        Edge width in points; defaults to 0.8.
    map_padding : float, optional
        Minimum fraction of each coordinate span added per side; defaults to 0.1.
        Bounds also expand to fit the panel without stretching geography.
    show_colorbar : bool, optional
        Whether to draw the static plot's colorbar.
    extent : tuple[float, float, float, float] | None, optional
        Explicit `(xmin, xmax, ymin, ymax)` plot limits, overriding padding.
    show_ticks : bool, optional
        Whether to show coordinate ticks and labels; defaults to True.
    norm : matplotlib.colors.Normalize | None, optional
        Explicit color normalization; defaults to the plotted value range.

    Returns
    -------
    tuple
        `(ax, gdf)` or `(ax, gdf, folium_map)` when `explore=True`.
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    import geopandas as gpd
    from shapely.geometry import LineString

    if ax is None:
        _, ax = plt.subplots(figsize=figsize, constrained_layout=True)

    if coord_order not in {"latlon", "lonlat"}:
        raise ValueError("coord_order must be 'latlon' or 'lonlat'")

    if basemap is not None and basemap is not False:
        from meadow.graph import project_coords

        coords = project_coords(
            site_coords,
            coord_order=coord_order,
            coords_crs=coords_crs,
            target_crs=basemap_crs,
        )
        x = coords[:, 0]
        y = coords[:, 1]
    else:
        if coord_order == "latlon":
            y = site_coords[:, 0]
            x = site_coords[:, 1]
        else:
            x = site_coords[:, 0]
            y = site_coords[:, 1]

    if edge_values is None:
        if model is None or edge_features is None:
            raise ValueError("Provide edge_values or (model and edge_features).")
        import torch

        edge_feat = torch.from_numpy(edge_features)
        edge_values, _, _ = model.edge_resistance(species_idx, edge_feat)
        edge_values = edge_values.detach().numpy()

    edge_support = None
    if show_support_decay:
        if edge_support_weight is None:
            raise ValueError(
                "show_support_decay=True requires edge_support_weight."
            )
        edge_support = np.asarray(edge_support_weight, dtype=float)
        if edge_support.shape[0] != edge_index.shape[0]:
            raise ValueError("edge_support_weight length must equal edge_index row count.")

    segments = []
    for i, j in edge_index:
        segments.append([(x[i], y[i]), (x[j], y[j])])

    lc = LineCollection(segments, cmap=cmap, alpha=alpha, norm=norm)
    lc.set_array(edge_values)
    lc.set_linewidth(linewidth)
    if edge_support is not None:
        lc.set_alpha(alpha * edge_support)
    ax.add_collection(lc)
    ax.set_xlabel("")
    ax.set_ylabel("")
    if not show_ticks:
        _hide_coordinate_ticks(ax)
    if show_colorbar:
        ax.figure.colorbar(lc, ax=ax, label=value_label, fraction=0.035, pad=0.03, aspect=30)

    bounds_x = [x]
    bounds_y = [y]
    coords_plot = site_coords if sample_coords is None else sample_coords
    if len(coords_plot):
        if basemap is not None and basemap is not False:
            from meadow.graph import project_coords

            coords_s = project_coords(
                coords_plot,
                coord_order=coord_order,
                coords_crs=coords_crs,
                target_crs=basemap_crs,
            )
            x_s = coords_s[:, 0]
            y_s = coords_s[:, 1]
        else:
            if coord_order == "latlon":
                y_s = coords_plot[:, 0]
                x_s = coords_plot[:, 1]
            else:
                x_s = coords_plot[:, 0]
                y_s = coords_plot[:, 1]

        bounds_x.append(x_s)
        bounds_y.append(y_s)
        if show_sites:
            ax.scatter(x_s, y_s, s=10, c="black", alpha=0.75, zorder=3)

    if extent is None:
        position = ax.get_position(original=True)
        panel_aspect = (
            position.width * ax.figure.get_figwidth()
            / (position.height * ax.figure.get_figheight())
        )
        extent = _padded_map_extent(
            np.concatenate(bounds_x), np.concatenate(bounds_y), map_padding, panel_aspect
        )
    ax.set_xlim(extent[:2])
    ax.set_ylim(extent[2:])
    ax.set_aspect("equal", adjustable="box")

    if basemap is not None and basemap is not False:
        basemap_source = ctx.providers.Esri.WorldGrayCanvas if basemap is True else basemap
        ctx.add_basemap(
            ax,
            source=basemap_source,
            crs=basemap_crs,
            attribution_size=5,
            headers={"User-Agent": "Meadow/1.0"},
            reset_extent=True,
        )

    crs = basemap_crs if basemap is not None and basemap is not False else coords_crs
    gdf = gpd.GeoDataFrame(
        {
            "edge_value": np.asarray(edge_values),
            "edge_support_weight": (
                edge_support
                if edge_support is not None
                else np.full(edge_index.shape[0], np.nan, dtype=float)
            ),
        },
        geometry=[LineString(seg) for seg in segments],
        crs=crs,
    )

    if outfile:
        ax.figure.savefig(outfile)

    folium_map = None
    if explore:
        folium_map = _explore_safe(gdf, edge_values, cmap, explore_kwargs)
        return ax, gdf, folium_map

    return ax, gdf


def plot_multi_edge_resistance(
    species_list,
    graphs,
    model,
    cmap=edge_cmap,
    alpha=0.8,
    basemap=True,
    basemap_crs: str = "EPSG:3857",
    coord_order: str = "latlon",
    coords_crs: str = "EPSG:4326",
    explore: bool = False,
    explore_kwargs: dict | None = None,
    overlay: bool = False,
    overlay_stat: str = "mean",
    combine_with_shared: bool = True,
    show_sites: bool = False,
    show_support_decay: bool = False,
    support_decay_km: float | None = None,
    sample_coords_list: list[np.ndarray] | None = None,
    ncols: int = 2,
    figsize: tuple[int, int] = (8, 10),
    outfile: str | None = None,
    outdir: str | None = None,
    show_colorbar: bool = True,
    linewidth: float = 0.8,
    map_padding: float = 0.1,
    resistance_scale: str = "raw",
    clip_color_scale: bool = False,
):
    """Plot resistance edges for multiple species as facets or an overlay summary.

    Parameters
    ----------
    species_list : list
        Species records used for titles and optional site overlays.
    graphs : list
        Graph objects with `edge_index`, `edge_features`, and `node_coords`.
    model : Any
        Trained model used to predict edge resistance.
    cmap : Any, optional
        Colormap used for edge coloring.
    alpha : float
        Edge opacity; defaults to 0.8.
    basemap : Any, optional
        `True`/provider object for background basemap, or `False`/`None` to disable.
    basemap_crs : str, optional
        Projection CRS used with basemap rendering.
    coord_order : str, optional
        Coordinate order for graph coordinates.
    coords_crs : str, optional
        CRS of graph coordinates.
    explore : bool, optional
        If `True`, also return interactive folium maps.
    explore_kwargs : dict | None, optional
        Extra kwargs passed to `GeoDataFrame.explore`.
    overlay : bool, optional
        If `True`, aggregate all species into one edge map.
    overlay_stat : str, optional
        Aggregation statistic for overlay mode (`"mean"` or `"std"`).
    combine_with_shared : bool, optional
        If `True`, plot the full species resistance obtained by combining the
        shared and species-specific components. If `False`, plot only the
        species-specific logit component.
    resistance_scale : str, optional
        "raw" (default) or "log2_median" for log2(resistance / median).
        The median is computed over all edges separately for each species,
        before any overlay aggregation. Requires combine_with_shared=True.
        Colors in log2 mode are symmetric around zero; returned edge_value
        columns contain the displayed values. This does not change the model.
    show_sites : bool, optional
        Whether to overlay sample/site points.
    show_support_decay : bool, optional
        Whether to attenuate plotted edge alpha by per-edge support weights.
    support_decay_km : float | None, optional
        Plot-time support decay scale. When omitted, existing graph
        `edge_support_weight` values are used.
    sample_coords_list : list[np.ndarray] | None, optional
        Per-species coordinate overrides for plotted points.
    ncols : int, optional
        Number of subplot columns in faceted mode.
    figsize : tuple[int, int], optional
        Size per panel in inches (or total figure size in overlay mode).
    show_colorbar : bool, optional
        Whether to draw static colorbars in both facet and overlay modes.
        Interactive legends remain controlled by `explore_kwargs`.
    linewidth : float, optional
        Edge width in points; defaults to 0.8.
    map_padding : float, optional
        Minimum fraction of each coordinate span added per side; defaults to 0.1.
        Bounds also expand to fit the panel without stretching geography.
        All facets use the same extent, including sample coordinates.

    Returns
    -------
    tuple
        Facet mode returns `(axes, gdfs)` (plus maps when `explore=True`);
        overlay mode returns `(ax, gdf)` (plus map when `explore=True`).
    """
    import matplotlib.pyplot as plt
    import torch

    if resistance_scale not in {"raw", "log2_median"}:
        raise ValueError("resistance_scale must be 'raw' or 'log2_median'")
    if resistance_scale == "log2_median" and not combine_with_shared:
        raise ValueError("resistance_scale='log2_median' requires combine_with_shared=True; "
                         "species-specific logits are not positive resistances.")

    if not graphs:
        raise ValueError("graphs is empty")
    if len(species_list) != len(graphs):
        raise ValueError("species_list and graphs must have the same length")
    if sample_coords_list is not None and len(sample_coords_list) != len(species_list):
        raise ValueError("sample_coords_list must match species_list length")

    def _coords_for_plot(_site_coords: np.ndarray):
        if coord_order not in {"latlon", "lonlat"}:
            raise ValueError("coord_order must be 'latlon' or 'lonlat'")

        if basemap is not None and basemap is not False:
            from meadow.graph import project_coords

            coords = project_coords(
                _site_coords,
                coord_order=coord_order,
                coords_crs=coords_crs,
                target_crs=basemap_crs,
            )
            return coords[:, 0], coords[:, 1], basemap_crs

        if coord_order == "latlon":
            return _site_coords[:, 1], _site_coords[:, 0], coords_crs
        return _site_coords[:, 0], _site_coords[:, 1], coords_crs

    def _edge_values_for_species(species_idx: int, graph) -> np.ndarray:
        edge_feat = torch.from_numpy(graph.edge_features)
        if combine_with_shared:
            edge_values, _, _ = model.edge_resistance(species_idx, edge_feat)
        else:
            _, edge_values = model.edge_logits(species_idx, edge_feat)
        values = edge_values.detach().numpy()
        if resistance_scale == "log2_median":
            if not np.all(np.isfinite(values) & (values > 0)):
                raise ValueError("log2_median requires finite, positive edge resistances.")
            values = np.log2(values / np.median(values))
        return values

    def _display_options(values):
        vals = np.asarray(values, dtype=float).reshape(-1)
        if resistance_scale == "raw":
            if not clip_color_scale:
                return dict(explore_kwargs=explore_kwargs)
            vmin, vmax = float(np.quantile(vals, 0.02)), float(np.quantile(vals, 0.98))
            if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
                vmin, vmax = float(np.min(vals)), float(np.max(vals))
                if vmax <= vmin:
                    vmax = vmin + 1e-6
            return dict(
                norm=clr.Normalize(vmin=vmin, vmax=vmax),
                explore_kwargs={"vmin": vmin, "vmax": vmax, **(explore_kwargs or {})},
            )
        if clip_color_scale:
            limit = float(np.quantile(np.abs(vals), 0.98))
            if not np.isfinite(limit) or limit <= 0.0:
                limit = float(np.max(np.abs(vals))) or 1.0
        else:
            limit = float(np.max(np.abs(vals))) or 1.0
        # A symmetric range keeps the species median at the colormap midpoint,
        # including for uniform resistance. Interactive overrides still apply.
        return dict(
            norm=clr.Normalize(vmin=-limit, vmax=limit),
            explore_kwargs={"vmin": -limit, "vmax": limit, **(explore_kwargs or {})},
        )

    def _support_weights_for_graph(graph) -> np.ndarray | None:
        if not show_support_decay:
            return None
        if support_decay_km is None:
            if graph.edge_support_weight is None:
                raise ValueError(
                    "show_support_decay=True requires graph.edge_support_weight "
                    "or a plot-time support_decay_km."
                )
            weights = np.asarray(graph.edge_support_weight, dtype=float)
        else:
            from meadow.graph import compute_edge_support_weight

            occupied_nodes = np.unique(np.concatenate([graph.pair_i, graph.pair_j]))
            weights = compute_edge_support_weight(
                graph.node_coords,
                graph.edge_index,
                occupied_nodes,
                support_decay_km=support_decay_km,
                support_floor=0.01,
            )
        if weights.shape[0] != graph.edge_index.shape[0]:
            raise ValueError("edge_support_weight length must equal edge_index row count.")
        return weights

    # Include all samples even when hidden so site toggles preserve framing.
    plot_samples = [
        sample_coords_list[i] if sample_coords_list is not None else sp.sample_coords
        for i, sp in enumerate(species_list)
    ]
    xs_all, ys_all = [], []
    for graph, samples in zip(graphs, plot_samples):
        for coords in (graph.node_coords, samples):
            if len(coords):
                x, y, _ = _coords_for_plot(coords)
                xs_all.append(x)
                ys_all.append(y)
    common_extent = _padded_map_extent(
        np.concatenate(xs_all), np.concatenate(ys_all), map_padding,
        figsize[0] / figsize[1],
    )

    colorbar_label = "Edge resistance" if combine_with_shared else "Species-specific edge logit"
    if resistance_scale == "log2_median":
        colorbar_label = "log2(resistance / median)"

    if overlay:
        values_by_species = []
        support_by_species = []
        base_graph = graphs[0]
        for g in graphs[1:]:
            if not np.array_equal(g.edge_index, base_graph.edge_index):
                raise ValueError("overlay=True requires identical edge_index across species.")
            if g.node_coords.shape != base_graph.node_coords.shape or not np.allclose(
                g.node_coords, base_graph.node_coords
            ):
                raise ValueError("overlay=True requires identical node_coords across species.")

        for idx, (sp, g) in enumerate(zip(species_list, graphs)):
            values_by_species.append(_edge_values_for_species(idx, g))
            support = _support_weights_for_graph(g)
            if support is not None:
                support_by_species.append(support)

        values_by_species = np.vstack(values_by_species)
        support_all = None
        if support_by_species:
            support_all = np.vstack(support_by_species).mean(axis=0)
        stat = overlay_stat.lower()
        if stat == "mean":
            values_all = values_by_species.mean(axis=0)
        elif stat in {"std", "sd"}:
            values_all = values_by_species.std(axis=0)
        else:
            raise ValueError("overlay_stat must be 'mean' or 'std'")

        display_options = _display_options(values_all)
        overlay_label = colorbar_label
        if resistance_scale == "log2_median":
            overlay_label = f"{stat.capitalize()} of {colorbar_label}"
        ax, gdf = plot_species_resistance(
            base_graph.node_coords,
            base_graph.edge_index,
            values_all,
            alpha=alpha,
            cmap=cmap,
            basemap=basemap,
            basemap_crs=basemap_crs,
            coord_order=coord_order,
            coords_crs=coords_crs,
            show_sites=show_sites,
            show_support_decay=show_support_decay,
            edge_support_weight=support_all,
            sample_coords=np.concatenate(plot_samples),
            value_label=overlay_label,
            figsize=figsize,
            outfile=outfile,
            linewidth=linewidth,
            map_padding=map_padding,
            show_colorbar=show_colorbar,
            extent=common_extent,
            show_ticks=False,
            **display_options,
        )
        gdf["overlay_stat"] = stat
        gdf["n_species"] = len(species_list)

        folium_map = None
        if explore:
            folium_map = _explore_safe(gdf, values_all, cmap, display_options["explore_kwargs"])
            return ax, gdf, folium_map
        return ax, gdf

    num = len(species_list)
    cols = max(1, min(ncols, num))
    rows = math.ceil(num / cols)
    fig, axes = plt.subplots(
        rows, cols, figsize=(figsize[0] * cols, figsize[1] * rows),
        constrained_layout=True,
    )
    axes_arr = np.array(axes).reshape(-1)

    gdfs = []
    maps = []

    for idx, (sp, g) in enumerate(zip(species_list, graphs)):
        edge_values = _edge_values_for_species(idx, g)
        edge_support = _support_weights_for_graph(g)

        ax_i = axes_arr[idx]
        coords_plot = (
            sample_coords_list[idx] if sample_coords_list is not None else sp.sample_coords
        )
        res = plot_species_resistance(
            g.node_coords,
            g.edge_index,
            edge_values,
            ax=ax_i,
            alpha=alpha,
            cmap=cmap,
            basemap=basemap,
            basemap_crs=basemap_crs,
            coord_order=coord_order,
            coords_crs=coords_crs,
            explore=explore,
            show_sites=show_sites,
            show_support_decay=show_support_decay,
            edge_support_weight=edge_support,
            sample_coords=coords_plot,
            value_label=colorbar_label,
            linewidth=linewidth,
            map_padding=map_padding,
            show_colorbar=show_colorbar,
            extent=common_extent,
            show_ticks=False,
            **_display_options(edge_values),
        )
        if explore:
            ax_i, gdf_i, fmap_i = res
        else:
            ax_i, gdf_i = res
        ax_i.set_title(sp.name)
        gdfs.append(gdf_i)
        if explore:
            maps.append(fmap_i)

    for ax_extra in axes_arr[num:]:
        ax_extra.remove()

    if outfile:
        fig.savefig(outfile)

    if outdir:
        fig.canvas.draw()
        for i, ax in enumerate(axes_arr[:num]):
            bbox = ax.get_tightbbox(fig.canvas.get_renderer())
            bbox = bbox.transformed(fig.dpi_scale_trans.inverted())
            fig.savefig(f"{outdir}/axis_{i}.png", bbox_inches=bbox)

    if explore:
        return axes_arr[:num], gdfs, maps
    return axes_arr[:num], gdfs


def plot_shared_resistance(
    species_list,
    graphs,
    model,
    alpha: float = 0.8,
    graph_index: int = 0,
    cmap=edge_cmap,
    basemap=True,
    basemap_crs: str = "EPSG:3857",
    coord_order: str = "latlon",
    coords_crs: str = "EPSG:4326",
    explore: bool = False,
    explore_kwargs: dict | None = None,
    rasterize: bool = False,
    grid_size: int = 200,
    interpolation: str = "midpoint",
    interp_method: str = "linear",
    fill_method: str = "nearest",
    rbf_function: str = "linear",
    rbf_kwargs: dict | None = None,
    kriging_kwargs: dict | None = None,
    show_sites: bool = False,
    show_support_decay: bool = False,
    support_decay_km: float | None = None,
    figsize: tuple = (6,5),
    outfile: str | None = None,
    linewidth: float = 0.8,
    map_padding: float = 0.1,
    resistance_scale: str = "raw",
    clip_color_scale: bool = False,
):
    """Plot the shared cross-species resistance component as edges or a surface.

    Parameters
    ----------
    species_list : list
        Species records aligned with `graphs`.
    graphs : list
        Graph objects with edge features and geometry.
    model : Any
        Trained model with shared edge network.
    alpha : float
        Set transparency for edge plotting
    graph_index : int, optional
        Which graph/species entry to visualize.
    cmap : Any, optional
        Colormap used for plotting.
    basemap : Any, optional
        `True`/provider object for basemap, or `False`/`None` to disable.
    basemap_crs : str, optional
        Projection CRS used with basemap rendering.
    coord_order : str, optional
        Coordinate order for graph coordinates.
    coords_crs : str, optional
        CRS of graph coordinates.
    explore : bool, optional
        If `True`, also return an interactive folium map.
    explore_kwargs : dict | None, optional
        Extra kwargs passed to `GeoDataFrame.explore`.
    resistance_scale : str, optional
        "raw" (default) or "log2_median" for log2(resistance / median),
        using the median shared resistance over all edges in the selected graph.
        Colors in log2 mode are symmetric around zero. For raster plots,
        transformation precedes interpolation. Returned values use the chosen
        scale; the fitted model is unchanged.
    rasterize : bool, optional
        If `True`, interpolate shared edge values to a raster surface.
    grid_size : int, optional
        Number of pixels along each raster axis when `rasterize=True`.
    interpolation : str, optional
        Interpolation family (`"midpoint"`, `"rbf"`, `"kriging"`).
    interp_method : str, optional
        SciPy griddata method for midpoint interpolation.
    fill_method : str, optional
        Fill strategy for midpoint interpolation (`"nearest"` or `"nan"`).
    rbf_function : str, optional
        RBF kernel function when `interpolation="rbf"`.
    rbf_kwargs : dict | None, optional
        Extra kwargs for `scipy.interpolate.Rbf`.
    kriging_kwargs : dict | None, optional
        Extra kwargs for `pykrige.ok.OrdinaryKriging`.
    show_sites : bool, optional
        Whether to overlay site points.
    show_support_decay : bool, optional
        Whether to attenuate plotted edge alpha by per-edge support weights.
    support_decay_km : float | None, optional
        Plot-time support decay scale. When omitted, existing graph
        `edge_support_weight` values are used.

    linewidth : float, optional
        Edge width in points when `rasterize=False`; defaults to 0.8.
    map_padding : float, optional
        Map padding fraction when `rasterize=False`; defaults to 0.1.

    Returns
    -------
    tuple
        Edge mode returns `plot_species_resistance` output;
        raster mode returns `(ax, surface)` (plus map when `explore=True`).
    """
    import torch

    if resistance_scale not in {"raw", "log2_median"}:
        raise ValueError("resistance_scale must be 'raw' or 'log2_median'")
    if not graphs:
        raise ValueError("graphs is empty")
    if graph_index < 0 or graph_index >= len(graphs):
        raise IndexError("graph_index out of range")

    g = graphs[graph_index]
    sp = species_list[graph_index]

    edge_feat = torch.from_numpy(g.edge_features)
    shared_logits = model.shared(edge_feat).squeeze(-1)
    edge_resistance = (torch.nn.functional.softplus(shared_logits) + 1e-4).detach().numpy()

    norm = None
    value_label = "Edge resistance"
    if resistance_scale == "log2_median":
        if not np.all(np.isfinite(edge_resistance) & (edge_resistance > 0)):
            raise ValueError("log2_median requires finite, positive edge resistances.")
        edge_resistance = np.log2(edge_resistance / np.median(edge_resistance))
        if clip_color_scale:
            limit = float(np.quantile(np.abs(edge_resistance), 0.98))
            if not np.isfinite(limit) or limit <= 0.0:
                limit = float(np.max(np.abs(edge_resistance))) or 1.0
        else:
            limit = float(np.max(np.abs(edge_resistance))) or 1.0
        norm = clr.Normalize(vmin=-limit, vmax=limit)
        explore_kwargs = {"vmin": -limit, "vmax": limit, **(explore_kwargs or {})}
        value_label = "log2(resistance / median)"
    elif clip_color_scale:
        vmin = float(np.quantile(edge_resistance, 0.02))
        vmax = float(np.quantile(edge_resistance, 0.98))
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
            vmin, vmax = float(np.min(edge_resistance)), float(np.max(edge_resistance))
            if vmax <= vmin:
                vmax = vmin + 1e-6
        norm = clr.Normalize(vmin=vmin, vmax=vmax)
        explore_kwargs = {"vmin": vmin, "vmax": vmax, **(explore_kwargs or {})}

    edge_support = None
    if show_support_decay:
        if support_decay_km is None:
            if g.edge_support_weight is None:
                raise ValueError(
                    "show_support_decay=True requires graph.edge_support_weight "
                    "or a plot-time support_decay_km."
                )
            edge_support = np.asarray(g.edge_support_weight, dtype=float)
        else:
            from meadow.graph import compute_edge_support_weight

            occupied_nodes = np.unique(np.concatenate([g.pair_i, g.pair_j]))
            edge_support = compute_edge_support_weight(
                g.node_coords,
                g.edge_index,
                occupied_nodes,
                support_decay_km=support_decay_km,
                support_floor=0.01,
            )
        if edge_support.shape[0] != g.edge_index.shape[0]:
            raise ValueError("edge_support_weight length must equal edge_index row count.")

    if rasterize and show_support_decay:
        raise ValueError("show_support_decay is only supported when rasterize=False.")

    all_sample_coords = np.vstack([s.sample_coords for s in species_list])

    if not rasterize:
        return plot_species_resistance(
            g.node_coords,
            g.edge_index,
            edge_resistance,
            cmap=cmap,
            basemap=basemap,
            basemap_crs=basemap_crs,
            coord_order=coord_order,
            coords_crs=coords_crs,
            explore=explore,
            explore_kwargs=explore_kwargs,
            show_sites=show_sites,
            show_support_decay=show_support_decay,
            edge_support_weight=edge_support,
            sample_coords=all_sample_coords,
            alpha=alpha,
            figsize=figsize,
            outfile=outfile,
            linewidth=linewidth,
            map_padding=map_padding,
            show_ticks=False,
            norm=norm,
            value_label=value_label,
        )

    import matplotlib.pyplot as plt
    from scipy.interpolate import griddata

    if coord_order not in {"latlon", "lonlat"}:
        raise ValueError("coord_order must be 'latlon' or 'lonlat'")

    if basemap is not None and basemap is not False:
        from meadow.graph import project_coords

        coords = project_coords(
            g.node_coords,
            coord_order=coord_order,
            coords_crs=coords_crs,
            target_crs=basemap_crs,
        )
        crs = basemap_crs
        x = coords[:, 0]
        y = coords[:, 1]
    else:
        crs = coords_crs
        if coord_order == "latlon":
            y = g.node_coords[:, 0]
            x = g.node_coords[:, 1]
        else:
            x = g.node_coords[:, 0]
            y = g.node_coords[:, 1]

    mid_x = (x[g.edge_index[:, 0]] + x[g.edge_index[:, 1]]) / 2.0
    mid_y = (y[g.edge_index[:, 0]] + y[g.edge_index[:, 1]]) / 2.0
    points = np.column_stack([mid_x, mid_y])

    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    xi = np.linspace(xmin, xmax, grid_size)
    yi = np.linspace(ymin, ymax, grid_size)
    grid_x, grid_y = np.meshgrid(xi, yi)

    from shapely.geometry import MultiPoint
    from matplotlib.path import Path as MplPath

    hull = MultiPoint(np.column_stack([x, y])).convex_hull
    hull_path = None
    if hasattr(hull, "exterior"):
        hull_path = MplPath(np.asarray(hull.exterior.coords))

    interpolation = interpolation.lower()
    if interpolation == "midpoint":
        grid_z = griddata(points, edge_resistance, (grid_x, grid_y), method=interp_method)
        if fill_method == "nearest":
            grid_z_near = griddata(points, edge_resistance, (grid_x, grid_y), method="nearest")
            grid_z = np.where(np.isnan(grid_z), grid_z_near, grid_z)
        elif fill_method == "nan":
            pass
        else:
            raise ValueError("fill_method must be 'nearest' or 'nan'")
    elif interpolation == "rbf":
        from scipy.interpolate import Rbf

        kwargs = dict(function=rbf_function)
        if rbf_kwargs:
            kwargs.update(rbf_kwargs)
        rbf = Rbf(points[:, 0], points[:, 1], edge_resistance, **kwargs)
        grid_z = rbf(grid_x, grid_y)
    elif interpolation == "kriging":
        try:
            from pykrige.ok import OrdinaryKriging
        except Exception as exc:
            raise ImportError(
                "pykrige is required for kriging interpolation. "
                "Install with `conda install -c conda-forge pykrige` "
                "or `pip install pykrige`."
            ) from exc

        kwargs = dict(variogram_model="linear")
        if kriging_kwargs:
            kwargs.update(kriging_kwargs)
        ok = OrdinaryKriging(points[:, 0], points[:, 1], edge_resistance, **kwargs)
        grid_z, _ = ok.execute("grid", xi, yi)
        grid_z = np.asarray(grid_z)
    else:
        raise ValueError("interpolation must be 'midpoint', 'rbf', or 'kriging'")

    if not np.isfinite(grid_z).any():
        grid_z = griddata(points, edge_resistance, (grid_x, grid_y), method="nearest")

    if hull_path is not None:
        mask = hull_path.contains_points(
            np.column_stack([grid_x.ravel(), grid_y.ravel()])
        ).reshape(grid_x.shape)
        grid_z = np.where(mask, grid_z, np.nan)

    fig, ax = plt.subplots(figsize=figsize)
    extent = (xmin, xmax, ymin, ymax)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    if basemap is not None and basemap is not False:
        import contextily as ctx

        if basemap is True:
            basemap_source = ctx.providers.CartoDB.Positron
        else:
            basemap_source = basemap
        ctx.add_basemap(ax, source=basemap_source, crs=basemap_crs, reset_extent=False)

    if resistance_scale == "log2_median":
        finite = grid_z[np.isfinite(grid_z)]
        limit = (float(np.max(np.abs(finite))) if finite.size else 0.0) or 1.0
        norm = clr.Normalize(vmin=-limit, vmax=limit)

    im = ax.imshow(
        grid_z,
        origin="lower",
        extent=extent,
        cmap=cmap,
        norm=norm,
        aspect="auto",
        alpha=0.85,
        zorder=1,
    )
    plt.colorbar(im, ax=ax, label=(value_label if resistance_scale == "log2_median"
                                   else "Shared resistance"))
    ax.set_xlabel("")
    ax.set_ylabel("")
    _hide_coordinate_ticks(ax)

    if show_sites:
        if coord_order == "latlon":
            y_s = all_sample_coords[:, 0]
            x_s = all_sample_coords[:, 1]
        else:
            x_s = all_sample_coords[:, 0]
            y_s = all_sample_coords[:, 1]
        if basemap is not None and basemap is not False:
            from meadow.graph import project_coords

            coords_s = project_coords(
                all_sample_coords,
                coord_order=coord_order,
                coords_crs=coords_crs,
                target_crs=basemap_crs,
            )
            x_s = coords_s[:, 0]
            y_s = coords_s[:, 1]
        ax.scatter(x_s, y_s, s=10, c="black", alpha=0.75, zorder=3)

    surface = {
        "grid": grid_z,
        "x": xi,
        "y": yi,
        "extent": (xmin, xmax, ymin, ymax),
        "crs": crs,
    }
    if explore:
        import folium
        from matplotlib import cm, colors
        from rasterio.crs import CRS
        from rasterio.warp import transform

        grid = np.asarray(grid_z)
        if resistance_scale == "log2_median":
            norm = im.norm
        else:
            vmin = float(np.nanmin(grid))
            vmax = float(np.nanmax(grid))
            if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
                vmin, vmax = 0.0, 1.0
            norm = colors.Normalize(vmin=vmin, vmax=vmax)
        mapper = cm.get_cmap(cmap)
        rgba = mapper(norm(grid))
        rgba[..., 3] = np.where(np.isnan(grid), 0.0, rgba[..., 3])
        img = (rgba * 255).astype(np.uint8)

        if crs != "EPSG:4326":
            src_crs = CRS.from_user_input(crs)
            dst_crs = CRS.from_user_input("EPSG:4326")
            lon_min, lat_min = transform(src_crs, dst_crs, [xmin], [ymin])
            lon_max, lat_max = transform(src_crs, dst_crs, [xmax], [ymax])
            bounds = [[lat_min[0], lon_min[0]], [lat_max[0], lon_max[0]]]
        else:
            bounds = [[ymin, xmin], [ymax, xmax]]

        m = folium.Map()
        folium.raster_layers.ImageOverlay(image=img, bounds=bounds, opacity=0.85).add_to(m)
        return ax, surface, m

    return ax, surface


def plot_resistance_matrix(R: np.ndarray, ax=None, title: Optional[str] = None):
    """Plot a heatmap for a resistance matrix.

    Parameters
    ----------
    R : np.ndarray
        `N x N` resistance matrix.
    ax : matplotlib.axes.Axes | None, optional
        Existing axis; a new one is created when omitted.
    title : Optional[str], optional
        Title text.

    Returns
    -------
    matplotlib.axes.Axes
        Axis containing the matrix heatmap.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(R, cmap="magma")
    plt.colorbar(im, ax=ax, label="Effective resistance")
    if title:
        ax.set_title(title)
    return ax
