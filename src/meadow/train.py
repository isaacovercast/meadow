from __future__ import annotations

from pathlib import Path
from typing import Iterable, List
import warnings

import numpy as np
import torch

from meadow.data import SpeciesData, aggregate_site_genotypes, pairwise_site_distance
from meadow.graph import (
    SpeciesGraph,
    apply_coastline_mask,
    build_edge_neighbor_pairs,
    build_dggrid_mesh_graph,
    build_geodesic_mesh_graph,
    classify_land_points,
    compute_edge_support_weight,
    edge_features,
    project_coords,
    standardize_features,
)
from meadow.model import MultiSpeciesResistanceModel
from meadow.raster import RasterStack, resolve_raster_paths


torch.set_default_dtype(torch.float64)


def _resolved_raster_list(
    raster_paths: Iterable[str | Path] | None,
    raster_root: str | Path | None,
    raster_pattern: str,
    raster_recursive: bool,
) -> list[Path] | None:
    if raster_paths is None and raster_root is not None:
        raster_paths = resolve_raster_paths(
            raster_root,
            pattern=raster_pattern,
            recursive=raster_recursive,
        )
    elif raster_paths is not None:
        raster_paths = resolve_raster_paths(
            raster_paths,
            pattern=raster_pattern,
            recursive=raster_recursive,
        )

    if raster_paths is None:
        return None

    raster_paths = list(raster_paths)
    if not raster_paths:
        raise FileNotFoundError("No raster files found.")
    return raster_paths


def _sample_node_env(
    raster_stack: RasterStack | None,
    node_coords: np.ndarray,
    num_nodes: int,
) -> np.ndarray:
    if raster_stack is None:
        return np.zeros((num_nodes, 0), dtype=np.float64)
    # Mesh geometry already includes the requested study-region buffer.
    # Restrict filling to that extent before indexing valid raster pixels.
    raster_stack.crop_to_points(node_coords)
    node_env, _ = raster_stack.sample_points(node_coords)
    return node_env


def choose_mesh_spacing_km(
    species_list: List[SpeciesData],
    project_to: str = "EPSG:3857",
    coord_order: str = "latlon",
    coords_crs: str = "EPSG:4326",
    quantile: float = 0.5,
    scale_factor: float = 1.25,
    min_spacing_km: float = 5.0,
) -> float:
    """Choose a mesh spacing from per-species nearest-neighbor sample distances.

    The heuristic pools nearest-neighbor distances within each species,
    summarizes them with a robust quantile, and then applies a modest
    coarse-graining factor so the default mesh is slightly smoother than the
    raw sample spacing.
    """
    from scipy.spatial import cKDTree

    if not species_list:
        raise ValueError("species_list is empty")
    if not (0.0 < quantile <= 1.0):
        raise ValueError("quantile must be in (0, 1].")
    if scale_factor <= 0.0:
        raise ValueError("scale_factor must be > 0.")
    if min_spacing_km <= 0.0:
        raise ValueError("min_spacing_km must be > 0.")

    nn_km: list[np.ndarray] = []
    for sp in species_list:
        coords = np.asarray(sp.sample_coords, dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError(f"Species '{sp.name}' has invalid sample_coords shape.")
        if coords.shape[0] < 2:
            continue

        xy = project_coords(
            coords,
            coord_order=coord_order,
            coords_crs=coords_crs,
            target_crs=project_to,
        )
        tree = cKDTree(xy)
        dists, _ = tree.query(xy, k=2)
        nearest_m = np.asarray(dists[:, 1], dtype=np.float64)
        nearest_km = nearest_m[np.isfinite(nearest_m) & (nearest_m > 0.0)] / 1000.0
        if nearest_km.size > 0:
            nn_km.append(nearest_km)

    if not nn_km:
        raise ValueError("Cannot auto-pick mesh spacing: need at least one species with >=2 distinct samples.")

    pooled = np.concatenate(nn_km)
    spacing_km = float(np.quantile(pooled, quantile) * scale_factor)
    return max(spacing_km, min_spacing_km)


def _check_graph_connected(num_nodes: int, edge_index: np.ndarray) -> None:
    """Require a single connected component, including unoccupied/isolated nodes."""
    import networkx as nx

    graph = nx.Graph()
    graph.add_nodes_from(range(num_nodes))
    graph.add_edges_from(edge_index)
    sizes = sorted((len(c) for c in nx.connected_components(graph)), reverse=True)
    if len(sizes) != 1:
        raise ValueError(
            f"Graph is disconnected: {len(sizes)} connected components "
            f"(sizes: {sizes}). Check for duplicate mesh vertices or disconnected "
            "regions. Repair the input graph or adjust mesh construction/coastline "
            "masking before continuing."
        )


def build_species_graphs(
    species_list: List[SpeciesData],
    project_to: str | None = "EPSG:3857",
    coord_order: str = "latlon",
    coords_crs: str = "EPSG:4326",
    standardize: bool = True,
    mesh_spacing_km: float | None = None,
    mesh_spacing_deg: float | None = None,
    mesh_grid_type: str = "triangular",
    mesh_env: np.ndarray | None = None,
    include_coord_midpoint: bool = True,
    buffer_km: float | None = None,
    bbox: str | None = "convex_hull",
    bbox_file: str | None = None,
    input_graph: str | None = None,
    raster_paths: Iterable[str | Path] | None = None,
    raster_root: str | Path | None = None,
    raster_pattern: str = "*.tif",
    raster_recursive: bool = True,
    raster_fill_method: str = "nearest",
    raster_coord_order: str = "latlon",
    raster_coords_crs: str = "EPSG:4326",
    mesh_builder: str = "dggrid",
    mask_coastline: str | None = None,
    support_decay_km: float | None = 150,
    support_floor: float = 0.01,
) -> tuple[List[SpeciesGraph], dict | None]:
    """Convert sample-level species inputs into graph-based training datasets.

    When `input_graph` is provided, samples are assigned to the nearest `.gml`
    graph node. Otherwise a shared mesh is built from species sample
    coordinates and samples are assigned to the nearest mesh node. If
    `mesh_spacing_km` is `None`, a spacing is chosen automatically from
    nearest-neighbor sample distances.
    Environmental covariates are sampled at graph nodes when raster inputs are
    provided. Raster fill indexes are automatically restricted to the final
    mesh extent plus a 32-pixel margin in each raster; nearest searches expand
    when necessary to preserve the full-raster nearest-pixel result.
    Graph-edge midpoint coordinates are included as features by default;
    set `include_coord_midpoint=False` to omit them. Graph nodes can optionally be
    masked to land or marine locations
    before sample assignment. Both constructed and input graphs must have exactly
    one connected component after masking; otherwise a ValueError reports the
    component sizes before sample assignment. Optional support attenuation weights
    can also be precomputed from graph distance to occupied nodes; setting
    `support_decay_km=None` disables this behavior.
    """
    if not species_list:
        raise ValueError("species_list is empty")
    mesh_builder = str(mesh_builder).lower()
    if mesh_builder not in {"geodesic", "dggrid"}:
        raise ValueError("mesh_builder must be 'geodesic' or 'dggrid'")
    if mask_coastline not in {"terrestrial", "marine", None}:
        raise ValueError("mask_coastline must be either 'terrestrial' or 'marine'")
    if support_decay_km is not None and support_decay_km <= 0.0:
        raise ValueError("support_decay_km must be > 0 when provided.")
    if not (0.0 <= support_floor <= 1.0):
        raise ValueError("support_floor must lie in [0, 1].")

    if not mask_coastline == None:
        for sp in species_list:
            sample_is_land = classify_land_points(
                sp.sample_coords,
                coord_order=coord_order,
                coords_crs=coords_crs,
            )
            keep = sample_is_land if mask_coastline == "terrestrial" else ~sample_is_land
            num_bad = int(np.count_nonzero(~keep))
            if num_bad > 0:
                print(
                    f"Species '{sp.name}' has {num_bad} sample(s) outside the "
                    f"'{mask_coastline}' coastline mask. Check coords:\n"
                    f"  {sp.sample_coords[~keep]}"
                )

    graphs: List[SpeciesGraph] = []
    all_feats = []

    resolved_rasters = _resolved_raster_list(
        raster_paths,
        raster_root,
        raster_pattern,
        raster_recursive,
    )

    raster_stack: RasterStack | None = None
    if resolved_rasters is not None:
        raster_stack = RasterStack(
            resolved_rasters,
            coord_order=raster_coord_order,
            coords_crs=raster_coords_crs,
            fill_method=raster_fill_method,
        )

    try:
        if input_graph is not None:
            import networkx as nx
            from scipy.spatial import cKDTree

            gml = nx.read_gml(input_graph)
            nodes = list(gml.nodes())
            node_coords = []
            node_index = {}
            for idx, node in enumerate(nodes):
                data = gml.nodes[node]
                if "lat" in data and "lon" in data:
                    lat = float(data["lat"])
                    lon = float(data["lon"])
                elif "y" in data and "x" in data:
                    lat = float(data["y"])
                    lon = float(data["x"])
                elif "pos" in data:
                    try:
                        # Handle the gml format of the pedicularis example nx gml
                        lonlat = np.fromstring(data["pos"].strip('[]'), sep=' ')
                        lon = lonlat[0]
                        lat = lonlat[1]
                    except AttributeError:
                        # Handle FEEMS-style simulated graphs generated with the
                        # sim.py script in examples/Simulations.
                        lon = data["pos"][0]
                        lat = data["pos"][1]
                else:
                    raise ValueError("GML nodes must have (lat, lon) or (x, y) attributes.")
                node_coords.append([lat, lon])
                node_index[node] = idx

            node_coords = np.asarray(node_coords, dtype=np.float64)
            edge_index = []
            for u, v in gml.edges():
                edge_index.append((node_index[u], node_index[v]))
            edge_index = np.asarray(edge_index, dtype=np.int64)
            if mask_coastline != None:
                node_coords, edge_index = apply_coastline_mask(
                    node_coords,
                    edge_index,
                    mask_coastline=mask_coastline,
                    coord_order="latlon",
                    coords_crs="EPSG:4326",
                )

            _check_graph_connected(node_coords.shape[0], edge_index)

            if raster_stack is not None and mesh_env is not None:
                raise ValueError("Provide either raster inputs or mesh_env, not both.")

            if raster_stack is not None:
                node_env = _sample_node_env(raster_stack, node_coords, node_coords.shape[0])
            elif mesh_env is not None:
                if mesh_env.shape[0] != node_coords.shape[0]:
                    raise ValueError("mesh_env must have the same number of rows as graph nodes.")
                node_env = mesh_env
            else:
                node_env = np.zeros((node_coords.shape[0], 0), dtype=np.float64)

            shared_edge_features = edge_features(
                node_coords,
                node_env,
                edge_index,
                include_coord_midpoint=include_coord_midpoint,
            )
            edge_nbr_i, edge_nbr_j = build_edge_neighbor_pairs(edge_index, node_coords.shape[0])
            tree = cKDTree(node_coords)

            for sp in species_list:
                _, sample_sites = tree.query(sp.sample_coords, k=1)
                sample_sites = sample_sites.astype(np.int64)

                valid, compact_sites = np.unique(sample_sites, return_inverse=True)
                if valid.size < 2:
                    raise ValueError(f"Species '{sp.name}' has <2 occupied graph nodes.")

                site_genos, _ = aggregate_site_genotypes(
                    sp.genotypes,
                    compact_sites,
                    num_sites=valid.size,
                    allow_empty=False,
                )

                dist = pairwise_site_distance(site_genos)
                pair_i, pair_j = np.triu_indices(dist.shape[0], k=1)
                pair_dist = dist[pair_i, pair_j]
                pair_i = valid[pair_i]
                pair_j = valid[pair_j]
                edge_support_weight = None
                if support_decay_km is not None:
                    edge_support_weight = compute_edge_support_weight(
                        node_coords,
                        edge_index,
                        valid,
                        support_decay_km=support_decay_km,
                        support_floor=support_floor,
                    )

                graph = SpeciesGraph(
                    name=sp.name,
                    edge_index=edge_index,
                    edge_features=shared_edge_features.copy(),
                    node_coords=node_coords,
                    sample_coords=sp.sample_coords,
                    pair_i=pair_i,
                    pair_j=pair_j,
                    pair_dist=pair_dist,
                    num_nodes=node_coords.shape[0],
                    edge_nbr_i=edge_nbr_i,
                    edge_nbr_j=edge_nbr_j,
                    edge_support_weight=edge_support_weight,
                )
                graphs.append(graph)
                all_feats.append(shared_edge_features)

        else:
            from scipy.spatial import cKDTree

            if mesh_spacing_km is None and mesh_spacing_deg is None:
                mesh_spacing_km = choose_mesh_spacing_km(
                    species_list,
                    project_to=project_to or "EPSG:3857",
                    coord_order=coord_order,
                    coords_crs=coords_crs,
                )
                print(f"Mesh spacing (km) = {mesh_spacing_km}")

            if buffer_km is None:
                # Set buffer == mesh_spacing as a safe default
                buffer_km = mesh_spacing_km

            if mesh_builder == "geodesic":
                graph_fn = build_geodesic_mesh_graph
            else:
                graph_fn = build_dggrid_mesh_graph
            coords_list = [sp.sample_coords for sp in species_list]
            graph_kwargs = dict(
                coords_list=coords_list,
                spacing_km=mesh_spacing_km,
                spacing_deg=mesh_spacing_deg,
                grid_type=mesh_grid_type,
                project_to=project_to,
                coord_order=coord_order,
                coords_crs=coords_crs,
                buffer_km=buffer_km,
                bbox=bbox,
                bbox_file=bbox_file,
            )
            mesh_coords, edge_index = graph_fn(**graph_kwargs)
            if mask_coastline != None:
                mesh_coords, edge_index = apply_coastline_mask(
                    mesh_coords,
                    edge_index,
                    mask_coastline=mask_coastline,
                    coord_order="latlon",
                    coords_crs="EPSG:4326",
                )

            _check_graph_connected(mesh_coords.shape[0], edge_index)

            if raster_stack is not None and mesh_env is not None:
                raise ValueError("Provide either raster inputs or mesh_env, not both.")

            if raster_stack is not None:
                node_env = _sample_node_env(raster_stack, mesh_coords, mesh_coords.shape[0])
            elif mesh_env is not None:
                if mesh_env.shape[0] != mesh_coords.shape[0]:
                    raise ValueError("mesh_env must have the same number of rows as mesh_coords.")
                node_env = mesh_env
            else:
                node_env = np.zeros((mesh_coords.shape[0], 0), dtype=np.float64)

            shared_edge_features = edge_features(
                mesh_coords,
                node_env,
                edge_index,
                include_coord_midpoint=include_coord_midpoint,
            )
            edge_nbr_i, edge_nbr_j = build_edge_neighbor_pairs(edge_index, mesh_coords.shape[0])
            tree = cKDTree(mesh_coords)

            for sp in species_list:
                _, sample_sites = tree.query(sp.sample_coords, k=1)
                sample_sites = sample_sites.astype(np.int64)

                valid, compact_sites = np.unique(sample_sites, return_inverse=True)
                if valid.size < 2:
                    raise ValueError(f"Species '{sp.name}' has <2 occupied mesh nodes.")

                site_genos, _ = aggregate_site_genotypes(
                    sp.genotypes,
                    compact_sites,
                    num_sites=valid.size,
                    allow_empty=False,
                )

                dist = pairwise_site_distance(site_genos)
                pair_i, pair_j = np.triu_indices(dist.shape[0], k=1)
                pair_dist = dist[pair_i, pair_j]
                pair_i = valid[pair_i]
                pair_j = valid[pair_j]
                edge_support_weight = None
                if support_decay_km is not None:
                    edge_support_weight = compute_edge_support_weight(
                        mesh_coords,
                        edge_index,
                        valid,
                        support_decay_km=support_decay_km,
                        support_floor=support_floor,
                    )

                graph = SpeciesGraph(
                    name=sp.name,
                    edge_index=edge_index,
                    edge_features=shared_edge_features.copy(),
                    node_coords=mesh_coords,
                    sample_coords=sp.sample_coords,
                    pair_i=pair_i,
                    pair_j=pair_j,
                    pair_dist=pair_dist,
                    num_nodes=mesh_coords.shape[0],
                    edge_nbr_i=edge_nbr_i,
                    edge_nbr_j=edge_nbr_j,
                    edge_support_weight=edge_support_weight,
                )
                graphs.append(graph)
                all_feats.append(shared_edge_features)

    finally:
        if raster_stack is not None:
            raster_stack.close()

    stats = None
    if standardize and all_feats:
        all_feats = np.vstack(all_feats)
        _, mean, std = standardize_features(all_feats)
        for g in graphs:
            g.edge_features = (g.edge_features - mean) / std
        stats = {"mean": mean, "std": std}

    return graphs, stats


def prepare_pairs(distance_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a full symmetric distance matrix into unique upper-triangle pairs.

    Parameters
    ----------
    distance_matrix : np.ndarray
        `N x N` pairwise distance matrix.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Pair row indices, pair column indices, and pair distances.
    """
    pair_i, pair_j = np.triu_indices(distance_matrix.shape[0], k=1)
    pair_dist = distance_matrix[pair_i, pair_j]
    return pair_i, pair_j, pair_dist


def split_pairs(
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    pair_dist: np.ndarray,
    num_nodes: int,
    val_fraction: float = 0.2,
    strategy: str = "site",
    seed: int | None = None,
    min_val_pairs: int = 10,
    species_name: str | None = None,
    _fallback_species: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split pairwise targets into train and validation subsets.

    Parameters
    ----------
    pair_i : np.ndarray
        Row node indices for pair targets.
    pair_j : np.ndarray
        Column node indices for pair targets.
    pair_dist : np.ndarray
        Target distances for each `(pair_i, pair_j)` entry.
    num_nodes : int
        Total graph node count, retained for API compatibility. Site selection
        uses only occupied node IDs appearing in the pair arrays.
    val_fraction : float, optional
        Fraction of occupied sites (site holdout) or pairs (pair holdout)
        assigned to validation.
    strategy : str, optional
        `"site"` for site holdout, `"pair"` for random pair holdout.
    seed : int | None, optional
        Random seed for split reproducibility. If `None`, a random seed is
        chosen automatically.
    min_val_pairs : int, optional
        Minimum pairs required in each split before accepting site-based holdout.
    species_name : str | None, optional
        Species label included in a warning if site holdout falls back to pairs.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        Train `pair_i`, train `pair_j`, train distances, validation `pair_i`,
        validation `pair_j`, validation distances.
    """
    if val_fraction <= 0.0 or val_fraction >= 1.0:
        raise ValueError("val_fraction must be in (0, 1)")

    rng = np.random.default_rng(seed)

    if strategy == "site":
        occupied = np.unique(np.concatenate([pair_i, pair_j]))

    if strategy == "site" and occupied.size >= 4:
        n_val = max(1, int(round(val_fraction * occupied.size)))
        val_sites = rng.choice(occupied, size=n_val, replace=False)
        in_val_i = np.isin(pair_i, val_sites)
        in_val_j = np.isin(pair_j, val_sites)
        val_mask = in_val_i & in_val_j
        train_mask = (~in_val_i) & (~in_val_j)

        if val_mask.sum() >= min_val_pairs and train_mask.sum() >= min_val_pairs:
            return (
                pair_i[train_mask],
                pair_j[train_mask],
                pair_dist[train_mask],
                pair_i[val_mask],
                pair_j[val_mask],
                pair_dist[val_mask],
            )

    if strategy == "site":
        label = f"Species '{species_name}': " if species_name is not None else ""
        reason = (
            f"site holdout produced {int(train_mask.sum())} training pairs and "
            f"{int(val_mask.sum())} validation pairs; at least min_val_pairs={min_val_pairs} "
            "are required in each split. "
            if occupied.size >= 4 else "site holdout requires at least 4 occupied sites. "
        )
        if _fallback_species is not None:
            _fallback_species.add(species_name or "unnamed species")
        else:
            warnings.warn(
                label + reason + "Using pair holdout instead, which can share sites between "
                "training and validation. Lower min_val_pairs or adjust val_fraction to "
                "obtain a usable site split, or explicitly set val_strategy='pair' in train_model.",
                UserWarning,
                stacklevel=2,
            )

    # fallback to random pair holdout
    num_pairs = pair_i.shape[0]
    n_val = max(1, int(round(val_fraction * num_pairs)))
    perm = rng.permutation(num_pairs)
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    return (
        pair_i[train_idx],
        pair_j[train_idx],
        pair_dist[train_idx],
        pair_i[val_idx],
        pair_j[val_idx],
        pair_dist[val_idx],
    )


def _warn_pair_fallbacks(species_names: set[str], min_val_pairs: int) -> None:
    """Report all automatic split fallbacks together, once per caller."""
    if species_names:
        warnings.warn(
            f"Site holdout fell back to pair holdout for {len(species_names)} species: "
            f"{', '.join(sorted(species_names))}. Site holdout requires at least "
            f"min_val_pairs={min_val_pairs} pairs in both splits and at least 4 occupied sites. "
            "Lower min_val_pairs or adjust val_fraction, or explicitly set val_strategy='pair'. "
            "Pair holdout can share sites between training and validation.",
            UserWarning,
            stacklevel=3,
        )


def _initialize_calibration(
    model: MultiSpeciesResistanceModel,
    species_graphs: List[SpeciesGraph],
) -> None:
    """Fit the initial intercept and nonnegative slope using training pairs only."""
    with torch.no_grad():
        for s, g in enumerate(species_graphs):
            features = torch.from_numpy(g.edge_features)
            edges = torch.from_numpy(g.edge_index)
            support = (
                None if g.edge_support_weight is None
                else torch.from_numpy(g.edge_support_weight)
            )
            R, _, _ = model.resistance_matrix(
                s, edges, features, g.num_nodes, edge_support_weight=support
            )
            x = R[g.pair_i, g.pair_j]
            y = torch.from_numpy(g.pair_dist)
            centered_x = x - x.mean()
            denominator = torch.sum(centered_x ** 2)
            tolerance = torch.finfo(x.dtype).eps * torch.sum(x ** 2).clamp_min(1.0)
            slope = x.new_zeros(())
            if denominator > tolerance:
                slope = (torch.sum(centered_x * (y - y.mean())) / denominator).clamp_min(0.0)
            model.beta[s].copy_(slope)
            model.alpha[s].copy_(y.mean() - slope * x.mean())


def _edge_smoothing_penalty(
    combined_logits: torch.Tensor,
    edge_nbr_i: torch.Tensor,
    edge_nbr_j: torch.Tensor,
    *,
    second_order_smoothing: bool = False,
) -> torch.Tensor:
    """Compute first-order or second-order/first-order edge smoothing penalty."""
    first_order = torch.mean((combined_logits[edge_nbr_i] - combined_logits[edge_nbr_j]) ** 2)
    if not second_order_smoothing:
        return first_order

    num_edges = combined_logits.shape[0]
    nbr_sum = torch.zeros(num_edges, dtype=combined_logits.dtype, device=combined_logits.device)
    nbr_deg = torch.zeros(num_edges, dtype=combined_logits.dtype, device=combined_logits.device)
    ones = torch.ones(edge_nbr_i.shape[0], dtype=combined_logits.dtype, device=combined_logits.device)

    nbr_sum = nbr_sum.index_add(0, edge_nbr_i, combined_logits[edge_nbr_j])
    nbr_sum = nbr_sum.index_add(0, edge_nbr_j, combined_logits[edge_nbr_i])
    nbr_deg = nbr_deg.index_add(0, edge_nbr_i, ones)
    nbr_deg = nbr_deg.index_add(0, edge_nbr_j, ones)

    has_nbr = nbr_deg > 0
    nbr_mean = nbr_sum[has_nbr] / nbr_deg[has_nbr]
    second_order = torch.mean((combined_logits[has_nbr] - nbr_mean) ** 2)
    return 0.5 * first_order + 0.5 * second_order


def train_model(
    species_graphs: List[SpeciesGraph],
    hidden_dim: int = 16,
    lr: float = 1e-2,
    epochs: int = 500,
    l2_shared: float = 1e-3,
    l2_species: float = 5e-3,
    edge_smoothing: float = 0.0,
    second_order_smoothing: bool = False,
    log_every: int = 25,
    val_fraction: float = 0.2,
    val_strategy: str = "site",
    min_val_pairs: int = 10,
    patience: int = 30,
    min_delta: float = 1e-3,
    restore_best: bool = True,
    seed: int | None = None,
    report_validation: bool = True,
    model: MultiSpeciesResistanceModel | None = None,
    support_mode: str = "neutral",
    resplit: bool = False,
) -> MultiSpeciesResistanceModel:
    """Train the multi-species resistance model on graph pair-distance targets.

    New models start with uniform edge resistances and fit each species' initial
    intercept and nonnegative multiplier to training pairs after the validation
    split. Supplied models retain their weights and calibration. Calibration
    parameters remain trainable by Adam as usual. Per-species training and
    early-stopping validation MSEs are normalized by each species' training
    `pair_dist` variance (falling back to 1.0 when constant) so all species
    contribute equally regardless of genetic distance scale.

    Parameters
    ----------
    species_graphs : List[SpeciesGraph]
        Per-species graph features and pairwise targets.
    hidden_dim : int, optional
        Hidden width for model edge networks.
    lr : float, optional
        Adam learning rate.
    epochs : int, optional
        Maximum number of additional optimization epochs for this call.
    l2_shared : float, optional
        L2 penalty weight for shared logits.
    l2_species : float, optional
        L2 penalty weight for species logits.
    edge_smoothing : float, optional
        Edge-neighbor smoothing control in `[0, 1]`. Larger values more strongly
        penalize differences between logits on edges that share a node.
    second_order_smoothing : bool, optional
        If `True`, replace pure first-order edge smoothing with an 80/20 blend
        of second-order curvature smoothing (`mean((z_e - mean(z_nbrs)) ** 2)`)
        and first-order smoothing (`mean((z_i - z_j) ** 2)`) under `edge_smoothing`.
    log_every : int, optional
        Epoch interval for console logging.
    val_fraction : float, optional
        Validation fraction for automatic split when validation pairs are absent.
    val_strategy : str, optional
        Validation split strategy (`"site"` or `"pair"`).
    min_val_pairs : int, optional
        Minimum validation pair count for site-based splitting.
    patience : int, optional
        Early-stopping patience in epochs.
    min_delta : float, optional
        Minimum relative validation improvement to reset patience (e.g.,
        `1e-3` requires at least a 0.1% drop below the best validation loss).
    restore_best : bool, optional
        Whether to restore the best evaluated validation parameters when
        training finishes, including when the epoch limit is reached.
    seed : int | None, optional
        Base random seed used during split creation. If `None`, a random seed
        is chosen automatically.
    report_validation : bool, optional
        Print final per-species validation MSE, the MSE of predicting the
        training-pair mean, and percentage improvement over that baseline.
        This summary is independent of `log_every`.
    model : MultiSpeciesResistanceModel | None, optional
        Continue training this model in place, retaining its weights and
        calibration. Reuse the same graphs, species order, and feature definitions.
        Graph pairs are used as supplied without creating a new validation split;
        `hidden_dim` and split settings are ignored. Each call starts a fresh Adam
        optimizer and early-stopping counter. With validation and `restore_best=True`,
        the incoming weights are eligible as the best checkpoint.
    support_mode : {"neutral", "zero"}, optional
        How `edge_support_weight` is applied on newly created models:
        `"neutral"` (default) shrinks unsupported edge logits toward the
        supported baseline; `"zero"` attenuates conductance toward zero.
    resplit : bool, optional
        If `True`, recombine any existing validation pairs (`val_pair_*`) back
        into `pair_*` before applying `val_fraction` (so a fresh split is drawn,
        or all pairs are used when `val_fraction=0`). Cannot be combined with
        `model` (resumed training).

    Returns
    -------
    MultiSpeciesResistanceModel
        Trained model instance. `validation_metrics` contains per-species
        `model_mse`, `constant_mse`, and `improvement_percent` for the returned
        weights. Improvement is `None` when the constant MSE is zero. Species
        without validation pairs are omitted.
    """
    if not (0.0 <= edge_smoothing <= 1.0):
        raise ValueError("edge_smoothing must be in [0, 1].")

    num_species = len(species_graphs)
    edge_feat_dim = species_graphs[0].edge_features.shape[1]
    smooth_weight = (edge_smoothing / max(1e-6, 1.0 - edge_smoothing)) ** 2

    continuing = model is not None
    if resplit and continuing:
        raise ValueError(
            "resplit=True cannot be used when continuing training with an existing model."
        )
    if resplit:
        for g in species_graphs:
            if (
                g.val_pair_i is not None
                and g.val_pair_j is not None
                and g.val_pair_dist is not None
            ):
                g.pair_i = np.concatenate([g.pair_i, g.val_pair_i])
                g.pair_j = np.concatenate([g.pair_j, g.val_pair_j])
                g.pair_dist = np.concatenate([g.pair_dist, g.val_pair_dist])
                g.val_pair_i = None
                g.val_pair_j = None
                g.val_pair_dist = None
    if model is None:
        model = MultiSpeciesResistanceModel(
            num_species,
            edge_feat_dim,
            hidden_dim=hidden_dim,
            support_mode=support_mode,
        )
    else:
        if len(model.species) != num_species:
            raise ValueError("Supplied model must have the same number of species as the graphs.")
        if any(g.edge_features.shape[1] != model.shared.net[0].in_features
               for g in species_graphs):
            raise ValueError("Supplied model and graphs must have the same edge feature width.")

    if not continuing and val_fraction and val_fraction > 0:
        if seed is None:
            seed = int(np.random.default_rng().integers(0, 2**31))
        fallback_species = set()
        for s, g in enumerate(species_graphs):
            if g.val_pair_i is None:
                (
                    g.pair_i,
                    g.pair_j,
                    g.pair_dist,
                    g.val_pair_i,
                    g.val_pair_j,
                    g.val_pair_dist,
                ) = split_pairs(
                    g.pair_i,
                    g.pair_j,
                    g.pair_dist,
                    g.num_nodes,
                    val_fraction=val_fraction,
                    strategy=val_strategy,
                    seed=seed + s,
                    min_val_pairs=min_val_pairs,
                    species_name=g.name,
                    _fallback_species=fallback_species,
                )
        _warn_pair_fallbacks(fallback_species, min_val_pairs)

    if not continuing:
        _initialize_calibration(model, species_graphs)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Normalize each species' training and early-stopping validation MSE by its
    # training target variance so species with different distance scales
    # contribute equally to gradients, regularization balance, and early stopping.
    target_scales = []
    for g in species_graphs:
        if g.pair_dist.size > 0:
            var = float(np.var(g.pair_dist))
            tol = float(np.finfo(np.float64).eps) * max(1.0, float(np.mean(g.pair_dist ** 2)))
            target_scales.append(var if var > tol else 1.0)
        else:
            target_scales.append(1.0)

    best_val = float("inf")
    best_state = None
    epochs_since_improve = 0

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        total_loss = 0.0
        total_val = 0.0
        has_val = False
        val_count = 0

        for s, g in enumerate(species_graphs):
            edge_feat = torch.from_numpy(g.edge_features)
            edge_index = torch.from_numpy(g.edge_index)
            edge_support_weight = (
                None
                if g.edge_support_weight is None
                else torch.from_numpy(g.edge_support_weight)
            )

            R, shared_logits, species_logits = model.resistance_matrix(
                s, edge_index, edge_feat, g.num_nodes, edge_support_weight=edge_support_weight
            )
            pred = model.alpha[s] + model.beta[s] * R[g.pair_i, g.pair_j]

            dist = torch.from_numpy(g.pair_dist)
            mse = torch.mean((pred - dist) ** 2) / target_scales[s]

            reg = l2_shared * torch.mean(shared_logits ** 2) + l2_species * torch.mean(
                species_logits ** 2
            )
            smooth_penalty = shared_logits.new_tensor(0.0)
            if (
                smooth_weight > 0.0
                and g.edge_nbr_i is not None
                and g.edge_nbr_j is not None
                and g.edge_nbr_i.size > 0
            ):
                edge_nbr_i = torch.from_numpy(g.edge_nbr_i)
                edge_nbr_j = torch.from_numpy(g.edge_nbr_j)
                combined_logits = shared_logits + species_logits
                smooth_penalty = _edge_smoothing_penalty(
                    combined_logits,
                    edge_nbr_i,
                    edge_nbr_j,
                    second_order_smoothing=second_order_smoothing,
                )

            loss = mse + reg + smooth_weight * smooth_penalty
            total_loss = total_loss + loss

            if g.val_pair_i is not None and g.val_pair_dist is not None:
                has_val = True
                val_count += 1
                val_pred = model.alpha[s] + model.beta[s] * R[g.val_pair_i, g.val_pair_j]
                val_dist = torch.from_numpy(g.val_pair_dist)
                val_mse = torch.mean((val_pred - val_dist) ** 2) / target_scales[s]
                total_val = total_val + val_mse

        if has_val:
            val_loss = (total_val / max(1, val_count)).item()
            if best_state is None or val_loss < best_val * (1.0 - min_delta):
                best_val = val_loss
                # Validation used the current forward pass, so checkpoint
                # these weights before the optimizer changes them.
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                epochs_since_improve = 0
            else:
                epochs_since_improve += 1

            if patience and epochs_since_improve >= patience:
                if log_every:
                    print(
                        f"early stop at epoch {epoch};  hold-out error {val_loss:.6f};  best model error {best_val:.6f}"
                    )
                break

        total_loss.backward()
        optimizer.step()

        if log_every and epoch % log_every == 0:
            if has_val:
                print(
                    f"epoch {epoch:4d};  training error {total_loss.item():.6f};  hold-out error {val_loss:.6f}"
                )
            else:
                print(f"epoch {epoch:4d};  training error {total_loss.item():.6f}")

    if restore_best and best_state is not None:
        model.load_state_dict(best_state)

    # Score the returned weights, not the last epoch or a stale forward pass.
    model.validation_metrics = {}
    with torch.no_grad():
        for s, g in enumerate(species_graphs):
            if (
                g.val_pair_i is None
                or g.val_pair_j is None
                or g.val_pair_dist is None
                or g.val_pair_dist.size == 0
                or g.pair_dist.size == 0
            ):
                continue
            edge_feat = torch.from_numpy(g.edge_features)
            edge_index = torch.from_numpy(g.edge_index)
            support = (
                None if g.edge_support_weight is None
                else torch.from_numpy(g.edge_support_weight)
            )
            R, _, _ = model.resistance_matrix(
                s, edge_index, edge_feat, g.num_nodes, edge_support_weight=support
            )
            pred = model.alpha[s] + model.beta[s] * R[g.val_pair_i, g.val_pair_j]
            target = torch.from_numpy(g.val_pair_dist)
            model_mse = float(torch.mean((pred - target) ** 2))
            training_mean = float(np.mean(g.pair_dist))
            constant_mse = float(torch.mean((training_mean - target) ** 2))
            improvement = (
                100.0 * (1.0 - model_mse / constant_mse)
                if constant_mse > 0.0 else None
            )
            model.validation_metrics[g.name] = {
                "model_mse": model_mse,
                "constant_mse": constant_mse,
                "improvement_percent": improvement,
            }
            if report_validation:
                improvement_text = (
                    f"{improvement:+.1f}%" if improvement is not None
                    else "n/a (constant MSE is zero)"
                )
                print(
                    f"Validation [{g.name}]: model MSE={model_mse:.6g}, "
                    f"constant MSE={constant_mse:.6g}, "
                    f"improvement={improvement_text}"
                )

    return model
