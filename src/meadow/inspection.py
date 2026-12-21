from __future__ import annotations

from typing import Literal, Sequence

import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from meadow.graph import SpeciesGraph
from meadow.model import MultiSpeciesResistanceModel


CollinearityMethod = Literal["group", "conditional", "none"]


def _species_target_scale(pair_dist: np.ndarray) -> float:
    """Compute variance scale matching `train_model` target normalization."""
    if pair_dist.size == 0:
        return 1.0
    var = float(np.var(pair_dist))
    tol = float(np.finfo(np.float64).eps) * max(1.0, float(np.mean(pair_dist ** 2)))
    return var if var > tol else 1.0


def _select_eval_pairs(
    graph: SpeciesGraph,
    use_val: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(pair_i, pair_j, pair_dist)` for evaluation."""
    if use_val:
        if (
            graph.val_pair_i is None
            or graph.val_pair_j is None
            or graph.val_pair_dist is None
        ):
            raise ValueError(
                f"use_val=True requested, but species {graph.name!r} has no validation pairs."
            )
        return graph.val_pair_i, graph.val_pair_j, graph.val_pair_dist
    return graph.pair_i, graph.pair_j, graph.pair_dist


def _evaluate_loss(
    model: MultiSpeciesResistanceModel,
    species_graphs: Sequence[SpeciesGraph],
    edge_features_list: Sequence[np.ndarray],
    target_scales: Sequence[float],
    use_val: bool = False,
) -> tuple[float, list[float]]:
    """Compute mean and per-species normalized MSE without gradients."""
    per_species: list[float] = []
    with torch.no_grad():
        for s, (g, feat_np) in enumerate(zip(species_graphs, edge_features_list)):
            pair_i, pair_j, pair_dist = _select_eval_pairs(g, use_val=use_val)
            if pair_dist.size == 0:
                per_species.append(0.0)
                continue

            edge_feat = torch.as_tensor(feat_np, dtype=model.alpha.dtype, device=model.alpha.device)
            edge_index = torch.as_tensor(g.edge_index, dtype=torch.long, device=model.alpha.device)
            edge_support_weight = (
                None
                if g.edge_support_weight is None
                else torch.as_tensor(
                    g.edge_support_weight,
                    dtype=model.alpha.dtype,
                    device=model.alpha.device,
                )
            )
            R, _, _ = model.resistance_matrix(
                s,
                edge_index,
                edge_feat,
                g.num_nodes,
                edge_support_weight=edge_support_weight,
            )
            pred = model.alpha[s] + model.beta[s] * R[pair_i, pair_j]
            dist = torch.as_tensor(pair_dist, dtype=model.alpha.dtype, device=model.alpha.device)
            mse = torch.mean((pred - dist) ** 2) / target_scales[s]
            per_species.append(float(mse.item()))

    mean_loss = float(np.mean(per_species)) if per_species else 0.0
    return mean_loss, per_species


def _cluster_correlated_features(
    edge_features: np.ndarray,
    corr_threshold: float,
) -> list[tuple[int, ...]]:
    """Group edge features whose absolute Pearson correlation meets `corr_threshold`."""
    n_features = edge_features.shape[1]
    if n_features <= 1:
        return [tuple(range(n_features))]

    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.corrcoef(edge_features, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    abs_corr = np.clip(np.abs(corr), 0.0, 1.0)
    np.fill_diagonal(abs_corr, 1.0)

    dist_matrix = np.clip(1.0 - abs_corr, 0.0, 1.0)
    condensed = squareform(dist_matrix, checks=False)
    linkage_mat = linkage(condensed, method="average")
    labels = fcluster(linkage_mat, t=1.0 - corr_threshold, criterion="distance")

    groups_by_label: dict[int, list[int]] = {}
    for idx, label in enumerate(labels):
        groups_by_label.setdefault(int(label), []).append(idx)

    return [tuple(indices) for indices in groups_by_label.values()]


def _fit_conditional_decomposition(
    edge_features: np.ndarray,
    feature_idx: int,
    ridge_alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Decompose `x[:, feature_idx]` into ridge prediction from other features and residual."""
    n_edges, n_features = edge_features.shape
    y = edge_features[:, feature_idx]
    if n_features <= 1:
        mean_y = np.full(n_edges, float(np.mean(y)), dtype=np.float64)
        return mean_y, y - mean_y

    other_cols = [j for j in range(n_features) if j != feature_idx]
    X = edge_features[:, other_cols]
    X_mean = X.mean(axis=0, keepdims=True)
    y_mean = float(y.mean())
    Xc = X - X_mean
    yc = y - y_mean

    # Solve (Xc^T Xc + alpha * I) w = Xc^T yc
    gram = Xc.T @ Xc
    gram[np.diag_indices_from(gram)] += float(ridge_alpha)
    rhs = Xc.T @ yc
    coef = np.linalg.solve(gram, rhs)

    y_hat = y_mean + Xc @ coef
    residual = y - y_hat
    return y_hat, residual


def permutation_importance(
    model: MultiSpeciesResistanceModel,
    species_graphs: Sequence[SpeciesGraph],
    n_repeats: int = 10,
    *,
    collinearity: CollinearityMethod = "group",
    corr_threshold: float = 0.7,
    feature_groups: Sequence[Sequence[int]] | dict[str, Sequence[int]] | None = None,
    feature_names: Sequence[str] | None = None,
    ridge_alpha: float = 1e-3,
    use_val: bool = False,
    seed: int | None = None,
) -> pd.DataFrame:
    """Compute permutation feature importance for a fitted Meadow resistance model.

    Measures the increase in normalized effective-resistance MSE when edge
    features are permuted, with two built-in strategies for handling collinear
    predictors (plus standard marginal permutation):

    - ``collinearity="group"``: Clusters correlated features (via hierarchical
      clustering on ``1 - |r|`` at ``corr_threshold``, or using explicit
      ``feature_groups``) and permutes all features in a cluster together. This
      prevents correlated twins from masking each other's importance.
    - ``collinearity="conditional"``: Regresses each feature on all other
      features with ridge regression, permutes only the residual, and adds it
      back to the conditional prediction. This preserves realistic joint
      combinations and isolates each feature's unique conditional contribution.
    - ``collinearity="none"``: Standard marginal permutation of each feature
      independently.

    Parameters
    ----------
    model : MultiSpeciesResistanceModel
        Fitted Meadow resistance model.
    species_graphs : Sequence[SpeciesGraph]
        Species graphs used to evaluate the model.
    n_repeats : int, optional
        Number of random permutation repeats per feature or group (default 10).
    collinearity : {"group", "conditional", "none"}, optional
        Strategy for handling collinear edge features (default ``"group"``).
    corr_threshold : float, optional
        Absolute Pearson correlation threshold in ``(0, 1]`` used to form
        feature clusters when ``collinearity="group"`` and ``feature_groups``
        is not supplied (default 0.7).
    feature_groups : Sequence[Sequence[int]] | dict[str, Sequence[int]] | None, optional
        Optional explicit feature groups (only used when ``collinearity="group"``).
    feature_names : Sequence[str] | None, optional
        Optional names for each edge feature column. Defaults to ``f0, f1, ...``.
    ridge_alpha : float, optional
        Ridge regularization strength used when ``collinearity="conditional"``
        (default ``1e-3``).
    use_val : bool, optional
        If ``True``, evaluate loss on validation pairs instead of training pairs.
    seed : int | None, optional
        Random seed for reproducible permutations.

    Returns
    -------
    pd.DataFrame
        Table sorted by ``importance_mean`` descending, containing:
        ``feature``, ``feature_indices``, ``importance_mean``, ``importance_std``,
        ``baseline_loss``, ``collinearity``, and per-species importance columns
        ``species_<name>``.
    """
    if not species_graphs:
        raise ValueError("species_graphs must not be empty.")
    if n_repeats < 1:
        raise ValueError(f"n_repeats must be >= 1, got {n_repeats}.")
    if collinearity not in ("group", "conditional", "none"):
        raise ValueError(
            f"collinearity must be 'group', 'conditional', or 'none', got {collinearity!r}."
        )
    if not (0.0 < corr_threshold <= 1.0):
        raise ValueError(f"corr_threshold must be in (0, 1], got {corr_threshold}.")
    if ridge_alpha < 0.0:
        raise ValueError(f"ridge_alpha must be >= 0, got {ridge_alpha}.")

    n_features = species_graphs[0].edge_features.shape[1]
    if len(model.species) != len(species_graphs):
        raise ValueError(
            "model and species_graphs must have the same number of species."
        )
    for g in species_graphs:
        if g.edge_features.shape[1] != n_features:
            raise ValueError("All species graphs must have the same number of edge features.")
    if n_features != model.shared.net[0].in_features:
        raise ValueError("model and species_graphs must have the same edge feature width.")

    if feature_names is None:
        names = [f"f{i}" for i in range(n_features)]
    else:
        names = list(feature_names)
        if len(names) != n_features:
            raise ValueError(
                f"feature_names length ({len(names)}) must match edge_features width ({n_features})."
            )

    base_features = [np.asarray(g.edge_features, dtype=np.float64) for g in species_graphs]
    target_scales = [
        _species_target_scale(_select_eval_pairs(g, use_val=use_val)[2])
        for g in species_graphs
    ]

    was_training = model.training
    model.eval()
    try:
        baseline_loss, baseline_per_species = _evaluate_loss(
            model, species_graphs, base_features, target_scales, use_val=use_val
        )

        # Build evaluation units: list of (label, tuple_of_indices)
        units: list[tuple[str, tuple[int, ...]]] = []
        if collinearity == "group":
            if feature_groups is not None:
                if isinstance(feature_groups, dict):
                    for label, idxs in feature_groups.items():
                        idx_tuple = tuple(int(i) for i in idxs)
                        if not idx_tuple:
                            raise ValueError(f"Feature group {label!r} is empty.")
                        units.append((str(label), idx_tuple))
                else:
                    for idxs in feature_groups:
                        idx_tuple = tuple(int(i) for i in idxs)
                        if not idx_tuple:
                            raise ValueError("Feature groups must not contain empty groups.")
                        label = "+".join(names[i] for i in idx_tuple)
                        units.append((label, idx_tuple))
            else:
                stacked = np.vstack(base_features)
                clusters = _cluster_correlated_features(stacked, corr_threshold=corr_threshold)
                for idx_tuple in clusters:
                    label = "+".join(names[i] for i in idx_tuple)
                    units.append((label, idx_tuple))
        else:
            for i in range(n_features):
                units.append((names[i], (i,)))

        # Precompute conditional decompositions when collinearity="conditional"
        conditional_cache: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        if collinearity == "conditional":
            for i in range(n_features):
                conditional_cache[i] = [
                    _fit_conditional_decomposition(feat, i, ridge_alpha=ridge_alpha)
                    for feat in base_features
                ]

        rng = np.random.default_rng(seed)
        rows: list[dict[str, object]] = []

        for label, idx_tuple in units:
            deltas = np.empty(n_repeats, dtype=np.float64)
            species_deltas = np.empty((n_repeats, len(species_graphs)), dtype=np.float64)

            for r in range(n_repeats):
                # Generate one shared permutation per unique edge count so species on
                # the same shared graph receive consistent edge permutations.
                perm_by_n_edges: dict[int, np.ndarray] = {}
                perturbed_list: list[np.ndarray] = []

                for s, feat in enumerate(base_features):
                    n_edges = feat.shape[0]
                    if n_edges not in perm_by_n_edges:
                        perm_by_n_edges[n_edges] = rng.permutation(n_edges)
                    perm = perm_by_n_edges[n_edges]

                    perturbed = feat.copy()
                    if collinearity == "conditional":
                        f_idx = idx_tuple[0]
                        y_hat, residual = conditional_cache[f_idx][s]
                        perturbed[:, f_idx] = y_hat + residual[perm]
                    else:
                        # Works for both "group" (all cols in group share `perm`) and "none"
                        for f_idx in idx_tuple:
                            perturbed[:, f_idx] = feat[perm, f_idx]
                    perturbed_list.append(perturbed)

                perm_loss, perm_per_species = _evaluate_loss(
                    model, species_graphs, perturbed_list, target_scales, use_val=use_val
                )
                deltas[r] = perm_loss - baseline_loss
                for s in range(len(species_graphs)):
                    species_deltas[r, s] = perm_per_species[s] - baseline_per_species[s]

            row: dict[str, object] = {
                "feature": label,
                "feature_indices": idx_tuple,
                "importance_mean": float(np.mean(deltas)),
                "importance_std": float(np.std(deltas)),
                "baseline_loss": baseline_loss,
                "collinearity": collinearity,
            }
            for s, g in enumerate(species_graphs):
                row[f"species_{g.name}"] = float(np.mean(species_deltas[:, s]))
            rows.append(row)
    finally:
        if was_training:
            model.train()

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("importance_mean", ascending=False).reset_index(drop=True)
    return df


def _truncate_label(label: str, max_len: int | None) -> str:
    if max_len is None or len(label) <= max_len:
        return label
    return label[: max(1, max_len - 1)] + "…"


def plot_permutation_importance(
    importance_df: pd.DataFrame,
    *,
    top_n: int | None = 15,
    show_std: bool = True,
    max_label_len: int | None = 45,
    ax=None,
    figsize: tuple[float, float] | None = None,
    color: str = "#2b6cb0",
    title: str | None = None,
    xlabel: str = "Permutation Importance (Δ normalized MSE)",
):
    """Plot a horizontal bar chart of overall permutation feature importances.

    Parameters
    ----------
    importance_df : pd.DataFrame
        DataFrame returned by :func:`permutation_importance`.
    top_n : int | None, optional
        Number of top features/groups to display (default 15; ``None`` shows all).
    show_std : bool, optional
        If ``True``, draw horizontal error bars for ``importance_std``.
    max_label_len : int | None, optional
        Maximum character length for feature labels on the y-axis (default 45).
    ax : matplotlib.axes.Axes | None, optional
        Existing axes to draw on. If ``None``, a new figure and axes are created.
    figsize : tuple[float, float] | None, optional
        Figure size ``(width, height)`` in inches when creating a new figure.
    color : str, optional
        Bar fill color.
    title : str | None, optional
        Plot title. Defaults to a title including the collinearity method if present.
    xlabel : str, optional
        X-axis label.

    Returns
    -------
    matplotlib.axes.Axes
        The axes containing the bar plot.
    """
    import matplotlib.pyplot as plt

    required = {"feature", "importance_mean"}
    missing = required - set(importance_df.columns)
    if missing:
        raise ValueError(f"importance_df is missing required columns: {sorted(missing)}")
    if importance_df.empty:
        raise ValueError("importance_df is empty.")

    df = importance_df.sort_values("importance_mean", ascending=False)
    if top_n is not None:
        if top_n < 1:
            raise ValueError(f"top_n must be >= 1, got {top_n}.")
        df = df.head(int(top_n))

    # Reverse so the most important feature appears at the top of the bar chart
    df = df.iloc[::-1].reset_index(drop=True)
    labels = [_truncate_label(str(lbl), max_label_len) for lbl in df["feature"]]
    means = df["importance_mean"].to_numpy(dtype=np.float64)
    stds = (
        df["importance_std"].to_numpy(dtype=np.float64)
        if show_std and "importance_std" in df.columns
        else None
    )

    if ax is None:
        if figsize is None:
            figsize = (8.0, max(3.0, 0.42 * len(df) + 1.2))
        _, ax = plt.subplots(figsize=figsize)

    y_pos = np.arange(len(df))
    ax.barh(
        y_pos,
        means,
        xerr=stds,
        color=color,
        alpha=0.88,
        edgecolor="none",
        error_kw={"ecolor": "#2d3748", "elinewidth": 1.0, "capsize": 3},
    )
    ax.axvline(0.0, color="#4a5568", linestyle="--", linewidth=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel(xlabel)

    if title is None:
        if "collinearity" in df.columns and df["collinearity"].nunique() == 1:
            method = df["collinearity"].iloc[0]
            title = f"Permutation Feature Importance (collinearity={method!r})"
        else:
            title = "Permutation Feature Importance"
    ax.set_title(title)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    return ax


def plot_species_permutation_importance(
    importance_df: pd.DataFrame,
    *,
    top_n: int | None = 15,
    kind: Literal["heatmap", "dot"] = "heatmap",
    normalize: bool = False,
    max_label_len: int | None = 45,
    ax=None,
    figsize: tuple[float, float] | None = None,
    cmap: str = "RdBu_r",
    annotate: bool = True,
    title: str | None = None,
):
    """Plot per-species permutation feature importances.

    Uses the ``species_<name>`` columns produced by :func:`permutation_importance`
    to compare how each feature/group affects individual species.

    Parameters
    ----------
    importance_df : pd.DataFrame
        DataFrame returned by :func:`permutation_importance`.
    top_n : int | None, optional
        Number of top features/groups (ranked by ``importance_mean``) to display
        (default 15; ``None`` shows all).
    kind : {"heatmap", "dot"}, optional
        - ``"heatmap"`` (default): 2D heatmap of features (rows) by species
          (columns), centered at zero with a diverging colormap.
        - ``"dot"``: Horizontal dot/strip plot comparing species markers along
          each feature row.
    normalize : bool, optional
        If ``True``, scale each species column by its maximum absolute importance
        so species with different loss scales can be compared on ``[-1, 1]``.
    max_label_len : int | None, optional
        Maximum character length for feature labels on the y-axis (default 45).
    ax : matplotlib.axes.Axes | None, optional
        Existing axes to draw on. If ``None``, a new figure and axes are created.
    figsize : tuple[float, float] | None, optional
        Figure size ``(width, height)`` in inches when creating a new figure.
    cmap : str, optional
        Colormap for ``kind="heatmap"`` (default ``"RdBu_r"``).
    annotate : bool, optional
        If ``True`` and ``kind="heatmap"``, annotate cells with numeric values.
    title : str | None, optional
        Plot title.

    Returns
    -------
    matplotlib.axes.Axes
        The axes containing the per-species importance plot.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    if kind not in ("heatmap", "dot"):
        raise ValueError(f"kind must be 'heatmap' or 'dot', got {kind!r}.")
    if "feature" not in importance_df.columns:
        raise ValueError("importance_df is missing required column 'feature'.")
    if importance_df.empty:
        raise ValueError("importance_df is empty.")

    species_cols = [c for c in importance_df.columns if c.startswith("species_")]
    if not species_cols:
        raise ValueError(
            "importance_df has no per-species columns (expected columns prefixed with 'species_')."
        )

    df = (
        importance_df.sort_values("importance_mean", ascending=False)
        if "importance_mean" in importance_df.columns
        else importance_df.copy()
    )
    if top_n is not None:
        if top_n < 1:
            raise ValueError(f"top_n must be >= 1, got {top_n}.")
        df = df.head(int(top_n))

    df = df.reset_index(drop=True)
    species_names = [c[len("species_") :] for c in species_cols]
    labels = [_truncate_label(str(lbl), max_label_len) for lbl in df["feature"]]
    mat = df[species_cols].to_numpy(dtype=np.float64)

    if normalize:
        col_max = np.max(np.abs(mat), axis=0, keepdims=True)
        col_max = np.where(col_max > 0.0, col_max, 1.0)
        mat = mat / col_max

    if ax is None:
        if figsize is None:
            width = max(6.5, 0.9 * len(species_names) + 3.2) if kind == "heatmap" else 8.5
            height = max(3.5, 0.45 * len(df) + 1.5)
            figsize = (width, height)
        _, ax = plt.subplots(figsize=figsize)

    if kind == "heatmap":
        vmax = float(np.nanmax(np.abs(mat))) if mat.size else 1.0
        if vmax <= 0.0:
            vmax = 1.0
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
        im = ax.imshow(mat, aspect="auto", cmap=cmap, norm=norm)
        ax.set_xticks(np.arange(len(species_names)))
        ax.set_xticklabels(species_names, rotation=40, ha="right")
        ax.set_yticks(np.arange(len(labels)))
        ax.set_yticklabels(labels)

        if annotate:
            for r in range(mat.shape[0]):
                for c in range(mat.shape[1]):
                    val = mat[r, c]
                    txt_color = "white" if abs(val) > 0.55 * vmax else "#1a202c"
                    ax.text(
                        c,
                        r,
                        f"{val:.2f}",
                        ha="center",
                        va="center",
                        color=txt_color,
                        fontsize=8,
                    )

        cbar = ax.figure.colorbar(im, ax=ax, pad=0.02)
        cbar.set_label(
            "Relative Importance (normalized)"
            if normalize
            else "Permutation Importance (Δ normalized MSE)"
        )
    else:
        # Dot plot: most important feature at the top
        y_pos = np.arange(len(labels))[::-1]
        ax.axvline(0.0, color="#4a5568", linestyle="--", linewidth=0.9)
        for s_idx, sp_name in enumerate(species_names):
            ax.scatter(
                mat[:, s_idx],
                y_pos,
                label=sp_name,
                s=45,
                alpha=0.85,
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.set_xlabel(
            "Relative Importance (normalized)"
            if normalize
            else "Permutation Importance (Δ normalized MSE)"
        )
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        ax.set_axisbelow(True)
        ax.legend(title="Species", bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=False)

    if title is None:
        suffix = " (normalized)" if normalize else ""
        title = f"Per-Species Permutation Importance{suffix}"
    ax.set_title(title)
    return ax
