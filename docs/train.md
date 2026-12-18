# Training Utilities

`meadow.train` converts sample-level `SpeciesData` inputs into graph training records, including sample-to-node assignment, optional raster covariate sampling at graph nodes, and model optimization.

## Graph Output Type
`build_species_graphs(...)` returns `SpeciesGraph` objects (defined in `meadow.graph`), each carrying:
- `name`: species identifier.
- `node_coords`: graph node coordinates.
- `sample_coords`: original observed sample coordinates.
- `edge_index` and `edge_features`: edge topology and edge covariates.
- `edge_nbr_i` and `edge_nbr_j`: neighboring-edge pairs used for optional smoothing penalties.
- `edge_support_weight`: optional attenuation applied to conductance far from occupied nodes.
- `pair_i`, `pair_j`, `pair_dist`: pairwise training targets.
- optional validation pairs (`val_pair_i`, `val_pair_j`, `val_pair_dist`).

## `build_species_graphs(...)`
Builds graph training data from sample-level species records.

Key behavior:

- `input_graph=None`: builds a shared mesh and assigns each sample to the nearest mesh node.
- `input_graph=...`: uses provided global graph nodes and assigns each sample to the nearest graph node.
- `mesh_builder`: chooses the shared mesh backend: `"dggrid"` (default) or `"geodesic"`.
- `mesh_grid_type`: retained for compatibility; surviving shared mesh backends support triangular layouts.
- `mesh_spacing_km=None`: automatically picks a spacing from nearest-neighbor sample distances.
- `include_coord_midpoint=True`: includes edge midpoint coordinates by default;
  explicitly pass `False` to omit them. Rebuild graphs to change feature options.
- `mask_coastline`: keeps only `"terrestrial"` or only `"marine"` graph nodes before sample assignment; the default is terrestrial.
- `support_decay_km`: optional graph-distance decay scale for down-weighting unsupported edges; `None` disables the feature.
- `support_floor`: lower bound retained on distant edges when support attenuation is enabled.

Both graph-building paths require a single connected component after any coastline masking, including isolated or unoccupied nodes. Disconnected graphs raise `ValueError` before sample assignment, reporting component sizes and guidance to repair duplicate mesh vertices or adjust mesh construction/masking.

Environmental extraction:

- pass `raster_paths` or `raster_root` to sample node covariates during graph construction.
- rasters are sampled at the exact node coordinates used for training.
- before filling missing covariates, raster reads and nearest-pixel indexes are
  automatically restricted to the final mesh extent (including the mesh's study
  buffer) plus 32 raster pixels on each side. Supplied input graphs use their node
  extent. Windows are transformed independently into each raster's pixel grid.
- nearest searches expand automatically when needed to find a globally nearest
  valid pixel. Global rasters remain unchanged; no intermediate crop files or
  notebook preprocessing are required. If mean filling is selected, it uses the
  regional window's mean.

Returns:

- `graphs`: list of `SpeciesGraph`.
- `stats`: `{mean, std}` if edge standardization is enabled, else `None`.

## `choose_mesh_spacing_km(...)`
Chooses a default mesh spacing from per-species nearest-neighbor sample distances.

Behavior:

- projects sample coordinates into a planar CRS,
- computes nearest-neighbor distances within each species,
- pools those distances,
- returns a robust spacing estimate in kilometers.

## `prepare_pairs(distance_matrix)`
Converts a full pairwise distance matrix into unique upper-triangle pair arrays.

## `split_pairs(...)`
Splits pair targets into training/validation sets using site holdout or random pair holdout.
Site holdout selects from unique occupied node IDs appearing in the pair arrays,
so `val_fraction=0.2` holds out approximately 20% of sampled sites. Adding empty
mesh nodes does not change the split. Training pairs connect two training sites;
validation pairs connect two held-out sites; mixed pairs are excluded.
If site holdout cannot meet `min_val_pairs` in both splits (or there are fewer
than four occupied sites), it falls back to pair holdout. Automatic training and sweeps
emit one summary warning per call, listing affected species once across all
splits and parameter combinations. The warning suggests lowering `min_val_pairs`,
adjusting `val_fraction`, or explicitly selecting `val_strategy="pair"` in
`train_model`. Pair holdout may share sites between training and validation.
This check happens during splitting, rather than `build_species_graphs`, because
the validation settings and actual split counts are only known then.

## `train_model(...)`
Trains `MultiSpeciesResistanceModel` with optional validation splits and early stopping.

New models start with uniform edge resistances: the final output layers of the
shared and species networks are initialized to zero, while hidden layers remain
random. After the validation split, each species' initial intercept and multiplier
are fitted by linear regression on **training pairs only**, including the graph's
support weights. The initial multiplier is clipped to be nonnegative. If the
resistance predictor has negligible variation, or its fitted slope is negative,
initial predictions use the training mean instead. This calibration happens once;
Adam subsequently trains the networks, intercepts, and multipliers as usual.
Existing checkpoints remain loadable with the same parameter names and shapes.

Key parameters:

- `l2_shared`, `l2_species`: quadratic penalties on shared and species-specific edge logits.
- `edge_smoothing`: value in `[0, 1]` that increasingly penalizes differences between logits on edges that share a node.
- `val_fraction`, `val_strategy`, `patience`, `min_delta`, `restore_best`: validation-split and early-stopping controls.
- `report_validation`: print the final validation comparison (default `True`), independently of epoch logging.

With `restore_best=True`, the returned weights match the best evaluated validation
checkpoint, whether training ends early or reaches its epoch limit. Checkpoints
are saved before the optimizer changes the weights that produced the score.

After training, each species with validation pairs gets a console summary of
model MSE, constant-predictor MSE, and percentage improvement. The constant
predictor uses that species' **training-pair mean** on the same validation pairs.
Improvement is `100 * (1 - model_mse / constant_mse)`; positive values beat the
baseline, and negative values perform worse. If the constant MSE is zero,
improvement is reported as unavailable. The full-precision numbers are also
available in `model.validation_metrics[species_name]`, with keys `model_mse`,
`constant_mse`, and `improvement_percent` (`None` when unavailable).
`report_validation=False` suppresses printing while retaining these metrics.
This diagnostic does not change plots or impose an acceptance threshold.

To continue training, pass the returned model back with the **same graphs**:

```python
model = train_model(graphs, epochs=500, lr=1e-3)
print(model.validation_metrics)

model = train_model(
    graphs, model=model, epochs=500, lr=3e-4, edge_smoothing=0.3,
)
print(model.validation_metrics)
```

This updates the supplied model in place, retaining its learned weights,
intercepts, and multipliers. `epochs` is the additional budget for each call.
Learning rate, smoothing, regularization, and early-stopping settings can change;
each call uses its own argument values, so repeat any nondefault settings you
want to retain. Adam's momentum and the early-stopping counter start fresh.
With validation and `restore_best=True`, the incoming weights are restored if
continuation does not improve validation MSE by `min_delta`.

Continuation uses graph training/validation pairs exactly as supplied, including
when no validation pairs exist; it does not recalibrate or resplit. `hidden_dim`
and split settings are ignored. Keep the mesh, species order, feature definitions,
and standardization unchanged. Species count and feature width are checked, but
matching species order and feature meanings remains the caller's responsibility.
Use `copy.deepcopy(model)` before continuation if you need to retain a separate
copy of the previous model. Figures are produced in the usual way.

## `choose_edge_smoothing_cv(...)`

```python
from meadow.cv import choose_edge_smoothing_cv

results = choose_edge_smoothing_cv(graphs, outdir="edge_smoothing_cv")
display(results)  # DataFrame, sorted by model MSE (best first)
best_smoothing = float(results.iloc[0]["edge_smoothing"])
```

The fixed default grid is `[0, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5]`.
It concentrates on the lower smoothing values that retained variation in the
wolf experiments, with larger values for comparison. Pass `smoothing_values=[...]`
to use a different grid. Each value uses the original spatial CV system with the
same folds and initialization seeds. There is no preliminary search, automatic
refinement, or automatic continuation. `epochs`, `patience`, and `min_delta`
control each fit as usual. Training and scoring both include support weights.

The returned DataFrame contains:

- `edge_smoothing`: the candidate value.
- `model_mse`: held-out prediction MSE; smaller is better.
- `model_mse_std`: standard deviation of model MSE across folds.
- `constant_mse`: MSE on the same held-out pairs when predicting each species'
  **training-pair mean**.
- `improvement_percent`: `100 * (1 - model_mse / constant_mse)`; positive beats
  the constant baseline, negative loses to it, and a zero baseline gives NaN.
- `edge_cv`: standard deviation / mean of combined learned edge resistances;
  zero means uniform edges.
- `edge_q90_q10`: 90th / 10th percentile of those resistances; one means uniform
  edges. Larger values indicate stronger contrast.

Errors and edge-variation metrics are averaged equally over scored species within
each fold, then equally over folds. Edge metrics describe learned resistances
before support attenuation, rather than effective resistance between site pairs.
They are diagnostics, not additional selection criteria. Fold assignments and
support summaries remain accessible through `results.attrs["fold_assignments"]`
and `results.attrs["fold_summaries"]`.

By default, figures are written to `edge_smoothing_cv/` under the working directory.
Pass `outdir="my_cv_figures"` (or a `Path`) to change it. Each candidate gets one
additional full-data refit using all supplied training and existing validation pairs,
with no holdout and the supplied `epochs` budget. The caller's graphs are preserved.
These refits are used for figures; the DataFrame still contains held-out CV scores.
The usual shared and multi-species plotting helpers produce:

- `shared/edge_smoothing_0.05.png`
- `multi/edge_smoothing_0.05.png`

Every figure title includes its smoothing value and identifies the final refit.
The standard plotting defaults, including basemaps, are retained. Repeated runs
in the same directory overwrite files with matching smoothing values.
`results.attrs["outdir"]` records the absolute output path. Set `outdir=None` to
run scoring only, skipping the additional fits and figures. Fit the selected model
separately if you need to retain a model object for subsequent analysis.

This function now returns the DataFrame directly,
replacing the previous result object and its `.best_edge_smoothing` attribute.

## `test_smoothing_and_decay(...)`

`meadow.cv.test_smoothing_and_decay` runs a resistance-map sensitivity experiment
from sample-level `SpeciesData` records. By default it fits all 18 combinations
of three support-decay distances, smoothing values `(0.1, 0.5, 0.9)`, and
`include_coord_midpoint=(True, False)`. Each fit uses the same initialization seed
and holdout split. Its score is the mean validation MSE across species.

Pass the graph settings from your notebook so the sweep uses the same mesh,
environmental covariates, and projection. For example, with the GreyWolves inputs:

```python
from meadow.cv import test_smoothing_and_decay

result = test_smoothing_and_decay(
    sp_list,
    output_dir="GreyWolves-smoothing-decay",
    graph_kwargs={
        "project_to": "ESRI:102008",
        "mesh_spacing_km": 50,
        "buffer_km": 50,
        "raster_paths": raster_paths,
        "raster_fill_method": "nearest",
    },
    n_jobs=3,
    # To use explicit distances instead of automatic defaults:
    # support_decay_km=(150, 250, 500),
)

print(result.support_decay_km)
print(result.best)
print(result.output_dir / result.best.multi_figure)
```

With `support_decay_km=None`, the function selects a low, medium, and high scale
from the observed coordinates and actual mesh resolution:

1. Deduplicate sampling locations within each species, then compute geodesic
   nearest-neighbor distances and their pooled 75th percentile.
2. Bound this sampling scale between 5% and 25% of the approximate geodesic study
   diameter. The lower bound accommodates widely separated dense sampling
   clusters; the upper bound limits excessively broad defaults for sparse data.
3. Use at least the median mesh-edge length, round the base upward to two
   significant digits, and test approximately 1, 2, and 4 times that base.

These values provide a search range, rather than an estimate of dispersal
distance. The diagnostics and selected values are available in
`result.decay_diagnostics` and `settings.json`. Geodesic calculations avoid
projection distortion and handle sites near the dateline. Input coordinates
follow `SpeciesData`: WGS84 latitude, longitude.

The destination must be empty. If `output_dir` is omitted, the function creates
a new timestamped directory. Outputs include:

- `multi/` and `shared/`: individual PNGs named `150-0.1-True.png`, for example.
- `comparisons/all-all-True.png` and `all-all-False.png`: shared-resistance grids
  using one linear color scale across the entire experiment.
- `results.csv` and `results.json`: per-species and mean validation errors, timing,
  and artifact filenames. These files update after each completed fit.
- `run_details/`: model checkpoints, resistance arrays, individual scores, and
  epoch logs. Checkpoints include model constructor arguments and feature
  standardization statistics. Resistance archives contain `shared`,
  `species_resistance` (species by edge), `species_names`, and mesh geometry.
- `settings.json`, `progress.json`, `figure_manifest.csv`, and `validation.json`:
  run configuration, progress, image hashes and dimensions, and final checks.

Use `train_kwargs={"epochs": 200, "patience": 20}` to change training options.
Training otherwise uses `train_model` defaults. `seed` and the three swept
parameters belong directly on the sweep call, rather than in the kwargs dicts.
Use `multi_plot_kwargs={"basemap": False}` and
`shared_plot_kwargs={"basemap": False}` for offline figures; both dictionaries
also accept the respective static plotting options. Unavailable basemaps fall
back to plain maps, with a warning recorded in the fit's log.

`n_jobs=1` is the default and works directly in notebooks. Larger values use
spawned processes with `torch_threads=1` per fit by default. When calling from
a Python script, put the call inside an `if __name__ == "__main__":` block for
parallel execution. Completed scores are retained if a later fit fails; inspect
the failed fit's log for details.
