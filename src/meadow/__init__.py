"""Minimal multi-species resistance model prototype."""

from ._version import version as __version__

from .climate import download_climate_layers, sample_climate_for_sites
from .cv import choose_edge_smoothing_cv
from .data import SpeciesData, aggregate_site_genotypes, pairwise_site_distance
from .graph import (
    SpeciesGraph,
    apply_coastline_mask,
    build_dggrid_mesh_graph,
    build_geodesic_mesh_graph,
    classify_land_points,
    compute_edge_support_weight,
    edge_features,
    project_coords,
    standardize_features,
)
from .inspection import (
    permutation_importance,
    plot_permutation_importance,
    plot_species_permutation_importance,
)
from .io import list_species, load_species
from .raster import (
    RasterStack,
    open_raster_stack,
    resolve_raster_paths,
    sample_raster_at_points,
    sample_rasters_for_sites,
)
from .train import build_species_graphs, choose_mesh_spacing_km, train_model
from .viz import (
    plot_multi_edge_resistance,
    plot_resistance_matrix,
    plot_samples,
    plot_shared_resistance,
    plot_sites,
    plot_species_resistance,
)

from .vcf_to_hdf5 import VCFtoHDF5
