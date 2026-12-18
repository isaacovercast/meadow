from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import h5py
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer

from meadow.data import SpeciesData
from meadow.vcf_to_hdf5 import VCFtoHDF5

def list_species(root: str | Path) -> List[str]:
    """List species names that have matching coordinate and genotype files.

    Parameters
    ----------
    root : str | Path
        Directory containing paired genotype and coordinates files, one per pair
        per species..

    Returns
    -------
    List[str]
        Species basenames for valid `<name>_coords.txt` and `<name>_genos.npy` pairs.
    """
    root = Path(root)
    coords_files = sorted(root.glob("*_coords.txt"))
    names = []
    for path in coords_files:
        name = path.name.replace("_coords.txt", "")
        if (root / f"{name}_genos.npy").exists() or (root / f"{name}.vcf").exists():
            names.append(name)
    return names


def load_species(
    root: str | Path,
    coords_order: str,
    species_names: Iterable[str] | None = None,
    mmap_mode: str | None = None,
    verbose: bool = False,
    impute_strategy: str = "mean",
    max_sample_missing: float | None = None,
    max_snp_missing: float | None = None,
) -> List[SpeciesData]:
    """Load FEEMS-style species as sample-level records.

    Expected files per species:
    - `<name>_coords.txt` with columns `lon lat` per sample.
    - `<name>_genos.npy` containing an `N x M` genotype matrix.

    Parameters
    ----------
    root : str | Path
        Directory containing species files.
    coords_order : str
        One of 'latlon' or 'lonlat'. You must specify this at load time.
    species_names : Iterable[str] | None, optional
        Species to load. If `None`, all valid species in `root` are used.
    mmap_mode : str | None, optional
        Memory-mapping mode for genotype array loading.
    verbose : bool, optional
        If `True`, print sample, site, and missingness summaries.
    impute_strategy : str, optional
        Strategy for filling missing genotypes (`"mean"`, `"most_frequent"`,
        `"median"`, or `"none"` to preserve `np.nan`). Default is `"mean"`.
    max_sample_missing : float | None, optional
        If set (in `[0, 1]`), drop samples whose missing-genotype fraction
        exceeds this threshold (applied before SNP filtering and imputation).
    max_snp_missing : float | None, optional
        If set (in `[0, 1]`), drop SNPs whose missing-genotype fraction across
        retained samples exceeds this threshold (applied before imputation).

    Returns
    -------
    List[SpeciesData]
        Loaded species records with sample-level coordinates and genotypes.
    """
    root = Path(root)

    if species_names is None:
        species_names = list_species(root)
    else:
        species_names = list(species_names)

    species_list: List[SpeciesData] = []
    if verbose: print("Importing genos/coords for all species")
    for name in species_names:
        if verbose: print(f"  Processing {name}")
        # Find the coords file for this sample, load and validate coords
        coord_path = root / f"{name}_coords.txt"
        if not coord_path.exists():
            raise FileNotFoundError(f"Missing coords file: {coord_path}")

        # Store sample_names from coordinates in dataframe format so we
        # can ensure coords and genos map to the same samples
        sample_names = None
        try:
            # Attempt to load coords data stored as raw numpy arrays
            sample_coords = np.loadtxt(coord_path)
            if sample_coords.ndim != 2 or sample_coords.shape[1] != 2:
                raise ValueError(f"Invalid coords file for species '{name}'")
        except ValueError:
            # Try loading from a 3 column csv (id,lat,lon)
            # Allow whitespace or comma separated. Set engine to python because otherwise you get errors.
            coords_df = pd.read_csv(coord_path, header=None, index_col=0, sep=r"\s+|,", engine="python")
            # Cast index to str to allow for integer sample names
            coords_df.index = coords_df.index.astype("string")

            # Check for and allow the coords file to have a header
            tmp_coords = pd.to_numeric(coords_df.iloc[0, 1:], errors="coerce")
            if tmp_coords.isna().any():
                # If we are here then column dtype is obj, so cast to float
                coords_df = coords_df.iloc[1:].astype(float)

            sample_coords = coords_df.values
            # Retain sample names in coords file order
            sample_names = list(coords_df.index)

        if verbose: print(f"    nsamples: {len(sample_coords)}\t"
                          f"    nsites: {np.unique(sample_coords, axis=0).shape[0]}")

        # Force the user to choose orientation of georeference data
        if coords_order not in ["latlon", "lonlat"]:
            raise ValueError(f"`coords_order` must be one of 'latlon' or 'lonlat'")
        if coords_order == "lonlat":
            # If coordinates are stored as lon,lat; convert once to lat,lon.
            sample_coords = sample_coords[:, [1, 0]].astype(np.float64)

        geno_path = root / f"{name}_genos.npy"
        miss_path = root / f"{name}_missingness.npz"
        hdf5_path = root / f"{name}.snps.hdf5"
        vcf_path = root / f"{name}.vcf"
        has_raw_source = hdf5_path.exists() or vcf_path.exists()

        sample_missing_rate = None
        snp_missing_rate = None
        kept_sample_names = sample_names

        # Check whether cached genos.npy matches the requested filter/imputation settings
        cache_valid = geno_path.exists()
        if cache_valid and has_raw_source:
            if miss_path.exists():
                with np.load(miss_path, allow_pickle=False) as mnpz:
                    cached_imp = str(mnpz["impute_strategy"]) if "impute_strategy" in mnpz else None
                    cached_max_samp = float(mnpz["max_sample_missing"]) if "max_sample_missing" in mnpz else np.nan
                    cached_max_snp = float(mnpz["max_snp_missing"]) if "max_snp_missing" in mnpz else np.nan
                    req_max_samp = np.nan if max_sample_missing is None else float(max_sample_missing)
                    req_max_snp = np.nan if max_snp_missing is None else float(max_snp_missing)
                    if (
                        cached_imp != impute_strategy
                        or not np.isclose(cached_max_samp, req_max_samp, equal_nan=True)
                        or not np.isclose(cached_max_snp, req_max_snp, equal_nan=True)
                    ):
                        cache_valid = False
            elif max_sample_missing is not None or max_snp_missing is not None or impute_strategy != "mean":
                cache_valid = False

        if not cache_valid:
            # If hdf5 exists, don't re-run vcf2hdf5 conversion
            if not hdf5_path.exists():
                # Try loading and converting a vcf file
                if not vcf_path.exists():
                    raise FileNotFoundError(f"No genos or vcf found: {geno_path} / {vcf_path}")
                print(f"Converting vcf to hdf5 for - {name}")
                v2h = VCFtoHDF5(str(vcf_path), vcf_path.stem)
                v2h.run(force=True)
                hdf5_path = Path(f"analysis-vcf2hdf5/{vcf_path.stem}.snps.hdf5")

            # Pull the snps out of the hdf5 and write to a np array
            with h5py.File(hdf5_path) as io5:
                genos = io5["genos"][:].sum(axis=2).T
                genos[genos == 18] = 9

                # Reorder to match name order in the coords file
                hnames = [
                    n.decode("utf-8") if isinstance(n, (bytes, np.bytes_)) else str(n)
                    for n in io5["snps"].attrs["names"]
                ]

                # Verify hnames and sample_names agree
                missing_coords = sorted(set(hnames) - set(sample_names))
                missing_vcf = sorted(set(sample_names) - set(hnames))

                if missing_coords or missing_vcf:
                    raise ValueError(
                        f"Sample names differ for species '{name}'. "
                        f"\n  {len(missing_coords)} VCF sample(s) missing from coords: {missing_coords[:10]}; "
                        f"\n  {len(missing_vcf)} coords sample(s) missing from VCF: {missing_vcf[:10]}. "
                        "\nMake the coords file and VCF use the same sample IDs, or filter both to their intersection."
                    )

                h_idx_map = {sname: i for i, sname in enumerate(hnames)}
                reorder_idx = [h_idx_map[sname] for sname in sample_names]
                genos = genos[reorder_idx]

                # 1. Remove any SNPs with 100% missing data
                n_snps_raw = genos.shape[1]
                all_missing_snps = np.all(genos == 9, axis=0)
                genos = genos[:, ~all_missing_snps]

                # 2. Compute per-sample missingness and optionally filter samples
                sample_missing_rate = (genos == 9).mean(axis=1).astype(np.float32)
                dropped_samples = []
                if max_sample_missing is not None:
                    keep_samples = sample_missing_rate <= max_sample_missing
                    dropped_samples = [
                        (sname, float(rate))
                        for sname, rate, keep in zip(sample_names, sample_missing_rate, keep_samples)
                        if not keep
                    ]
                    if int(np.count_nonzero(keep_samples)) < 2:
                        raise ValueError(
                            f"Species '{name}': max_sample_missing={max_sample_missing} left "
                            f"fewer than 2 samples ({int(np.count_nonzero(keep_samples))}/{len(sample_names)})."
                        )
                    genos = genos[keep_samples]
                    sample_coords = sample_coords[keep_samples]
                    kept_sample_names = [s for s, k in zip(sample_names, keep_samples) if k]
                    sample_missing_rate = sample_missing_rate[keep_samples]

                # 3. Compute per-SNP missingness on retained samples and optionally filter SNPs
                snp_missing_rate = (genos == 9).mean(axis=0).astype(np.float32)
                keep_snps = snp_missing_rate < 1.0
                if max_snp_missing is not None:
                    keep_snps = keep_snps & (snp_missing_rate <= max_snp_missing)
                if int(np.count_nonzero(keep_snps)) == 0:
                    raise ValueError(
                        f"Species '{name}': max_snp_missing={max_snp_missing} left 0 SNPs."
                    )
                genos = genos[:, keep_snps]
                snp_missing_rate = snp_missing_rate[keep_snps]
                # Recompute per-sample missingness on retained SNPs
                sample_missing_rate = (genos == 9).mean(axis=1).astype(np.float32)

                # 4. Impute missing values
                genos = genos.astype(np.float32)
                if impute_strategy == "none":
                    genos[genos == 9] = np.nan
                else:
                    imp = SimpleImputer(missing_values=9, strategy=impute_strategy)
                    genos = imp.fit_transform(genos).astype(np.float32)

                np.save(f"{geno_path}", genos)
                np.savez(
                    miss_path,
                    sample_names=np.asarray(kept_sample_names, dtype=str),
                    sample_missing_rate=sample_missing_rate,
                    snp_missing_rate=snp_missing_rate,
                    impute_strategy=np.asarray(impute_strategy),
                    max_sample_missing=np.asarray(
                        np.nan if max_sample_missing is None else float(max_sample_missing)
                    ),
                    max_snp_missing=np.asarray(
                        np.nan if max_snp_missing is None else float(max_snp_missing)
                    ),
                )

                if verbose and dropped_samples:
                    print(
                        f"    dropped {len(dropped_samples)} sample(s) > {max_sample_missing:.0%} missing: "
                        + ", ".join(f"{s} ({r:.1%})" for s, r in dropped_samples)
                    )
                if verbose:
                    print(f"    snps: {genos.shape[1]}/{n_snps_raw} kept (impute={impute_strategy})")
        elif miss_path.exists():
            with np.load(miss_path, allow_pickle=False) as mnpz:
                sample_missing_rate = mnpz["sample_missing_rate"]
                snp_missing_rate = mnpz["snp_missing_rate"]
                if "sample_names" in mnpz:
                    kept_sample_names = [str(s) for s in mnpz["sample_names"]]
                    if sample_names is not None and kept_sample_names != sample_names:
                        c_idx_map = {sname: i for i, sname in enumerate(sample_names)}
                        sample_coords = sample_coords[[c_idx_map[s] for s in kept_sample_names]]

        genotypes = np.load(geno_path, mmap_mode=mmap_mode)
        if genotypes.shape[0] != sample_coords.shape[0]:
            raise ValueError(
                f"Sample count mismatch for species '{name}': "
                f"{genotypes.shape[0]} genotypes vs {sample_coords.shape[0]} coords"
            )

        if verbose and sample_missing_rate is not None and snp_missing_rate is not None:
            q = np.quantile(snp_missing_rate, [0.0, 0.25, 0.5, 0.75, 0.9, 1.0])
            print(
                f"    missingness: overall={sample_missing_rate.mean():.1%}\n"
                f"\t\t sample min/med/max={sample_missing_rate.min():.1%}/"
                f"{np.median(sample_missing_rate):.1%}/{sample_missing_rate.max():.1%}\n"
                f"\t\t snp q0/25/50/75/90/100={q[0]:.1%}/{q[1]:.1%}/{q[2]:.1%}/{q[3]:.1%}/{q[4]:.1%}/{q[5]:.1%}"
            )

        species_list.append(
            SpeciesData(
                name=name,
                genotypes=genotypes,
                sample_coords=sample_coords,
                sample_names=kept_sample_names,
                sample_missing_rate=sample_missing_rate,
                snp_missing_rate=snp_missing_rate,
            )
        )

    return species_list
