#!/usr/bin/env python3
"""Build the stored form-factor production dataset without re-running analyses.

The generator reads already computed properties through :mod:`fairmd.lipids.api`.
It never constructs a trajectory or invokes MAICoS.  Each simulation is stored as
an HDF5 group containing the form factor, total/lipid/water/derived-ion electron
densities, thickness, composition, and resolved simulation metadata.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fairmd.lipids.api import get_density, get_FF, get_thickness
from fairmd.lipids.core import System, initialize_databank

DEFAULT_OUTPUT = "ff-dataset.h5"
DENSITY_DOMAINS = ("total", "lipids", "water")


def _jsonable(value: Any) -> Any:
    """Convert metadata values into JSON-compatible Python values."""
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def _frame(data: np.ndarray, columns: tuple[str, ...]) -> pd.DataFrame:
    """Convert one API table to a named dataframe."""
    array = np.asarray(data, dtype=float)
    if array.ndim != 2 or array.shape[1] != len(columns):
        raise ValueError(f"Expected an array with columns {columns}, got shape {array.shape}")
    return pd.DataFrame(array, columns=columns)


def _density_array(data: np.ndarray) -> np.ndarray:
    """Normalize a stored density to ``(z, value, error)`` columns."""
    array = np.asarray(data, dtype=float)
    if array.ndim != 2 or array.shape[1] not in (2, 3):
        raise ValueError(
            f"Expected a density with two or three columns, got shape {array.shape}"
        )
    if array.shape[1] == 2:
        array = np.column_stack((array, np.full(array.shape[0], np.nan)))
    return array


def _density_frame(data: np.ndarray) -> pd.DataFrame:
    """Convert a stored density, adding missing errors as NaN."""
    return _frame(_density_array(data), ("z_nm", "value", "error"))


def _form_factor_frame(data: np.ndarray) -> pd.DataFrame:
    """Convert a stored form factor, adding missing errors as NaN."""
    array = np.asarray(data, dtype=float)
    if array.ndim != 2 or array.shape[1] not in (2, 3):
        raise ValueError(f"Expected a form factor with two or three columns, got shape {array.shape}")
    if array.shape[1] == 2:
        array = np.column_stack((array, np.full(array.shape[0], np.nan)))
    return _frame(array, ("q_inv_angstrom", "value", "error"))


def _derived_ions(total: np.ndarray, lipids: np.ndarray, water: np.ndarray) -> np.ndarray:
    """Derive the ion profile from the three stored density profiles."""
    arrays = [_density_array(item) for item in (total, lipids, water)]
    if any(item.shape != arrays[0].shape for item in arrays[1:]):
        raise ValueError("Stored density profiles have different shapes")
    if not all(np.allclose(item[:, 0], arrays[0][:, 0]) for item in arrays[1:]):
        raise ValueError("Stored density profiles use different z axes")
    ions = arrays[0].copy()
    ions[:, 1] = arrays[0][:, 1] - arrays[1][:, 1] - arrays[2][:, 1]
    ions[:, 2] = np.sqrt(arrays[0][:, 2] ** 2 + arrays[1][:, 2] ** 2 + arrays[2][:, 2] ** 2)
    return ions


def _zero_ions(total: np.ndarray) -> np.ndarray:
    """Build an explicit zero ion profile for an ion-free simulation."""
    array = _density_array(total)
    ions = np.zeros_like(array)
    ions[:, 0] = array[:, 0]
    return ions


def _sample_table(system: System) -> pd.DataFrame:
    """Build the molecule composition table required by production datasets."""
    rows = []
    for name, fraction in system.membrane_composition(basis="molar").items():
        molecule = system.lipids[name]
        properties = molecule.metadata["bioschema_properties"]
        rows.append(
            {
                "name": name,
                "INCHiKey": properties["inChIKey"],
                "fraction": fraction,
            }
        )
    return pd.DataFrame(rows, columns=("name", "INCHiKey", "fraction"))


def _attrs(system: System, thickness: float) -> dict[str, Any]:
    """Return portable metadata shared by all tables of one simulation."""
    metadata = _jsonable(dict(system.metadata))
    smiles = {
        name: molecule.metadata["bioschema_properties"]["smiles"]
        for name, molecule in system.lipids.items()
    }
    return {
        "simulation_id": int(system["ID"]),
        "simulation_path": system["path"],
        "thickness_nm": float(thickness),
        "composition_json": json.dumps(_jsonable(system["COMPOSITION"]), sort_keys=True),
        "metadata_json": json.dumps(metadata, sort_keys=True),
        "smiles_json": json.dumps(smiles, sort_keys=True),
    }


def store_simulation(store: pd.HDFStore, system: System, logger: logging.Logger) -> None:
    """Store one simulation using only already persisted API properties."""
    ff = get_FF(system)
    densities = {domain: get_density(system, domain) for domain in DENSITY_DOMAINS}
    thickness = get_thickness(system)
    solution = system.solution_composition(basis="molar")
    ions = _derived_ions(
        densities["total"], densities["lipids"], densities["water"]
    ) if solution else _zero_ions(densities["total"])
    frames = {
        "form_factor": _form_factor_frame(ff),
        "density_total": _density_frame(densities["total"]),
        "density_lipids": _density_frame(densities["lipids"]),
        "density_water": _density_frame(densities["water"]),
        "density_ions": _frame(ions, ("z_nm", "value", "error")),
        "sample_table": _sample_table(system),
    }
    group = f"/simulations/simulation_{system['ID']}"
    attrs = _attrs(system, thickness)
    for name, frame in frames.items():
        key = f"{group}/{name}"
        store.put(key, frame, format="table", data_columns=True)
        storer = store.get_storer(key)
        for attr_name, attr_value in attrs.items():
            setattr(storer.attrs, attr_name, attr_value)
    logger.info("Stored simulation %s", system["ID"])


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(DEFAULT_OUTPUT), help="Output HDF5 file")
    parser.add_argument("--strict", action="store_true", help="Stop at the first incomplete simulation")
    return parser


def run(output: Path, *, strict: bool = False, logger: logging.Logger | None = None) -> tuple[int, int]:
    """Export all simulations with stored form-factor properties.

    Returns the number of stored and skipped simulations.  Skipping is useful for
    release automation because older records may not contain every computed file.
    """
    logger = logger or logging.getLogger("form-factor-dataset")
    logger.setLevel(logging.INFO)
    stored, skipped = 0, 0
    with pd.HDFStore(output, mode="w") as hdf:
        hdf.root._v_attrs.dataset = "EDFFSIM"
        hdf.root._v_attrs.schema_version = "1"
        for system in initialize_databank():
            try:
                store_simulation(hdf, system, logger)
            except (FileNotFoundError, ValueError, KeyError) as error:
                if strict:
                    raise
                skipped += 1
                logger.warning("Skipping simulation %s: %s", system["ID"], error)
            else:
                stored += 1
    return stored, skipped


def main(argv: list[str] | None = None) -> int:
    """Run the stored-property dataset export."""
    args = build_parser().parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO)
    stored, skipped = run(args.output, strict=args.strict)
    logging.info("Stored %d simulations; skipped %d", stored, skipped)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
