"""Read and write the original terminal HDF5 and JSON checkpoint format."""

import json
from math import isclose, isfinite
from pathlib import Path

import numpy as np
from dolfin import Function, HDF5File

from case import SAVLCRDEVSSGParameters, SimulationState


class CacheValidationError(RuntimeError):
    """Raised when a requested completed-run cache is absent or inconsistent."""


def _write_json(path, payload):
    path = Path(path)
    with path.open("w", encoding="utf-8") as output:
        json.dump(payload, output, indent=2, sort_keys=True)
        output.write("\n")
        output.flush()


def _read_json(path):
    with Path(path).open(encoding="utf-8") as source:
        return json.load(source)


def _finite_function(function):
    return bool(np.all(np.isfinite(function.vector().get_local())))


def _run_metadata(parameters):
    metadata = {
        "rho": float(parameters.rho), "theta": float(parameters.theta),
        "beta": float(parameters.beta), "Wi": float(parameters.Wi),
        "C0": float(parameters.sav_C0), "T": float(parameters.T),
        "delta_t": float(parameters.delta_t), "nx": int(parameters.nx),
        "ny": int(parameters.ny), "quadrature_degree": int(parameters.quadrature_degree),
        "velocity_degree": 2, "velocity_components": 2,
        "pressure_degree": 1, "pressure_components": 1,
        "psi_degree": 2, "psi_components": 3,
    }
    if hasattr(parameters, "eta_s") and hasattr(parameters, "eta_p"):
        metadata.update(eta_s=float(parameters.eta_s), eta_p=float(parameters.eta_p))
    return metadata


def _ensure_metadata_matches(metadata, parameters):
    expected = _run_metadata(parameters)
    mismatches = [key for key, value in expected.items() if metadata.get(key) != value]
    if mismatches:
        raise CacheValidationError("final-state metadata mismatch: {}".format(", ".join(mismatches)))


def validate_time_grid(parameters):
    """Return `N=round(T/delta_t)` only when the supplied grid reaches T exactly."""

    if not isinstance(parameters, SAVLCRDEVSSGParameters):
        raise TypeError("parameters must be SAVLCRDEVSSGParameters")
    if not isfinite(parameters.T) or parameters.T <= 0.0:
        raise ValueError("T must be finite and strictly positive")
    if not isfinite(parameters.delta_t) or parameters.delta_t <= 0.0:
        raise ValueError("delta_t must be finite and strictly positive")
    ratio = parameters.T / parameters.delta_t
    number_of_steps = int(round(ratio))
    if number_of_steps <= 0 or not isclose(ratio, number_of_steps, rel_tol=1.0e-12, abs_tol=1.0e-12):
        raise ValueError("T / delta_t must be an integer within floating-point tolerance")
    return number_of_steps


def save_final_state(spaces, parameters, state, output_directory):
    """Save terminal u, p, psi through classic-DOLFIN HDF5 and strict metadata."""

    output_directory = Path(output_directory)
    hdf_path = output_directory / "final_state.h5"
    hdf = HDF5File(spaces.mesh.mpi_comm(), str(hdf_path), "w")
    try:
        hdf.write(state.u, "u")
        hdf.write(state.p, "p")
        hdf.write(state.psi, "psi")
    finally:
        hdf.close()
    metadata = _run_metadata(parameters)
    metadata.update({"r": float(state.r), "time": float(state.time), "step": int(state.step)})
    _write_json(output_directory / "final_state_metadata.json", metadata)
    return hdf_path


def load_final_state(spaces, parameters, output_directory):
    """Load a final state only if the saved configuration exactly matches."""

    output_directory = Path(output_directory)
    hdf_path = output_directory / "final_state.h5"
    metadata_path = output_directory / "final_state_metadata.json"
    if not hdf_path.is_file() or not metadata_path.is_file():
        raise CacheValidationError("final-state checkpoint files are missing")
    metadata = _read_json(metadata_path)
    _ensure_metadata_matches(metadata, parameters)
    expected_steps = validate_time_grid(parameters)
    if metadata.get("step") != expected_steps or not isclose(
            float(metadata.get("time", float("nan"))), parameters.T,
            rel_tol=1.0e-12, abs_tol=1.0e-12):
        raise CacheValidationError("final-state metadata does not describe the terminal layer")
    u = Function(spaces.velocity)
    p = Function(spaces.pressure)
    psi = Function(spaces.log_conformation)
    hdf = HDF5File(spaces.mesh.mpi_comm(), str(hdf_path), "r")
    try:
        hdf.read(u, "u")
        hdf.read(p, "p")
        hdf.read(psi, "psi")
    finally:
        hdf.close()
    state = SimulationState(
        u=u, p=p, psi=psi, r=float(metadata["r"]), time=float(metadata["time"]),
        step=int(metadata["step"]),
    )
    if not all(_finite_function(function) for function in (u, p, psi)):
        raise CacheValidationError("checkpoint contains non-finite degrees of freedom")
    return state
