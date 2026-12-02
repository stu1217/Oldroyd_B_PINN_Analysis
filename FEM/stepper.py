"""Interpolate analytic initial fields and advance the original SAV algorithm."""

from dataclasses import dataclass
from math import isfinite, sqrt

import numpy as np
from dolfin import Measure, TestFunction, assemble, div, interpolate

from case import (
    SimulationState,
    copy_function,
    exact_pressure_expression,
    inlet_psi_expression,
    inlet_velocity_expression,
    pressure_outlet_bc,
    pressure_outlet_error,
    psi_inlet_error,
    velocity_boundary_errors,
)
from devss import solve_poiseuille_devss_velocity_subproblems
from lcr import solve_poiseuille_log_conformation_step
from pressure import pressure_correct_poiseuille
from sav import compute_elastic_energy, update_auxiliary_variable_and_recover


@dataclass(frozen=True)
class SteadyInitializedGuess:
    state: SimulationState
    q0: float
    elastic_energy: float


def _measure(spaces, parameters):
    return Measure(
        "dx", domain=spaces.mesh, metadata=parameters.quadrature_metadata
    )


def build_steady_initialized_guess(spaces, parameters):
    """Interpolate the verified analytic fields and set r0 to discrete q0."""

    u0 = interpolate(inlet_velocity_expression(), spaces.velocity)
    p0 = interpolate(
        exact_pressure_expression(), spaces.pressure
    )
    psi0 = interpolate(
        inlet_psi_expression(parameters.Wi), spaces.log_conformation
    )
    elastic_energy = compute_elastic_energy(psi0, parameters, _measure(spaces, parameters))
    q0 = sqrt(elastic_energy + parameters.sav_C0)
    state = SimulationState(u0, p0, psi0, q0, 0.0, 0)
    return SteadyInitializedGuess(state, q0, elastic_energy)


@dataclass(frozen=True)
class PoiseuilleStepResult:
    state_np1: SimulationState
    log_conformation_result: object
    velocity_result: object
    auxiliary_result: object
    pressure_result: object
    predictor_divergence: float
    corrected_divergence: float
    inlet_velocity_error: float
    wall_velocity_error: float
    inlet_psi_error: float
    outlet_pressure_error: float

    @property
    def xi(self):
        return self.auxiliary_result.scalars.xi

    @property
    def sav_denominator(self):
        return self.auxiliary_result.scalars.denominator


def weak_divergence_norm(spaces, parameters, boundaries, velocity):
    """Measure divergence in Q_h with outlet-zero pressure test functions."""

    measure = Measure(
        "dx", domain=spaces.mesh, metadata=parameters.quadrature_metadata
    )
    residual = assemble(
        div(velocity) * TestFunction(spaces.pressure) * measure
    )
    pressure_outlet_bc(spaces, boundaries).apply(residual)
    return float(residual.norm("l2"))


def advance_poiseuille_one_step(spaces, parameters, boundaries, state_n):
    """Advance one Poiseuille layer in the unchanged SAV algorithm order."""

    log_result = solve_poiseuille_log_conformation_step(
        spaces, parameters, boundaries, state_n.u, state_n.psi
    )
    velocity_result = solve_poiseuille_devss_velocity_subproblems(
        spaces,
        parameters,
        boundaries,
        state_n.u,
        state_n.p,
        log_result.psi_np1,
    )
    auxiliary_result = update_auxiliary_variable_and_recover(
        spaces,
        parameters,
        state_n.u,
        log_result.psi_np1,
        state_n.r,
        velocity_result.u_bar_1,
        velocity_result.devss_grad_proj_1,
        velocity_result.u_bar_2,
        velocity_result.devss_grad_proj_2,
    )
    predictor_divergence = weak_divergence_norm(
        spaces, parameters, boundaries, auxiliary_result.recovery.u_bar_np1
    )
    pressure_result = pressure_correct_poiseuille(
        spaces,
        parameters,
        boundaries,
        state_n.p,
        auxiliary_result.recovery.u_bar_np1,
    )
    corrected_divergence = weak_divergence_norm(
        spaces, parameters, boundaries, pressure_result.u_np1
    )
    state_np1 = SimulationState(
        u=copy_function(pressure_result.u_np1),
        p=copy_function(pressure_result.p_np1),
        psi=copy_function(log_result.psi_np1),
        r=auxiliary_result.recovery.r_np1,
        time=state_n.time + parameters.delta_t,
        step=state_n.step + 1,
    )
    inlet_velocity_error, wall_velocity_error = velocity_boundary_errors(
        state_np1.u, spaces, boundaries
    )
    inlet_log_error = psi_inlet_error(
        state_np1.psi, spaces, boundaries, parameters.Wi
    )
    outlet_p_error = pressure_outlet_error(
        state_np1.p, spaces, boundaries
    )
    scalars = auxiliary_result.scalars
    if not all(
        isfinite(float(value))
        for value in (
            state_np1.r,
            scalars.xi,
            scalars.denominator,
            predictor_divergence,
            corrected_divergence,
        )
    ):
        raise FloatingPointError("Poiseuille step produced a non-finite scalar")
    if state_np1.r <= 0.0 or scalars.denominator <= 0.0:
        raise RuntimeError("Poiseuille SAV scalar or denominator is not positive")
    if max(
        inlet_velocity_error,
        wall_velocity_error,
        inlet_log_error,
        outlet_p_error,
    ) > 1.0e-12:
        raise RuntimeError("Poiseuille physical boundary check failed")
    return PoiseuilleStepResult(
        state_np1=state_np1,
        log_conformation_result=log_result,
        velocity_result=velocity_result,
        auxiliary_result=auxiliary_result,
        pressure_result=pressure_result,
        predictor_divergence=predictor_divergence,
        corrected_divergence=corrected_divergence,
        inlet_velocity_error=inlet_velocity_error,
        wall_velocity_error=wall_velocity_error,
        inlet_psi_error=inlet_log_error,
        outlet_pressure_error=outlet_p_error,
    )


def finite_state(state):
    return (
        all(np.all(np.isfinite(field.vector().get_local())) for field in (state.u, state.p, state.psi))
        and isfinite(float(state.r))
    )
