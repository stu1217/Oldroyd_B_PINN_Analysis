"""Elastic energy, SAV scalar update, and recovery of intermediate fields."""

from dataclasses import dataclass
from math import isfinite, sqrt

import numpy as np
from dolfin import *  # classic FEniCS/DOLFIN

from case import SAVLCRDEVSSGParameters
from lcr import (
    frobenius_inner,
    identity_matrix_2d,
    symmetric_components_to_matrix,
    symmetric_matrix_exp_minus_ufl,
    symmetric_matrix_exp_ufl,
)


def compute_elastic_energy(psi, parameters, measure):
    r"""Assemble \(E_e(psi)=beta/(2Wi) int tr(exp(psi)-psi-I)\)."""

    psi_tensor = symmetric_components_to_matrix(psi)
    conformation = symmetric_matrix_exp_ufl(
        psi_tensor, parameters.matrix_exp_tolerance
    )
    form = (
        parameters.beta / (2.0 * parameters.Wi)
        * tr(conformation - psi_tensor - identity_matrix_2d())
        * measure
    )
    return float(assemble(form, form_compiler_parameters=parameters.quadrature_metadata))


@dataclass(frozen=True)
class SAVScalars:
    """All real quantities from the literal fifth SAV step."""

    E_e_np1: float
    q_np1: float
    elastic_dissipation: float
    xi_1: float
    xi_2: float
    xi: float
    denominator: float
    convective_1: float
    polymeric_1: float
    convective_2: float
    polymeric_2: float


@dataclass(frozen=True)
class IntermediateRecovery:
    """Recovered SAV auxiliary variable and intermediate fields only."""

    r_np1: float
    u_bar_np1: object
    devss_grad_proj_np1: object


@dataclass(frozen=True)
class AuxiliaryVariableStepResult:
    """Combined scalar calculation and intermediate-field recovery result."""

    scalars: SAVScalars
    recovery: IntermediateRecovery


def _measure_for(function, parameters):
    return Measure(
        "dx",
        domain=function.function_space().mesh(),
        metadata=parameters.quadrature_metadata,
    )


def _require_parameters(parameters):
    if not isinstance(parameters, SAVLCRDEVSSGParameters):
        raise TypeError("parameters must be SAVLCRDEVSSGParameters")


def _require_function_shape(function, expected_shape, name):
    if getattr(function, "ufl_shape", None) != expected_shape:
        raise ValueError("{} must have UFL shape {}".format(name, expected_shape))


def _require_finite_real(value, name):
    scalar = float(value)
    if not isfinite(scalar):
        raise FloatingPointError("{} must be finite".format(name))
    return scalar


def _same_finite_element_space(left, right):
    """Accept equivalent DOLFIN split spaces, not only identical Python IDs."""

    return (
        left.mesh().id() == right.mesh().id()
        and left.ufl_element() == right.ufl_element()
    )


def _assert_finite_function(function, name):
    if not np.all(np.isfinite(function.vector().get_local())):
        raise FloatingPointError("{} contains NaN or Inf degrees of freedom".format(name))


def _conformation_expressions(parameters, psi_np1):
    psi_np1_tensor = symmetric_components_to_matrix(psi_np1)
    conformation_np1 = symmetric_matrix_exp_ufl(
        psi_np1_tensor, parameters.matrix_exp_tolerance
    )
    exp_minus_psi_np1 = symmetric_matrix_exp_minus_ufl(
        psi_np1_tensor, parameters.matrix_exp_tolerance
    )
    return psi_np1_tensor, conformation_np1, exp_minus_psi_np1


def compute_elastic_dissipation(parameters, psi_np1):
    r"""Assemble (D=beta/(2Wi^2)\int tr(e^psi+e^{-psi}-2I)\)."""

    _require_parameters(parameters)
    _require_function_shape(psi_np1, (3,), "psi_np1")
    _, conformation_np1, exp_minus_psi_np1 = _conformation_expressions(
        parameters, psi_np1
    )
    form = (
        parameters.beta / (2.0 * parameters.Wi * parameters.Wi)
        * tr(conformation_np1 + exp_minus_psi_np1 - 2.0 * identity_matrix_2d())
        * _measure_for(psi_np1, parameters)
    )
    elastic_dissipation = float(
        assemble(form, form_compiler_parameters=parameters.quadrature_metadata)
    )
    elastic_dissipation = _require_finite_real(
        elastic_dissipation, "elastic_dissipation"
    )
    if elastic_dissipation < 0.0:
        raise ValueError("elastic_dissipation must be nonnegative")
    return elastic_dissipation


def compute_sav_scalars(parameters, u_n, psi_np1, r_n, u_bar_1, u_bar_2):
    """Compute the complete Word fifth-step scalar formulas without recovery."""

    _require_parameters(parameters)
    _require_function_shape(u_n, (2,), "u_n")
    _require_function_shape(psi_np1, (3,), "psi_np1")
    _require_function_shape(u_bar_1, (2,), "u_bar_1")
    _require_function_shape(u_bar_2, (2,), "u_bar_2")
    r_n = _require_finite_real(r_n, "r_n")
    if not _same_finite_element_space(u_n.function_space(), u_bar_1.function_space()):
        raise ValueError("u_n and u_bar_1 must belong to the same velocity space")
    if not _same_finite_element_space(u_n.function_space(), u_bar_2.function_space()):
        raise ValueError("u_n and u_bar_2 must belong to the same velocity space")

    measure = _measure_for(psi_np1, parameters)
    E_e_np1 = _require_finite_real(
        compute_elastic_energy(psi_np1, parameters, measure), "E_e_np1"
    )
    if E_e_np1 < 0.0:
        raise ValueError("E_e_np1 must be nonnegative")
    energy_radicand = _require_finite_real(
        E_e_np1 + parameters.sav_C0, "E_e_np1 + sav_C0"
    )
    if energy_radicand <= 0.0:
        raise ValueError("E_e_np1 + sav_C0 must be strictly positive")
    q_np1 = _require_finite_real(sqrt(energy_radicand), "q_np1")
    elastic_dissipation = compute_elastic_dissipation(parameters, psi_np1)

    _, conformation_np1, _ = _conformation_expressions(parameters, psi_np1)
    polymeric_stress = conformation_np1 - identity_matrix_2d()
    convective_velocity = dot(grad(u_n), u_n)
    convective_1 = _require_finite_real(
        assemble(
            parameters.rho * inner(convective_velocity, u_bar_1) * measure,
            form_compiler_parameters=parameters.quadrature_metadata,
        ),
        "convective_1",
    )
    polymeric_1 = _require_finite_real(
        assemble(
            (parameters.beta / parameters.Wi)
            * frobenius_inner(polymeric_stress, grad(u_bar_1))
            * measure,
            form_compiler_parameters=parameters.quadrature_metadata,
        ),
        "polymeric_1",
    )
    convective_2 = _require_finite_real(
        assemble(
            parameters.rho * inner(convective_velocity, u_bar_2) * measure,
            form_compiler_parameters=parameters.quadrature_metadata,
        ),
        "convective_2",
    )
    polymeric_2 = _require_finite_real(
        assemble(
            (parameters.beta / parameters.Wi)
            * frobenius_inner(polymeric_stress, grad(u_bar_2))
            * measure,
            form_compiler_parameters=parameters.quadrature_metadata,
        ),
        "polymeric_2",
    )
    xi_1 = _require_finite_real(
        (convective_1 + polymeric_1) / (2.0 * q_np1), "xi_1"
    )
    xi_2 = _require_finite_real(
        (-convective_2 - polymeric_2 + elastic_dissipation) / (2.0 * q_np1),
        "xi_2",
    )
    denominator = _require_finite_real(
        q_np1 + parameters.delta_t * xi_2, "denominator"
    )
    if denominator <= 0.0:
        raise ValueError("SAV denominator q_np1 + delta_t * xi_2 must be strictly positive")
    xi = _require_finite_real(
        (r_n + parameters.delta_t * xi_1) / denominator, "xi"
    )
    return SAVScalars(
        E_e_np1=E_e_np1,
        q_np1=q_np1,
        elastic_dissipation=elastic_dissipation,
        xi_1=xi_1,
        xi_2=xi_2,
        xi=xi,
        denominator=denominator,
        convective_1=convective_1,
        polymeric_1=polymeric_1,
        convective_2=convective_2,
        polymeric_2=polymeric_2,
    )


def recover_intermediate_fields(
        spaces,
        xi,
        q_np1,
        u_bar_1,
        devss_grad_proj_1,
        u_bar_2,
        devss_grad_proj_2):
    """Recover `r_np1`, `u_bar_np1`, and `devss_grad_proj_np1` by DOF sums."""

    xi = _require_finite_real(xi, "xi")
    q_np1 = _require_finite_real(q_np1, "q_np1")
    if q_np1 <= 0.0:
        raise ValueError("q_np1 must be strictly positive")
    _require_function_shape(u_bar_1, (2,), "u_bar_1")
    _require_function_shape(u_bar_2, (2,), "u_bar_2")
    _require_function_shape(devss_grad_proj_1, (4,), "devss_grad_proj_1")
    _require_function_shape(devss_grad_proj_2, (4,), "devss_grad_proj_2")
    if not _same_finite_element_space(u_bar_1.function_space(), spaces.velocity):
        raise ValueError("u_bar_1 must belong to spaces.velocity")
    if not _same_finite_element_space(u_bar_2.function_space(), spaces.velocity):
        raise ValueError("u_bar_2 must belong to spaces.velocity")
    if not _same_finite_element_space(
            devss_grad_proj_1.function_space(), spaces.devss_gradient):
        raise ValueError("devss_grad_proj_1 must belong to spaces.devss_gradient")
    if not _same_finite_element_space(
            devss_grad_proj_2.function_space(), spaces.devss_gradient):
        raise ValueError("devss_grad_proj_2 must belong to spaces.devss_gradient")

    u_bar_np1 = Function(spaces.velocity)
    u_bar_np1.vector().set_local(
        u_bar_1.vector().get_local() + xi * u_bar_2.vector().get_local()
    )
    u_bar_np1.vector().apply("insert")
    devss_grad_proj_np1 = Function(spaces.devss_gradient)
    devss_grad_proj_np1.vector().set_local(
        devss_grad_proj_1.vector().get_local()
        + xi * devss_grad_proj_2.vector().get_local()
    )
    devss_grad_proj_np1.vector().apply("insert")
    u_bar_np1.rename("u_bar_np1", "intermediate velocity")
    devss_grad_proj_np1.rename("devss_grad_proj_np1", "DEVSS-G gradient projection")
    r_np1 = _require_finite_real(xi * q_np1, "r_np1")
    _assert_finite_function(u_bar_np1, "u_bar_np1")
    _assert_finite_function(devss_grad_proj_np1, "devss_grad_proj_np1")
    return IntermediateRecovery(
        r_np1=r_np1,
        u_bar_np1=u_bar_np1,
        devss_grad_proj_np1=devss_grad_proj_np1,
    )


def update_auxiliary_variable_and_recover(
        spaces,
        parameters,
        u_n,
        psi_np1,
        r_n,
        u_bar_1,
        devss_grad_proj_1,
        u_bar_2,
        devss_grad_proj_2):
    """Compute fifth-step SAV scalars and recover only the intermediate fields."""

    scalars = compute_sav_scalars(
        parameters, u_n, psi_np1, r_n, u_bar_1, u_bar_2
    )
    recovery = recover_intermediate_fields(
        spaces,
        scalars.xi,
        scalars.q_np1,
        u_bar_1,
        devss_grad_proj_1,
        u_bar_2,
        devss_grad_proj_2,
    )
    return AuxiliaryVariableStepResult(scalars=scalars, recovery=recovery)
