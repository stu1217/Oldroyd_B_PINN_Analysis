"""2D tensor operations and the linear log-conformation solve with inlet data."""

from dataclasses import dataclass

import numpy as np
from dolfin import *  # classic FEniCS/DOLFIN
from ufl_legacy import cosh, max_value, sinh

from case import SAVLCRDEVSSGParameters, psi_inflow_bcs, psi_inlet_error

DOLFIN_AVAILABLE = True


def _require_shape(expression, expected_shape, name):
    if getattr(expression, "ufl_shape", None) != expected_shape:
        raise ValueError("{} must have UFL shape {}".format(name, expected_shape))


def symmetric_components_to_matrix(components):
    """Convert CG2 components `(11, 12, 22)` to a 2 x 2 symmetric tensor."""

    _require_shape(components, (3,), "symmetric components")
    return as_matrix(((components[0], components[1]),
                      (components[1], components[2])))


def devss_components_to_matrix(components):
    """Convert CG1 DEVSS-G components `(11, 12, 21, 22)` to a full matrix."""

    _require_shape(components, (4,), "DEVSS-G components")
    return as_matrix(((components[0], components[1]),
                      (components[2], components[3])))


def identity_matrix_2d():
    """Return the UFL 2D identity matrix."""

    return Identity(2)


def frobenius_inner(left, right):
    """Return a true matrix Frobenius product, never a component-vector dot."""

    _require_shape(left, (2, 2), "left tensor")
    _require_shape(right, (2, 2), "right tensor")
    return inner(left, right)


def _require_dolfin():
    if not DOLFIN_AVAILABLE:
        raise RuntimeError("classic DOLFIN is required for UFL matrix expressions")


def _ufl_sinhc(delta_squared, tolerance):
    delta_fourth = delta_squared * delta_squared
    series = 1.0 + delta_squared / 6.0 + delta_fourth / 120.0
    delta = sqrt(delta_squared)
    return conditional(le(delta_squared, tolerance * tolerance), series, sinh(delta) / delta)


def _ufl_cosh(delta_squared, tolerance):
    delta_fourth = delta_squared * delta_squared
    series = 1.0 + delta_squared / 2.0 + delta_fourth / 24.0
    return conditional(le(delta_squared, tolerance * tolerance), series, cosh(sqrt(delta_squared)))


def symmetric_matrix_exp_ufl(psi_tensor, tolerance=1.0e-8):
    """UFL invariant formula equal to the symmetric spectral exponential."""

    _require_dolfin()
    if getattr(psi_tensor, "ufl_shape", None) != (2, 2):
        raise ValueError("psi_tensor must have UFL shape (2, 2)")
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")
    symmetric_psi = 0.5 * (psi_tensor + psi_tensor.T)
    mean = 0.5 * tr(symmetric_psi)
    traceless = symmetric_psi - mean * Identity(2)
    delta_squared = 0.5 * inner(traceless, traceless)
    return exp(mean) * (
        _ufl_cosh(delta_squared, tolerance) * Identity(2)
        + _ufl_sinhc(delta_squared, tolerance) * traceless
    )


def symmetric_matrix_exp_minus_ufl(psi_tensor, tolerance=1.0e-8):
    """Return `exp(-psi)` in the same UFL representation."""

    return symmetric_matrix_exp_ufl(-psi_tensor, tolerance)


def _conditional_matrix(condition, true_value, false_value):
    return as_matrix(tuple(tuple(
        conditional(condition, true_value[i, j], false_value[i, j])
        for j in range(2)
    ) for i in range(2)))


def lcr_decomposition_ufl(velocity_gradient, conformation, eigenvalue_tolerance=1.0e-10):
    """UFL invariant reformulation of supplement equations (S.13)--(S.17)."""

    if not DOLFIN_AVAILABLE:
        raise RuntimeError("classic DOLFIN is required for UFL LCR expressions")
    if getattr(velocity_gradient, "ufl_shape", None) != (2, 2):
        raise ValueError("velocity_gradient must have UFL shape (2, 2)")
    if getattr(conformation, "ufl_shape", None) != (2, 2):
        raise ValueError("conformation must have UFL shape (2, 2)")
    if eigenvalue_tolerance <= 0.0:
        raise ValueError("eigenvalue_tolerance must be positive")

    conformation = 0.5 * (conformation + conformation.T)
    identity = Identity(2)
    trace_C = tr(conformation)
    gap_squared = max_value(
        (conformation[0, 0] - conformation[1, 1]) ** 2
        + 4.0 * conformation[0, 1] * conformation[0, 1],
        0.0,
    )
    gap = sqrt(gap_squared)
    lambda_1 = 0.5 * (trace_C - gap)
    lambda_2 = 0.5 * (trace_C + gap)
    scale = max_value(1.0, max_value(abs(lambda_1), abs(lambda_2)))
    degenerate = le(gap, eigenvalue_tolerance * scale)
    safe_gap = conditional(degenerate, 1.0, gap)
    safe_gap_squared = conditional(degenerate, 1.0, gap_squared)

    projector_1 = (lambda_2 * identity - conformation) / safe_gap
    projector_2 = (conformation - lambda_1 * identity) / safe_gap
    lcr_B_distinct = (
        dot(projector_1, dot(velocity_gradient, projector_1))
        + dot(projector_2, dot(velocity_gradient, projector_2))
    )
    commutator_rhs = (
        dot(velocity_gradient, conformation)
        + dot(conformation, velocity_gradient.T)
        - dot(lcr_B_distinct, conformation)
        - dot(conformation, lcr_B_distinct)
    )
    skew_coefficient = (
        2.0 * conformation[0, 1] * commutator_rhs[0, 0]
        + (conformation[1, 1] - conformation[0, 0]) * commutator_rhs[0, 1]
    ) / safe_gap_squared
    skew_unit = as_matrix(((0.0, 1.0), (-1.0, 0.0)))
    lcr_S_distinct = skew_coefficient * skew_unit

    return (
        _conditional_matrix(degenerate, skew(velocity_gradient), lcr_S_distinct),
        _conditional_matrix(degenerate, sym(velocity_gradient), lcr_B_distinct),
    )


@dataclass(frozen=True)
class LogConformationForms:
    """Weak forms and old-time UFL coefficients for one log-tensor solve."""

    a: object
    L: object
    trial_components: object
    test_components: object
    conformation_n: object
    exp_minus_psi_n: object
    lcr_S_n: object
    lcr_B_n: object
    measure: object


@dataclass(frozen=True)
class LogConformationStepResult:
    """New log tensor and retained coefficients for diagnostics only."""

    psi_np1: object
    conformation_n: object
    exp_minus_psi_n: object
    lcr_S_n: object
    lcr_B_n: object
    conformation_np1: object
    forms: LogConformationForms


def _validate_inputs(spaces, parameters, u_n, psi_n):
    if not isinstance(parameters, SAVLCRDEVSSGParameters):
        raise TypeError("parameters must be SAVLCRDEVSSGParameters")
    if getattr(u_n, "ufl_shape", None) != (2,):
        raise ValueError("u_n must be a two-component velocity Function")
    if getattr(psi_n, "ufl_shape", None) != (3,):
        raise ValueError("psi_n must use the three-component symmetric representation")
    if spaces.log_conformation is None or spaces.velocity is None:
        raise ValueError("spaces must provide velocity and log_conformation spaces")
    if u_n.function_space().id() != spaces.velocity.id():
        raise ValueError("u_n must belong to spaces.velocity")
    if psi_n.function_space().id() != spaces.log_conformation.id():
        raise ValueError("psi_n must belong to spaces.log_conformation")


def _advected_symmetric_tensor(u_n, psi_trial_components):
    """Form `(u_n . grad) psi` component by component in the fixed order."""

    adv_components = as_vector((
        dot(u_n, grad(psi_trial_components[0])),
        dot(u_n, grad(psi_trial_components[1])),
        dot(u_n, grad(psi_trial_components[2])),
    ))
    return symmetric_components_to_matrix(adv_components)


def build_log_conformation_forms(spaces, parameters, u_n, psi_n):
    """Build the literal linear weak forms for the Word log-conformation step.

    This function constructs forms only.  It neither applies a boundary
    condition nor solves a system.
    """

    _validate_inputs(spaces, parameters, u_n, psi_n)
    trial_components = TrialFunction(spaces.log_conformation)
    test_components = TestFunction(spaces.log_conformation)
    psi_trial = symmetric_components_to_matrix(trial_components)
    phi_test = symmetric_components_to_matrix(test_components)
    psi_n_tensor = symmetric_components_to_matrix(psi_n)

    conformation_n = symmetric_matrix_exp_ufl(
        psi_n_tensor, parameters.matrix_exp_tolerance
    )
    exp_minus_psi_n = symmetric_matrix_exp_minus_ufl(
        psi_n_tensor, parameters.matrix_exp_tolerance
    )
    lcr_S_n, lcr_B_n = lcr_decomposition_ufl(
        grad(u_n), conformation_n, parameters.lcr_eigenvalue_tolerance
    )
    advected_psi_trial = _advected_symmetric_tensor(u_n, trial_components)
    commutator = dot(lcr_S_n, psi_trial) - dot(psi_trial, lcr_S_n)
    measure = Measure(
        "dx", domain=spaces.mesh, metadata=parameters.quadrature_metadata
    )

    a = (
        (1.0 / parameters.delta_t) * frobenius_inner(psi_trial, phi_test)
        + frobenius_inner(advected_psi_trial, phi_test)
        - frobenius_inner(commutator, phi_test)
    ) * measure
    L = (
        (1.0 / parameters.delta_t) * frobenius_inner(psi_n_tensor, phi_test)
        + 2.0 * frobenius_inner(lcr_B_n, phi_test)
        + (1.0 / parameters.Wi)
        * frobenius_inner(exp_minus_psi_n - identity_matrix_2d(), phi_test)
    ) * measure
    return LogConformationForms(
        a=a,
        L=L,
        trial_components=trial_components,
        test_components=test_components,
        conformation_n=conformation_n,
        exp_minus_psi_n=exp_minus_psi_n,
        lcr_S_n=lcr_S_n,
        lcr_B_n=lcr_B_n,
        measure=measure,
    )


def _finite_function(function, name):
    if not np.all(np.isfinite(function.vector().get_local())):
        raise FloatingPointError("{} contains NaN or Inf".format(name))


def solve_poiseuille_log_conformation_step(
    spaces, parameters, boundaries, u_n, psi_n, psi_np1=None
):
    """Reuse the core LCR form and add psi_ex Dirichlet data at the inlet only."""

    forms = build_log_conformation_forms(spaces, parameters, u_n, psi_n)
    psi_np1 = Function(spaces.log_conformation) if psi_np1 is None else psi_np1
    boundary_conditions = psi_inflow_bcs(spaces, boundaries, parameters.Wi)
    problem = LinearVariationalProblem(
        forms.a, forms.L, psi_np1, list(boundary_conditions)
    )
    solver = LinearVariationalSolver(problem)
    solver.parameters["linear_solver"] = parameters.linear_solver_backend
    solver.solve()
    _finite_function(psi_np1, "psi_np1")
    if psi_inlet_error(
        psi_np1, spaces, boundaries, parameters.Wi
    ) > 1.0e-12:
        raise RuntimeError("log-conformation solve violates inlet psi data")
    conformation_np1 = symmetric_matrix_exp_ufl(
        symmetric_components_to_matrix(psi_np1),
        parameters.matrix_exp_tolerance,
    )
    return LogConformationStepResult(
        psi_np1=psi_np1,
        conformation_n=forms.conformation_n,
        exp_minus_psi_n=forms.exp_minus_psi_n,
        lcr_S_n=forms.lcr_S_n,
        lcr_B_n=forms.lcr_B_n,
        conformation_np1=conformation_np1,
        forms=forms,
    )
