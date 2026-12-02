"""Two DEVSS-G velocity subproblems for the pipe inlet, walls, and open outlet."""

from dataclasses import dataclass

import numpy as np
from dolfin import *  # classic FEniCS/DOLFIN

from case import SAVLCRDEVSSGParameters, velocity_split_bcs
from lcr import (
    devss_components_to_matrix,
    frobenius_inner,
    identity_matrix_2d,
    symmetric_components_to_matrix,
    symmetric_matrix_exp_ufl,
)


@dataclass(frozen=True)
class DEVSSBilinearForm:
    """The common mixed operator and its split trial/test functions."""

    mixed_space: object
    a: object
    trial_functions: object
    test_functions: object
    u_bar_trial: object
    devss_grad_proj_trial: object
    velocity_test: object
    devss_test: object
    measure: object


@dataclass(frozen=True)
class DEVSSRightHandSide:
    """One independently assembled right side and retained UFL diagnostics."""

    L: object
    convective_velocity: object = None
    conformation_np1: object = None


@dataclass(frozen=True)
class DEVSSVelocitySubproblems:
    """Four deep-copied fields from the two independent mixed solves."""

    u_bar_1: object
    devss_grad_proj_1: object
    u_bar_2: object
    devss_grad_proj_2: object
    bilinear_form: DEVSSBilinearForm
    first_rhs: DEVSSRightHandSide
    second_rhs: DEVSSRightHandSide


def build_devss_bilinear_form(mixed_space, parameters, *, solvent_viscosity=None):
    """Build the single literal mixed left hand side shared by (15) and (16)."""

    if not isinstance(parameters, SAVLCRDEVSSGParameters):
        raise TypeError("parameters must be SAVLCRDEVSSGParameters")
    viscosity = parameters.beta if solvent_viscosity is None else solvent_viscosity
    trial_functions = TrialFunctions(mixed_space)
    test_functions = TestFunctions(mixed_space)
    u_bar_trial, devss_trial_components = trial_functions
    velocity_test, devss_test_components = test_functions
    devss_grad_proj_trial = devss_components_to_matrix(devss_trial_components)
    devss_test = devss_components_to_matrix(devss_test_components)
    measure = Measure(
        "dx", domain=mixed_space.mesh(), metadata=parameters.quadrature_metadata
    )

    a = (
        (parameters.rho / parameters.delta_t) * inner(u_bar_trial, velocity_test)
        + (parameters.theta + viscosity)
        * inner(grad(u_bar_trial), grad(velocity_test))
        - parameters.theta * frobenius_inner(devss_grad_proj_trial, grad(velocity_test))
        + frobenius_inner(devss_grad_proj_trial, devss_test)
        - frobenius_inner(grad(u_bar_trial), devss_test)
    ) * measure
    return DEVSSBilinearForm(
        mixed_space=mixed_space,
        a=a,
        trial_functions=trial_functions,
        test_functions=test_functions,
        u_bar_trial=u_bar_trial,
        devss_grad_proj_trial=devss_grad_proj_trial,
        velocity_test=velocity_test,
        devss_test=devss_test,
        measure=measure,
    )


def _require_bilinear_form(test_functions):
    if not isinstance(test_functions, DEVSSBilinearForm):
        raise TypeError("test_functions must be the DEVSSBilinearForm returned by build_devss_bilinear_form")
    return test_functions


def build_first_velocity_rhs(test_functions, parameters, u_n, p_n):
    """Build exactly the equation-(15) right side, with no forcing or SAV term."""

    forms = _require_bilinear_form(test_functions)
    if not isinstance(parameters, SAVLCRDEVSSGParameters):
        raise TypeError("parameters must be SAVLCRDEVSSGParameters")
    if getattr(u_n, "ufl_shape", None) != (2,) or getattr(p_n, "ufl_shape", None) != ():
        raise ValueError("u_n and p_n must be vector and scalar UFL fields")
    L = (
        (parameters.rho / parameters.delta_t) * inner(u_n, forms.velocity_test)
        + p_n * div(forms.velocity_test)
    ) * forms.measure
    return DEVSSRightHandSide(L=L)


def build_second_velocity_rhs(test_functions, parameters, u_n, psi_np1):
    """Build exactly the equation-(16) right side using its prescribed indices."""

    forms = _require_bilinear_form(test_functions)
    if not isinstance(parameters, SAVLCRDEVSSGParameters):
        raise TypeError("parameters must be SAVLCRDEVSSGParameters")
    if getattr(u_n, "ufl_shape", None) != (2,):
        raise ValueError("u_n must be a two-component velocity UFL field")
    if getattr(psi_np1, "ufl_shape", None) != (3,):
        raise ValueError("psi_np1 must use the three-component symmetric representation")
    psi_np1_tensor = symmetric_components_to_matrix(psi_np1)
    conformation_np1 = symmetric_matrix_exp_ufl(
        psi_np1_tensor, parameters.matrix_exp_tolerance
    )
    convective_velocity = dot(grad(u_n), u_n)
    L = (
        -parameters.rho * inner(convective_velocity, forms.velocity_test)
        - (parameters.beta / parameters.Wi)
        * frobenius_inner(
            conformation_np1 - identity_matrix_2d(), grad(forms.velocity_test)
        )
    ) * forms.measure
    return DEVSSRightHandSide(
        L=L,
        convective_velocity=convective_velocity,
        conformation_np1=conformation_np1,
    )


def _finite_function(function, name):
    if not np.all(np.isfinite(function.vector().get_local())):
        raise FloatingPointError("{} contains NaN or Inf".format(name))


def build_polymer_outlet_flux(
    bilinear_form, parameters, boundaries, conformation_np1
):
    """Return + beta/Wi*((C-I)n,v)_Gamma_out for subproblem-2 RHS."""

    traction = dot(
        conformation_np1 - identity_matrix_2d(), boundaries.normal
    )
    return (
        (parameters.beta / parameters.Wi)
        * inner(traction, bilinear_form.velocity_test)
        * boundaries.ds_out
    )


def build_poiseuille_second_velocity_rhs(
    bilinear_form, parameters, boundaries, u_n, psi_np1
):
    """Add the positive outlet term to the unchanged equation-(16) RHS."""

    base = build_second_velocity_rhs(
        bilinear_form, parameters, u_n, psi_np1
    )
    outlet_flux = build_polymer_outlet_flux(
        bilinear_form, parameters, boundaries, base.conformation_np1
    )
    return DEVSSRightHandSide(
        L=base.L + outlet_flux,
        convective_velocity=base.convective_velocity,
        conformation_np1=base.conformation_np1,
    )


def _solve_devss_system(mixed_space, bilinear_form, right_side, bcs):
    matrix = assemble(bilinear_form.a)
    vector = assemble(right_side.L)
    for boundary_condition in bcs:
        boundary_condition.apply(matrix, vector)
    solution = Function(mixed_space)
    LUSolver(matrix).solve(solution.vector(), vector)
    return solution


def solve_poiseuille_devss_velocity_subproblems(
    spaces, parameters, boundaries, u_n, p_n, psi_np1
):
    """Solve ubar1=u_D and ubar2=0 on inlet/walls, with open outlet."""

    mixed_space = spaces.devss_mixed
    bilinear_form = build_devss_bilinear_form(
        mixed_space, parameters, solvent_viscosity=parameters.eta_s
    )
    first_rhs = build_first_velocity_rhs(
        bilinear_form, parameters, u_n, p_n
    )
    second_rhs = build_poiseuille_second_velocity_rhs(
        bilinear_form, parameters, boundaries, u_n, psi_np1
    )
    first_solution = _solve_devss_system(
        mixed_space,
        bilinear_form,
        first_rhs,
        velocity_split_bcs(mixed_space.sub(0), boundaries, "first"),
    )
    second_solution = _solve_devss_system(
        mixed_space,
        bilinear_form,
        second_rhs,
        velocity_split_bcs(mixed_space.sub(0), boundaries, "second"),
    )
    u_bar_1, devss_grad_proj_1 = first_solution.split(deepcopy=True)
    u_bar_2, devss_grad_proj_2 = second_solution.split(deepcopy=True)
    for function, name in (
        (u_bar_1, "u_bar_1"),
        (devss_grad_proj_1, "devss_grad_proj_1"),
        (u_bar_2, "u_bar_2"),
        (devss_grad_proj_2, "devss_grad_proj_2"),
    ):
        _finite_function(function, name)
    return DEVSSVelocitySubproblems(
        u_bar_1=u_bar_1,
        devss_grad_proj_1=devss_grad_proj_1,
        u_bar_2=u_bar_2,
        devss_grad_proj_2=devss_grad_proj_2,
        bilinear_form=bilinear_form,
        first_rhs=first_rhs,
        second_rhs=second_rhs,
    )
