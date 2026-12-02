"""Mixed pressure correction with zero pressure increment at the pipe outlet."""

from dataclasses import dataclass

import numpy as np
from dolfin import *  # classic FEniCS/DOLFIN

from case import (
    SAVLCRDEVSSGParameters,
    pressure_correction_bcs,
    pressure_outlet_error,
    velocity_boundary_errors,
)


@dataclass(frozen=True)
class PoiseuillePressureForms:
    a: object
    L: object
    discrete_gradient_trial: object
    pressure_increment_trial: object
    velocity_test: object
    pressure_test: object
    measure: object


@dataclass(frozen=True)
class PoiseuillePressureCorrectionResult:
    discrete_pressure_gradient_np1: object
    pressure_increment_np1: object
    linear_residual_norm: float
    p_np1: object
    u_np1: object
    forms: PoiseuillePressureForms


def _same_space(left, right):
    return (
        left.mesh().id() == right.mesh().id()
        and left.ufl_element() == right.ufl_element()
    )


def _require_field(function, space, shape, name):
    if getattr(function, "ufl_shape", None) != shape:
        raise ValueError("{} has the wrong value shape".format(name))
    if not _same_space(function.function_space(), space):
        raise ValueError("{} belongs to the wrong finite-element space".format(name))


def _transfer(source, target_space):
    target = Function(target_space)
    FunctionAssigner(target_space, source.function_space()).assign(target, source)
    return target


def _finite(function, name):
    if not np.all(np.isfinite(function.vector().get_local())):
        raise FloatingPointError("{} contains NaN or Inf".format(name))


def build_poiseuille_pressure_correction_forms(
    spaces, parameters, u_bar_np1
):
    """Build (g,v)+(delta_p,div v)+(div g,q)=rho/dt(div ubar,q)."""

    if not isinstance(parameters, SAVLCRDEVSSGParameters):
        raise TypeError("parameters must be SAVLCRDEVSSGParameters")
    _require_field(u_bar_np1, spaces.velocity, (2,), "u_bar_np1")
    mixed = spaces.pressure_correction
    discrete_gradient_trial, pressure_increment_trial = TrialFunctions(mixed)
    velocity_test, pressure_test = TestFunctions(mixed)
    measure = Measure(
        "dx", domain=spaces.mesh, metadata=parameters.quadrature_metadata
    )
    a = (
        inner(discrete_gradient_trial, velocity_test)
        + pressure_increment_trial * div(velocity_test)
        + div(discrete_gradient_trial) * pressure_test
    ) * measure
    L = (
        (parameters.rho / parameters.delta_t)
        * div(u_bar_np1)
        * pressure_test
    ) * measure
    return PoiseuillePressureForms(
        a=a,
        L=L,
        discrete_gradient_trial=discrete_gradient_trial,
        pressure_increment_trial=pressure_increment_trial,
        velocity_test=velocity_test,
        pressure_test=pressure_test,
        measure=measure,
    )


def _linear_residual_norm(matrix, solution, vector):
    residual = matrix * solution.vector()
    residual.axpy(-1.0, vector)
    return float(residual.norm("l2"))


def solve_poiseuille_pressure_increment(
    spaces, parameters, boundaries, u_bar_np1
):
    """Solve only (g_h,delta_p_h); this space contains no Real multiplier."""

    forms = build_poiseuille_pressure_correction_forms(
        spaces, parameters, u_bar_np1
    )
    matrix = assemble(forms.a)
    vector = assemble(forms.L)
    boundary_conditions = pressure_correction_bcs(spaces, boundaries)
    for boundary_condition in boundary_conditions:
        boundary_condition.apply(matrix, vector)
    mixed_solution = Function(spaces.pressure_correction)
    LUSolver(matrix).solve(mixed_solution.vector(), vector)
    residual = _linear_residual_norm(matrix, mixed_solution, vector)
    gradient_split, increment_split = mixed_solution.split(deepcopy=True)
    gradient = _transfer(gradient_split, spaces.velocity)
    increment = _transfer(increment_split, spaces.pressure)
    gradient.rename("discrete_pressure_gradient_np1", "discrete pressure gradient")
    increment.rename("pressure_increment_np1", "pressure increment")
    _finite(gradient, "discrete_pressure_gradient_np1")
    _finite(increment, "pressure_increment_np1")
    if pressure_outlet_error(increment, spaces, boundaries) > 1.0e-12:
        raise RuntimeError("pressure increment violates outlet delta_p=0")
    return gradient, increment, residual, forms


def update_poiseuille_pressure_and_velocity(
    spaces,
    parameters,
    boundaries,
    p_n,
    u_bar_np1,
    discrete_pressure_gradient_np1,
    pressure_increment_np1,
):
    """Apply p=p_n+delta_p and u=ubar-dt/rho*g without mean removal."""

    _require_field(p_n, spaces.pressure, (), "p_n")
    _require_field(u_bar_np1, spaces.velocity, (2,), "u_bar_np1")
    _require_field(
        discrete_pressure_gradient_np1,
        spaces.velocity,
        (2,),
        "discrete_pressure_gradient_np1",
    )
    _require_field(
        pressure_increment_np1,
        spaces.pressure,
        (),
        "pressure_increment_np1",
    )
    p_np1 = Function(spaces.pressure)
    p_np1.vector().set_local(
        p_n.vector().get_local() + pressure_increment_np1.vector().get_local()
    )
    p_np1.vector().apply("insert")
    u_np1 = Function(spaces.velocity)
    u_np1.vector().set_local(
        u_bar_np1.vector().get_local()
        - (parameters.delta_t / parameters.rho)
        * discrete_pressure_gradient_np1.vector().get_local()
    )
    u_np1.vector().apply("insert")
    p_np1.rename("p_np1", "pressure")
    u_np1.rename("u_np1", "final velocity")
    _finite(p_np1, "p_np1")
    _finite(u_np1, "u_np1")
    if pressure_outlet_error(p_np1, spaces, boundaries) > 1.0e-12:
        raise RuntimeError("updated pressure violates outlet p=0")
    inlet_error, wall_error = velocity_boundary_errors(
        u_np1, spaces, boundaries
    )
    if max(inlet_error, wall_error) > 1.0e-12:
        raise RuntimeError("pressure correction changed prescribed velocity data")
    return p_np1, u_np1


def pressure_correct_poiseuille(
    spaces, parameters, boundaries, p_n, u_bar_np1
):
    gradient, increment, residual, forms = solve_poiseuille_pressure_increment(
        spaces, parameters, boundaries, u_bar_np1
    )
    p_np1, u_np1 = update_poiseuille_pressure_and_velocity(
        spaces,
        parameters,
        boundaries,
        p_n,
        u_bar_np1,
        gradient,
        increment,
    )
    return PoiseuillePressureCorrectionResult(
        discrete_pressure_gradient_np1=gradient,
        pressure_increment_np1=increment,
        linear_residual_norm=residual,
        p_np1=p_np1,
        u_np1=u_np1,
        forms=forms,
    )
