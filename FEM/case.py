"""Configuration, fields, mesh, and boundary conditions for the fixed M3 case."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from dolfin import *  # classic FEniCS/DOLFIN

DOMAIN = ((0.0, 6.0), (0.0, 1.0))
RHO = 1.0
THETA = 0.1
BETA_SOLVENT = 0.1
WI_CODE = 1.0
SAV_C0 = 1.0
DELTA_T = 0.001
FINAL_TIME = 2.0
PRESSURE_DROP_PER_LENGTH = 0.8

INLET = 1
OUTLET = 2
WALL = 3


@dataclass(frozen=True)
class StructuredMeshLevel:
    """One uniform triangular-mesh configuration on (0,6)x(0,1)."""

    name: str
    h: float
    nx: int
    ny: int
    triangles: int

    def __post_init__(self):
        if not self.name:
            raise ValueError("mesh level name must not be empty")
        if not isfinite(float(self.h)) or self.h <= 0.0:
            raise ValueError("h must be finite and strictly positive")
        if self.nx <= 0 or self.ny <= 0:
            raise ValueError("mesh dimensions must be positive")
        if self.triangles != 2 * self.nx * self.ny:
            raise ValueError("triangles must equal 2*nx*ny")



M3 = StructuredMeshLevel("M3", 1.0 / 16.0, 96, 16, 3072)


@dataclass(frozen=True)
class SAVLCRDEVSSGParameters:
    """Parameters fixed by the supplied supplement, plus numerical tolerances."""

    rho: float = 1.0
    theta: float = 0.5
    beta: float = 0.5
    Wi: float = 1.0
    sav_C0: float = 1.0
    T: float = 1.0
    delta_t: float = 0.1
    nx: int = 64
    ny: int = 64
    lcr_eigenvalue_tolerance: float = 1.0e-10
    matrix_exp_tolerance: float = 1.0e-8
    quadrature_degree: int = 8
    linear_solver_tolerance: float = 1.0e-10
    linear_solver_backend: str = "lu"

    def __post_init__(self):
        for name in (
            "rho", "theta", "beta", "Wi", "sav_C0", "T", "delta_t",
            "lcr_eigenvalue_tolerance", "matrix_exp_tolerance",
            "linear_solver_tolerance",
        ):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0.0:
                raise ValueError("{} must be finite and strictly positive".format(name))
        for name in ("nx", "ny", "quadrature_degree"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or value <= 0:
                raise ValueError("{} must be a positive integer".format(name))
        if self.quadrature_degree < 8:
            raise ValueError("quadrature_degree must be at least 8")
        if self.linear_solver_backend != "lu":
            raise ValueError("only the approved direct LU backend is supported")

    @property
    def C0(self):
        r"""Mathematical alias retained for the source notation \(C_0\)."""

        return self.sav_C0

    @property
    def quadrature_metadata(self):
        return {"quadrature_degree": int(self.quadrature_degree)}


@dataclass(frozen=True)
class PoiseuilleCoreParameters(SAVLCRDEVSSGParameters):
    """The inherited beta is the polymer fraction used by the SAV core."""

    @property
    def eta_p(self):
        return self.beta

    @property
    def eta_s(self):
        return 1.0 - self.eta_p


def case_parameters():
    """Use the original M3/Wi=1 reference-parameter run settings."""
    return PoiseuilleCoreParameters(
        rho=RHO,
        theta=THETA,
        beta=1.0 - BETA_SOLVENT,  # The solver's beta is the polymer fraction.
        Wi=WI_CODE,
        sav_C0=SAV_C0,
        T=FINAL_TIME,
        delta_t=DELTA_T,
        nx=M3.nx,
        ny=M3.ny,
    )


def _require_finite_function(function, name):
    if not np.all(np.isfinite(function.vector().get_local())):
        raise FloatingPointError("{} contains NaN or Inf degrees of freedom".format(name))


def copy_function(function):
    """Return an independent Function in the function's existing finite-element space."""

    copied = Function(function.function_space())
    copied.vector().set_local(function.vector().get_local())
    copied.vector().apply("insert")
    return copied


@dataclass(frozen=True)
class SimulationState:
    """One time-layer state; this class creates no spaces and solves no equations."""

    u: object
    p: object
    psi: object
    r: float
    time: float
    step: int

    def __post_init__(self):
        if getattr(self.u, "ufl_shape", None) != (2,):
            raise ValueError("u must be a two-component velocity Function")
        if getattr(self.p, "ufl_shape", None) != ():
            raise ValueError("p must be a scalar pressure Function")
        if getattr(self.psi, "ufl_shape", None) != (3,):
            raise ValueError("psi must use the three-component symmetric representation")
        if not isfinite(float(self.r)):
            raise ValueError("r must be finite")
        if not isfinite(float(self.time)):
            raise ValueError("time must be finite")
        if isinstance(self.step, bool) or int(self.step) != self.step or self.step < 0:
            raise ValueError("step must be a nonnegative integer")
        _require_finite_function(self.u, "u")
        _require_finite_function(self.p, "p")
        _require_finite_function(self.psi, "psi")

    def copy(self):
        """Deep-copy all Functions while preserving scalar metadata exactly."""

        return SimulationState(
            u=copy_function(self.u),
            p=copy_function(self.p),
            psi=copy_function(self.psi),
            r=float(self.r),
            time=float(self.time),
            step=int(self.step),
        )


def inlet_velocity_expression(degree=6):
    # A compiled Expression is required here because classic DOLFIN loses a
    # Python UserExpression callback when eliminating a mixed-subspace BC.
    return Expression(
        ("0.4*x[1]*(1.0-x[1])", "0.0"), degree=degree
    )


def inlet_psi_expression(Wi, degree=6):
    # Use the same explicit logarithm as in the original pipe case, exposed
    # as a compiled Expression.  Classic DOLFIN can lose a Python
    # UserExpression callback when a DirichletBC is applied during a mixed
    # sequence of variational solves (``Missing eval()``).  The identities
    # asinh(z)=log(z+sqrt(1+z^2)) and log1p(z^2)=log(1+z^2) make the compiled
    # expression algebraically identical to the verified NumPy formula.
    z = "(0.4*Wi*(1.0-2.0*x[1]))"
    denominator = "std::sqrt(1.0+({0})*({0}))".format(z)
    half_log_determinant = "0.5*std::log(1.0+({0})*({0}))".format(z)
    scaled_asinh = "std::log(({0})+({1}))/({1})".format(z, denominator)
    return Expression(
        (
            "({0})+({1})*({2})".format(
                half_log_determinant, z, scaled_asinh
            ),
            scaled_asinh,
            "({0})-({1})*({2})".format(
                half_log_determinant, z, scaled_asinh
            ),
        ),
        Wi=float(Wi),
        degree=degree,
    )


def exact_pressure_expression(degree=1):
    return Expression(
        "pressure_drop*(6.0-x[0])", pressure_drop=PRESSURE_DROP_PER_LENGTH, degree=degree
    )


class _Inlet(SubDomain):
    def inside(self, coordinates, on_boundary):
        return bool(on_boundary and near(coordinates[0], DOMAIN[0][0]))


class _Outlet(SubDomain):
    def inside(self, coordinates, on_boundary):
        return bool(on_boundary and near(coordinates[0], DOMAIN[0][1]))


class _Wall(SubDomain):
    def inside(self, coordinates, on_boundary):
        return bool(
            on_boundary
            and (
                near(coordinates[1], DOMAIN[1][0])
                or near(coordinates[1], DOMAIN[1][1])
            )
        )


@dataclass(frozen=True)
class PoiseuilleBoundaries:
    facet_markers: object
    measure: object
    normal: object

    @property
    def ds_in(self):
        return self.measure(INLET)

    @property
    def ds_out(self):
        return self.measure(OUTLET)

    @property
    def ds_wall(self):
        return self.measure(WALL)


@dataclass(frozen=True)
class PoiseuilleSpaces:
    mesh: object
    velocity: object
    pressure: object
    log_conformation: object
    devss_gradient: object
    devss_mixed: object
    pressure_correction: object


def create_boundary_markers(mesh):
    """Mark inlet, outlet, and both walls without floating-point equality."""

    markers = MeshFunction("size_t", mesh, mesh.topology().dim() - 1, 0)
    _Wall().mark(markers, WALL)
    _Inlet().mark(markers, INLET)
    _Outlet().mark(markers, OUTLET)
    measure = Measure("ds", domain=mesh, subdomain_data=markers)
    return PoiseuilleBoundaries(markers, measure, FacetNormal(mesh))


def create_poiseuille_spaces(mesh_level):
    """Create the unchanged CG2/CG1/CG2(3)/CG1(4) spaces on the rectangle."""

    if not isinstance(mesh_level, StructuredMeshLevel):
        raise TypeError("mesh_level must be StructuredMeshLevel")
    mesh = RectangleMesh(
        Point(DOMAIN[0][0], DOMAIN[1][0]),
        Point(DOMAIN[0][1], DOMAIN[1][1]),
        mesh_level.nx,
        mesh_level.ny,
    )
    velocity = VectorFunctionSpace(mesh, "CG", 2, dim=2)
    pressure = FunctionSpace(mesh, "CG", 1)
    log_conformation = VectorFunctionSpace(mesh, "CG", 2, dim=3)
    devss_gradient = VectorFunctionSpace(mesh, "CG", 1, dim=4)
    devss_mixed = FunctionSpace(
        mesh,
        MixedElement([velocity.ufl_element(), devss_gradient.ufl_element()]),
    )
    pressure_correction = FunctionSpace(
        mesh, MixedElement([velocity.ufl_element(), pressure.ufl_element()])
    )
    return PoiseuilleSpaces(
        mesh=mesh,
        velocity=velocity,
        pressure=pressure,
        log_conformation=log_conformation,
        devss_gradient=devss_gradient,
        devss_mixed=devss_mixed,
        pressure_correction=pressure_correction,
    )


def create_poiseuille_setup(mesh_level):
    spaces = create_poiseuille_spaces(mesh_level)
    return spaces, create_boundary_markers(spaces.mesh)


def velocity_split_bcs(velocity_subspace, boundaries, role):
    """Return ubar1=u_D or ubar2=0 on inlet and walls only."""

    if role not in ("first", "second"):
        raise ValueError("role must be first or second")
    inlet_value = (
        inlet_velocity_expression()
        if role == "first"
        else Constant((0.0, 0.0))
    )
    return (
        DirichletBC(
            velocity_subspace,
            inlet_value,
            boundaries.facet_markers,
            INLET,
        ),
        DirichletBC(
            velocity_subspace,
            Constant((0.0, 0.0)),
            boundaries.facet_markers,
            WALL,
        ),
    )


def physical_velocity_bcs(spaces, boundaries):
    return velocity_split_bcs(spaces.velocity, boundaries, "first")


def psi_inflow_bcs(spaces, boundaries, Wi):
    """Apply psi_ex on Gamma_in only; outlet and walls remain unconstrained."""

    return (
        DirichletBC(
            spaces.log_conformation,
            inlet_psi_expression(Wi),
            boundaries.facet_markers,
            INLET,
        ),
    )


def pressure_correction_bcs(spaces, boundaries):
    """Set g=0 on velocity-Dirichlet facets and delta_p=0 at the outlet."""

    mixed = spaces.pressure_correction
    return (
        DirichletBC(
            mixed.sub(0),
            Constant((0.0, 0.0)),
            boundaries.facet_markers,
            INLET,
        ),
        DirichletBC(
            mixed.sub(0),
            Constant((0.0, 0.0)),
            boundaries.facet_markers,
            WALL,
        ),
        DirichletBC(
            mixed.sub(1),
            Constant(0.0),
            boundaries.facet_markers,
            OUTLET,
        ),
    )


def pressure_outlet_bc(spaces, boundaries):
    return DirichletBC(
        spaces.pressure,
        Constant(0.0),
        boundaries.facet_markers,
        OUTLET,
    )


def max_bc_error(function, boundary_condition):
    values = function.vector().get_local()
    prescribed = boundary_condition.get_boundary_values()
    return max(
        [abs(values[index] - value) for index, value in prescribed.items()]
        or [0.0]
    )


def velocity_boundary_errors(function, spaces, boundaries):
    inlet, wall = physical_velocity_bcs(spaces, boundaries)
    return max_bc_error(function, inlet), max_bc_error(function, wall)


def psi_inlet_error(function, spaces, boundaries, Wi):
    return max_bc_error(function, psi_inflow_bcs(spaces, boundaries, Wi)[0])


def pressure_outlet_error(function, spaces, boundaries):
    return max_bc_error(function, pressure_outlet_bc(spaces, boundaries))
