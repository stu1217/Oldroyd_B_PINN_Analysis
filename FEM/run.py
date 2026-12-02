"""Reproduce the M3 Poiseuille run at Wi_code=1 (Wi_H=0.1) through t=2."""

from datetime import datetime
from math import isclose
from pathlib import Path
from uuid import uuid4

from dolfin import LogLevel, set_log_level

from case import M3, case_parameters, create_poiseuille_setup
from output import save_final_state, validate_time_grid
from stepper import (
    advance_poiseuille_one_step,
    build_steady_initialized_guess,
    finite_state,
)


def main():
    set_log_level(LogLevel.ERROR)
    parameters = case_parameters()
    steps = validate_time_grid(parameters)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = (
        Path(__file__).resolve().parent / "results"
        / f"M3_Wi{parameters.Wi:g}_T{parameters.T:g}_{stamp}_{uuid4().hex[:8]}"
    )
    output.mkdir(parents=True, exist_ok=False)
    print(
        f"{M3.name}: Wi={parameters.Wi:g}, dt={parameters.delta_t:g}, "
        f"T={parameters.T:g}, steps={steps}, "
        f"eta_s={parameters.eta_s:g}, eta_p={parameters.eta_p:g}\n"
        f"Output: {output}",
        flush=True,
    )

    spaces, boundaries = create_poiseuille_setup(M3)
    state = build_steady_initialized_guess(spaces, parameters).state
    for step in range(1, steps + 1):
        state = advance_poiseuille_one_step(spaces, parameters, boundaries, state).state_np1
        if step == 1 or step % 100 == 0 or step == steps:
            print(f"step={state.step}/{steps}, t={state.time:.6f}", flush=True)

    if state.step != steps or not isclose(state.time, parameters.T, rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError("The solve did not reach the requested terminal layer")
    if not finite_state(state):
        raise FloatingPointError("The terminal state contains NaN or Inf")
    checkpoint = save_final_state(spaces, parameters, state, output)
    print(f"Saved terminal state: {checkpoint}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
