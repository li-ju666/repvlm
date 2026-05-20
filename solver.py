import math
from typing import Callable, Optional, Sequence, Tuple, Union

import torch
from flow_matching.solver.solver import Solver
from flow_matching.utils import ModelWrapper, gradient
from flow_matching.utils.manifolds import Manifold, geodesic
from torch import Tensor

try:
    from tqdm import tqdm

    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False


class RiemannianODESolver(Solver):
    r"""Riemannian ODE solver
    Initialize the ``RiemannianODESolver``.

    Args:
        manifold (Manifold): the manifold to solve on.
        velocity_model (ModelWrapper): a velocity field model receiving :math:`(x,t)`
            and returning :math:`u_t(x)` which is assumed to lie on the tangent plane at `x`.
    """

    def __init__(self, manifold: Manifold, velocity_model: ModelWrapper):
        super().__init__()
        self.manifold = manifold
        self.velocity_model = velocity_model

    def sample(
        self,
        x_init: Tensor,
        step_size: float,
        projx: bool = True,
        proju: bool = True,
        method: str = "euler",
        time_grid: Tensor = torch.tensor([0.0, 1.0]),
        return_intermediates: bool = False,
        verbose: bool = False,
        enable_grad: bool = False,
        **model_extras,
    ) -> Tensor:
        r"""Solve the ODE with the `velocity_field` on the manifold.

        Args:
            x_init (Tensor): initial conditions (e.g., source samples :math:`X_0 \sim p`).
            step_size (float): The step size.
            projx (bool): Whether to project the point onto the manifold at each step. Defaults to True.
            proju (bool): Whether to project the vector field onto the tangent plane at each step. Defaults to True.
            method (str): One of ["euler", "midpoint", "rk4"]. Defaults to "euler".
            time_grid (Tensor, optional): The process is solved in the interval [min(time_grid, max(time_grid)] and if step_size is None then time discretization is set by the time grid. Defaults to torch.tensor([0.0,1.0]).
            return_intermediates (bool, optional): If True then return intermediate time steps according to time_grid. Defaults to False.
            verbose (bool, optional): Whether to print progress bars. Defaults to False.
            enable_grad (bool, optional): Whether to compute gradients during sampling. Defaults to False.
            **model_extras: Additional input for the model.

        Returns:
            Tensor: The sampled sequence. Defaults to returning samples at :math:`t=1`.

        Raises:
            ImportError: To run in verbose mode, tqdm must be installed.
        """
        step_fns = {
            "euler": _euler_step,
            "midpoint": _midpoint_step,
            "rk4": _rk4_step,
        }
        assert method in step_fns.keys(), f"Unknown method {method}"
        step_fn = step_fns[method]

        def velocity_func(x, t):
            return self.velocity_model(x=x, t=t, **model_extras)

        # --- Factor this out.
        time_grid = torch.sort(time_grid.to(device=x_init.device)).values

        if step_size is None:
            # If step_size is None then set the t discretization to time_grid.
            t_discretization = time_grid
            n_steps = len(time_grid) - 1
        else:
            # If step_size is float then t discretization is uniform with step size set by step_size.
            t_init = time_grid[0].item()
            t_final = time_grid[-1].item()
            assert (t_final - t_init) > step_size, (
                f"Time interval [min(time_grid), max(time_grid)] must be larger than step_size. Got a time interval [{t_init}, {t_final}] and step_size {step_size}."
            )

            n_steps = math.ceil((t_final - t_init) / step_size)
            t_discretization = torch.tensor(
                [step_size * i for i in range(n_steps)] + [t_final],
                device=x_init.device,
            )
        # ---
        t0s = t_discretization[:-1]

        if verbose:
            if not TQDM_AVAILABLE:
                raise ImportError(
                    "tqdm is required for verbose mode. Please install it."
                )
            t0s = tqdm(t0s)

        if return_intermediates:
            xts = []
            i_ret = 0

        with torch.set_grad_enabled(enable_grad):
            xt = x_init
            for t0, t1 in zip(t0s, t_discretization[1:]):
                dt = t1 - t0
                xt_next = step_fn(
                    velocity_func,
                    xt,
                    t0,
                    dt,
                    manifold=self.manifold,
                    projx=projx,
                    proju=proju,
                )
                if return_intermediates:
                    while (
                        i_ret < len(time_grid)
                        and t0 <= time_grid[i_ret]
                        and time_grid[i_ret] <= t1
                    ):
                        xts.append(
                            interp(self.manifold, xt, xt_next, t0, t1, time_grid[i_ret])
                        )
                        i_ret += 1
                xt = xt_next

        if return_intermediates:
            return torch.stack(xts, dim=0)
        else:
            return xt

    def compute_likelihood(
        self,
        x_1: Tensor,
        log_p0: Callable[[Tensor], Tensor],
        step_size: Optional[float] = None,
        method: str = "euler",
        atol: float = 1e-5,
        rtol: float = 1e-5,
        time_grid: Tensor = torch.tensor([1.0, 0.0]),
        return_intermediates: bool = False,
        exact_divergence: bool = False,
        enable_grad: bool = False,
        num_hutchinson_samples: int = 5,
        **model_extras,
    ) -> Union[Tuple[Tensor, Tensor], Tuple[Sequence[Tensor], Tensor]]:
        r"""Compute log-likelihood via the continuity equation on the manifold.

        Solves the reverse ODE from t=1 to t=0 using manifold-aware integration.
        At each step, states are projected back onto the manifold and velocities
        are projected onto the tangent space, preventing drift away from S^{d-1}.

        The log-density evolves according to:
            log p_1(z|c) = log p_0(z_0) - int_0^1 div_{S^{d-1}}(v_t) dt

        Args:
            x_1 (Tensor): target sample (e.g., samples X_1 ~ p_1).
            log_p0 (Callable[[Tensor], Tensor]): Log probability function of the
                source distribution.
            step_size (Optional[float]): The step size for fixed-step methods.
                If None, derived from time_grid.
            method (str): Integration method. One of ["euler", "midpoint"].
                Defaults to "euler".
            atol (float): Not used (kept for API compatibility).
            rtol (float): Not used (kept for API compatibility).
            time_grid (Tensor): Must start at 1.0 and end at 0.0.
                Defaults to torch.tensor([1.0, 0.0]).
            return_intermediates (bool): If True, return intermediate states.
                Defaults to False.
            exact_divergence (bool): Whether to compute exact divergence (costly)
                or use the Hutchinson estimator. Defaults to False.
            enable_grad (bool): Whether to enable outer gradient computation.
                Defaults to False.
            num_hutchinson_samples (int): Number of random vectors for the
                Hutchinson trace estimator. More samples reduce variance.
                Defaults to 1.
            **model_extras: Additional input for the model.

        Returns:
            Tuple of (final_state, log_likelihood) or
            (list_of_states, log_likelihood) if return_intermediates=True.
        """
        assert time_grid[0] == 1.0 and time_grid[-1] == 0.0, (
            f"Time grid must start at 1.0 and end at 0.0. Got {time_grid}"
        )
        assert method in ("euler", "midpoint"), (
            f"Unknown method {method}. Must be one of ['euler', 'midpoint']."
        )

        time_grid = time_grid.to(device=x_1.device)
        batch_size = x_1.shape[0]

        # Build the time discretization (reverse: from time_grid[0] down to time_grid[-1])
        if step_size is not None:
            t_start = time_grid[0].item()
            t_end = time_grid[-1].item()
            n_steps = math.ceil(abs(t_start - t_end) / step_size)
            # Descending from t_start to t_end (typically 1.0 -> 0.0)
            t_discretization = torch.linspace(
                t_start, t_end, n_steps + 1, device=x_1.device
            )
        else:
            # Use the provided time_grid directly (must be descending)
            t_discretization = time_grid

        # Fix random projection vectors for Hutchinson estimator
        if not exact_divergence:
            # Rademacher random vectors (entries in {-1, +1})
            z_probes = [
                torch.randint(0, 2, x_1.shape, device=x_1.device, dtype=x_1.dtype)
                * 2.0
                - 1.0
                for _ in range(num_hutchinson_samples)
            ]

        # Initialize
        xt = self.manifold.projx(x_1.clone())
        log_det = torch.zeros(batch_size, device=x_1.device)

        if return_intermediates:
            intermediates = [xt.clone()]

        def velocity_and_divergence(x, t_scalar):
            """Compute tangent velocity and divergence at (x, t_scalar).

            Returns (ut_detached, div). Always runs in an inner grad-enabled
            scope so it works regardless of the outer enable_grad setting.
            """
            with torch.enable_grad():
                x_grad = x.detach().requires_grad_(True)
                t_batch = torch.full(
                    (batch_size,), float(t_scalar), device=x_1.device
                )
                u = self.velocity_model(x=x_grad, t=t_batch, **model_extras)
                # Project to tangent space: required for the divergence identity
                # div_{S^{d-1}}(v) = div_{R^d}(P v) to hold.
                u = self.manifold.proju(x_grad, u)

                if exact_divergence:
                    d = torch.zeros(batch_size, device=x_1.device)
                    u_flat = u.flatten(start_dim=1)
                    for i in range(u_flat.shape[1]):
                        g = gradient(u_flat[:, i], x_grad, create_graph=False)
                        d = d + g.flatten(start_dim=1)[:, i]
                else:
                    d = torch.zeros(batch_size, device=x_1.device)
                    for k, z in enumerate(z_probes):
                        z_tan = self.manifold.proju(x_grad, z)
                        u_dot_z = torch.einsum(
                            "bi,bi->b",
                            u.flatten(start_dim=1),
                            z_tan.flatten(start_dim=1),
                        )
                        retain = k < len(z_probes) - 1
                        grad_u_dot_z = torch.autograd.grad(
                            u_dot_z, x_grad,
                            grad_outputs=torch.ones_like(u_dot_z),
                            retain_graph=retain,
                        )[0]
                        d_sample = torch.einsum(
                            "bi,bi->b",
                            grad_u_dot_z.flatten(start_dim=1),
                            z_tan.flatten(start_dim=1),
                        )
                        d = d + d_sample
                    d = d / num_hutchinson_samples

            return u.detach(), d.detach()

        with torch.set_grad_enabled(enable_grad):
            for t_curr, t_next in zip(t_discretization[:-1], t_discretization[1:]):
                dt = t_next - t_curr  # negative since we go from 1 -> 0

                # Ensure xt is on the manifold
                xt = self.manifold.projx(xt)

                # Velocity + divergence at the start of the step
                ut, div = velocity_and_divergence(xt, t_curr.item())

                if method == "midpoint":
                    # Take a half-step using the start velocity to find the midpoint
                    xt_mid = self.manifold.projx(xt + 0.5 * dt * ut)

                    # Recompute velocity AND divergence at the midpoint so both
                    # the state update and the likelihood integral are 2nd-order.
                    t_mid_val = (t_curr + 0.5 * dt).item()
                    ut_mid, div_mid = velocity_and_divergence(xt_mid, t_mid_val)

                    # Full step using midpoint quantities
                    xt = xt + dt * ut_mid
                    log_det = log_det + div_mid * dt  # dt negative => correct sign
                else:
                    # Euler step
                    xt = xt + dt * ut
                    log_det = log_det + div * dt  # dt negative => correct sign

                # Project back onto the manifold after the step
                xt = self.manifold.projx(xt)

                if return_intermediates:
                    intermediates.append(xt.clone())

        # Compute source log probability
        x_source = self.manifold.projx(xt)
        source_log_p = log_p0(x_source)

        # log p_1(x) = log p_0(x_0) + log_det
        # where log_det = -integral of divergence (sign handled by negative dt)
        log_likelihood = source_log_p + log_det

        if return_intermediates:
            return intermediates, log_likelihood
        else:
            return x_source, log_likelihood


def interp(manifold, xt, xt_next, t, t_next, t_ret):
    return geodesic(manifold, xt, xt_next)(
        (t_ret - t) / (t_next - t).reshape(1)
    ).reshape_as(xt)


def _euler_step(
    velocity_model: Callable,
    xt: Tensor,
    t0: Tensor,
    dt: Tensor,
    manifold: Manifold,
    projx: bool = True,
    proju: bool = True,
) -> Tensor:
    r"""Perform an Euler step on a manifold.

    Args:
        velocity_model (Callable): the velocity model
        xt (Tensor): tensor containing the state at time t0
        t0 (Tensor): the time at which this step is taken
        dt (Tensor): the step size
        manifold (Manifold): a manifold object
        projx (bool, optional): whether to project the state onto the manifold. Defaults to True.
        proju (bool, optional): whether to project the velocity onto the tangent plane. Defaults to True.

    Returns:
        Tensor: tensor containing the state after the step
    """
    velocity_fn = lambda x, t: (
        manifold.proju(x, velocity_model(x, t)) if proju else velocity_model(x, t)
    )
    projx_fn = lambda x: manifold.projx(x) if projx else x

    vt = velocity_fn(xt, t0)

    xt = xt + dt * vt

    return projx_fn(xt)


def _midpoint_step(
    velocity_model: Callable,
    xt: Tensor,
    t0: Tensor,
    dt: Tensor,
    manifold: Manifold,
    projx: bool = True,
    proju: bool = True,
) -> Tensor:
    r"""Perform a midpoint step on a manifold.

    Args:
        velocity_model (Callable): the velocity model
        xt (Tensor): tensor containing the state at time t0
        t0 (Tensor): the time at which this step is taken
        dt (Tensor): the step size
        manifold (Manifold): a manifold object
        projx (bool, optional): whether to project the state onto the manifold. Defaults to True.
        proju (bool, optional): whether to project the velocity onto the tangent plane. Defaults to True.

    Returns:
        Tensor: tensor containing the state after the step
    """
    velocity_fn = lambda x, t: (
        manifold.proju(x, velocity_model(x, t)) if proju else velocity_model(x, t)
    )
    projx_fn = lambda x: manifold.projx(x) if projx else x

    half_dt = 0.5 * dt
    vt = velocity_fn(xt, t0)
    x_mid = xt + half_dt * vt
    x_mid = projx_fn(x_mid)

    xt = xt + dt * velocity_fn(x_mid, t0 + half_dt)

    return projx_fn(xt)


def _rk4_step(
    velocity_model: Callable,
    xt: Tensor,
    t0: Tensor,
    dt: Tensor,
    manifold: Manifold,
    projx: bool = True,
    proju: bool = True,
) -> Tensor:
    r"""Perform an RK4 step on a manifold.

    Args:
        velocity_model (Callable): the velocity model
        xt (Tensor): tensor containing the state at time t0
        t0 (Tensor): the time at which this step is taken
        dt (Tensor): the step size
        manifold (Manifold): a manifold object
        projx (bool, optional): whether to project the state onto the manifold. Defaults to True.
        proju (bool, optional): whether to project the velocity onto the tangent plane. Defaults to True.

    Returns:
        Tensor: tensor containing the state after the step
    """
    velocity_fn = lambda x, t: (
        manifold.proju(x, velocity_model(x, t)) if proju else velocity_model(x, t)
    )
    projx_fn = lambda x: manifold.projx(x) if projx else x

    k1 = velocity_fn(xt, t0)
    k2 = velocity_fn(projx_fn(xt + dt * k1 / 3), t0 + dt / 3)
    k3 = velocity_fn(projx_fn(xt + dt * (k2 - k1 / 3)), t0 + dt * 2 / 3)
    k4 = velocity_fn(projx_fn(xt + dt * (k1 - k2 + k3)), t0 + dt)

    return projx_fn(xt + (k1 + 3 * (k2 + k3) + k4) * dt * 0.125)