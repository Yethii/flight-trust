# %% [markdown]
# # Does JEPA help on real flights?
#
# An unofficial test of the idea in *SkyJEPA: Learning Long-Horizon World Models for Zero-Shot Sim-to-Real Control of
# Quadrotors* ([arXiv 2606.23444v2](https://arxiv.org/abs/2606.23444v2)). The authors have not released their code, so
# this is written from the paper and cannot be checked against theirs. It is not a reproduction of their results.
#
# **The question.** SkyJEPA first learns to predict its own latent states (JEPA), then learns a probe that turns the
# latents into forces for a simple physics integrator. Does the JEPA stage help, compared with the same network and the
# same training budget without it?
#
# **Two tests**
#
# | | Real flights | Simulated flights |
# | --- | --- | --- |
# | Source | [NeuroBEM](https://rpg.ifi.uzh.ch/neuro_bem/Readme.html): 75 minutes of fast indoor flight | made here, from the paper's description |
# | Vehicles | one | 500, all different |
# | New at test time | flights | vehicles |
# | Can show | whether it works on real aerodynamics | whether it adapts to an unknown vehicle |
# | Cannot show | adapting to a new vehicle | anything about real flight |
#
# **How to run:** Runtime → Change runtime type → A100 or L4 GPU, then Runtime → Run all. When Google Drive asks for
# access, tick every box. Wait for **READY TO LEAVE**, then keep the tab open and the computer awake. If Colab
# disconnects, choose Run all again and it continues from Drive.

# %% [markdown]
# ## What is compared
#
# All learned models have the same encoders, GRU and starting weights, and draw their training windows from the same random
# sequence. Each gets 34,000 updates in total, except the untrained control.
#
# | Model | Training |
# | --- | --- |
# | **SkyJEPA** | JEPA for 24,000 updates, then only the probe for 10,000 |
# | **Reconstruction + probe** | the paper's closest rival: the first stage rebuilds the state instead of predicting latents |
# | **Untrained encoder + probe** | a control: the encoders and GRU keep their random starting weights, and only the probe learns, for 10,000. If SkyJEPA is no better than this, its first stage taught it nothing useful |
# | **Direct + probe** | everything end to end on the state error, no first stage |
# | **JEPA start** | JEPA for 12,000, then everything end to end for 22,000 (our addition) |
# | **Predictive** | no physics: predicts the change in state and feeds it back |
#
# Physics without neural networks: a standard model, and on real flights also a regression on 66 terms and a version
# corrected by the last 0.5 s of flight. On simulated flights, the vehicle's numbers are fitted to the last 0.5 s.
#
# **Decided before any full-size run (22 December 2026)**
#
# - The main number is the position error (RMSE) on the validation flights, 0.5 s ahead for real flights and 1 s ahead for
#   simulated ones. The real horizon is shorter because our physics models, tested before any training, already lose the
#   real drone's attitude after 0.5 s (about 45° RMSE): its measured motor speeds explain less than half of its turning.
# - Four comparisons count: SkyJEPA against Direct, against Reconstruction and against the untrained control, and JEPA
#   start against Direct.
# - Each gets an interval that covers both the choice of flights (or vehicles) and the training seed, widened because
#   there are four. A difference below 5% counts as no meaningful difference.
# - The test flights stay locked. They are used once, after everything else is final.
#
# ## Choices the paper does not settle, and known departures
#
# | Item | Paper | Here |
# | --- | --- | --- |
# | Kernel size and latent size | not stated; "about 9K" parameters | 5 and 16, which give 9,104 |
# | Last layer of the state encoder | not stated | linear, so latents can be negative |
# | SIGReg scale | Eq. 10 to 12 have no batch factor | multiplied by 2,048, as in the [LeJEPA code](https://github.com/rbalestr-lab/lejepa). In our short trials the latents collapsed without it |
# | SIGReg weight | 0.02; Eq. 9 sums over latent dimensions | 0.02. The LeJEPA code averages over dimensions instead, which equals a weight of 0.32 here. The variant `LeJEPA balance` uses that |
# | Training length | 50 epochs, and a schedule of 24,000 updates; an epoch is not defined | the 24,000-update schedule |
# | Position input | position is part of the state | measured from the last state of each window, for every model |
# | Kept weights | not stated | the best of ten checks on validation windows, for every stage of every model |
# | Actions | motor forces, resampled with splines | the average force over each 0.05 s |
# | Probe | an MLP; width and schedule not stated | 3 layers, width 64; Adam, 1e-3 to 1e-5 |
# | Predictive baseline | details not stated | trained on 20-step rollouts; its rotations stay valid by construction |

# %%
# Part 1 of 10: settings
import base64, hashlib, io, json, math, os, re, shutil, subprocess, sys, time, zipfile
import torch, torch.nn as nn, torch.nn.functional as F

VERSION = "real-1"   # stored with every result; results of different versions never mix
G = 9.81
DT = 0.05            # s: one model step, 20 Hz (paper Sec. V-B)
H, T = 10, 20        # history steps and training rollout steps (Sec. V-C)
MARKS = (0.25, 0.5, 1, 2)                 # seconds ahead that are reported
MAIN = {"real": 0.5, "simulated": 1}      # the one that counts

PRESETS = {
    "quick": dict(domains=40, flights=5, warmup=8, cosine=40, probe=20, batch=64),
    "full": dict(domains=500, flights=40, warmup=4000, cosine=20000, probe=10000, batch=2048),
}

# %% [markdown]
# ## 1. The simulator
#
# A rigid body with linear drag and first-order motor lag, as the paper describes. The state has 18 numbers: position,
# velocity, rotation matrix (column by column) and body rates. The action is four motor forces.
#
# $$\dot v = c_T \Big(\sum_i s_i\Big) r_z - R\,\mathrm{diag}(c_D)\,R^\top v - g e_3,\qquad
# \dot\omega = c_\omega \odot \mathrm{mix}(s) + \gamma \odot (\omega_y\omega_z,\ \omega_z\omega_x,\ \omega_x\omega_y),\qquad
# \dot s = (u - s)/\tau$$

# %%
# Part 2 of 10: the simulator
M_NOM, ARM = 1.3, 0.17                                   # kg (Sec. V-A); m, Flightmare
J_NOM = (0.01408875, 0.01408875, 0.021915833)            # kg m^2: m l^2 / 12 * (4.5, 4.5, 7), Flightmare's rule
KAPPA, F_MAX = 0.016, 12.75                              # yaw torque per newton (m), Flightmare; N per motor (thrust-to-weight 4:1)
MIX = torch.tensor([[-1., -1, 1, 1], [-1, 1, 1, -1], [1, -1, 1, -1]])     # roll, pitch, yaw signs; motors front-right, rear-right, rear-left, front-left


def lumped(m, J, kf, km, D, tau):
    """(B, 11): c_T, c_wx, c_wy, c_wz, c_Dx, c_Dy, c_Dz, tau, gamma_x, gamma_y, gamma_z. kf and km are factors of nominal."""
    a = ARM / math.sqrt(2)
    Jx, Jy, Jz = J.unbind(-1)
    return torch.stack([kf / m, a * kf / Jx, a * kf / Jy, KAPPA * km / Jz, *(D / m[:, None]).unbind(-1), tau,
                        (Jy - Jz) / Jx, (Jz - Jx) / Jy, (Jx - Jy) / Jz], -1)


def turn_rate(x):
    """dR/dt = R [w]x, column by column (B, 9)."""
    rx, ry, rz = x[:, 6:9], x[:, 9:12], x[:, 12:15]
    wx, wy, wz = x[:, 15:16], x[:, 16:17], x[:, 17:18]
    return torch.cat([wz * ry - wy * rz, wx * rz - wz * rx, wy * rx - wx * ry], -1)


def deriv(x, s, L):
    """Time derivative of the 18-number state for motor forces s (B, 4), in commanded newtons."""
    v, w = x[:, 3:6], x[:, 15:18]
    drag = sum(L[:, 4 + i, None] * (x[:, 6 + 3 * i:9 + 3 * i] * v).sum(-1, keepdim=True) * x[:, 6 + 3 * i:9 + 3 * i] for i in range(3))
    dv = L[:, :1] * s.sum(-1, keepdim=True) * x[:, 12:15] - drag
    dv = torch.cat([dv[:, :2], dv[:, 2:] - G], -1)
    wx, wy, wz = w[:, :1], w[:, 1:2], w[:, 2:]
    dw = L[:, 1:4] * (s @ MIX.to(s).T) + L[:, 8:11] * torch.cat([wy * wz, wz * wx, wx * wy], -1)
    return torch.cat([v, dv, turn_rate(x), dw], -1)


def orthonormalise(x):
    """One Newton step of R towards the nearest rotation matrix: R (3 I - R^T R) / 2."""
    C = x[:, 6:15].reshape(-1, 3, 3)                                  # rows are the columns of R
    C = 1.5 * C - 0.5 * (C @ C.transpose(1, 2)) @ C
    return torch.cat([x[:, :6], C.reshape(-1, 9), x[:, 15:]], -1)


def rk4(f0, f_half, f_full, x, h):
    """One Runge-Kutta step. The three functions give dx/dt at the start, middle and end of the step."""
    k1 = f0(x)
    k2 = f_half(x + h / 2 * k1)
    k3 = f_half(x + h / 2 * k2)
    k4 = f_full(x + h * k3)
    return orthonormalise(x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4))


def advance(x, s, u, L, dt, substeps):
    """Hold command u for dt. Motor lag is exact; the rigid body uses RK4. Returns (x, s)."""
    h = dt / substeps
    half, full = torch.exp(-0.5 * h / L[:, 7:8]), torch.exp(-h / L[:, 7:8])
    for _ in range(substeps):
        s_half, s_full = u + (s - u) * half, u + (s - u) * full
        x = rk4(lambda y: deriv(y, s, L), lambda y: deriv(y, s_half, L), lambda y: deriv(y, s_full, L), x, h)
        s = s_full
    return x, s


def sample_vehicles(n, gen, device="cpu"):
    """Table I: mass, thrust and torque coefficients +-50%, inertia +-30%, motor lag 0.01 to 0.1 s, drag 0.1 to 0.5 (read as N s/m).
    Inertias that no solid body can have (one axis larger than the sum of the other two) are drawn again."""
    r = lambda lo, hi, *shape: lo + (hi - lo) * torch.rand(n, *shape, generator=gen)
    J = torch.tensor(J_NOM) * r(.7, 1.3, 3)
    while (bad := 2 * J.amax(1) > J.sum(1)).any():
        J = torch.where(bad[:, None], torch.tensor(J_NOM) * r(.7, 1.3, 3), J)
    p = dict(m=M_NOM * r(.5, 1.5), J=J, kf=r(.5, 1.5), km=r(.5, 1.5), D=r(.1, .5, 3), tau=r(.01, .1))
    return {k: v.to(device) for k, v in p.items()}


def nominal_lumped(n, device="cpu"):
    one = torch.ones(n, device=device)
    return lumped(M_NOM * one, torch.tensor(J_NOM, device=device).expand(n, 3), one, one, 0.3 * one[:, None].expand(n, 3), 0.055 * one)

# %% [markdown]
# ## 2. Simulated flights
#
# Paths come from the paper's Gaussian process: each axis is a sum of three periodic kernels with the stated length
# scales and periods. The paper gives no amplitude or time unit, so each path gets an amplitude of 1 to 5 m and is sped up
# 1 to 3 times, within 10 m/s and 10 m/s². A controller flies each path at 100 Hz on a vehicle it knows only roughly.
# The paper uses NMPC and MPPI instead.
#
# **Two test sets.** *Logged* uses the commands the controller really sent, averaged over each step. They contain its
# reactions to what happened later, so this is prediction after the fact. *What if* starts from the same moments but holds
# each command for the whole step and adds a random change to it. That is the question a planning controller asks.

# %%
# Part 3 of 10: simulated flights
PERIODS = torch.tensor([[37., 61, 13], [17, 23, 52], [19, 29, 53]])       # s, per axis (Sec. V-B)
LENGTHS = torch.tensor([1.3, 3.0, 4.0])
N_HARM = 7           # cosines per kernel; the rest add less than 1e-7


def kernel_weights():
    """Weight of each cosine in each kernel, (3, N_HARM + 1), from
    exp(-2 sin^2(pi t / p) / l^2) = e^-z [I_0(z) + 2 sum_j I_j(z) cos(2 pi j t / p)], with z = 1 / l^2 and Bessel functions I_j."""
    z = (1 / LENGTHS**2).double()
    bessel = torch.stack([sum((z / 2) ** (2 * i + j) / float(math.factorial(i) * math.factorial(i + j)) for i in range(9)) for j in range(N_HARM + 1)], -1)
    return torch.exp(-z)[:, None] * bessel * torch.tensor([1.] + [2.] * N_HARM)


def reference_paths(n, times, gen):
    """Position, velocity and acceleration (n, len(times), 3) of n random paths."""
    weight = kernel_weights()
    omega = 2 * math.pi * torch.arange(N_HARM + 1.) / PERIODS[..., None]                     # (3 axes, 3 kernels, harmonics)
    a, b = (torch.randn(n, 3, 3, N_HARM + 1, generator=gen) * weight.sqrt().float() for _ in range(2))
    amp, speed = 1 + 4 * torch.rand(n, 1, 1, generator=gen), 1 + 2 * torch.rand(n, 1, 1, generator=gen)
    phase = omega[None, ..., None] * (speed * times)[:, None, :, :].unsqueeze(2)             # (n, 3, 3, harmonics, times)
    c, s = torch.cos(phase), torch.sin(phase)
    a, b, om = a[..., None], b[..., None], omega[None, ..., None]
    pos = (a * c + b * s).sum((2, 3)).transpose(1, 2) * amp
    vel = (om * (b * c - a * s)).sum((2, 3)).transpose(1, 2) * amp * speed
    acc = (-om**2 * (a * c + b * s)).sum((2, 3)).transpose(1, 2) * amp * speed**2
    shrink = torch.minimum(10 / vel.norm(dim=-1).amax(1).clamp(min=1e-6), 10 / acc.norm(dim=-1).amax(1).clamp(min=1e-6)).clamp(max=1)[:, None, None]
    pos = pos - pos[:, :1]
    return pos * shrink, vel * shrink, acc * shrink


def frame(z, yaw):
    """Rotation matrix (B, 3, 3), columns = body axes, with body z along z and heading yaw."""
    z = F.normalize(z, dim=-1)
    head = torch.stack([torch.cos(yaw), torch.sin(yaw), torch.zeros_like(yaw)], -1)
    y = F.normalize(torch.linalg.cross(z, head), dim=-1)
    return torch.stack([torch.linalg.cross(y, z), y, z], -1)


@torch.no_grad()
def fly(p, gen, seconds=10.0, device="cpu"):
    """Fly one random path per vehicle row of p. Returns 20 Hz states (n, 201, 18), average commands (n, 200, 4), motor forces (n, 201, 4), tracking error (n,)."""
    n, dt, every = len(p["m"]), 0.01, round(DT / 0.01)
    steps = round(seconds / dt)
    sizes = [len(c) for c in torch.arange(n).split(250)]                             # small pieces, to keep memory low
    ref = [torch.cat(r).to(device) for r in zip(*[reference_paths(m, dt * torch.arange(steps + 1.), gen) for m in sizes])]
    rnd = lambda *shape: torch.rand(n, *shape, generator=gen).to(device)
    jitter = lambda *shape: 0.7 * (1.3 / 0.7) ** rnd(*shape)
    yaw0, yaw_rate = 2 * math.pi * rnd(), rnd() - 0.5
    kp, kv, ki = 3.0 * jitter(1), 2.5 * jitter(1), 0.5
    kR, kw = jitter(1) * torch.tensor([60., 60, 20], device=device), jitter(1) * torch.tensor([15., 15, 8], device=device)
    hover = (p["kf"] / p["m"] * M_NOM * (0.9 + 0.2 * rnd()))[:, None]                 # estimated thrust per command, relative to nominal
    noise_std, rho = 0.5 * rnd(1), math.exp(-dt / 0.05)                               # N; motor noise with a 50 ms memory
    L = lumped(**p)
    a = ARM / math.sqrt(2)
    alloc = torch.linalg.inv(torch.cat([torch.ones(1, 4), MIX * torch.tensor([[a], [a], [KAPPA]])])).to(device)
    J = torch.tensor(J_NOM, device=device)
    R = frame(ref[2][:, 0] + torch.tensor([0, 0, G], device=device), yaw0)
    x = torch.cat([ref[0][:, 0] + 0.2 * (rnd(3) - 0.5), ref[1][:, 0] + 0.4 * (rnd(3) - 0.5), R.transpose(1, 2).reshape(n, 9), rnd(3) - 0.5], -1)
    s = (M_NOM * G / 4 / hover).expand(n, 4).clone().clamp(0, F_MAX)
    integral, ou, held, miss = torch.zeros(n, 3, device=device), torch.zeros(n, 4, device=device), 0, 0
    X, U, S = [x], [], [s]
    for k in range(steps):
        p_r, v_r, a_r = (r[:, k] for r in ref)
        e = p_r - x[:, :3]
        integral = (integral + e * dt).clamp(-3, 3)
        a_cmd = a_r + (kp * e).clamp(-8, 8) + kv * (v_r - x[:, 3:6]) + ki * integral
        lateral = a_cmd[:, :2] * (12 / a_cmd[:, :2].norm(dim=-1, keepdim=True).clamp(min=12))
        thrust_vec = torch.cat([lateral, (a_cmd[:, 2:] + G).clamp(min=3.0)], -1)
        R = x[:, 6:15].reshape(n, 3, 3).transpose(1, 2)
        Rd = frame(thrust_vec, yaw0 + yaw_rate * k * dt)
        E = Rd.transpose(1, 2) @ R - R.transpose(1, 2) @ Rd
        e_R = 0.5 * torch.stack([E[:, 2, 1], E[:, 0, 2], E[:, 1, 0]], -1)
        alpha = -kR * e_R - kw * x[:, 15:18]
        force = M_NOM * (thrust_vec * R[:, :, 2]).sum(-1, keepdim=True) / hover
        ou = rho * ou + math.sqrt(1 - rho**2) * noise_std * torch.randn(n, 4, generator=gen).to(device)
        u = (torch.cat([force, J * alpha], -1) @ alloc.T + ou).clamp(0, F_MAX)
        x, s = advance(x, s, u, L, dt, 2)
        held, miss = held + u / every, miss + e.norm(dim=-1) / steps
        if (k + 1) % every == 0:
            X.append(x); U.append(held); S.append(s)
            held = 0
    return torch.stack(X, 1), torch.stack(U, 1), torch.stack(S, 1), miss


def pick(rows, starts, stride, steps):
    """rows[start + stride * (0 .. steps - 1)] for every start: (B, steps, ...)."""
    return rows[starts[:, None] + stride * torch.arange(steps, device=starts.device)]


@torch.no_grad()
def simulated_data(cfg, seed=0, device="cpu", chunk=5000, log=print):
    """All simulated flights as one table of rows, the windows to train on, and the validation and test sets. Split 80/10/10 by vehicle."""
    gen = torch.Generator().manual_seed(seed)
    n = cfg["domains"]
    veh = sample_vehicles(n, gen)
    dom = torch.arange(n).repeat_interleave(cfg["flights"])
    dom = dom[torch.randperm(len(dom), generator=gen)]
    parts = [fly({k: v[d].to(device) for k, v in veh.items()}, gen, device=device) for d in dom.split(chunk)]
    X, U, S, miss = (torch.cat(z) for z in zip(*parts))
    ok = (torch.isfinite(X).all(-1).all(-1) & (X[..., 15:18].norm(dim=-1).amax(1) < 30) & (X[..., 3:6].norm(dim=-1).amax(1) < 30)).cpu()
    N, horizon = X.shape[1], 60
    n_tr, n_va = round(0.8 * n), round(0.1 * n)                     # vehicles are random draws, so take them in order
    split = {"train": ok & (dom < n_tr), "val": ok & (dom >= n_tr) & (dom < n_tr + n_va), "test": ok & (dom >= n_tr + n_va)}
    log(f"{len(X)} simulated flights of {n} vehicles, {int((~ok).sum())} dropped; per split " + str({k: int(v.sum()) for k, v in split.items()})
        + f"; median speed {X[..., 3:6].norm(dim=-1).median():.2f} m/s, median tracking error {miss.median():.2f} m")
    L = lumped(**veh)[dom].to(device)
    X, U, S = X.flatten(0, 1), torch.cat([U, torch.full_like(U[:, :1], float("nan"))], 1).flatten(0, 1), S.flatten(0, 1)

    def windows(which, first):
        f = torch.nonzero(split[which])[:, 0]
        return (f[:, None] * N + first).flatten(), dom[f].repeat_interleave(len(first))
    starts, group = windows("train", torch.arange(N - (H + T) + 1))
    sets = {}
    for which in ("val", "test"):
        k, g = windows(which, torch.linspace(0, N - (H + horizon), 3).round().long())
        k = k.to(device)
        x, u, l, s0 = pick(X, k, 1, H + horizon), pick(U, k, 1, H - 1 + horizon), L[k // N], S[k + H - 1]
        sets[which] = {"logged": dict(X=x, U=u, L=l, S=s0, group=g)}
        change = 0.6 * torch.randn(len(k), horizon, 4, generator=gen).to(device)              # N, as the paper's largest MPPI noise entry
        u2 = torch.cat([u[:, :H - 1], (u[:, H - 1:] + change).clamp(0, F_MAX)], 1)
        y, s, out = x[:, H - 1], s0, []
        for j in range(horizon):
            y, s = advance(y, s, u2[:, H - 1 + j], l, DT, 10)
            out.append(y)
        sets[which]["what if"] = dict(X=torch.cat([x[:, :H], torch.stack(out, 1)], 1), U=u2, L=l, S=s0, group=g)
    return dict(kind="simulated", X=X, U=U, S=S, L=L, flight_rows=N, stride=1, mass=M_NOM, starts=starts, group=group, sets=sets)

# %% [markdown]
# ## 3. Real flights
#
# [NeuroBEM](https://rpg.ifi.uzh.ch/neuro_bem/Readme.html) (Bauersfeld and others, RSS 2021): one racing quadrotor in a
# hall with motion capture, up to about 18 m/s, 400 samples per second.
#
# - **Actions are measured motor speeds,** turned into forces with one number fitted on the training flights. A
#   controller would only know its commands, so this is prediction after the fact.
# - **The states were smoothed by the authors using samples from before and after each moment.** The last history state may
#   therefore contain a trace of the near future. That is the same for every method here.
# - **Test:** the 13 flight segments that [later work](https://github.com/RCL-NUS/NeuroMHE) lists as the original test set.
#   All other segments of those recordings are left out completely.
# - **Validation:** every sixth remaining recording. The rest is for training.
# - Many recordings repeat the same path at another speed, so a new flight is not always a new manoeuvre.
# - **A network can also learn the habits of the autopilot,** such as levelling out after a turn. That helps here and would
#   not help a planner that wants to try something else. Real recordings cannot separate the two; the *what if* set of the
#   simulated flights can.

# %%
# Part 4 of 10: real flights
REAL_URL = "https://download.ifi.uzh.ch/rpg/NeuroBEM/processed_data.zip"
REAL_SHA256 = "a3e2e83d156b48a95c346c4fd9b3ded0b62781331dc613f1cb9ab285be2b36a8"
REAL_MASS = 0.772                                                          # kg, the dataset's readme
REAL_TEST = ["2021-02-18-13-44-23_seg_2", "2021-02-18-16-53-35_seg_2", "2021-02-18-17-03-20_seg_2", "2021-02-18-17-19-08_seg_2",
             "2021-02-18-17-26-00_seg_1", "2021-02-18-18-08-45_seg_1", "2021-02-23-10-48-03_seg_2", "2021-02-23-11-41-38_seg_3",
             "2021-02-23-14-21-48_seg_3", "2021-02-23-17-27-24_seg_2", "2021-02-23-19-45-06_seg_2", "2021-02-23-22-26-25_seg_2",
             "2021-02-23-22-54-17_seg_1"]
COLUMNS = ["t", "ang acc x", "ang acc y", "ang acc z", "ang vel x", "ang vel y", "ang vel z", "quat x", "quat y", "quat z", "quat w",
           "acc x", "acc y", "acc z", "vel x", "vel y", "vel z", "pos x", "pos y", "pos z", "mot 1", "mot 2", "mot 3", "mot 4"]
STRIDE = 20                                                                # rows per model step: 400 Hz to 20 Hz


def fetch_real(path, log=print):
    """Download the dataset once and check that it is the exact file this notebook was written for."""
    if not os.path.exists(path):
        import urllib.request
        log("downloading 657 MB of real flights")
        urllib.request.urlretrieve(REAL_URL, path + ".tmp")
        os.replace(path + ".tmp", path)
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 24):
            h.update(block)
    if h.hexdigest() != REAL_SHA256:
        raise RuntimeError("the downloaded flights are not the expected file")
    return path


def real_split(names):
    """{segment: split}. Recordings with a test segment give nothing to training or validation."""
    recording = lambda n: n.split("_seg_")[0]
    held = {recording(n) for n in REAL_TEST}
    rest = sorted({recording(n) for n in names} - held)
    val = set(rest[3::6])
    return {n: "test" if n in REAL_TEST else "unused" if recording(n) in held else "val" if recording(n) in val else "train" for n in names}


def quaternion_columns(q):
    """Columns of the body-to-world rotation (B, 9) from quaternions x, y, z, w."""
    x, y, z, w = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w),
                        2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w),
                        2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)], -1)


def real_data(path, log=print):
    """The real flights in the same form as simulated_data. Extra rows for the physics regressions: measured accelerations."""
    import pandas as pd
    z = zipfile.ZipFile(path)
    names = {m.group(1): m.group(0) for f in z.namelist() if (m := re.fullmatch(r"processed_data/merged_(.*_seg_\d+)\.csv", f))}
    split = real_split(names)
    assert set(REAL_TEST) <= set(names)
    groups = {r: i for i, r in enumerate(sorted({n.split("_seg_")[0] for n in names}))}
    X, U, A, start, where, horizon, base = [], [], [], {k: [] for k in ("train", "val", "test")}, {k: [] for k in ("train", "val", "test")}, 40, 0
    label_rows, label_group, seconds = [], [], {k: 0.0 for k in ("train", "val", "test", "unused")}
    for name in sorted(names):
        which = split[name]
        d = torch.from_numpy(pd.read_csv(io.BytesIO(z.read(names[name])))[COLUMNS].to_numpy())
        seconds[which] += len(d) / 400
        if which == "unused":
            continue
        cuts = [0] + (torch.nonzero(d[1:, 0] - d[:-1, 0] > 0.003)[:, 0] + 1).tolist() + [len(d)]      # never step over a gap in time
        for a, b in zip(cuts, cuts[1:]):
            e, n = d[a:b], b - a
            if n < 2 * STRIDE:
                continue
            C = quaternion_columns(e[:, 7:11])
            v = (C.unflatten(-1, (3, 3)) * e[:, 14:17, None]).sum(1)                                   # body to world
            f = e[:, [21, 20, 22, 23]] ** 2 / 1e6                                                      # front-right, rear-right, rear-left, front-left
            total = torch.cat([torch.zeros(1, 4, dtype=f.dtype), ((f[1:] + f[:-1]) / 2).cumsum(0)])
            u = torch.full((n, 4), float("nan"), dtype=f.dtype)
            u[:n - STRIDE] = (total[STRIDE:] - total[:-STRIDE]) / STRIDE                               # average over the next 0.05 s
            X.append(torch.cat([e[:, 17:20], v, C, e[:, 4:7]], -1)); U.append(u); A.append(torch.cat([e[:, 11:14], e[:, 1:4], f], -1))
            length = STRIDE * ((H + (T if which == "train" else horizon)) - 1)
            k = torch.arange(0, max(0, n - length), 1 if which == "train" else 10 * STRIDE)
            start[which].append(base + k)
            where[which].append(torch.full_like(k, groups[name.split("_seg_")[0]]))
            if which == "train":
                label_rows.append(base + torch.arange(0, n, 4))
                label_group.append(torch.full_like(label_rows[-1], groups[name.split("_seg_")[0]]))
            base += n
    X, U, A, label_rows = torch.cat(X), torch.cat(U), torch.cat(A), torch.cat(label_rows)
    F_tot = A[label_rows, 6:].sum(-1)
    k_f = REAL_MASS * float((F_tot * A[label_rows, 2]).sum() / (F_tot**2).sum())                       # N per (1000 rad/s)^2, training flights only
    U, A[:, 6:] = U * k_f, A[:, 6:] * k_f
    start, where = ({k: torch.cat(v) for k, v in q.items()} for q in (start, where))
    log("real flights: " + ", ".join(f"{k} {v / 60:.1f} min" for k, v in seconds.items()) + "; recordings per split "
        + str({k: len(v.unique()) for k, v in where.items()}) + f"; {k_f:.3f} N per motor at 1000 rad/s")
    sets = {w: {"logged": dict(X=pick(X, start[w], STRIDE, H + horizon).float(), U=pick(U, start[w], STRIDE, H - 1 + horizon).float(), group=where[w])} for w in ("val", "test")}
    return dict(kind="real", X=X.float(), U=U.float(), labels=A[label_rows].float(), label_rows=label_rows, label_group=torch.cat(label_group), stride=STRIDE, mass=REAL_MASS,
                starts=start["train"], group=where["train"], sets=sets)

# %% [markdown]
# ## 4. The networks
#
# **Stage 1.** Two small temporal convolution networks turn the last 10 states and the last 10 actions into a latent state
# and a latent action. A GRU rolls the latent state forward. JEPA pulls each predicted latent towards the encoding of the
# real future (Eq. 9), and SIGReg keeps the latents spread out like a unit Gaussian (Eq. 10 to 13).
#
# **Stage 2.** The probe reads each predicted latent and outputs a correction to the acceleration and a 3×4 matrix that
# turns motor forces into angular acceleration. A simple integrator then produces the states (Eq. 14 to 17).

# %%
# Part 5 of 10: the networks
class TCN(nn.Module):
    """Causal temporal convolutions with residual blocks (Bai et al. 2018, without weight norm or dropout). Reads (B, C, time); returns the last step."""
    def __init__(self, c_in, channels, kernel=5):
        super().__init__()
        self.blocks, self.kernel = nn.ModuleList(), kernel
        for i, c in enumerate(channels):
            self.blocks.append(nn.ModuleList([nn.Conv1d(c_in, c, kernel, dilation=2**i), nn.Conv1d(c, c, kernel, dilation=2**i),
                                              nn.Conv1d(c_in, c, 1) if c_in != c else nn.Identity()]))
            c_in = c

    def forward(self, x):
        for i, (c1, c2, skip) in enumerate(self.blocks):
            pad = (self.kernel - 1) * 2**i
            y = F.relu(c2(F.pad(F.relu(c1(F.pad(x, (pad, 0)))), (pad, 0))))
            x = F.relu(y + skip(x))
        return x[..., -1]


class Backbone(nn.Module):
    """The two encoders and the GRU, shared by every learned model here."""
    def __init__(self, stats, latent=16):
        super().__init__()
        for k in ("x_mean", "x_std", "u_mean", "u_std", "rel_std", "move_std"):
            self.register_buffer(k, stats[k])
        self.enc_x, self.enc_u = TCN(18, [8, 8, 16]), TCN(4, [4, 4, 8])
        self.to_latent, self.gru = nn.Linear(16, latent), nn.GRUCell(latent + 8, 24)

    def encode_x(self, X):
        """Latent state at every step from H - 1 on. Position is measured from the last state of each window."""
        w = X.unfold(1, H, 1)                                                          # (B, windows, 18, H)
        w = torch.cat([(w[:, :, :3] - w[:, :, :3, -1:]) / self.rel_std[:, None], (w[:, :, 3:] - self.x_mean[3:, None]) / self.x_std[3:, None]], 2)
        return self.to_latent(self.enc_x(w.flatten(0, 1))).unflatten(0, w.shape[:2])

    def encode_u(self, U):
        w = ((U - self.u_mean) / self.u_std).unfold(1, H, 1)
        return self.enc_u(w.flatten(0, 1)).unflatten(0, w.shape[:2])


class WorldModel(Backbone):
    """X (B, >= H, 18) are true states, U (B, H - 1 + K, 4) the actions up to the last predicted move."""
    def __init__(self, stats, latent=16):
        super().__init__(stats, latent)
        self.head = nn.Linear(24, latent)

    def rollout(self, X, U):
        z, s = self.encode_u(U), self.encode_x(X[:, :H])[:, 0]
        h, out = s.new_zeros(len(s), 24), []
        for k in range(z.shape[1]):
            h = self.gru(torch.cat([s, z[:, k]], -1), h)
            s = self.head(h)
            out.append(s)
        return torch.stack(out, 1)                                                     # predicted latents of steps 1 .. K


def sigreg(S, gen, projections=64, knots=17, scale=2048):
    """SIGReg on latents S (B, K, D), one test per rollout step, averaged. Follows the LeJEPA reference code,
    with its batch-size factor fixed at the paper's 2,048 so that a small trial batch behaves the same."""
    t = torch.linspace(0, 3, knots, device=S.device)
    phi = torch.exp(-t**2 / 2)
    w = torch.full((knots,), 2 * 3 / (knots - 1), device=S.device)
    w[[0, -1]] /= 2
    A = F.normalize(torch.randn(S.shape[-1], projections, generator=gen, device=S.device), dim=0)
    xt = (S @ A)[..., None] * t
    err = (xt.cos().mean(0) - phi) ** 2 + xt.sin().mean(0) ** 2
    return (err @ (w * phi)).mean() * scale


def so3_exp(phi):
    """Rotation matrices exp([phi]x) for phi (B, 3)."""
    th2 = (phi**2).sum(-1)[..., None, None]
    th = (th2 + 1e-12).sqrt()
    x, y, z = phi.unbind(-1)
    o = torch.zeros_like(x)
    K = torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).unflatten(-1, (3, 3))
    return torch.eye(3, device=phi.device) + torch.sin(th) / th * K + (1 - torch.cos(th)) / (th2 + 1e-12) * (K @ K)


def rotate(columns, phi):
    """R exp([phi]x), with R and the result stored column by column (B, 9)."""
    return (columns.unflatten(-1, (3, 3)).transpose(1, 2) @ so3_exp(phi)).transpose(1, 2).flatten(1)


def euler_step(x, u, dv, K, mass):
    """Eq. 15 and 16: one 0.05 s step from state x with motor forces u, correction dv (B, 3) and matrix K (B, 3, 4)."""
    v, w = x[:, 3:6], x[:, 15:18]
    acc = u.sum(-1, keepdim=True) / mass * x[:, 12:15] + dv - torch.tensor([0, 0, G], device=x.device)
    return torch.cat([x[:, :3] + v * DT, v + acc * DT, rotate(x[:, 6:15], w * DT), w + (K @ u[..., None])[..., 0] * DT], -1)


class Probe(nn.Module):
    """Eq. 14: latent -> (dv, K), then the integrator. Outputs are scaled by data statistics, not by vehicle parameters."""
    def __init__(self, stats, d_in=16):
        super().__init__()
        for k in ("dv_scale", "K_scale", "mass"):
            self.register_buffer(k, stats[k])
        self.net = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 15))

    def integrate(self, latents, x, U):
        o = self.net(latents)
        dv, K = o[..., :3] * self.dv_scale, (o[..., 3:] * self.K_scale.repeat_interleave(4)).unflatten(-1, (3, 4))
        out = []
        for k in range(latents.shape[1]):
            x = euler_step(x, U[:, k], dv[:, k], K[:, k], self.mass)
            out.append(x)
        return torch.stack(out, 1)


class Probed(nn.Module):
    """A world model with a physics-inspired probe. With frozen=True, only the probe learns."""
    def __init__(self, stats, frozen):
        super().__init__()
        self.world, self.probe, self.frozen = WorldModel(stats), Probe(stats), frozen

    def forward(self, X, U):
        if self.frozen:
            with torch.no_grad():
                s = self.world.rollout(X, U)
        else:
            s = self.world.rollout(X, U)
        return self.probe.integrate(s, X[:, H - 1], U[:, H - 1:])


class Predictive(Backbone):
    """Autoregressive: predicts the change in position, velocity, rotation and body rates, and feeds the new state back in."""
    def __init__(self, stats):
        super().__init__(stats)
        self.head = nn.Linear(24, 12)

    def forward(self, X, U):
        z, hist = self.encode_u(U), X[:, :H]
        h, out = X.new_zeros(len(X), 24), []
        for k in range(z.shape[1]):
            h = self.gru(torch.cat([self.encode_x(hist)[:, 0], z[:, k]], -1), h)
            d, x = self.head(h) * self.move_std, hist[:, -1]
            x = torch.cat([x[:, :6] + d[:, :6], rotate(x[:, 6:15], d[:, 6:9]), x[:, 15:] + d[:, 9:]], -1)
            hist = torch.cat([hist[:, 1:], x[:, None]], 1)
            out.append(x)
        return torch.stack(out, 1)


class Decoder(nn.Module):
    """Used only to train the reconstruction model: latent -> normalised state."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 18))

    def forward(self, s):
        return self.net(s)

# %% [markdown]
# ## 5. Training
#
# Adam with weight decay 1e-5, gradients clipped at 0.5, batches of 2,048, and the paper's learning rate for full training:
# up to 5e-3 over 4,000 updates, then down to 1e-4. *JEPA start* uses the same shape at half length for its first stage.
# Its second stage peaks at 2e-3, so that it does not erase the first.

# %%
# Part 6 of 10: training
VARIANTS = {
    "main": {},
    "little data": dict(share=0.2),
    "LeJEPA balance": dict(lam=0.32, only=("SkyJEPA", "JEPA start")),
}
LEARNED = ["SkyJEPA", "Reconstruction + probe", "Untrained encoder + probe", "Direct + probe", "JEPA start", "Predictive"]


def smaller(data, share):
    """The same data with only a share of the training vehicles or recordings (at least 3), spread evenly over the list."""
    if share == 1:
        return data
    ids = data["group"].unique()
    keep = torch.isin(data["group"], ids[torch.linspace(0, len(ids) - 1, max(3, round(share * len(ids)))).round().long()])
    return {**data, "starts": data["starts"][keep.to(data["starts"].device)], "group": data["group"][keep]}


def batch_of(data, starts, steps):
    """States (B, H + steps, 18) and actions (B, H - 1 + steps, 4) from first rows."""
    return pick(data["X"], starts, data["stride"], H + steps), pick(data["U"], starts, data["stride"], H - 1 + steps)


def statistics(data, n=20000):
    """Means and scales from training windows only."""
    gen = torch.Generator().manual_seed(0)
    X, U = batch_of(data, data["starts"][torch.randint(len(data["starts"]), (n,), generator=gen)], T)
    d, C = X[:, 1:] - X[:, :-1], X[..., 6:15].unflatten(-1, (3, 3))
    E = C[:, :-1] @ C[:, 1:].transpose(-1, -2)                                         # R_k^T R_(k+1)
    turn = 0.5 * torch.stack([E[..., 2, 1] - E[..., 1, 2], E[..., 0, 2] - E[..., 2, 0], E[..., 1, 0] - E[..., 0, 1]], -1)
    acc = d[..., 3:6] / DT - U.sum(-1, keepdim=True) / data["mass"] * X[:, :-1, 12:15] + torch.tensor([0, 0, G], device=X.device)
    flat = lambda z: z.flatten(0, 1)
    return dict(x_mean=flat(X).mean(0), x_std=flat(X).std(0), u_mean=flat(U).mean(0), u_std=flat(U).std(0), rel_std=flat(X[:, H - 1:, :3] - X[:, :1 - H, :3]).std(0),
                move_std=flat(torch.cat([d[..., :6], turn, d[..., 15:]], -1)).std(0), dv_scale=flat(acc).std(0),
                K_scale=flat(d[..., 15:18] / DT).std(0) / flat(U - U.mean(-1, keepdim=True)).std(), mass=torch.tensor(data["mass"], device=X.device))


def rate(k, warmup, cosine, peak, last):
    """Learning rate of update k: a straight rise to peak, then a cosine down to last."""
    if k < warmup:
        return peak * (k + 1) / warmup
    return last + 0.5 * (peak - last) * (1 + math.cos(math.pi * min(1, (k - warmup) / cosine)))


def state_loss(pred, X):
    """Eq. 17: squared error of the full state, summed over its 18 numbers, averaged over steps and batch."""
    return ((pred - X[:, H:]) ** 2).sum(-1).mean()


def jepa_loss(world, X, U, gen, lam):
    """Eq. 13. Targets keep their gradient, as in the paper: SIGReg, not a stop-gradient, prevents collapse."""
    pred, target = world.rollout(X, U), world.encode_x(X)[:, 1:]
    return ((pred - target) ** 2).sum(-1).mean() + lam * sigreg(pred, gen)


def reconstruction_loss(world, decoder, X, U):
    """Predicted latents must contain the future state (normalised; position measured from the last history state)."""
    target = torch.cat([(X[:, H:, :3] - X[:, H - 1:H, :3]) / world.rel_std, (X[:, H:, 3:] - world.x_mean[3:]) / world.x_std[3:]], -1)
    return ((decoder(world.rollout(X, U)) - target) ** 2).sum(-1).mean()


def fingerprint(*things):
    """A short hash of tensors, numbers and text."""
    h = hashlib.sha256()
    for t in things:
        h.update(t.detach().cpu().contiguous().numpy().tobytes() if torch.is_tensor(t) else json.dumps(t, sort_keys=True).encode())
    return h.hexdigest()[:16]


def save_file(obj, path):
    """Write to a temporary name, then rename, so a cut during the save cannot spoil the old file."""
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def beat():
    """Tell the launcher that this process is alive."""
    if os.environ.get("HEARTBEAT"):
        with open(os.environ["HEARTBEAT"], "w") as fh:
            fh.write(str(time.time()))


def train(name, module, loss_fn, data, steps, batch, rates, seed, recipe, ckpt=None, save_every=300, log=print, checks=10):
    """Adam on random training windows. Checks a fixed set of validation windows `checks` times and ends with the best weights.
    loss_fn(X, U, gen) -> loss. With a ckpt path, continues from its last save, but only if that was made by the same recipe."""
    params, device = [p for p in module.parameters() if p.requires_grad], data["X"].device
    recipe = fingerprint(recipe, name, steps, batch, seed, VERSION)
    opt = torch.optim.Adam(params, lr=1e-3, weight_decay=1e-5)
    order, noise = torch.Generator(device).manual_seed(1000 + seed), torch.Generator(device).manual_seed(2000 + seed)
    held = next(iter(data["sets"]["val"].values()))                                     # the logged validation set
    pickv = torch.randperm(len(held["X"]), generator=torch.Generator().manual_seed(1))[:2048]
    Xv, Uv = held["X"][pickv][:, :H + T].to(device), held["U"][pickv][:, :H - 1 + T].to(device)
    st = dict(recipe=recipe, done=0, curve=[], best=math.inf, total=0.0)
    files = [f for f in (ckpt, f"{ckpt}.part") if ckpt and os.path.exists(f)]

    @torch.no_grad()
    def load(values):
        for p, v in zip(params, values, strict=True):
            p.copy_(v)
    if files:
        st = {**st, **torch.load(files[0], map_location="cpu", weights_only=True)}
        if st["recipe"] != recipe:
            raise RuntimeError(f"{files[0]} was made by another recipe. Move or delete that folder.")
        load(st["params"])
        if st["done"] < steps:
            opt.load_state_dict(st["opt"])
            order.set_state(st["order"]); noise.set_state(st["noise"])
        log(f"  {name}: continues from update {st['done']}/{steps}")
    starts, total, every = data["starts"].to(device), torch.tensor(st["total"], device=device), max(1, steps // checks)
    first, t0 = st["done"], time.time()
    saved = beaten = t0
    for k in range(first, steps):
        for g in opt.param_groups:
            g["lr"] = rates(k)
        X, U = batch_of(data, starts[torch.randint(len(starts), (batch,), generator=order, device=device)], T)
        loss = loss_fn(X, U, noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 0.5)
        opt.step()
        total, done, now = total + loss.detach(), k + 1, time.time()
        if done % every == 0 or done == steps:
            with torch.no_grad():
                val = loss_fn(Xv, Uv, torch.Generator(device).manual_seed(3000)).item()
            mean = total.item() / (done - (st["curve"][-1][0] if st["curve"] else 0))
            if not (math.isfinite(val) and math.isfinite(mean) and all(torch.isfinite(p).all() for p in params)):
                raise RuntimeError(f"{name}: not finite at update {done}")
            st["curve"].append((done, mean, val))
            if val < st["best"]:
                st["best"], st["best_params"] = val, [p.detach().cpu().clone() for p in params]
            total = torch.zeros((), device=device)
            log(f"  {name}: update {done:6d}/{steps}  loss {mean:.4g}  validation {val:.4g}  about {(now - t0) / (done - first) * (steps - done) / 60:.1f} min left")
        if now - beaten > 20:
            beat()
            beaten = now
        if ckpt and done < steps and now - saved >= save_every and torch.isfinite(total):
            save_file({**st, "done": done, "total": total.item(), "params": [p.detach().cpu() for p in params], "opt": opt.state_dict(),
                       "order": order.get_state(), "noise": noise.get_state()}, f"{ckpt}.part")
            saved = now
    if first < steps:
        load(st["best_params"])
        if ckpt:
            save_file({"recipe": recipe, "done": steps, "curve": st["curve"], "best": st["best"], "params": st["best_params"]}, ckpt)
            if os.path.exists(f"{ckpt}.part"):
                os.remove(f"{ckpt}.part")
    return st["curve"]


@torch.no_grad()
def latent_health(world, X, U):
    """On validation windows, 1 s ahead: spread per latent dimension (healthy: near 1), effective rank (at most 16), and the
    share of the target latents' variance that the prediction misses (0 is perfect)."""
    s, target = world.rollout(X[:, :H + T], U[:, :H - 1 + T])[:, -1], world.encode_x(X[:, :H + T])[:, -1]
    ev = torch.linalg.eigvalsh(torch.cov(s.T).cpu().double()).clamp(min=0)
    q = ev / ev.sum().clamp(min=1e-30)
    return dict(spread=s.std(0).mean().item(), rank=torch.exp(-(q * (q + 1e-30).log()).sum()).item(),
                missed=(((s - target) ** 2).sum() / ((target - target.mean(0)) ** 2).sum().clamp(min=1e-30)).item())


def train_models(data, cfg, seed=0, folder=None, share=1.0, lam=0.02, only=LEARNED, log=print):
    """The learned models of one entry: ({name: model}, curves, latent checks). Every stage is saved in folder, if given."""
    device, stats = data["X"].device, {k: v.to(data["X"].device) for k, v in data["stats"][share].items()}
    data = smaller(data, share)
    w, c, p, b = cfg["warmup"], cfg["cosine"], cfg["probe"], cfg["batch"]
    full = w + c + p
    torch.manual_seed(seed)
    seeded = Probed(stats, False).to(device).state_dict()                               # one set of starting weights for all
    models, curves, health = {}, {}, {}
    base = dict(data=data["id"], share=share, lam=lam)
    held = next(iter(data["sets"]["val"].values()))
    Xh, Uh = held["X"].to(device), held["U"].to(device)

    def new(frozen):
        m = Probed(stats, frozen).to(device)
        m.load_state_dict(seeded)
        return m

    def go(label, stage, whole, module, loss, steps, rates):
        recipe = {**base, "start": fingerprint(*whole.state_dict().values())}          # everything this stage builds on, frozen parts included
        curves[label] = train(label, module, loss, data, steps, b, rates, seed, recipe, f"{folder}/{stage}.pt" if folder else None, log=log)

    def check(name, world):
        health[name] = h = latent_health(world, Xh, Uh)
        log(f"  latents of {name}: spread {h['spread']:.3f}, effective rank {h['rank']:.1f} of 16, missed {h['missed']:.3f}"
            + ("  WARNING: collapsed" if h["spread"] < 0.1 or h["rank"] < 2 else ""))
    gentle = lambda n: lambda k: rate(k, 0, n, 1e-3, 1e-5)
    state = lambda m: lambda X, U, g: state_loss(m(X, U), X)
    jepa = lambda m: lambda X, U, g: jepa_loss(m.world, X, U, g, lam)
    if "SkyJEPA" in only:
        m = models["SkyJEPA"] = new(True)
        go("SkyJEPA, stage 1", "sky_world", m, m.world, jepa(m), w + c, lambda k: rate(k, w, c, 5e-3, 1e-4))
        check("SkyJEPA", m.world)
        go("SkyJEPA, stage 2", "sky_probe", m, m.probe, state(m), p, gentle(p))
    if "Reconstruction + probe" in only:
        m = models["Reconstruction + probe"] = new(True)
        torch.manual_seed(5000 + seed)
        pair = nn.ModuleList([m.world, Decoder().to(device)])
        go("Reconstruction, stage 1", "rec_world", pair, pair, lambda X, U, g: reconstruction_loss(pair[0], pair[1], X, U), w + c, lambda k: rate(k, w, c, 5e-3, 1e-4))
        go("Reconstruction, stage 2", "rec_probe", m, m.probe, state(m), p, gentle(p))
    if "Untrained encoder + probe" in only:
        m = models["Untrained encoder + probe"] = new(True)
        go("Untrained, probe", "untrained_probe", m, m.probe, state(m), p, gentle(p))
    if "Direct + probe" in only:
        m = models["Direct + probe"] = new(False)
        go("Direct", "direct", m, m, state(m), full, lambda k: rate(k, w, c + p, 5e-3, 1e-4))
    if "JEPA start" in only:
        m = models["JEPA start"] = new(False)
        w1, c1 = w // 2, c // 2
        go("JEPA start, stage 1", "start_world", m, m.world, jepa(m), w1 + c1, lambda k: rate(k, w1, c1, 5e-3, 1e-4))
        check("JEPA start", m.world)
        rest = full - w1 - c1
        go("JEPA start, stage 2", "start_all", m, m, state(m), rest, lambda k: rate(k, w1 // 2, rest - w1 // 2, 2e-3, 1e-4))
    if "Predictive" in only:
        m = models["Predictive"] = Predictive(stats).to(device)
        m.load_state_dict({k[6:]: v for k, v in seeded.items() if k.startswith("world.") and "head" not in k}, strict=False)
        go("Predictive", "predictive", m, m, state(m), full, lambda k: rate(k, w, c + p, 5e-3, 1e-4))
    for m in models.values():
        m.eval()
    return models, curves, health

# %% [markdown]
# ## 6. Physics without neural networks
#
# **Real flights**
#
# - *Standard physics:* thrust, linear drag, motor torques, rotational damping and gyroscopic terms. Its 17 numbers come
#   from the measured accelerations of the training flights, by least squares.
# - *Regression physics:* the same six accelerations from all 66 terms up to second order in airspeed, body rates, thrust
#   and motor differences. This is in the spirit of the dataset paper's PolyFit baseline.
# - *Regression + recent flight:* adds the average miss over the last 0.5 s, shrunk by a factor learned on training flights.
#
# **Simulated flights**
#
# - *Nominal physics:* the simulator's equations with the nominal vehicle's numbers.
# - *Fitted physics:* nine vehicle numbers and four starting motor forces, fitted to the last 0.5 s. It also knows how
#   those numbers vary over the training vehicles, and how large the errors of the true numbers are. This is a best case:
#   its equations are the simulator's own.
# - *True parameters:* told the real numbers and motor forces.
#
# *Constant velocity* is the simplest possible guess: keep the velocity and the spin rate.

# %%
# Part 7 of 10: physics without neural networks
N_FIT = 9            # fitted vehicle numbers


def complete(theta, tau_floor=0.005):
    """Lumped vector (B, 11) from nine logs: c_T, three c_w, three c_D, tau and km / kf. The last only sets the gyroscopic terms."""
    q = theta.exp()
    Jx, Jy, Jz = (ARM / math.sqrt(2)) / q[:, 1], (ARM / math.sqrt(2)) / q[:, 2], KAPPA * q[:, 8] / q[:, 3]       # inertia over kf
    return torch.cat([q[:, :7], q[:, 7:8].clamp(min=tau_floor), torch.stack([(Jy - Jz) / Jx, (Jz - Jx) / Jy, (Jx - Jy) / Jz], -1)], -1)


def fit_logs(L):
    """The nine logs of a true lumped vector: the inverse of complete()."""
    a = ARM / math.sqrt(2)
    ratio = (a / L[:, 2] - L[:, 8] * a / L[:, 1]) * L[:, 3] / KAPPA                    # Jz = Jy - gamma_x Jx
    return torch.cat([L[:, :8], ratio[:, None]], -1).log()


def motor_history(s0, U, tau):
    """Motor force at every step boundary: (B, K + 1, 4) from s0 (B, 4) and commands U (B, K, 4)."""
    keep, s = torch.exp(-DT / tau), [s0]
    for k in range(U.shape[1]):
        s.append(U[:, k] + (s[-1] - U[:, k]) * keep)
    return torch.stack(s, 1)


def one_step_miss(L, s0, X, U):
    """Velocity and body-rate error (B, H - 1, 6) of predicting each history state from the true one before it."""
    B, K = U.shape[:2]
    s = motor_history(s0, U, L[:, 7:8])[:, :-1]
    pred, _ = advance(X[:, :-1].flatten(0, 1), s.flatten(0, 1), U.flatten(0, 1), L.repeat_interleave(K, 0), DT, 5)
    e = (pred - X[:, 1:].flatten(0, 1)).unflatten(0, (B, K))
    return torch.cat([e[..., 3:6], e[..., 15:18]], -1)


def fit_prior(data, n=2000):
    """From training vehicles only: mean and spread of the nine logs, and the one-step miss of the true parameters."""
    N = data["flight_rows"]
    k = data["starts"][torch.randint(len(data["starts"]), (n,), generator=torch.Generator().manual_seed(0))].to(data["X"].device)
    theta = fit_logs(data["L"][torch.unique(data["starts"] // N).to(data["L"].device)].double())
    miss = one_step_miss(data["L"][k // N].double(), data["S"][k].double(), pick(data["X"], k, 1, H).double(), pick(data["U"], k, 1, H - 1).double())
    return dict(mean=theta.mean(0), std=theta.std(0), sigma=miss.flatten(0, 1).pow(2).mean(0).sqrt())


@torch.no_grad()
def fit_physics(X, U, prior, iters=8, h=1e-4):
    """Maximum a posteriori fit by damped Gauss-Newton. X (B, H, 18) and U (B, H - 1, 4) are the history only."""
    X, U = X.double(), U.double()
    B, n = len(X), N_FIT + 4
    mean = torch.cat([prior["mean"].expand(B, N_FIT), U[:, 0]], -1)
    prec = torch.cat([prior["std"] ** -2, torch.full((4,), 1 / 1.0**2, dtype=torch.float64, device=X.device)])   # motor start: +-1 N
    residual = lambda q: (one_step_miss(complete(q[:, :N_FIT]), q[:, N_FIT:], X, U) / prior["sigma"]).flatten(1)
    cost = lambda q, r: (r**2).sum(-1) + ((q - mean) ** 2 * prec).sum(-1)
    q, lam = mean.clone(), torch.full((B,), 1e-3, dtype=torch.float64, device=X.device)
    r = residual(q)
    c = cost(q, r)
    for _ in range(iters):
        cols = []
        for j in range(n):
            d = torch.zeros(n, dtype=torch.float64, device=X.device)
            d[j] = h
            cols.append((residual(q + d) - residual(q - d)) / (2 * h))
        Jac = torch.stack(cols, -1)
        A = Jac.transpose(1, 2) @ Jac + torch.diag(prec)
        g = (Jac.transpose(1, 2) @ r[..., None])[..., 0] + prec * (q - mean)
        step = torch.linalg.solve(A + torch.diag_embed(lam[:, None] * A.diagonal(dim1=1, dim2=2)), g)
        q_new = q - step.clamp(-1, 1)
        r_new = residual(q_new)
        c_new = cost(q_new, r_new)
        better = c_new < c                                                             # NaN counts as worse
        q, r, c = torch.where(better[:, None], q_new, q), torch.where(better[:, None], r_new, r), torch.where(better, c_new, c)
        lam = torch.where(better, lam / 5, lam * 10)
    L = complete(q[:, :N_FIT])
    return L, motor_history(q[:, N_FIT:], U, L[:, 7:8])[:, -1]


@torch.no_grad()
def physics_rollout(L, s, x, U):
    out = []
    for k in range(U.shape[1]):
        x, s = advance(x, s, U[:, k], L, DT, 5)
        out.append(x)
    return torch.stack(out, 1)


def body(x, v):
    """World vector v (B, 3) in body axes: R^T v."""
    return (x[:, 6:15].unflatten(-1, (3, 3)) * v[:, None]).sum(-1)


def world(x, v):
    """Body vector v (B, 3) in world axes: R v."""
    return (x[:, 6:15].unflatten(-1, (3, 3)) * v[..., None]).sum(1)


def signals(vb, w, f):
    """The ten inputs of the regressions: airspeed in body axes, body rates, total force, and the roll, pitch and yaw motor differences."""
    return torch.cat([vb, w, f.sum(-1, keepdim=True), f @ MIX.to(f).T], -1)


def standard_terms(q):
    """For each of the six accelerations (force per mass x, y, z; angular x, y, z), its own physical terms."""
    vx, vy, vz, wx, wy, wz, f, mx, my, mz = q.unbind(-1)
    one = torch.ones_like(vx)
    return [torch.stack(c, -1) for c in ([vx], [vy], [f, vz], [mx, wx, vy, wy * wz, one], [my, wy, vx, wz * wx, one], [mz, wz, wx * wy])]


def all_terms(q):
    """All 66 products up to second order, the same for each of the six accelerations."""
    one = torch.ones_like(q[:, :1])
    i, j = torch.triu_indices(10, 10, device=q.device)
    return [torch.cat([one, q, q[:, i] * q[:, j]], -1)] * 6


class Regression:
    """Six accelerations as weighted sums of terms, fitted to measured accelerations of the training flights by ridge regression."""
    def __init__(self, terms, x, labels, ridge=1e-4):
        q = signals(body(x, x[:, 3:6]), x[:, 15:18], labels[:, 6:]).double()
        self.terms, self.lo, self.hi, self.scale = terms, q.amin(0), q.amax(0), q.std(0)
        self.coef = []
        for i, A in enumerate(terms(q / self.scale)):
            M = A.T @ A
            self.coef.append(torch.linalg.solve(M + ridge * len(A) * torch.diag((M.diagonal() / len(A)).clamp(min=1e-12)), A.T @ labels[:, i].double()))

    def accelerations(self, x, f):
        """(B, 6) in body axes. Inputs are kept inside the range seen in training, so the squares cannot run away."""
        q = signals(body(x, x[:, 3:6]), x[:, 15:18], f).clamp(self.lo, self.hi)
        return torch.stack([A @ c for A, c in zip(self.terms(q / self.scale), self.coef)], -1)

    def rollout(self, x, U, extra=0.0, substeps=5):
        """States (B, K, 18) from x (B, 18), holding each action for one step. extra (B, 6) is added to the accelerations."""
        x, out = x.double(), []
        for k in range(U.shape[1]):
            f = U[:, k].double()

            def d(y):
                a = self.accelerations(y, f) + extra
                return torch.cat([y[:, 3:6], world(y, a[:, :3]) - torch.tensor([0, 0, G], dtype=y.dtype, device=y.device), turn_rate(y), a[:, 3:]], -1)
            for _ in range(substeps):
                x = rk4(d, d, d, x, DT / substeps)
            out.append(x)
        return torch.stack(out, 1)

    def recent_miss(self, X, U):
        """Average acceleration error (B, 6), body axes, of one-step predictions along the true states X (B, K + 1, 18)."""
        B, K = U.shape[:2]
        x0, x1 = X[:, :-1].flatten(0, 1).double(), X[:, 1:].flatten(0, 1).double()
        pred = self.rollout(x0, U.flatten(0, 1)[:, None])[:, 0]
        return torch.cat([body(x0, x1[:, 3:6] - pred[:, 3:6]), x1[:, 15:18] - pred[:, 15:18]], -1).unflatten(0, (B, K)).mean(1) / DT

    def learn_shrink(self, data, n=4000):
        """How much of the last 0.5 s of error to expect in the next 0.5 s: one factor per axis, from training windows."""
        k = data["starts"][torch.randint(len(data["starts"]), (n,), generator=torch.Generator().manual_seed(0))]
        X, U = batch_of(data, k.to(data["X"].device), T)
        past, after = self.recent_miss(X[:, :H], U[:, :H - 1]), self.recent_miss(X[:, H - 1:2 * H], U[:, H - 1:2 * H - 1])
        self.shrink = ((past * after).sum(0) / (past**2).sum(0)).clamp(0, 1)


def constant_velocity(X, U):
    x, out = X[:, H - 1].double(), []
    for k in range(U.shape[1] - (H - 1)):
        x = torch.cat([x[:, :3] + x[:, 3:6] * DT, x[:, 3:6], rotate(x[:, 6:15], x[:, 15:] * DT), x[:, 15:]], -1)
        out.append(x)
    return torch.stack(out, 1)


def physics_methods(data):
    """{name: function(set of windows) -> predicted states}, tuned on data's training part only. Only "True parameters" reads L and S."""
    after = lambda w: (w["X"][:, H - 1].double(), w["U"][:, H - 1:].double())
    out = {"Constant velocity": lambda w: constant_velocity(w["X"], w["U"])}
    if data["kind"] == "real":
        keep = torch.isin(data["label_group"], data["group"].unique())
        x, labels = data["X"][data["label_rows"][keep]], data["labels"][keep.to(data["labels"].device)]
        standard, regression = Regression(standard_terms, x, labels), Regression(all_terms, x, labels)
        regression.learn_shrink(data)
        out["Standard physics"] = lambda w: standard.rollout(*after(w))
        out["Regression physics"] = lambda w: regression.rollout(*after(w))
        out["Regression + recent flight"] = lambda w: regression.rollout(*after(w), regression.shrink * regression.recent_miss(w["X"][:, :H], w["U"][:, :H - 1]))
        return out
    prior = fit_prior(data)

    def nominal(w):
        L = nominal_lumped(len(w["X"]), w["X"].device).double()
        s = motor_history(w["U"][:, 0].double(), w["U"][:, :H - 1].double(), L[:, 7:8])[:, -1]
        return physics_rollout(L, s, *after(w))
    out["Nominal physics"] = nominal
    out["Fitted physics"] = lambda w: physics_rollout(*fit_physics(w["X"][:, :H], w["U"][:, :H - 1], prior), *after(w))
    out["True parameters"] = lambda w: physics_rollout(w["L"].double(), w["S"].double(), *after(w))
    return out

# %% [markdown]
# ## 7. Scoring
#
# Every method sees 0.5 s of flight and all the actions, never a later state. Errors are position distance and rotation
# angle (Eq. 31 to 34). A rollout that stops being finite counts as an infinite error, so it cannot be hidden in an average.

# %%
# Part 8 of 10: scoring
def pose_errors(pred, truth):
    """Position error (m) and rotation angle (deg), each (B, steps). The angle uses atan2, so small angles stay accurate."""
    pred, truth = pred.double(), truth.double()
    P, Q = (z[..., 6:15].unflatten(-1, (3, 3)) for z in (pred, truth))
    E = Q @ P.transpose(-1, -2)                                                        # R_true^T R_pred
    sin = 0.5 * torch.stack([E[..., 2, 1] - E[..., 1, 2], E[..., 0, 2] - E[..., 2, 0], E[..., 1, 0] - E[..., 0, 1]], -1).norm(dim=-1)
    cos = 0.5 * (E.diagonal(dim1=-2, dim2=-1).sum(-1) - 1)
    return (pred[..., :3] - truth[..., :3]).norm(dim=-1), torch.rad2deg(torch.atan2(sin, cos))


@torch.no_grad()
def score(methods, windows, device, chunk=1000):
    """{name: errors (2, windows, steps)}: position, then rotation. The future states are hidden from every method."""
    out = {name: [] for name in methods}
    for i in range(0, len(windows["X"]), chunk):
        w = {k: v[i:i + chunk].to(device) for k, v in windows.items() if k != "group"}
        truth = w["X"][:, H:]
        w["X"] = torch.cat([w["X"][:, :H], torch.full_like(truth, float("nan"))], 1)
        for name, f in methods.items():
            pred = f({k: v for k, v in w.items() if k in ("X", "U") or name == "True parameters"})
            bad = (~torch.isfinite(pred).all(-1)).cumsum(1) > 0                        # once lost, always lost
            pos, ang = pose_errors(pred, truth)
            out[name].append(torch.stack([pos.masked_fill(bad, math.inf), ang.masked_fill(bad, math.inf)]).float().cpu())
        beat()
    return {name: torch.cat(v, 1) for name, v in out.items()}


def at(seconds):
    return round(seconds / DT) - 1


def rmse(e):
    return e.double().pow(2).mean().sqrt().item()


def group_sums(e, group):
    """Sum of squared errors and number of windows per vehicle or recording."""
    _, g = group.unique(return_inverse=True)
    m = int(g.max()) + 1
    add = lambda v: torch.zeros(m, dtype=torch.float64).index_add_(0, g, v)
    return add(e.double() ** 2), add(torch.ones(len(e), dtype=torch.float64))


def interval(e, group, n=2000):
    """95% interval of an RMSE, resampling whole vehicles or recordings."""
    ss, c = group_sums(e, group)
    k = torch.randint(len(c), (n, len(c)), generator=torch.Generator().manual_seed(0))
    return (ss[k].sum(1) / c[k].sum(1)).sqrt().quantile(torch.tensor([.025, .975], dtype=torch.float64)).tolist()


def contrast(a, b, group, level=0.05 / 4, margin=0.05, n=4000):
    """Compare two models over seeds. a, b: lists of errors (windows,), one per seed, same windows. Returns (ratio, low, high, verdict).
    The ratio of RMSEs is averaged over seeds on a log scale. The interval resamples seeds and vehicles or recordings together."""
    if not all(torch.isfinite(e).all() for e in (*a, *b)):
        return math.nan, math.nan, math.nan, "cannot be judged: some rollouts failed"
    A, B = (torch.stack([group_sums(e, group)[0] for e in z]) for z in (a, b))           # (seeds, groups)
    ratio = math.exp(0.5 * (A.sum(1).log() - B.sum(1).log()).mean())
    if len(a) < 3:
        return ratio, math.nan, math.nan, "too few seeds to judge"
    gen = torch.Generator().manual_seed(0)
    s, g = torch.randint(len(A), (n, len(A)), generator=gen), torch.randint(A.shape[1], (n, A.shape[1]), generator=gen)
    pick2 = lambda M: M[s[:, :, None], g[:, None, :]].sum(-1).log()                      # (n, seeds)
    r = torch.exp(0.5 * (pick2(A) - pick2(B)).mean(1))
    lo, hi = r.quantile(torch.tensor([level / 2, 1 - level / 2], dtype=torch.float64)).tolist()
    verdict = ("the first is better" if hi < 1 - margin else "the second is better" if lo > 1 + margin
               else "no meaningful difference" if lo > 1 - margin and hi < 1 + margin
               else "the first is better, but perhaps by less than 5%" if hi < 1 else "the second is better, but perhaps by less than 5%" if lo > 1 else "not settled")
    return ratio, lo, hi, verdict


CONTRASTS = (("SkyJEPA", "Direct + probe"), ("SkyJEPA", "Reconstruction + probe"), ("SkyJEPA", "Untrained encoder + probe"), ("JEPA start", "Direct + probe"))


def table(errors, group):
    """Markdown: RMSE of every method, with 95% intervals for position."""
    marks = [s for s in MARKS if at(s) < next(iter(errors.values())).shape[2]]
    rows = ["| method | " + " | ".join(f"position, {s:g} s (m)" for s in marks) + " | " + " | ".join(f"rotation, {s:g} s (deg)" for s in marks) + " | failed |",
            "| --- |" + " --- |" * (2 * len(marks) + 1)]
    for name, e in errors.items():
        cells = []
        for s in marks:
            p = e[0][:, at(s)]
            cells.append(f"{rmse(p):.3g}" + (" ({:.3g} to {:.3g})".format(*interval(p, group)) if torch.isfinite(p).all() else ""))
        rows.append(f"| {name} | " + " | ".join(cells + [f"{rmse(e[1][:, at(s)]):.3g}" for s in marks]) + f" | {int(torch.isinf(e[0][:, -1]).sum())} of {e.shape[1]} |")
    return "\n".join(rows)

# %% [markdown]
# ## 8. The list of experiments
#
# Fixed on 22 December 2026, before any full-size run, from most to least important.
#
# | Test | Variant | Question | Seeds |
# | --- | --- | --- | --- |
# | real | `main` | the main question, on real flights | 5 |
# | real | `little data` | does JEPA need less data? A fifth of the training recordings | 5 |
# | real | `LeJEPA balance` | is SkyJEPA held back by its SIGReg weight? | 5 |
# | simulated | `main` | the main question, on unknown vehicles | 5 |
# | simulated | `little data` | a fifth of the training vehicles | 5 |

# %%
# Part 9 of 10: the experiments
SEEDS = 5
QUEUE = [("real", v, s) for v in ("main", "little data", "LeJEPA balance") for s in range(SEEDS)] + [("simulated", v, s) for v in ("main", "little data") for s in range(SEEDS)]


def make_log(folder):
    def log(text):
        line = time.strftime("%Y-%m-%d %H:%M:%S  ", time.gmtime()) + text              # UTC
        print(line, flush=True)
        try:
            with open(f"{folder}/log.txt", "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            pass
    return log


def entry_folder(out, kind, variant, seed):
    return f"{out}/{kind}/{variant.replace(' ', '_')}_s{seed}"


def prepare(kind, cfg, path, device, zip_path=None, log=print):
    """Make or read the flights, score the untrained methods for every data share, and save it all to one file.
    The test sets go to a separate file that nothing here opens."""
    data = simulated_data(cfg, device=device, log=log) if kind == "simulated" else real_data(fetch_real(zip_path, log), log)
    data["id"] = fingerprint(data["X"], torch.nan_to_num(data["U"]), data["starts"], data["group"], data["stride"])
    test = data["sets"].pop("test")
    save_file(test, path + ".locked_test")
    moved = {k: v.to(device) if k in ("X", "U", "S", "L", "labels") else v for k, v in data.items()}
    physics, data["stats"] = {}, {}
    for share in sorted({v.get("share", 1.0) for v in VARIANTS.values()}, reverse=True):
        methods = physics_methods(smaller(moved, share))
        data["stats"][share] = {k: v.cpu() for k, v in statistics(smaller(moved, share)).items()}      # stored, so that every GPU uses the same numbers
        physics[share] = {name: score(methods, w, device) for name, w in data["sets"]["val"].items()}
        for name, e in physics[share].items():
            log(f"{kind} flights, {name}, no neural network, {share:.0%} of the training data\n{table(e, data['sets']['val'][name]['group'])}")
    cpu = lambda v: v.cpu() if torch.is_tensor(v) else {k: cpu(u) for k, u in v.items()} if isinstance(v, dict) else v
    for k in ("S", "L", "labels", "label_rows", "label_group"):                        # only the physics methods needed these
        data.pop(k, None)
    save_file(dict(data=cpu(data), physics=physics, version=VERSION), path)


def load_prepared(path, device):
    """(data, physics scores). Row tables go to the device; window sets stay on the CPU and move in pieces."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["version"] != VERSION:
        raise RuntimeError(f"{path} was made by version {saved['version']}")
    data = {k: v.to(device) if k in ("X", "U", "starts") else v for k, v in saved["data"].items()}
    return data, saved["physics"]


def identity(kind, variant, seed, cfg, data):
    """What makes a result what it is."""
    return fingerprint(VERSION, kind, variant, {k: list(v) if isinstance(v, tuple) else v for k, v in VARIANTS[variant].items()}, seed, cfg, data["id"])


def finished(folder, who):
    """True if folder holds the complete result of exactly this entry. A result of something else is an error, never reused."""
    try:
        with open(f"{folder}/result.json") as fh:
            info = json.load(fh)
    except (OSError, ValueError):
        return False
    if info.get("identity") != who:
        raise RuntimeError(f"{folder} holds a result of another version, setting or dataset. Move that folder away.")
    return os.path.exists(f"{folder}/errors.pt")


def run_one(kind, variant, seed, data, physics, cfg, out, log):
    """Train and score one entry, unless it is already there."""
    folder, who = entry_folder(out, kind, variant, seed), identity(kind, variant, seed, cfg, data)
    if finished(folder, who):
        log(f"{kind}, {variant}, seed {seed}: already done")
        return
    os.makedirs(folder, exist_ok=True)
    log(f"{kind}, {variant}, seed {seed}: start")
    t0, device = time.time(), data["X"].device
    models, curves, health = train_models(data, cfg, seed, folder, log=log, **VARIANTS[variant])
    methods, errors = {n: (lambda w, m=m: m(w["X"], w["U"])) for n, m in models.items()}, {}
    known = physics[VARIANTS[variant].get("share", 1.0)]
    for name, w in data["sets"]["val"].items():
        errors[name] = score(methods, w, device)
        log(f"{kind}, {variant}, seed {seed}, {name}\n{table({**errors[name], **known[name]}, w['group'])}")
    save_file({"identity": who, "errors": errors}, f"{folder}/errors.pt")
    info = dict(identity=who, version=VERSION, kind=kind, variant=variant, seed=seed, config=cfg, data=data["id"], health=health, curves=curves, minutes=(time.time() - t0) / 60,
                parameters={n: sum(p.numel() for p in m.parameters()) for n, m in models.items()}, device=torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU", torch=torch.__version__)
    with open(f"{folder}/result.tmp", "w") as fh:
        json.dump(info, fh)
    os.replace(f"{folder}/result.tmp", f"{folder}/result.json")
    log(f"{kind}, {variant}, seed {seed}: done after {info['minutes']:.0f} min")


def report(out, prepared, queue):
    """Markdown: every finished entry of the list, averaged over seeds, and the four comparisons that were fixed in advance."""
    text = ["# Results on the validation flights", "", f"Version {VERSION}. Position and rotation errors are RMSE, mean ± standard deviation over seeds."]
    for kind in dict.fromkeys(k for k, _, _ in queue):
        if kind not in prepared:
            continue
        data, physics = load_prepared(prepared[kind][0], "cpu")
        cfg, main = prepared[kind][1], {}
        for variant in dict.fromkeys(v for k, v, _ in queue if k == kind):
            wanted, runs = [s for k, v, s in queue if (k, v) == (kind, variant)], {}
            for s in wanted:
                folder = entry_folder(out, kind, variant, s)
                if finished(folder, identity(kind, variant, s, cfg, data)):
                    with open(f"{folder}/result.json") as fh:
                        runs[s] = (torch.load(f"{folder}/errors.pt", weights_only=True)["errors"], json.load(fh))
            if not runs:
                continue
            if variant == "main":
                main = runs
            text += ["", f"## {kind} flights, {variant}", "", f"Seeds finished: {sorted(runs)}. " + (f"**Missing: {sorted(set(wanted) - set(runs))}.**" if len(runs) < len(wanted) else "None missing.")]
            for m in dict.fromkeys(n for _, i in runs.values() for n in i["health"]):
                h = [i["health"][m] for _, i in runs.values()]
                sick = sum(q["spread"] < 0.1 or q["rank"] < 2 for q in h)
                text.append(f"Latents of {m}, per seed: spread " + ", ".join(f"{q['spread']:.2f}" for q in h) + "; effective rank " + ", ".join(f"{q['rank']:.1f}" for q in h)
                            + (f". **{sick} of {len(h)} collapsed.**" if sick else "."))
            for name, w in data["sets"]["val"].items():
                marks = [m for m in MARKS if at(m) < w["X"].shape[1] - H]
                text += ["", f"**{name}**, {len(w['X'])} windows from {len(w['group'].unique())} " + ("vehicles" if kind == "simulated" else "recordings"), "",
                         "| method | " + " | ".join(f"position, {m:g} s (m)" for m in marks) + " | " + " | ".join(f"rotation, {m:g} s (deg)" for m in marks)
                         + f" | median position, {MAIN[kind]:g} s (m) | failed rollouts |", "| --- |" + " --- |" * (2 * len(marks) + 2)]
                learned = [n for n in LEARNED if all(n in e[name] for e, _ in runs.values())]
                for n in learned + list(physics[1.0][name]):
                    es = [e[name][n] for e, _ in runs.values()] if n in learned else [physics[VARIANTS[variant].get("share", 1.0)][name][n]]
                    middle = lambda e: e.double().median().item()
                    cells = []
                    for i, m, f in [(i, m, rmse) for i in (0, 1) for m in marks] + [(0, MAIN[kind], middle)]:
                        v = torch.tensor([f(e[i][:, at(m)]) for e in es], dtype=torch.float64)
                        cells.append(f"{v.mean():.3g}" + (f" ± {v.std():.2g}" if len(v) > 1 else ""))
                    text.append(f"| {n} | " + " | ".join(cells) + f" | {sum(int(torch.isinf(e[0][:, -1]).sum()) for e in es)} of {sum(e.shape[1] for e in es)} |")
                lines = []
                for a, b in CONTRASTS:
                    other = runs if b in learned else main if "share" not in VARIANTS[variant] else {}       # a variant without b is compared with b of the main runs
                    seeds = [s for s in runs if s in other and b in other[s][0][name]]
                    if a in learned and seeds:
                        r, lo, hi, verdict = contrast([runs[s][0][name][a][0][:, at(MAIN[kind])] for s in seeds], [other[s][0][name][b][0][:, at(MAIN[kind])] for s in seeds], w["group"])
                        lines.append(f"- {a} / {b}" + ("" if b in learned else " (main)") + f": {r:.3f}" + ("" if math.isnan(lo) else f" ({lo:.3f} to {hi:.3f})") + f": {verdict}")
                if lines:
                    text += ["", f"Position error {MAIN[kind]:g} s ahead, as a ratio (below 1: the first model is better):", *lines]
    return "\n".join(text) + "\n"

# %% [markdown]
# ## 9. Running many trainings at once
#
# Each entry runs as its own process. The notebook first measures how many of them the GPU can serve side by side. Results
# stay on this machine and are copied to Google Drive every five minutes.

# %%
# Part 10 of 10: running many trainings at once
def speed_worker(job, device):
    """Count training updates of the three kinds in turn during job["seconds"], after a common start signal."""
    data, _ = load_prepared(job["prepared"], device)
    b, stats = job["cfg"]["batch"], {k: v.to(device) for k, v in data["stats"][1.0].items()}
    jepa, direct, predictive = Probed(stats, False).to(device), Probed(stats, False).to(device), Predictive(stats).to(device)
    gen = torch.Generator(device).manual_seed(job["index"])
    kinds = [(m, torch.optim.Adam(m.parameters(), lr=1e-5), f) for m, f in (
        (jepa.world, lambda X, U: jepa_loss(jepa.world, X, U, gen, 0.02)), (direct, lambda X, U: state_loss(direct(X, U), X)), (predictive, lambda X, U: state_loss(predictive(X, U), X)))]

    def updates(n):
        for i in range(n):
            m, opt, f = kinds[i % 3]
            opt.zero_grad(set_to_none=True)
            f(*batch_of(data, data["starts"][torch.randint(len(data["starts"]), (b,), generator=gen, device=device)], T)).backward()
            opt.step()
        if device == "cuda":
            torch.cuda.synchronize()
    updates(6)
    open(f"{job['folder']}/ready_{job['index']}", "w").close()
    while not os.path.exists(f"{job['folder']}/go"):
        time.sleep(0.05)
    t0, done = time.time(), 0
    while time.time() - t0 < job["seconds"]:
        updates(9)
        done += 9
    with open(f"{job['folder']}/count_{job['index']}", "w") as fh:
        fh.write(str(done / (time.time() - t0)))


def worker(job):
    """What one separate process does."""
    if job.get("gpu") and not torch.cuda.is_available():
        raise RuntimeError("this process cannot use the GPU")
    device = "cuda" if job.get("gpu") else "cpu"
    if job["do"] == "prepare":
        prepare(job["kind"], job["cfg"], job["prepared"], device, job["zip"], make_log(job["out"]))
        return
    torch.set_num_threads(1)
    if job["do"] == "speed":
        speed_worker(job, device)
        return
    beat()
    folder = entry_folder(job["out"], job["kind"], job["variant"], job["seed"])
    os.makedirs(folder, exist_ok=True)
    data, physics = load_prepared(job["prepared"], device)
    run_one(job["kind"], job["variant"], job["seed"], data, physics, job["cfg"], job["out"], make_log(folder))


def launch(code, job, log_path, env=None):
    """Start a process that runs job. Its output goes to a new file at log_path."""
    with open(log_path, "w") as fh:
        return subprocess.Popen([sys.executable, "-u", code, json.dumps(job)], stdout=fh, stderr=subprocess.STDOUT,
                                env={**os.environ, "OMP_NUM_THREADS": "1", "HEARTBEAT": log_path + ".beat", **(env or {})})


def stop(processes):
    for p in processes:
        if p.poll() is None:
            p.kill()
        p.wait()


def last_line(path):
    try:
        with open(path, errors="replace") as fh:
            lines = [line.strip() for line in fh if line.strip()]
        return lines[-1][:200] if lines else ""
    except OSError:
        return ""


def speed(n, code, prepared, cfg, work, gpu, env=None, seconds=12):
    """Updates per second of n trainings side by side, all together. 0 if any of them fails."""
    folder = f"{work}/speed_{n}_{time.time_ns()}"
    os.makedirs(folder)
    ps = [launch(code, dict(do="speed", gpu=gpu, prepared=prepared, cfg=cfg, folder=folder, index=i, seconds=seconds), f"{folder}/log_{i}", env) for i in range(n)]
    try:
        limit = time.time() + 300
        while len([f for f in os.listdir(folder) if f.startswith("ready")]) < n:
            if time.time() > limit or any(p.poll() is not None for p in ps):
                return 0.0
            time.sleep(0.2)
        open(f"{folder}/go", "w").close()
        limit = time.time() + 10 * seconds + 60
        while any(p.poll() is None for p in ps) and time.time() < limit:
            time.sleep(0.2)
        counts = [f"{folder}/{f}" for f in os.listdir(folder) if f.startswith("count")]
        return sum(float(open(f).read()) for f in counts) if len(counts) == n else 0.0
    finally:
        stop(ps)


def start_sharing(work):
    """NVIDIA's Multi-Process Service lets processes use the GPU at the same moment instead of taking turns. Returns the
    environment its users need, or None where it is not available. It is only kept if the speed test shows that it helps."""
    if not shutil.which("nvidia-cuda-mps-control"):
        return None
    env = {"CUDA_MPS_PIPE_DIRECTORY": f"{work}/mps", "CUDA_MPS_LOG_DIRECTORY": f"{work}/mps_log"}
    for d in env.values():
        os.makedirs(d, exist_ok=True)
    try:
        done = subprocess.run(["nvidia-cuda-mps-control", "-d"], env={**os.environ, **env}, capture_output=True, timeout=30)
        return env if done.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def stop_sharing(env):
    try:
        subprocess.run(["nvidia-cuda-mps-control"], input=b"quit\n", env={**os.environ, **env}, capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        pass


def choose_parallel(code, prepared, cfg, work, gpu, log=print, seconds=12):
    """Try more and more trainings side by side, with and without GPU sharing. Returns (how many, environment)."""
    counts = [n for n in (1, 2, 4, 6, 8, 12, 16, 24) if n <= max(2, os.cpu_count())]
    best = (0.0, 1, None)

    def climb(env, label, start):
        nonlocal best
        for n in counts:
            if n < start:
                continue
            total = speed(n, code, prepared, cfg, work, gpu, env, seconds)
            log(f"  {n} side by side{label}: {total:.0f} updates per second in total")
            if total <= 1.05 * best[0]:                    # not worth another process
                break
            best = (total, n, env)
    climb(None, "", 1)
    shared = start_sharing(work)
    if shared:
        climb(shared, ", sharing the GPU", best[1])
        if best[2] is None:
            stop_sharing(shared)
    if best[0] == 0:
        raise RuntimeError("no training could run; look at the speed folders in the work folder")
    log(f"using {best[1]} side by side" + (", sharing the GPU" if best[2] else "") + f", about {best[0]:.0f} updates per second")
    return best[1], best[2]


class Backup:
    """Copies results to a Google Drive folder as they appear, and compares every copy with the original.
    A problem here is logged and tried again; it never stops the training."""
    def __init__(self, out, drive_dir=None, log=print):
        self.out, self.drive_dir, self.log, self.copied, self.last = out, drive_dir, log, {}, 0.0

    def changed(self):
        """{path inside out: version} of files that are new or different since the last copy."""
        found = {}
        for root, _, names in os.walk(self.out):
            for name in names:
                path = os.path.join(root, name)
                if name.endswith(".tmp"):
                    continue
                try:
                    version = (os.stat(path).st_mtime_ns, os.stat(path).st_size)
                except FileNotFoundError:                                                          # renamed a moment ago
                    continue
                rel = os.path.relpath(path, self.out).replace(os.sep, "/")
                if self.copied.get(rel) != version:
                    found[rel] = version
        return found

    def save(self, now=False):
        """Copy what is new, at most every 5 minutes unless now=True. Returns True only if every file is in Drive."""
        if not self.drive_dir:
            return False
        if not now and time.time() - self.last < 300:
            return True
        self.last, fine = time.time(), True
        for rel, version in self.changed().items():
            target = f"{self.drive_dir}/{rel}"
            try:
                with open(f"{self.out}/{rel}", "rb") as fh:
                    content = fh.read()
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with open(target + ".tmp", "wb") as fh:
                    fh.write(content)
                os.replace(target + ".tmp", target)
                with open(target, "rb") as fh:
                    if fh.read() != content:
                        raise OSError("the copy differs")
                self.copied[rel] = version
            except FileNotFoundError:
                if os.path.exists(f"{self.out}/{rel}"):
                    fine = False
            except OSError as err:
                fine = False
                self.log(f"backup of {rel} failed, will try again: {err}")
        for root, _, names in os.walk(self.drive_dir) if fine else ():                             # finished stages no longer need their partial save
            for name in names:
                rel = os.path.relpath(os.path.join(root, name), self.drive_dir).replace(os.sep, "/")
                if name.endswith(".part") and not os.path.exists(f"{self.out}/{rel}") and os.path.exists(f"{self.out}/{rel[:-5]}"):
                    os.remove(os.path.join(root, name))
        return fine


def restore(out, drive_dir):
    """Bring back files that this machine lacks. Returns how many."""
    back = 0
    for root, _, names in os.walk(drive_dir):
        for name in names:
            source = os.path.join(root, name)
            target = os.path.join(out, os.path.relpath(source, drive_dir))
            if not name.endswith(".tmp") and not os.path.exists(target):
                os.makedirs(os.path.dirname(target), exist_ok=True)
                shutil.copyfile(source, target + ".tmp")
                os.replace(target + ".tmp", target)
                back += 1
    return back


def run_parallel(queue, prepared, out, code, work, n, gpu, env=None, attempts=3, every=600, stuck=1800, log=None, backup=None):
    """Work through the list with n processes. prepared: {kind: (file, cfg)}. A failed or silent entry is started again and
    continues from its last save. Returns the entries that never finished."""
    log = log or make_log(out)
    waiting, running, failed, shown = [(*q, 1) for q in queue], {}, [], time.time()

    def write_report():
        text = report(out, prepared, queue)
        with open(f"{out}/summary.md", "w", encoding="utf-8") as fh:
            fh.write(text + (f"\nGiven up after {attempts} attempts: {failed}\n" if failed else ""))
        return text
    try:
        while waiting or running:
            while waiting and len(running) < n:
                kind, v, s, k = waiting.pop(0)
                path = f"{work}/{kind}_{v.replace(' ', '_')}_s{s}_{time.time_ns()}.log"            # a new file for every attempt
                p = launch(code, dict(do="run", gpu=gpu, kind=kind, variant=v, seed=s, cfg=prepared[kind][1], out=out, prepared=prepared[kind][0]), path, env)
                running[p] = (kind, v, s, k, path, time.time())
            time.sleep(1)
            if backup:
                backup.save()
            for p, (kind, v, s, k, path, began) in list(running.items()):
                if p.poll() is None:
                    try:
                        alive = max(began, os.path.getmtime(path + ".beat"))
                    except OSError:
                        alive = began
                    if time.time() - alive <= stuck:
                        continue
                    log(f"{kind}, {v}, seed {s}: silent for {stuck / 60:.0f} minutes, stopping it")
                    stop([p])
                del running[p]
                if p.returncode == 0 and os.path.exists(f"{entry_folder(out, kind, v, s)}/result.json"):
                    log(f"{kind}, {v}, seed {s}: done; {len(waiting) + len(running)} entries left")
                    write_report()
                else:
                    log(f"{kind}, {v}, seed {s}: FAILED, attempt {k} of {attempts}: {last_line(path)}")
                    if k < attempts:
                        waiting.insert(0, (kind, v, s, k + 1))
                    else:
                        failed.append((kind, v, s))
            if time.time() - shown > every:
                shown = time.time()
                log("running now:\n" + "\n".join(f"  {kind}, {v}, seed {s}: {last_line(path)}" for kind, v, s, _, path, _ in running.values()))
    finally:
        stop(running)
    log(f"list finished; entries that failed: {failed or 'none'}\n{write_report()}")
    return failed

# %% [markdown]
# ## Run it

# %% [run]
RUN = "full"           #@param ["quick", "full"]
STOP_WHEN_DONE = True  #@param {type:"boolean"}

GPU = bool(shutil.which("nvidia-smi"))
if RUN == "full" and not GPU:
    raise SystemExit("No GPU found. Choose Runtime > Change runtime type > A100 or L4, then Run all.")
if GPU:
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
print(os.cpu_count(), "CPU cores; PyTorch", torch.__version__)
OUT, WORK, DRIVE = os.path.abspath(f"skyjepa_real/{VERSION}_{RUN}"), os.path.abspath("work_real"), None      # results stay here; a backup copies them
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    try:
        drive.mount("/content/drive")
    except Exception as err:
        raise SystemExit(f"Google Drive did not connect ({err}). Run this cell again and tick EVERY box in the permission window.")
    DRIVE = f"/content/drive/MyDrive/skyjepa_real/{VERSION}_{RUN}"
    os.makedirs(DRIVE, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
os.makedirs(WORK, exist_ok=True)
print("Results:", DRIVE or OUT)
if DRIVE:
    print(restore(OUT, DRIVE), "files from an earlier session brought back")
backup = Backup(OUT, DRIVE, make_log(OUT))

# The separate processes run the code cells above, exactly as you last ran them.
parts = {}
for cell in In:
    if m := re.match(r"# Part (\d+) of 10: ", cell):
        parts[int(m.group(1))] = cell
if sorted(parts) != list(range(1, 11)):
    raise SystemExit("Some code cells have not been run. Choose Runtime > Run all.")
CODE = f"{WORK}/skyjepa_real_code.py"
with open(CODE, "w", encoding="utf-8") as fh:
    fh.write("\n\n".join(parts[i] for i in sorted(parts)) + "\n\nif __name__ == '__main__':\n    worker(json.loads(sys.argv[1]))\n")

# %% [run]
# The flights, then a tiny run of every variant, to find any problem while someone is still watching.
# The tiny run's numbers mean nothing, and warnings about collapsed latents are normal in it.
def ready_file(kind, cfg, path, out):
    if not os.path.exists(path):
        p = launch(CODE, dict(do="prepare", gpu=GPU, kind=kind, cfg=cfg, prepared=path, out=out, zip=f"{WORK}/neurobem.zip"), f"{WORK}/prepare.log", {"OMP_NUM_THREADS": str(os.cpu_count())})
        failed = p.wait()
        text = open(f"{WORK}/prepare.log", errors="replace").read()
        if failed:
            raise SystemExit(f"Preparing the {kind} flights failed:\n{text[-3000:]}")
        print(text)
    return path

TRIAL = f"{WORK}/trial_{time.time_ns()}"
os.makedirs(TRIAL)
real = ready_file("real", PRESETS[RUN], f"{OUT}/real.pt", OUT)
small = ready_file("simulated", PRESETS["quick"], f"{TRIAL}/simulated.pt", TRIAL)
quick = {"real": (real, PRESETS["quick"]), "simulated": (small, PRESETS["quick"])}
bad = run_parallel([(k, v, 0) for k in quick for v in VARIANTS], quick, TRIAL, CODE, TRIAL, n=min(4, os.cpu_count()), gpu=GPU, attempts=1)
if bad:
    raise SystemExit(f"The self-check failed for {bad}. Do not leave this running.")
print("Self-check passed.")

# %% [run]
if RUN == "full":
    simulated = ready_file("simulated", PRESETS["full"], f"{OUT}/simulated.pt", OUT)
    files = {"real": (real, PRESETS["full"]), "simulated": (simulated, PRESETS["full"])}
    N, SHARING = choose_parallel(CODE, simulated, PRESETS["full"], WORK, GPU)
    if DRIVE and not backup.save(now=True):
        raise SystemExit("Copying to Google Drive does not work. Do not leave this running.")
    print("\n" + "=" * 60 + f"\nREADY TO LEAVE. {len(QUEUE)} entries, {N} at a time.\nResults go to {DRIVE or OUT}\n" + "=" * 60, flush=True)
    missing = run_parallel(QUEUE, files, OUT, CODE, WORK, N, GPU, SHARING, backup=backup)
    safe = backup.save(now=True)
    if SHARING:
        stop_sharing(SHARING)
    print("Entries that failed:", missing or "none", "| everything copied to Drive:", safe)
    if STOP_WHEN_DONE and IN_COLAB and safe:
        from google.colab import runtime
        drive.flush_and_unmount()          # wait until Drive has received everything
        runtime.unassign()                 # stop using compute units

# %% [markdown]
# ## Reading the results
#
# `summary.md` in the results folder holds the averages over seeds and the four comparisons fixed in advance.
#
# - **Do not compare these numbers with the paper's.** The flights differ, and the paper does not state the horizon or test
#   data behind its main table.
# - **"No meaningful difference" and "not settled" are different answers.** The first means any gap is below 5%. The second
#   means there is not enough evidence.
# - **Validation flights were also used to pick the best of ten checks in each stage,** so all learned models look slightly
#   better than they are. The final word needs the locked test flights.
# - **The paper's integrator limits every model with a probe.** It takes one simple step per 0.05 s. An independent check on
#   simulated flights found that even with perfect velocities and body rates it is 0.08 m off after 1 s.
# - **Beating the physics rows says nothing about JEPA.** Only the comparisons with Direct, Reconstruction and the untrained
#   control do.
# - **The physics methods get information the networks do not:** measured accelerations on real flights, and the simulator's
#   own equations on simulated ones.
