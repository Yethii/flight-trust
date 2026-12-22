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
# All learned models have the same encoders, GRU and starting weights. Update number k uses the same training windows for
# every model with the same seed. Each gets 34,000 updates in total, except the untrained control.
#
# | Model | Training |
# | --- | --- |
# | **SkyJEPA** | JEPA for 24,000 updates, then only the probe for 10,000 |
# | **Reconstruction + probe** | the paper's closest rival: the first stage rebuilds the state instead of predicting latents |
# | **Untrained encoder + probe** | a control: the encoders and GRU keep their random starting weights, and only the probe learns, for 10,000 |
# | **Direct + probe** | everything end to end on the state error, in one stage |
# | **JEPA start** | JEPA for 12,000, then everything end to end for 22,000 (our addition) |
# | **Direct, restarted** | the control for *JEPA start*: the same two stages and learning rates, but both on the state error |
# | **Predictive** | no physics: predicts the change in state and feeds it back (real flights only) |
#
# These are whole recipes. SkyJEPA and Direct differ in their loss, in what stays frozen and in their schedule, so a gap
# between them says which recipe works better, not why. *Reconstruction* differs from SkyJEPA only in the first loss, and
# *JEPA start* differs from *Direct, restarted* only in the first loss.
#
# Physics without neural networks: a standard model, and on real flights also a regression on 66 terms and a version
# corrected by the last 0.5 s of flight. On simulated flights, the vehicle's numbers are fitted to the last 0.5 s.
#
# **Decided before any full-size run (22 December 2026)**
#
# - **The one main question:** is SkyJEPA better than Direct on real flights, in position error (RMSE) 0.5 s ahead, on the
#   validation recordings? It gets a verdict only when all ten seeds are finished. A gap below 5% counts as no meaningful
#   difference; that limit is a convention, not a safety requirement.
# - **What this can settle:** with one drone and 14 validation recordings, expect intervals of roughly ±10 to 20%. Only a
#   large effect can be settled. The paper's own gain over its closest rival is 7%, so "not settled" is a likely answer there.
# - Direct uses the learning rate that the paper chose for its JEPA stage. The variant `gentler rate` checks whether that
#   holds Direct back, as `16x SIGReg` does for SkyJEPA. The main question keeps the settings above whatever they show.
# - Everything else is exploratory. It gets 95% intervals, without a correction for the number of comparisons and without
#   verdicts.
# - The horizon is 0.5 s because our physics models, tested before any training, already lose the real drone's attitude by
#   then (about 40° RMSE). For simulated flights it is 1 s.
# - No model sees the validation recordings during training. The best of ten checks is picked on separate recordings.
# - The test flights stay locked. They are used once, after everything else is final.
#
# ## Choices the paper does not settle, and known departures
#
# | Item | Paper | Here |
# | --- | --- | --- |
# | Kernel size and latent size | not stated; "about 9K" parameters | 5 and 16, which give 9,104 |
# | Last layer of the state encoder | not stated | linear, so latents can be negative |
# | SIGReg scale | Eq. 10 to 12 have no batch factor | multiplied by 2,048, as in the [LeJEPA code](https://github.com/rbalestr-lab/lejepa). In our short trials the latents collapsed without it |
# | SIGReg weight | 0.02; Eq. 9 sums over latent dimensions | 0.02. The LeJEPA code averages over dimensions instead, which equals a weight of 0.32 here. The variant `16x SIGReg` uses that |
# | Training length | 50 epochs, and a schedule of 24,000 updates; an epoch is not defined | the 24,000-update schedule |
# | History | 10 steps, called 0.5 s; Eq. 7 has 11 | 10 states, which span 0.45 s |
# | Position input | position is part of the state | measured from the last state of each window, for every model |
# | Kept weights | not stated | the best of ten checks on separate flights, for every stage of every model |
# | Actions | motor forces, resampled with splines | the average force over each 0.05 s |
# | Integrator | Eq. 16: one first-order step per 0.05 s | a second-order step. On the real validation flights the paper's step is 0.20 m off after 0.5 s even with perfect velocities; ours is 0.005 m off. The variant `paper's step` uses theirs |
# | Probe | an MLP; width and schedule not stated | 3 layers, width 64; Adam, 1e-3 to 1e-5 |
# | Forces used by step k | Eq. 14 to 16 mix two index conventions; Fig. 3 | the latent predicted for step k+1 drives the move from k to k+1 |
# | Predictive baseline | details not stated | trained on 20-step rollouts; its rotations stay valid by construction |

# %%
# Part 1 of 10: settings
import base64, hashlib, io, json, math, os, re, shutil, subprocess, sys, threading, time, zipfile
import torch, torch.nn as nn, torch.nn.functional as F

VERSION = "real-2"
CODE = "unsaved"     # replaced by a hash of Parts 1 to 8; stored with every result, so that results of different code never mix
G = 9.81
DT = 0.05            # s: one model step, 20 Hz (paper Sec. V-B)
H, T = 10, 20        # history steps and training rollout steps (Sec. V-C)
MARKS = (0.25, 0.5, 1, 2)                 # seconds ahead that are reported
MAIN = {"real": 0.5, "simulated": 1}      # the one that counts


def at(seconds):
    """Index of the predicted step that lies this many seconds ahead."""
    return round(seconds / DT) - 1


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
# **Three test sets,** all starting from the same moments:
#
# - *As flown:* the commands the controller really sent, averaged over each step. They contain its reactions to what
#   happened later, so this is prediction after the fact.
# - *Held:* the same averages, each held for its whole step, with the flight simulated again.
# - *Changed:* the same, plus an independent random change to every motor and step (0.2 N). This shows whether a model
#   follows commands that no controller chose. It is still built around the real commands, so it does not show how a model
#   would do inside a planner. Larger changes would mostly test tumbling, because no controller reacts to them.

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
    """Simulated flights: a table of rows for training only, the windows to train on, and separate sets of windows.
    Split by vehicle: 75% training, 5% for picking the best check, 10% validation, 10% test."""
    gen = torch.Generator().manual_seed(seed)
    n = cfg["domains"]
    veh = sample_vehicles(n, gen)
    dom = torch.arange(n).repeat_interleave(cfg["flights"])
    dom = dom[torch.randperm(len(dom), generator=gen)]
    parts = [fly({k: v[d].to(device) for k, v in veh.items()}, gen, device=device) for d in dom.split(chunk)]
    X, U, S, miss = (torch.cat(z) for z in zip(*parts))
    ok = (torch.isfinite(X).all(-1).all(-1) & (X[..., 15:18].norm(dim=-1).amax(1) < 30) & (X[..., 3:6].norm(dim=-1).amax(1) < 30)).cpu()
    N, horizon = X.shape[1], 60
    edge = [0, round(0.75 * n), round(0.8 * n), round(0.9 * n), n]   # vehicles are random draws, so take them in order
    split = {w: ok & (dom >= a) & (dom < b) for w, a, b in zip(("train", "check", "val", "test"), edge, edge[1:])}
    f = torch.nonzero(split["train"])[:, 0]
    log(f"{len(X)} simulated flights of {n} vehicles, {int((~ok).sum())} dropped; per split " + str({k: int(v.sum()) for k, v in split.items()})
        + f"; training flights: median speed {X[f][..., 3:6].norm(dim=-1).median():.2f} m/s, median tracking error {miss[f].median():.2f} m")
    L = lumped(**veh)[dom].to(device)
    U = torch.cat([U, torch.full_like(U[:, :1], float("nan"))], 1)
    sets = {}
    for which in ("check", "val", "test"):
        steps = T if which == "check" else horizon
        g = torch.nonzero(split[which])[:, 0]
        first = torch.linspace(0, N - (H + steps), 3).round().long()
        k, group = (g[:, None] * N + first).flatten().to(device), dom[g].repeat_interleave(len(first))
        x, u, l, s0 = pick(X.flatten(0, 1), k, 1, H + steps), pick(U.flatten(0, 1), k, 1, H - 1 + steps), L[k // N], S.flatten(0, 1)[k + H - 1]
        sets[which] = {"as flown": dict(X=x, U=u, L=l, S=s0, group=group)}
        for name, size in (("held", 0.0), ("changed", 0.2)) if which != "check" else ():
            change = size * torch.randn(len(k), steps, 4, generator=gen).to(device)
            u2 = torch.cat([u[:, :H - 1], (u[:, H - 1:] + change).clamp(0, F_MAX)], 1)
            y, s, out = x[:, H - 1], s0, []
            for j in range(steps):
                y, s = advance(y, s, u2[:, H - 1 + j], l, DT, 10)
                out.append(y)
            sets[which][name] = dict(X=torch.cat([x[:, :H], torch.stack(out, 1)], 1), U=u2, L=l, S=s0, group=group)
            if which == "val":
                log(f"{name} commands: {(out[at(MAIN['simulated'])][:, 14] < 0).float().mean():.1%} of flights are upside down after {MAIN['simulated']} s")
    first = torch.arange(N - (H + T) + 1)
    return dict(kind="simulated", X=X[f].flatten(0, 1), U=U[f].flatten(0, 1), S=S[f].flatten(0, 1), L=L[f], flight_rows=N, stride=1, mass=M_NOM,
                starts=(torch.arange(len(f))[:, None] * N + first).flatten(), group=dom[f].repeat_interleave(len(first)), sets=sets)

# %% [markdown]
# ## 3. Real flights
#
# [NeuroBEM](https://rpg.ifi.uzh.ch/neuro_bem/Readme.html) (Bauersfeld and others, RSS 2021): one racing quadrotor in a
# hall with motion capture, up to about 18 m/s, 400 samples per second.
#
# - **Actions are measured motor speeds,** turned into forces with one number measured on the training flights
#   (all of them, also for the variant with little data). A controller would only know its commands, so this is prediction after the fact.
# - **The states were smoothed by the authors using samples from before and after each moment.** The last history state may
#   therefore contain a trace of the near future. That is the same for every method here.
# - **Test:** the 13 flight segments that [later work](https://github.com/RCL-NUS/NeuroMHE) lists as the original test set.
#   All other segments of those recordings are left out completely.
# - **Validation:** every sixth remaining recording. Every twelfth is used only to pick the best check. The rest is for
#   training.
# - Many recordings repeat the same path at another speed, so a new flight is not always a new manoeuvre.
# - **A network can also learn the habits of the autopilot,** such as levelling out after a turn. That helps here and may not
#   help a planner. Real recordings cannot separate the two.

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
    import urllib.request

    def right(file):
        h = hashlib.sha256()
        with open(file, "rb") as fh:
            while block := fh.read(1 << 24):
                h.update(block)
        return h.hexdigest() == REAL_SHA256
    if os.path.exists(path) and right(path):
        return path
    for attempt in range(3):
        log(f"downloading 657 MB of real flights, attempt {attempt + 1}")
        try:
            with urllib.request.urlopen(REAL_URL, timeout=60) as src, open(path + ".tmp", "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            if right(path + ".tmp"):
                os.replace(path + ".tmp", path)
                return path
        except OSError as err:
            log(f"download failed: {err}")
    raise RuntimeError("the real flights could not be downloaded, or are not the expected file")


def real_split(names):
    """{segment: split}. Recordings with a test segment give nothing to training or validation."""
    recording = lambda n: n.split("_seg_")[0]
    held = {recording(n) for n in REAL_TEST}
    rest = sorted({recording(n) for n in names} - held)
    val, check = set(rest[3::6]), set(rest[0::12])
    return {n: "test" if n in REAL_TEST else "unused" if recording(n) in held else "val" if recording(n) in val else "check" if recording(n) in check else "train" for n in names}


def quaternion_columns(q):
    """Columns of the body-to-world rotation (B, 9) from quaternions x, y, z, w."""
    x, y, z, w = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w),
                        2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w),
                        2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)], -1)


def real_data(path, log=print):
    """The real flights in the same form as simulated_data: rows of the training flights only, and separate sets of windows."""
    import pandas as pd
    z = zipfile.ZipFile(path)
    names = {m.group(1): m.group(0) for f in z.namelist() if (m := re.fullmatch(r"processed_data/merged_(.*_seg_\d+)\.csv", f))}
    split = real_split(names)
    assert set(REAL_TEST) <= set(names)
    groups = {r: i for i, r in enumerate(sorted({n.split("_seg_")[0] for n in names}))}
    steps = {"train": T, "check": T, "val": 40, "test": 40}
    every = {"train": 1, "check": 5 * STRIDE, "val": 10 * STRIDE, "test": 10 * STRIDE}                  # rows between windows
    X, U, starts, group, base, num, den = [], [], [], [], 0, 0.0, 0.0
    found, seconds = {k: [] for k in ("check", "val", "test")}, {k: 0.0 for k in ("train", "check", "val", "test", "unused")}
    for name in sorted(names):
        which = split[name]
        d = torch.from_numpy(pd.read_csv(io.BytesIO(z.read(names[name])))[COLUMNS].to_numpy())
        seconds[which] += len(d) / 400
        if which == "unused":
            continue
        cuts = [0] + (torch.nonzero(d[1:, 0] - d[:-1, 0] > 0.003)[:, 0] + 1).tolist() + [len(d)]      # never step over a gap in time
        for a, b in zip(cuts, cuts[1:]):
            e, n = d[a:b], b - a
            k = torch.arange(0, max(0, n - STRIDE * (H + steps[which] - 1)), every[which])
            if not len(k):
                continue
            C = quaternion_columns(e[:, 7:11])
            v = (C.unflatten(-1, (3, 3)) * e[:, 14:17, None]).sum(1)                                   # body to world
            f = e[:, [21, 20, 22, 23]] ** 2 / 1e6                                                      # front-right, rear-right, rear-left, front-left
            total = torch.cat([torch.zeros(1, 4, dtype=f.dtype), ((f[1:] + f[:-1]) / 2).cumsum(0)])
            u = torch.full((n, 4), float("nan"), dtype=f.dtype)
            u[:n - STRIDE] = (total[STRIDE:] - total[:-STRIDE]) / STRIDE                               # average over the next 0.05 s
            x, who = torch.cat([e[:, 17:20], v, C, e[:, 4:7]], -1), torch.full_like(k, groups[name.split("_seg_")[0]])
            if which == "train":
                X.append(x); U.append(u); starts.append(base + k); group.append(who)
                base += n
                num, den = num + float((f.sum(-1) * e[:, 13]).sum()), den + float((f.sum(-1) ** 2).sum())
            else:
                found[which].append((pick(x, k, STRIDE, H + steps[which]), pick(u, k, STRIDE, H - 1 + steps[which]), who))
    k_f = REAL_MASS * num / den                                                                        # N per (1000 rad/s)^2, from training flights
    sets = {w: {"as flown": dict(X=torch.cat(x).float(), U=(torch.cat(u) * k_f).float(), group=torch.cat(g))} for w, (x, u, g) in ((w, zip(*v)) for w, v in found.items())}
    group = torch.cat(group)
    log("real flights: " + ", ".join(f"{k} {v / 60:.1f} min" for k, v in seconds.items()) + f"; recordings: train {len(group.unique())}, "
        + ", ".join(f"{w} {len(s['as flown']['group'].unique())}" for w, s in sets.items()) + f"; {k_f:.3f} N per motor at 1000 rad/s")
    return dict(kind="real", X=torch.cat(X).float(), U=(torch.cat(U) * k_f).float(), stride=STRIDE, mass=REAL_MASS, starts=torch.cat(starts), group=group, sets=sets)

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


def probe_step(x, u, dv, K, mass, gravity, order=2):
    """One 0.05 s step from state x with motor forces u, correction dv (B, 3) and matrix K (B, 3, 4): the accelerations of
    Eq. 15. order=1 is the paper's Eq. 16. order=2 also counts what the accelerations do to position and rotation within the step."""
    v, w = x[:, 3:6], x[:, 15:18]
    acc = u.sum(-1, keepdim=True) / mass * x[:, 12:15] + dv - gravity
    dw, half = (K @ u[..., None])[..., 0], DT / 2 if order == 2 else 0.0
    return torch.cat([x[:, :3] + (v + acc * half) * DT, v + acc * DT, rotate(x[:, 6:15], (w + dw * half) * DT), w + dw * DT], -1)


class Probe(nn.Module):
    """Eq. 14: latent -> (dv, K), then the integrator. Outputs are scaled by data statistics, not by vehicle parameters."""
    def __init__(self, stats, d_in=16, order=2):
        super().__init__()
        self.order = order
        for k in ("dv_scale", "K_scale", "mass"):
            self.register_buffer(k, stats[k])
        self.register_buffer("gravity", torch.tensor([0, 0, G]))
        self.net = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 15))

    def integrate(self, latents, x, U):
        o = self.net(latents)
        dv, K = o[..., :3] * self.dv_scale, (o[..., 3:] * self.K_scale.repeat_interleave(4)).unflatten(-1, (3, 4))
        out = []
        for k in range(latents.shape[1]):
            x = probe_step(x, U[:, k], dv[:, k], K[:, k], self.mass, self.gravity, self.order)
            out.append(x)
        return torch.stack(out, 1)


class Probed(nn.Module):
    """A world model with a physics-inspired probe. With frozen=True, only the probe learns."""
    def __init__(self, stats, frozen, order=2):
        super().__init__()
        self.world, self.probe, self.frozen = WorldModel(stats), Probe(stats, order=order), frozen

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
    "little data": dict(share=0.2, only=("SkyJEPA", "Reconstruction + probe", "Untrained encoder + probe", "Direct + probe")),
    "more seeds": dict(only=("SkyJEPA", "Reconstruction + probe", "Direct + probe")),
    "16x SIGReg": dict(lam=0.32, only=("SkyJEPA",)),
    "gentler rate": dict(peak=2e-3, only=("Direct + probe",)),
    "paper's step": dict(order=1, only=("SkyJEPA", "Direct + probe")),
}
LEARNED = ["SkyJEPA", "Reconstruction + probe", "Untrained encoder + probe", "Direct + probe", "JEPA start", "Direct, restarted", "Predictive"]


def planned(kind, variant):
    """The learned models of an entry."""
    return [m for m in VARIANTS[variant].get("only", LEARNED) if kind == "real" or m != "Predictive"]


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


def train(name, module, loss_fn, data, steps, batch, rates, seed, recipe, first=0, ckpt=None, save_every=300, log=print, checks=10):
    """Adam on random training windows. Checks a fixed set of windows from separate flights `checks` times and ends with the
    best weights. loss_fn(X, U, gen) -> loss. first is the number of updates the model had before this stage: the windows of
    an update depend only on the seed and its overall number. With a ckpt path, continues from its last save, but only if
    that was made by the same recipe."""
    params, device = [p for p in module.parameters() if p.requires_grad], data["X"].device
    recipe = fingerprint(recipe, name, steps, batch, seed, first, [rates(k) for k in range(0, steps, max(1, steps // 97))], CODE, VERSION)
    opt = torch.optim.Adam(params, lr=1e-3, weight_decay=1e-5)
    order, noise = torch.Generator(), torch.Generator(device)
    held = next(iter(data["sets"]["check"].values()))
    few = torch.randperm(len(held["X"]), generator=torch.Generator().manual_seed(1))[:2048]
    Xv, Uv = held["X"][few].to(device), held["U"][few].to(device)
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
        log(f"  {name}: continues from update {st['done']}/{steps}")
    starts, total, every = data["starts"].to(device), torch.tensor(st["total"], device=device), max(1, steps // checks)
    begin, t0 = st["done"], time.time()
    saved = beaten = t0
    healthy = lambda: all(torch.isfinite(p).all() for p in params)
    for k in range(begin, steps):
        for g in opt.param_groups:
            g["lr"] = rates(k)
        number = 1_000_003 * (seed + 1) + first + k                                    # one CPU draw per update: the same on every machine
        chosen = torch.randint(len(starts), (batch,), generator=order.manual_seed(number)).to(device)
        X, U = batch_of(data, starts[chosen], T)
        loss = loss_fn(X, U, noise.manual_seed(number))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 0.5)
        opt.step()
        total, done, now = total + loss.detach(), k + 1, time.time()
        if done % every == 0 or done == steps:
            with torch.no_grad():
                check = loss_fn(Xv, Uv, torch.Generator(device).manual_seed(3000)).item()
            mean = total.item() / (done - (st["curve"][-1][0] if st["curve"] else 0))
            if not (math.isfinite(check) and math.isfinite(mean) and healthy()):
                raise RuntimeError(f"{name}: not finite at update {done}")
            st["curve"].append((done, mean, check))
            if check < st["best"]:
                st["best"], st["best_params"] = check, [p.detach().cpu().clone() for p in params]
            total = torch.zeros((), device=device)
            log(f"  {name}: update {done:6d}/{steps}  loss {mean:.4g}  check {check:.4g}  about {(now - t0) / (done - begin) * (steps - done) / 60:.1f} min left")
        if now - beaten > 20:
            beat()
            beaten = now
        if ckpt and done < steps and now - saved >= save_every and torch.isfinite(total) and healthy():
            save_file({**st, "done": done, "total": total.item(), "params": [p.detach().cpu() for p in params], "opt": opt.state_dict()}, f"{ckpt}.part")
            saved = now
    if begin < steps:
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


def train_models(data, cfg, seed=0, folder=None, share=1.0, lam=0.02, order=2, peak=5e-3, only=None, log=print):
    """The learned models of one entry: ({name: model}, curves, latent checks). Every stage is saved in folder, if given."""
    device, stats = data["X"].device, {k: v.to(data["X"].device) for k, v in data["stats"][share].items()}
    data, only = smaller(data, share), only or planned(data["kind"], "main")
    w, c, p, b = cfg["warmup"], cfg["cosine"], cfg["probe"], cfg["batch"]
    full = w + c + p
    torch.manual_seed(seed)
    seeded = Probed(stats, False).to(device).state_dict()                               # one set of starting weights for all
    models, curves, health = {}, {}, {}
    base = dict(data=data["id"], share=share, lam=lam, order=order)
    held = next(iter(data["sets"]["val"].values()))
    Xh, Uh = held["X"].to(device), held["U"].to(device)

    def new(frozen):
        m = Probed(stats, frozen, order).to(device)
        m.load_state_dict(seeded)
        return m

    def go(label, stage, whole, module, loss, steps, rates, first=0):
        recipe = {**base, "start": fingerprint(*whole.state_dict().values())}          # everything this stage builds on, frozen parts included
        curves[label] = train(label, module, loss, data, steps, b, rates, seed, recipe, first, f"{folder}/{stage}.pt" if folder else None, log=log)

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
        go("SkyJEPA, stage 2", "sky_probe", m, m.probe, state(m), p, gentle(p), w + c)
    if "Reconstruction + probe" in only:
        m = models["Reconstruction + probe"] = new(True)
        torch.manual_seed(5000 + seed)
        pair = nn.ModuleList([m.world, Decoder().to(device)])
        go("Reconstruction, stage 1", "rec_world", pair, pair, lambda X, U, g: reconstruction_loss(pair[0], pair[1], X, U), w + c, lambda k: rate(k, w, c, 5e-3, 1e-4))
        go("Reconstruction, stage 2", "rec_probe", m, m.probe, state(m), p, gentle(p), w + c)
    if "Untrained encoder + probe" in only:
        m = models["Untrained encoder + probe"] = new(True)
        go("Untrained, probe", "untrained_probe", m, m.probe, state(m), p, gentle(p), w + c)
    if "Direct + probe" in only:
        m = models["Direct + probe"] = new(False)
        go("Direct", "direct", m, m, state(m), full, lambda k: rate(k, w, c + p, peak, 1e-4))
    w1, c1 = w // 2, c // 2
    rest = full - w1 - c1
    half, second = (lambda k: rate(k, w1, c1, 5e-3, 1e-4)), (lambda k: rate(k, w1 // 2, rest - w1 // 2, 2e-3, 1e-4))
    if "JEPA start" in only:
        m = models["JEPA start"] = new(False)
        go("JEPA start, stage 1", "start_world", m, m.world, jepa(m), w1 + c1, half)
        check("JEPA start", m.world)
        go("JEPA start, stage 2", "start_all", m, m, state(m), rest, second, w1 + c1)
    if "Direct, restarted" in only:
        m = models["Direct, restarted"] = new(False)
        go("Direct restarted, stage 1", "again_1", m, m, state(m), w1 + c1, half)
        go("Direct restarted, stage 2", "again_2", m, m, state(m), rest, second, w1 + c1)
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
# - *Standard physics:* thrust, linear drag, motor torques, rotational damping and gyroscopic terms: 17 numbers, fitted to
#   the training flights by least squares. The targets are the average accelerations over each 0.05 s step, from the same
#   states and forces that the networks see.
# - *Regression physics:* the same six accelerations from all 66 terms up to second order in airspeed (assuming still air),
#   body rates, thrust and motor differences. This is in the spirit of the dataset paper's PolyFit baseline.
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
    """Six accelerations as weighted sums of terms, fitted by ridge regression to steps of the training flights:
    states x0, x_mid and x1 (n, 18) at the start, middle and end of a step, and the average forces f (n, 4) during it."""
    def __init__(self, terms, x0, x_mid, x1, f, ridge=1e-4):
        x0, x_mid, x1, f = (z.double() for z in (x0, x_mid, x1, f))
        q = signals(body(x_mid, x_mid[:, 3:6]), x_mid[:, 15:18], f)
        push = body(x_mid, (x1[:, 3:6] - x0[:, 3:6]) / DT + torch.tensor([0, 0, G], dtype=f.dtype, device=f.device))
        labels = torch.cat([push, (x1[:, 15:18] - x0[:, 15:18]) / DT], -1)
        self.terms, self.lo, self.hi, self.scale = terms, q.amin(0), q.amax(0), q.std(0)
        self.coef = []
        for i, A in enumerate(terms(q / self.scale)):
            M = A.T @ A
            self.coef.append(torch.linalg.solve(M + ridge * len(A) * torch.diag((M.diagonal() / len(A)).clamp(min=1e-12)), A.T @ labels[:, i]))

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
        k = data["starts"][::4].to(data["X"].device)
        step = [data["X"][k], data["X"][k + data["stride"] // 2], data["X"][k + data["stride"]], data["U"][k]]
        standard, regression = Regression(standard_terms, *step), Regression(all_terms, *step)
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
    """{name: errors (3, windows, steps)}: position, rotation, velocity. The future states are hidden from every method."""
    out = {name: [] for name in methods}
    for i in range(0, len(windows["X"]), chunk):
        w = {k: v[i:i + chunk].to(device) for k, v in windows.items() if k != "group"}
        truth = w["X"][:, H:]
        w["X"] = torch.cat([w["X"][:, :H], torch.full_like(truth, float("nan"))], 1)
        for name, f in methods.items():
            pred = f({k: v for k, v in w.items() if k in ("X", "U") or name == "True parameters"})
            bad = (~torch.isfinite(pred).all(-1)).cumsum(1) > 0                        # once lost, always lost
            pos, ang = pose_errors(pred, truth)
            vel = (pred[..., 3:6].double() - truth[..., 3:6].double()).norm(dim=-1)
            out[name].append(torch.stack([e.masked_fill(bad, math.inf) for e in (pos, ang, vel)]).float().cpu())
        beat()
    return {name: torch.cat(v, 1) for name, v in out.items()}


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


def contrast(a, b, group, level=0.05):
    """Compare two models. a, b: lists of errors (windows,), one per seed, on the same windows. Returns (ratio, low, high).
    The ratio of RMSEs is averaged over seeds on a log scale. Its uncertainty adds two parts: the spread between seeds, and
    the effect of leaving out each recording or vehicle in turn. The t distribution allows for how few there are of both."""
    from scipy.stats import t as student
    if not a or not all(torch.isfinite(e).all() for e in (*a, *b)):
        return math.nan, math.nan, math.nan
    A, B = (torch.stack([group_sums(e, group)[0] for e in z]) for z in (a, b))           # (seeds, groups)
    r = 0.5 * (A.sum(1).log() - B.sum(1).log())
    S, n = A.shape
    if S < 2 or n < 2:
        return math.exp(r.mean()), math.nan, math.nan
    without = 0.5 * ((A.sum(1, keepdim=True) - A).log() - (B.sum(1, keepdim=True) - B).log()).mean(0)
    by_seed, by_group = float(r.var() / S), float((n - 1) / n * ((without - without.mean()) ** 2).sum())
    var = by_seed + by_group
    if var < 1e-20:
        return (math.exp(r.mean()),) * 3
    half = float(student.ppf(1 - level / 2, min(S, n) - 1)) * math.sqrt(var)             # cautious: the smaller of the two numbers counts
    return math.exp(r.mean()), math.exp(r.mean() - half), math.exp(r.mean() + half)


def verdict(low, high, margin=1.05):
    """What an interval for the ratio first / second says. Swapping the two models swaps the answer."""
    if math.isnan(low):
        return "cannot be judged"
    if high < 1 / margin:
        return "the first is better"
    if low > margin:
        return "the second is better"
    if low > 1 / margin and high < margin:
        return "no meaningful difference"
    return ("the first is better, but perhaps by less than 5%" if high < 1 else "the second is better, but perhaps by less than 5%" if low > 1 else "not settled")


MAIN_QUESTION = ("SkyJEPA", "Direct + probe")          # asked on the real flights
CONTRASTS = (("SkyJEPA", "Direct + probe"), ("SkyJEPA", "Reconstruction + probe"), ("SkyJEPA", "Untrained encoder + probe"), ("JEPA start", "Direct, restarted"))


def table(errors, group):
    """Markdown: RMSE of every method, with 95% intervals for position."""
    marks = [s for s in MARKS if at(s) < next(iter(errors.values())).shape[2]]
    last = at(marks[-1])
    rows = ["| method | " + " | ".join(f"position, {s:g} s (m)" for s in marks) + " | " + " | ".join(f"rotation, {s:g} s (deg)" for s in marks) + " | failed |",
            "| --- |" + " --- |" * (2 * len(marks) + 1)]
    for name, e in errors.items():
        cells = []
        for s in marks:
            p = e[0][:, at(s)]
            cells.append(f"{rmse(p):.3g}" + (" ({:.3g} to {:.3g})".format(*interval(p, group)) if torch.isfinite(p).all() else ""))
        rows.append(f"| {name} | " + " | ".join(cells + [f"{rmse(e[1][:, at(s)]):.3g}" for s in marks]) + f" | {int(torch.isinf(e[0][:, last]).sum())} of {e.shape[1]} |")
    return "\n".join(rows)

# %% [markdown]
# ## 8. The list of experiments
#
# Fixed on 22 December 2026, before any full-size run, from most to least important.
#
# | Test | Variant | Question | Learned models | Seeds |
# | --- | --- | --- | --- | --- |
# | real | `main` | the main question | all seven | 5 |
# | real | `more seeds` | the main question, with five more seeds | three | 5 |
# | real | `little data` | does the order change with a fifth of the training recordings? | four | 5 |
# | real | `16x SIGReg` | is SkyJEPA held back by its SIGReg weight? | SkyJEPA | 5 |
# | real | `gentler rate` | is Direct held back by its learning rate? | Direct | 5 |
# | simulated | `main` | the same comparison on unknown vehicles | six | 5 |
# | real | `paper's step` | what does the paper's integrator change? | SkyJEPA, Direct | 3 |
#
# *Little data* is one fixed subset, so its seeds do not cover the choice of subset. The recordings that pick the best check
# stay the same.

# %%
# Part 9 of 10: the experiments
QUEUE = [("real", "main", s) for s in range(5)] + [("real", "more seeds", s) for s in range(5, 10)] \
    + [("real", v, s) for v in ("little data", "16x SIGReg", "gentler rate") for s in range(5)] + [("simulated", "main", s) for s in range(5)] + [("real", "paper's step", s) for s in range(3)]
MAIN_SEEDS = {s for k, v, s in QUEUE if k == "real" and v in ("main", "more seeds")}



def updates(kind, variant, cfg):
    """Training updates of one entry."""
    full = cfg["warmup"] + cfg["cosine"] + cfg["probe"]
    return sum(cfg["probe"] if m.startswith("Untrained") else full for m in planned(kind, variant))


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
    name = re.sub("[^a-zA-Z0-9]+", "_", variant)
    return f"{out}/{kind}/{name}_s{seed}"


def prepare(kind, cfg, path, device, zip_path=None, log=print):
    """Make or read the flights, score the untrained methods for every data share, and save it all to one file.
    The test sets go to a separate file that nothing here opens."""
    data = simulated_data(cfg, device=device, log=log) if kind == "simulated" else real_data(fetch_real(zip_path, log), log)
    data["id"] = fingerprint(data["X"], torch.nan_to_num(data["U"]), data["starts"], data["group"], data["stride"], data["mass"],
                             *[v for which in sorted(data["sets"]) for w in data["sets"][which].values() for v in w.values()])
    test = data["sets"].pop("test")
    save_file(test, path + ".locked_test")
    moved = {k: v.to(device) if k in ("X", "U", "S", "L") else v for k, v in data.items()}
    physics, data["stats"] = {}, {}
    for share in sorted({v.get("share", 1.0) for v in VARIANTS.values()}, reverse=True):
        methods = physics_methods(smaller(moved, share))
        data["stats"][share] = {k: v.cpu() for k, v in statistics(smaller(moved, share)).items()}      # stored, so that every GPU uses the same numbers
        physics[share] = {name: score(methods, w, device) for name, w in data["sets"]["val"].items()}
        for name, e in physics[share].items():
            log(f"{kind} flights, {name}, no neural network, {share:.0%} of the training data\n{table(e, data['sets']['val'][name]['group'])}")
    cpu = lambda v: v.cpu() if torch.is_tensor(v) else {k: cpu(u) for k, u in v.items()} if isinstance(v, dict) else v
    for table_ in (data, *data["sets"]["val"].values(), *data["sets"]["check"].values()):       # true vehicles: only the physics methods needed them
        table_.pop("S", None), table_.pop("L", None)
    save_file(dict(data=cpu(data), physics=physics, code=CODE), path)


def load_prepared(path, device):
    """(data, physics scores). Row tables go to the device; window sets stay on the CPU and move in pieces."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["code"] != CODE:
        raise RuntimeError(f"{path} was made by other code. Move or delete that folder.")
    data = {k: v.to(device) if k in ("X", "U", "starts") else v for k, v in saved["data"].items()}
    return data, saved["physics"]


def identity(kind, variant, seed, cfg, data):
    """What makes a result what it is."""
    return fingerprint(VERSION, CODE, kind, variant, {k: list(v) if isinstance(v, tuple) else v for k, v in VARIANTS[variant].items()}, seed, cfg, data["id"])


def read_entry(folder, who, models):
    """(errors, info) of a finished entry, or None if it is missing, damaged or incomplete, so that it is done again.
    A sound result of something else is an error: it is never reused and never overwritten."""
    try:
        with open(f"{folder}/result.json") as fh:
            info = json.load(fh)
        saved = torch.load(f"{folder}/errors.pt", map_location="cpu", weights_only=True)
        same = {info["identity"], saved["identity"]}
    except Exception:                                      # a damaged file can fail in many ways
        return None
    if same != {who}:
        raise RuntimeError(f"{folder} holds a result of other code, settings or data. Move that folder away.")
    if any(set(e) != set(models) or any(v.dim() != 3 or torch.isnan(v).any() for v in e.values()) for e in saved["errors"].values()):
        return None
    return saved["errors"], info


def run_one(kind, variant, seed, data, physics, cfg, out, log):
    """Train and score one entry, unless it is already there."""
    folder, who = entry_folder(out, kind, variant, seed), identity(kind, variant, seed, cfg, data)
    if read_entry(folder, who, planned(kind, variant)):
        log(f"{kind}, {variant}, seed {seed}: already done")
        return
    os.makedirs(folder, exist_ok=True)
    log(f"{kind}, {variant}, seed {seed}: start")
    t0, device = time.time(), data["X"].device
    models, curves, health = train_models(data, cfg, seed, folder, log=log, **{**VARIANTS[variant], "only": planned(kind, variant)})
    methods, errors = {n: (lambda w, m=m: m(w["X"], w["U"])) for n, m in models.items()}, {}
    known = physics[VARIANTS[variant].get("share", 1.0)]
    for name, w in data["sets"]["val"].items():
        errors[name] = score(methods, w, device)
        log(f"{kind}, {variant}, seed {seed}, {name}\n{table({**errors[name], **known[name]}, w['group'])}")
    save_file({"identity": who, "errors": errors}, f"{folder}/errors.pt")
    info = dict(identity=who, version=VERSION, code=CODE, kind=kind, variant=variant, seed=seed, config=cfg, data=data["id"], health=health, curves=curves, minutes=(time.time() - t0) / 60,
                parameters={n: sum(p.numel() for p in m.parameters()) for n, m in models.items()}, device=torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU", torch=torch.__version__)
    with open(f"{folder}/result.tmp", "w") as fh:
        json.dump(info, fh)
    os.replace(f"{folder}/result.tmp", f"{folder}/result.json")
    log(f"{kind}, {variant}, seed {seed}: done after {info['minutes']:.0f} min")


def report(out, prepared, queue):
    """Markdown: every finished entry of the list, averaged over seeds, and the comparisons that were fixed in advance."""
    text, answer = [], "The main question has no answer yet."
    for kind in dict.fromkeys(k for k, _, _ in queue):
        if kind not in prepared:
            continue
        data, physics = load_prepared(prepared[kind][0], "cpu")
        cfg, main = prepared[kind][1], {}
        for variant in dict.fromkeys(v for k, v, _ in queue if k == kind):
            wanted, runs = [s for k, v, s in queue if (k, v) == (kind, variant)], {}
            for s in wanted:
                if found := read_entry(entry_folder(out, kind, variant, s), identity(kind, variant, s, cfg, data), planned(kind, variant)):
                    runs[s] = found
            if not runs:
                continue
            if variant == "main":
                main = runs
            learned, share = planned(kind, variant), VARIANTS[variant].get("share", 1.0)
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
                         + f" | velocity, {MAIN[kind]:g} s (m/s) | median position, {MAIN[kind]:g} s (m) | rollouts lost by {marks[-1]:g} s |", "| --- |" + " --- |" * (2 * len(marks) + 3)]
                for n in learned + list(physics[share][name]):
                    es = [e[name][n] for e, _ in runs.values()] if n in learned else [physics[share][name][n]]
                    middle = lambda e: e.double().median().item()
                    cells = []
                    for i, m, f in [(i, m, rmse) for i in (0, 1) for m in marks] + [(2, MAIN[kind], rmse), (0, MAIN[kind], middle)]:
                        v = torch.tensor([f(e[i][:, at(m)]) for e in es], dtype=torch.float64)
                        cells.append(f"{v.mean():.3g}" + (f" ± {v.std():.2g}" if len(v) > 1 and torch.isfinite(v).all() else ""))
                    text.append(f"| {n} | " + " | ".join(cells) + f" | {sum(int(torch.isinf(e[0][:, at(marks[-1])]).sum()) for e in es)} of {sum(e.shape[1] for e in es)} |")
                lines = []
                mine = {**main, **runs} if variant == "more seeds" else runs                         # the ten seeds of the main question
                pairs = [(a, b, mine, mine, b) for a, b in CONTRASTS if a in learned and b in learned]
                if variant not in ("main", "more seeds") and share == 1:                            # another setting of a model: against the main runs
                    pairs += [(a, a, runs, main, f"{a} (main)") for a in learned]
                    pairs += [(a, b, runs, main, f"{b} (main)") for a, b in (MAIN_QUESTION, MAIN_QUESTION[::-1]) if a in learned and b not in learned]
                for a, b, one, other, label in pairs:
                    seeds, mark = sorted(s for s in one if s in other), at(MAIN[kind])
                    if not seeds:
                        continue
                    first, second = ([z[s][0][name][n][0][:, mark] for s in seeds] for z, n in ((one, a), (other, b)))
                    ratio, lo, hi = contrast(first, second, w["group"])
                    lines.append(f"- {a} / {label}: {ratio:.3f}" + ("" if math.isnan(lo) else f" ({lo:.3f} to {hi:.3f})")
                                 + "; per seed " + ", ".join(f"{rmse(x) / rmse(y):.2f}" for x, y in zip(first, second)))
                    if kind == "real" and variant in ("main", "more seeds") and (a, b) == MAIN_QUESTION:
                        answer = (f"**Is SkyJEPA better than Direct on real flights?** Position error {MAIN[kind]:g} s ahead, SkyJEPA / Direct: {ratio:.3f} (95% interval {lo:.3f} to {hi:.3f}). "
                                  + (f"Verdict: **{verdict(lo, hi)}** (first: SkyJEPA, second: Direct)." if set(seeds) == MAIN_SEEDS else f"No verdict yet: {len(seeds)} of {len(MAIN_SEEDS)} seeds are finished."))
                if lines:
                    text += ["", f"Position error {MAIN[kind]:g} s ahead, as a ratio with its 95% interval (below 1: the first model is better). Exploratory, except the main question:", *lines]
    return "\n".join(["# Results on the validation flights", "", f"Version {VERSION}, code {CODE}. Errors are RMSE, mean ± standard deviation over seeds.", "", answer, *text]) + "\n"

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


def code_id(text):
    """A hash of everything that can change a trained model or its score: Parts 1 to 8."""
    return fingerprint(text.split("# Part 9 of 10")[0])


def worker(job):
    """What one separate process does."""
    global CODE
    with open(__file__, encoding="utf-8") as fh:
        CODE = code_id(fh.read())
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
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            pass


def last_line(path):
    try:
        with open(path, errors="replace") as fh:
            lines = [line.strip() for line in fh if line.strip()]
        return lines[-1][:200] if lines else ""
    except OSError:
        return ""


def memory_used():
    """Share of the GPU's memory in use, 0 without a GPU."""
    try:
        text = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        used, total = (float(v) for v in text.strip().splitlines()[0].split(","))
        return used / total
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return 0.0


def speed(n, code, prepared, cfg, work, gpu, env=None, seconds=12):
    """(updates per second of n trainings side by side, all together; highest share of GPU memory seen). Speed 0 if any of them fails."""
    folder, peak = f"{work}/speed_{n}_{time.time_ns()}", 0.0
    os.makedirs(folder)
    ps = [launch(code, dict(do="speed", gpu=gpu, prepared=prepared, cfg=cfg, folder=folder, index=i, seconds=seconds), f"{folder}/log_{i}", env) for i in range(n)]
    try:
        limit = time.time() + 300
        while len([f for f in os.listdir(folder) if f.startswith("ready")]) < n:
            if time.time() > limit or any(p.poll() is not None for p in ps):
                return 0.0, peak
            time.sleep(0.2)
        open(f"{folder}/go", "w").close()
        limit = time.time() + 10 * seconds + 60
        while any(p.poll() is None for p in ps) and time.time() < limit:
            peak = max(peak, memory_used())
            time.sleep(0.5)
        counts = [f"{folder}/{f}" for f in os.listdir(folder) if f.startswith("count")]
        return (sum(float(open(f).read()) for f in counts) if len(counts) == n else 0.0), peak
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
    """Try more and more trainings side by side, with and without GPU sharing. Returns (how many, environment, updates per second)."""
    counts = [n for n in (1, 2, 4, 6, 8, 12, 16, 24) if n <= max(2, os.cpu_count())]
    best = (0.0, 1, None)

    def climb(env, label, start, gain):
        nonlocal best
        for n in counts:
            if n < start:
                continue
            total, peak = speed(n, code, prepared, cfg, work, gpu, env, seconds)
            log(f"  {n} side by side{label}: {total:.0f} updates per second in total, {peak:.0%} of GPU memory")
            if peak > 0.8 or total <= gain * best[0]:      # keep memory free; an extra process must be worth it
                break
            best, gain = (total, n, env), 1.05
    climb(None, "", 1, 1.05)
    shared = start_sharing(work)
    if shared:
        climb(shared, ", sharing the GPU", best[1], 1.25)  # sharing has its own risks, so it must help a lot
        if best[2] is None:
            stop_sharing(shared)
    if best[0] == 0:
        raise RuntimeError("no training could run; look at the speed folders in the work folder")
    log(f"using {best[1]} side by side" + (", sharing the GPU" if best[2] else ""))
    return best[1], best[2], best[0]


def progress(path):
    """How many updates a saved training stage has done, or -1 if the file cannot be read."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)["done"]
    except Exception:
        return -1


class Backup:
    """Copies results to a Google Drive folder as they appear, and compares every copy with the original.
    A problem here is logged and tried again; it never stops the training."""
    def __init__(self, out, drive_dir=None, log=print, mount=None):
        self.out, self.drive_dir, self.log, self.mount, self.copied, self.last = out, drive_dir, log, mount, {}, 0.0

    def files(self):
        """{path inside out: version} of everything worth keeping."""
        found = {}

        def fail(err):
            raise err
        for root, _, names in os.walk(self.out, onerror=fail):
            for name in names:
                path = os.path.join(root, name)
                if not name.endswith(".tmp"):
                    try:
                        found[os.path.relpath(path, self.out).replace(os.sep, "/")] = (os.stat(path).st_mtime_ns, os.stat(path).st_size)
                    except FileNotFoundError:                                                      # renamed a moment ago
                        pass
        return found

    def copy(self, rel):
        """Put one file into Drive, unless an identical one is there. Raises OSError if it did not arrive."""
        source, target = f"{self.out}/{rel}", f"{self.drive_dir}/{rel}"
        with open(source, "rb") as fh:
            content = fh.read()

        def there():
            if not os.path.exists(target) or os.path.getsize(target) != len(content):
                return False
            with open(target, "rb") as fh:
                return fh.read() == content
        if there():
            return
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target + ".tmp", "wb") as fh:
            fh.write(content)
        os.replace(target + ".tmp", target)
        if not there():
            raise OSError("the copy differs")

    def save(self, now=False):
        """Copy what is new, at most every 5 minutes. With now=True, compare every file again, also those copied before.
        Returns True only if everything is in Drive."""
        if not self.drive_dir:
            return False
        if not now and time.time() - self.last < 300:
            return True
        self.last, fine = time.time(), True
        if self.mount and not os.path.ismount(self.mount):                                         # else the copies would land on this machine
            self.log("Google Drive is no longer connected; nothing was copied")
            return False
        try:
            files = self.files()
            for rel, version in files.items():
                if not now and self.copied.get(rel) == version:
                    continue
                try:
                    self.copy(rel)
                    self.copied[rel] = version
                except FileNotFoundError:
                    fine = fine and not os.path.exists(f"{self.out}/{rel}")                        # replaced or finished a moment ago
                except OSError as err:
                    fine = False
                    self.log(f"backup of {rel} failed, will try again: {err}")
            for rel in list(self.copied) if fine else ():                                          # a finished stage no longer needs its partial save
                if rel.endswith(".part") and rel not in files and rel[:-5] in self.copied:
                    del self.copied[rel]
                    if os.path.exists(f"{self.drive_dir}/{rel}"):
                        os.remove(f"{self.drive_dir}/{rel}")
            return fine
        except Exception as err:
            self.log(f"backup failed, will try again: {type(err).__name__}: {err}")
            return False


def restore(out, drive_dir):
    """Bring back files that this machine lacks, and partial saves that are further along in Drive. Returns how many."""
    back = 0
    for root, _, names in os.walk(drive_dir):
        for name in names:
            source = os.path.join(root, name)
            target = os.path.join(out, os.path.relpath(source, drive_dir))
            if name.endswith(".tmp") or os.path.exists(target) and not (name.endswith(".part") and progress(source) > progress(target)):
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.copyfile(source, target + ".tmp")
            os.replace(target + ".tmp", target)
            back += 1
    return back


def run_parallel(queue, prepared, out, code, work, n, gpu, env=None, attempts=3, every=600, stuck=1800, log=None, backup=None, stop_at=math.inf, pause=(60, 300)):
    """Work through the list with n processes. prepared: {kind: (file, cfg)}. An entry that fails is started again after a pause and
    continues from its last save, with fewer processes at once if memory ran out, and without GPU sharing. Failures that would
    only repeat are not tried again. At the time stop_at everything is stopped. Returns (entries that failed, entries that were not finished in time)."""
    log = log or make_log(out)
    waiting, running, failed, shown, copier = [(*q, 1, 0.0) for q in queue], {}, [], time.time(), None       # the last number: do not start before

    def write_report(note=""):
        try:
            text = report(out, prepared, queue) + note
            with open(f"{out}/summary.tmp", "w", encoding="utf-8") as fh:
                fh.write(text)
            os.replace(f"{out}/summary.tmp", f"{out}/summary.md")
            return text
        except Exception as err:                           # a bad report must not stop the training
            log(f"the summary could not be written: {type(err).__name__}: {err}")
            return ""
    try:
        while (waiting or running) and time.time() < stop_at:
            while len(running) < n and (ready := [w for w in waiting if w[4] <= time.time()]):
                waiting.remove(ready[0])
                kind, v, s, k, _ = ready[0]
                path = f"{work}/{kind}_{v.replace(' ', '_')}_s{s}_{time.time_ns()}.log"            # a new file for every attempt
                p = launch(code, dict(do="run", gpu=gpu, kind=kind, variant=v, seed=s, cfg=prepared[kind][1], out=out, prepared=prepared[kind][0]), path, env)
                running[p] = (kind, v, s, k, path, time.time())
            time.sleep(1)
            if backup and not (copier and copier.is_alive()):                                      # a thread of its own: a slow Drive must not hold up the list
                copier = threading.Thread(target=backup.save, daemon=True)
                copier.start()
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
                    continue
                reason = last_line(path)
                log(f"{kind}, {v}, seed {s}: FAILED, attempt {k} of {attempts}: {reason}")
                os.makedirs(f"{out}/failures", exist_ok=True)
                shutil.copyfile(path, f"{out}/failures/{os.path.basename(path)}")
                memory = "out of memory" in reason.lower()
                if memory and n > 1:
                    n -= 1
                    log(f"continuing with {n} at a time, to save memory")
                if env:
                    env = None
                    log("new trainings no longer share the GPU")
                if k < attempts and not any(w in reason for w in ("not finite", "another recipe", "other code", "KeyError")):
                    waiting.insert(0, (kind, v, s, k + 1, time.time() + pause[min(k, len(pause)) - 1]))
                else:
                    failed.append((kind, v, s))
            if time.time() - shown > every:
                shown = time.time()
                log("running now:\n" + "\n".join(f"  {kind}, {v}, seed {s}: {last_line(path)}" for kind, v, s, _, path, _ in running.values()))
    finally:
        stop(running)
        if copier:
            copier.join(900)
    late = [r[:3] for r in running.values()] + [w[:3] for w in waiting]
    note = (f"\nEntries that failed: {failed}\n" if failed else "") + (f"\nNot finished within the time limit: {late}\n" if late else "")
    log(f"list ended; failed: {failed or 'none'}; not finished in time: {late or 'none'}\n{write_report(note)}")
    return failed, late

# %% [markdown]
# ## Run it

# %% [run]
RUN = "full"           #@param ["quick", "full"]
MAX_HOURS = 10         #@param {type:"number"}
STOP_WHEN_DONE = True  #@param {type:"boolean"}

GPU = bool(shutil.which("nvidia-smi"))
if RUN == "full" and not (GPU and torch.cuda.is_available()):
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
    if shutil.disk_usage("/content/drive/MyDrive").free < 5e9:
        print("WARNING: Google Drive seems to have less than 5 GB free. This run needs about 2 GB.")
os.makedirs(OUT, exist_ok=True)
os.makedirs(WORK, exist_ok=True)
print("Results:", DRIVE or OUT)
if DRIVE:
    print(restore(OUT, DRIVE), "files from an earlier session brought back")
backup = Backup(OUT, DRIVE, make_log(OUT), "/content/drive" if IN_COLAB else None)

# The separate processes run the code cells above, exactly as you last ran them.
parts = {}
for cell in In:
    if m := re.match(r"# Part (\d+) of 10: ", cell):
        parts[int(m.group(1))] = cell
if sorted(parts) != list(range(1, 11)):
    raise SystemExit("Some code cells have not been run. Choose Runtime > Run all.")
CODE_FILE, text = f"{WORK}/skyjepa_real_code.py", "\n\n".join(parts[i] for i in sorted(parts)) + "\n\nif __name__ == '__main__':\n    worker(json.loads(sys.argv[1]))\n"
CODE = code_id(text)
for path in (CODE_FILE, f"{OUT}/code_{CODE}.py"):          # one copy stays with the results
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
print("Code", CODE)

# %% [run]
# The flights, then a tiny run of every variant, to find any problem while someone is still watching.
# The tiny run's numbers mean nothing, and warnings about collapsed latents are normal in it.
def ready_file(kind, cfg, path, out):
    if not (os.path.exists(path) and os.path.exists(path + ".locked_test")):
        p = launch(CODE_FILE, dict(do="prepare", gpu=GPU, kind=kind, cfg=cfg, prepared=path, out=out, zip=f"{WORK}/neurobem.zip"), f"{WORK}/prepare.log", {"OMP_NUM_THREADS": str(os.cpu_count())})
        failed = p.wait()
        text = open(f"{WORK}/prepare.log", errors="replace").read()
        if failed:
            raise SystemExit(f"Preparing the {kind} flights failed:\n{text[-3000:]}")
        print(text)
    load_prepared(path, "cpu")                             # stops here if the file belongs to other code
    return path

TRIAL = f"{WORK}/trial_{time.time_ns()}"
os.makedirs(TRIAL)
real = ready_file("real", PRESETS[RUN], f"{OUT}/real.pt", OUT)
small = ready_file("simulated", PRESETS["quick"], f"{TRIAL}/simulated.pt", TRIAL)
tiny = {**PRESETS["quick"], "batch": PRESETS["full"]["batch"] if GPU else PRESETS["quick"]["batch"]}         # on a GPU, with the real batch size
check = {"real": (real, tiny), "simulated": (small, tiny)}
bad, late = run_parallel([(k, v, 0) for k, v in dict.fromkeys((k, v) for k, v, _ in QUEUE)], check, TRIAL, CODE_FILE, TRIAL, n=min(4, os.cpu_count()), gpu=GPU, attempts=1)
if bad or not os.path.exists(f"{TRIAL}/summary.md"):
    raise SystemExit(f"The self-check failed for {bad or 'the summary'}. Do not leave this running.")
print("Self-check passed.")

# %% [run]
if RUN == "full":
    simulated = ready_file("simulated", PRESETS["full"], f"{OUT}/simulated.pt", OUT)
    files = {"real": (real, PRESETS["full"]), "simulated": (simulated, PRESETS["full"])}
    N, SHARING, RATE = choose_parallel(CODE_FILE, simulated, PRESETS["full"], WORK, GPU)
    left = [q for q in QUEUE if not os.path.exists(f"{entry_folder(OUT, *q)}/result.json")]
    hours = lambda entries: sum(updates(k, v, files[k][1]) for k, v, _ in entries) / RATE / 3600
    if DRIVE and not backup.save(now=True):
        raise SystemExit("Copying to Google Drive does not work. Do not leave this running.")
    print("\n" + "=" * 70 + f"\nREADY TO LEAVE. {len(left)} entries left, {N} at a time."
          f"\nAbout {hours([q for q in left if q[1] in ('main', 'more seeds') and q[0] == 'real']):.1f} hours to the main question, {hours(left):.1f} hours for everything."
          f"\nIt stops after {MAX_HOURS:g} hours at the latest. Run all again continues where it stopped.\nResults go to {DRIVE or OUT}\n" + "=" * 70, flush=True)
    try:
        failed, late = run_parallel(QUEUE, files, OUT, CODE_FILE, WORK, N, GPU, SHARING, backup=backup, stop_at=time.time() + 3600 * MAX_HOURS)
        print("Failed:", failed or "none", "| not finished in time:", late or "none")
    except Exception as err:
        print(f"The launcher stopped: {type(err).__name__}: {err}")
    if SHARING:
        stop_sharing(SHARING)
    for attempt in range(6):                               # a short Drive fault must not decide
        if safe := backup.save(now=True):
            break
        time.sleep(300)
    print("Every result compared with its copy in Drive:", safe)
    if STOP_WHEN_DONE and IN_COLAB:
        try:
            if safe:
                drive.flush_and_unmount(timeout_ms=3_600_000)          # wait until Drive has received everything
        except Exception as err:
            safe = False
            print(f"Drive did not finish: {err}")
        if safe:
            from google.colab import runtime
            runtime.unassign()                                         # stop using compute units
        else:
            print("This machine is left ON, because some results may only exist here. Copy the skyjepa_real folder, then disconnect it yourself.")

# %% [markdown]
# ## Reading the results
#
# `summary.md` in the results folder starts with the answer to the main question. The rest is exploratory.
#
# - **Do not compare these numbers with the paper's.** The flights differ, and the paper does not state the horizon or test
#   data behind its main table.
# - **"No meaningful difference" and "not settled" are different answers.** The first means any gap is below 5%. The second
#   means there is not enough evidence.
# - **An interval covers the training seeds and the choice of recordings or vehicles.** It assumes that both are independent
#   draws. In made-up studies of this size with ten seeds, it missed the truth 3 to 6% of the time, as a 95% interval
#   should. Some real recordings repeat the same path, so the truth may be less certain than it looks.
# - **The paper's integrator limits every model with a probe.** It takes one simple step per 0.05 s. An independent check on
#   simulated flights found that with perfect velocities and body rates it is still about 0.08 m off after 1 s, although a
#   model can trade some velocity error for position.
# - **Beating the physics rows says nothing about JEPA.** Only the comparisons with Direct, Reconstruction and the untrained
#   control do.
# - **Fitted physics has an unfair advantage on simulated flights:** it uses the simulator's own equations.
