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
# **The flights** are [NeuroBEM](https://rpg.ifi.uzh.ch/neuro_bem/Readme.html): 75 minutes of fast indoor flight of one real
# drone. They can show whether the idea works on real aerodynamics. They cannot show whether it adapts to a new vehicle.
#
# **What changed on 23 December 2026.** The run of 22 December had a mistake of ours that was unfair to SkyJEPA. For every
# stage it kept the weights with the lowest check loss. The JEPA loss compares a model with its own moving latents, so a low
# value does not mean a good model: in two of SkyJEPA's three settings a typical seed kept the weights of update 2,400 of
# 24,000. This version keeps the final weights of the JEPA stage. The seven finished entries of that run on real flights are
# used again, because their recipes are still valid recipes. **We changed the plan after seeing results on the validation
# flights**, so the answer needs the locked test flights to confirm it.
#
# **What the trained models of that run show:**
#
# - What the mistake changed is not known, because the late weights are gone. The setting it hardly touched is `paper's weight`:
#   every seed kept weights of update 12,000 to 24,000, and its error, 0.592 m, is the highest of the three.
# - With that weight, SkyJEPA predicts its own latents well: 1 s ahead it misses 8 to 10% of their variance. A straight-line
#   readout finds less about the drone's velocity and acceleration in them than in the latents of an untrained network, but
#   far more about its heading. Heading changes slowly, so it is easy to predict, and it does not help to predict forces.
# - With the two larger weights, 18 of 20 seeds predict their own latents worse than a constant would. Most of these seeds kept
#   early weights, so this describes the mistake as much as the weight.
# - In a small trial on a laptop (batch 128, 700 updates, one or two seeds), SIGReg on the *encoded* latents, instead of the
#   predicted ones, let a straight-line readout find more of the change in velocity: 25% of its variance against 1%, at weight
#   0.32. That is only a hint, so this run tests it.
#
# **How to run.** It needs a GPU with about 16 GB of memory. The first half hour checks everything; wait for **READY TO LEAVE**
# and read its time estimate. Every session continues where the last one stopped.
#
# - **Kaggle (free):** File → Import notebook. Choose the accelerator *GPU T4 x2*. Add the earlier results as input (Add
#   Input → Upload), then Save Version → *Save & Run All*. It runs without your browser. To continue, add the output of the
#   finished version as input too, and save a new version.
# - **Colab:** put the earlier results, as a folder or a zip file, into *My Drive/skyjepa_real*. Choose Runtime → Change runtime type → a GPU,
#   then Runtime → Run all, and tick every box when Google Drive asks. Keep the tab open and the computer awake. If Colab
#   disconnects, reconnect first. Choose Run all again only if the last cell is no longer running.
#   If no progress of this run is found, nothing starts. To start from the beginning, set `START_NEW` to True.
# - **Anywhere else:** put the earlier results next to the notebook and run all cells.
#
# *The earlier results* are one zip file, in one of two forms. The notebook recognises both, whatever the file is called:
#
# - `progress_so_far.zip`: the folder `real-7_full` of this run's last session. It holds everything, also the run of 22 December.
# - `earlier_results.zip`: the folder `real-6_full` of the run of 22 December, without its simulated flights. For a new start.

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
# | **Predictive** | no physics: predicts the change in state and feeds it back |
#
# **The paper's own claim is a different one:** in its Table III, SkyJEPA has a mean position
# error of 1.43 m, *Reconstruction* 1.53 m and *Predictive* 8.80 m. It has no
# comparison with *Direct*.
#
# These are whole recipes. SkyJEPA and Direct differ in their loss, in what stays frozen and in their schedule, so a gap
# between them says which recipe works better, not why. *Reconstruction* and
# SkyJEPA differ in the first loss, and in how the first stage's weights and learning rate were chosen. *JEPA start* and *Direct, restarted* share
# their schedule and learning rates. They differ in the first loss, and so in whether the probe has already learned something when the second stage starts.
#
# Physics without neural networks: a standard model, and on real flights also a regression on 66 terms and a version
# corrected by the last 0.5 s of flight.
#
# **The plan.** Points marked with a star changed on 23 December.
#
# - **Two main questions (\*),** both about position error (RMSE) 0.5 s ahead on the validation recordings of real flights:
#   1. Is SkyJEPA, with the paper's loss, better than Direct?
#   2. Is JEPA with our change, SIGReg on the encoded latents, better than Direct?
# - **Who competes (\*):** `best of search, predicted latents` and `best of search, encoded latents`, each against Direct at the
#   learning rate, 5e-3 or 2e-3, that did best on the *check* flights. Those flights are separate from the validation flights.
#   Ten seeds each. The other SkyJEPA rows of 22 December are shown, but they do not compete. Direct's rate is
#   chosen as planned on 22 December, by the error of all check windows together: 0.219 m for 5e-3 and 0.224 m for 2e-3. If every
#   recording counts the same, 2e-3 is ahead by less than 1%. So the report also compares with each of them.
# - **The search (\*):** one seed for each of eight settings for each question: SIGReg weights from 0.002 to 5.12 and two
#   highest learning rates. One uses the paper's coefficient without our batch factor. The setting with the lowest error on the check flights, where
#   every recording counts the same, is trained again with ten new seeds. One seed cannot rank settings that are close, and seven
#   check recordings are few, so this is a screening, not proof that no better setting exists.
# - **What we expect, written down before the run:** Direct wins question 1 clearly. All SkyJEPA settings of 22 December had 0.49 to
#   0.53 m on the check flights, an untrained network 0.51 m and Direct 0.22 m. For question 2 we only have a hint from a small trial.
# - **Did the correction help?** That is judged by `best of search` against the untrained control, not by the main questions.
# - JEPA gets eight tries for each question and Direct two. That usually favours JEPA, on purpose.
# - **Kept weights (\*):** the first stage of the searches, of both `best of search` entries and of both `starting point` models
#   keeps its final weights. If a seed of a `best of search` entry breaks before the end of that stage, there is no verdict. Every stage that
#   trains on the state error keeps the best of ten checks, except the first stage of *Direct, restarted*, which has to match
#   its partner.
# - The answer is the geometric mean, over seeds, of the ratio of the two errors, with a 95% interval. It gets a verdict only
#   when both sides are finished with ten seeds. A ratio between 0.952 and 1.05 counts as no meaningful difference; that
#   limit is a convention, not a safety requirement.
# - **What this can settle:** with one drone and 14 validation recordings, expect intervals of roughly ±10 to 20%. Only a
#   large effect can be settled. The paper's own gain over its closest rival is about 6.5%, so "not settled" is a likely answer there.
# - Everything else is exploratory. It gets 95% intervals, without a correction for the number of comparisons and without
#   verdicts.
# - The horizon is 0.5 s because our physics models, tested before any training, already lose the real drone's attitude by
#   then (about 40° RMSE).
# - No model sees the validation recordings during training. Weights and settings are picked on separate recordings.
# - The test flights stay locked. They are used once, after everything else is final.
#
# ## Choices the paper does not settle, and known departures
#
# | Item | Paper | Here |
# | --- | --- | --- |
# | Kernel size and latent size | not stated; "about 9K" parameters | 5 and 16, which give 9,104 |
# | Last layer of the state encoder | not stated | linear, so latents can be negative |
# | SIGReg scale | Eq. 10 to 12 have no batch factor | multiplied by 2,048, as in the [LeJEPA code](https://github.com/rbalestr-lab/lejepa). In our short trials the latents collapsed without it |
# | SIGReg weight | 0.02; Eq. 9 sums over latent dimensions | 0.32 in `main`: the LeJEPA code averages over dimensions, and its 0.02 corresponds to 0.32 here. The search tries 0.002 to 5.12, and the paper's coefficient without the batch factor, which is 0.02 / 2,048 here |
# | Training length | 50 epochs, and a schedule of 24,000 updates; an epoch is not defined | the 24,000-update schedule |
# | History | 10 steps, called 0.5 s; Eq. 7 has 11 | 10 states, which span 0.45 s |
# | Position input | position is part of the state | measured from the last state of each window, for every model |
# | Kept weights | not stated | the final ones after a JEPA stage; otherwise the best of ten checks on separate flights |
# | Actions | motor forces, resampled with splines | the average force over each 0.05 s |
# | Integrator | Eq. 16: one first-order step per 0.05 s | one step that also moves and turns the drone by the acceleration within the step. On the real validation flights the paper's step is 0.20 m off after 0.5 s even with perfect velocities; ours is 0.005 m off |
# | Predictive baseline | details not stated | trained on 20-step rollouts; its rotations stay valid by construction |
# | Probe | an MLP; width and schedule not stated | 3 layers, width 64; Adam, 1e-3 to 1e-5 |
# | Latents that SIGReg looks at | the predicted ones | the predicted ones; half of the search tries the encoded ones |
# | Random directions of SIGReg | number not stated; "not highly sensitive" to it | 16 for each of the 20 prediction steps, drawn anew for every update: 320 in all. LeJEPA's minimal example uses 256 |
# | Forces used by step k | Eq. 14 to 16 mix two index conventions; Fig. 3 | the latent predicted for step k+1 drives the move from k to k+1 |

# %%
# Part 1 of 10: settings
import copy, hashlib, io, json, math, os, re, shutil, subprocess, sys, threading, time, zipfile
import torch, torch.nn as nn, torch.nn.functional as F

VERSION = "real-7"
CODE = "unsaved"     # replaced by a hash of Parts 1 to 9; stored with every result, so that results of different code never mix
G = 9.81
DT = 0.05            # s: one model step, 20 Hz (paper Sec. V-B)
H, T = 10, 20        # history steps and training rollout steps (Sec. V-C)
MARKS = (0.25, 0.5, 1, 2)                 # seconds ahead that are reported
MAIN = {"real": 0.5, "simulated": 1}      # the one that counts


def at(seconds):
    """Index of the predicted step that lies this many seconds ahead."""
    return round(seconds / DT) - 1


PRESETS = {
    "quick": dict(domains=40, flights=5, warmup=8, cosine=40, probe=20, batch=64, seeds=2),
    "full": dict(domains=500, flights=40, warmup=4000, cosine=20000, probe=10000, batch=2048, seeds=10),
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


class GRU(nn.Module):
    """The same as torch's GRUCell, written out so that several copies can be trained at once."""
    def __init__(self, d_in, d_hidden):
        super().__init__()
        for name, value in nn.GRUCell(d_in, d_hidden).named_parameters():
            self.register_parameter(name, nn.Parameter(value.detach()))

    def forward(self, x, h):
        r, z, n = F.linear(x, self.weight_ih, self.bias_ih).chunk(3, -1)
        r2, z2, n2 = F.linear(h, self.weight_hh, self.bias_hh).chunk(3, -1)
        r, z = torch.sigmoid(r + r2), torch.sigmoid(z + z2)
        n = torch.tanh(n + r * n2)
        return n + z * (h - n)


class Backbone(nn.Module):
    """The two encoders and the GRU, shared by every learned model here."""
    def __init__(self, stats, latent=16):
        super().__init__()
        for k in ("x_mean", "x_std", "u_mean", "u_std", "rel_std", "move_std"):
            self.register_buffer(k, stats[k])
        self.enc_x, self.enc_u = TCN(18, [8, 8, 16]), TCN(4, [4, 4, 8])
        self.to_latent, self.gru = nn.Linear(16, latent), GRU(latent + 8, 24)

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


def sigreg(S, A, knots=17, scale=2048):
    """SIGReg on latents S (B, K, D), one test per rollout step along that step's own unit directions A (K, D, directions),
    averaged. Follows the LeJEPA reference code, with its batch-size factor fixed at the paper's 2,048 so that a small trial
    batch behaves the same."""
    t = torch.linspace(0, 3, knots, device=S.device)
    phi = torch.exp(-t**2 / 2)
    w = torch.cat([t.new_ones(1), t.new_full((knots - 2,), 2.0), t.new_ones(1)]) * 3 / (knots - 1)
    xt = (S.transpose(0, 1) @ A)[..., None] * t                                        # (K, B, directions, knots)
    err = (xt.cos().mean(1) - phi) ** 2 + xt.sin().mean(1) ** 2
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
    """A world model with a physics-inspired probe."""
    def __init__(self, stats, order=2):
        super().__init__()
        self.world, self.probe = WorldModel(stats), Probe(stats, order=order)

    def forward(self, X, U):
        return self.probe.integrate(self.world.rollout(X, U), X[:, H - 1], U[:, H - 1:])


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
# up to 5e-3 over 4,000 updates, then down to 1e-4. All repeats (seeds) of a model are trained at the same time, side by side in
# one set of tensors, because one of these small models cannot keep a GPU busy. They never influence each other. The search
# trains its settings in the same way, each with its own SIGReg weight and learning rate. *JEPA start* uses the same shape
# at half length for its first stage.
# Its second stage peaks at 2e-3, so that it does not erase the first.

# %%
# Part 6 of 10: training
SKY, REC, UNTRAINED, DIRECT = "SkyJEPA", "Reconstruction + probe", "Untrained encoder + probe", "Direct + probe"
START, RESTART, PREDICTIVE = "JEPA start", "Direct, restarted", "Predictive"
SEARCHES = "search, predicted latents", "search, encoded latents"
FOUND, OURS = "best of search, predicted latents", "best of search, encoded latents"
HALF = {name: [(lam, 5e-3, on) for lam in rates] + [(lam, 1e-3, on) for lam in (0.1, 0.32)] for name, on, rates in (                   # SIGReg weight, highest learning rate, and the latents that SIGReg looks at
    (SEARCHES[0], "predicted", (0.02 / 2048, 0.002, 0.02, 0.1, 0.32, 1.28)), (SEARCHES[1], "encoded", (0.002, 0.02, 0.1, 0.32, 1.28, 5.12)))}
GRID = [tried for half in HALF.values() for tried in half]
VARIANTS = {                                               # settings that differ from train_model's defaults
    "main": {},
    "paper's weight": dict(lam=0.02),
    "heavier weight": dict(lam=1.28),
    "gentler rate": dict(peak=2e-3),
    **{name: dict(lam=[t[0] for t in half], peak=[t[1] for t in half], on=half[0][2], last=True) for name, half in HALF.items()},
    FOUND: dict(last=True, on="predicted"),                # and the weight and learning rate that its half of the search finds
    OURS: dict(last=True, on="encoded"),
    "starting point": dict(last=True),                     # and the best of the whole search for JEPA start, with the same learning rate for its control
    "no physics": {},
    "little data": dict(share=0.2),
    "paper's step": dict(order=1),
}
NEEDS_SEARCH = {(FOUND, SKY): (SEARCHES[:1], ("lam", "peak")), (OURS, SKY): (SEARCHES[1:], ("lam", "peak")),                       # which searches an entry waits for, and what it takes from them
                ("starting point", START): (SEARCHES, ("lam", "peak", "on")), ("starting point", RESTART): (SEARCHES, ("peak",))}
SETTINGS = {DIRECT: ("main", "gentler rate")}              # the better one, on the check flights, competes


def seeds_of(kind, variant, cfg):
    """The repeats of an entry: ten for the two main questions, five for everything else. The search trains one copy per setting, all
    from one seed that is used nowhere else."""
    if variant in SEARCHES:
        return [100] * len(HALF[variant])
    return list(range(min(cfg["seeds"], 10 if kind == "real" and variant in (FOUND, OURS, "main", "gentler rate", "paper's weight", "heavier weight") else 5)))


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


def jepa_loss(world, X, U, A, lam, on="predicted"):
    """Eq. 13. Targets keep their gradient, as in the paper: SIGReg, not a stop-gradient, prevents collapse. The paper applies SIGReg
    to the predicted latents; on="encoded" applies it to their targets, the encoded future states."""
    pred, target = world.rollout(X, U), world.encode_x(X)[:, 1:]
    return ((pred - target) ** 2).sum(-1).mean() + lam * sigreg(pred if on == "predicted" else target, A)


def jepa_parts(world, X, U, A, on="predicted"):
    """What the JEPA loss is made of, to understand its course: prediction error, SIGReg without its weight, and one second ahead
    the spread of the predicted and of the target latents, the share of the target's variance that the prediction misses (0 is
    perfect, 1 is no better than a constant), and the covariance of the predicted latents."""
    pred, target = world.rollout(X, U), world.encode_x(X)[:, 1:]
    away, wanted = pred[:, -1] - pred[:, -1].mean(0), target[:, -1] - target[:, -1].mean(0)
    missed = ((pred[:, -1] - target[:, -1]) ** 2).sum() / (wanted**2).sum().clamp(min=1e-30)
    return ((pred - target) ** 2).sum(-1).mean(), sigreg(pred if on == "predicted" else target, A), pred[:, -1].std(0).mean(), target[:, -1].std(0).mean(), missed, away.T @ away / (len(away) - 1)


def effective_rank(cov):
    """How many directions a covariance matrix really uses: 1 up to its size, or nan if it is not finite."""
    if not torch.isfinite(cov).all():
        return math.nan
    ev = torch.linalg.eigvalsh(cov.cpu().double()).clamp(min=0)
    q = ev / ev.sum().clamp(min=1e-30)
    return torch.exp(-(q * (q + 1e-30).log()).sum()).item()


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
    """Save obj with a checksum in front. Written to a temporary name, then renamed, so a cut cannot spoil the old file."""
    box = io.BytesIO()
    torch.save(obj, box)
    with open(path + ".tmp", "wb") as fh:
        fh.write(hashlib.sha256(box.getbuffer()).digest())
        fh.write(box.getbuffer())
    os.replace(path + ".tmp", path)


def load_file(path):
    """What save_file saved. Raises ValueError if a single byte has changed."""
    with open(path, "rb") as fh:
        mark, content = fh.read(32), fh.read()
    if hashlib.sha256(content).digest() != mark:
        raise ValueError(f"{path} is damaged")
    return torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)


def beat():
    """Tell the launcher that this process is alive."""
    if os.environ.get("HEARTBEAT"):
        with open(os.environ["HEARTBEAT"], "w") as fh:
            fh.write(str(time.time()))


class Objective(nn.Module):
    """A model with the loss of one training stage: "jepa", "reconstruction" or "state". lam=None: every copy brings its own
    SIGReg weight, as a fixed value called "lam" among its weights."""
    def __init__(self, model, kind, lam=0.32, on="predicted"):
        super().__init__()
        self.model, self.kind, self.on = model, kind, on
        self.lam = nn.Parameter(torch.zeros(()), requires_grad=False) if lam is None and kind == "jepa" else lam
        if kind == "reconstruction":
            self.decoder = Decoder()

    def forward(self, X, U, A, parts=False):
        if parts:
            return jepa_parts(self.model.world, X, U, A, self.on)
        if self.kind == "jepa":
            return jepa_loss(self.model.world, X, U, A, self.lam, self.on)
        if self.kind == "reconstruction":
            return reconstruction_loss(self.model.world, self.decoder, X, U)
        return state_loss(self.model(X, U), X)


class Together:
    """Several copies (seeds) of one objective, trained at the same time. weights: {name: (seeds, ...)}. Only names that start
    with `learn` are trained. Every copy has its own gradient clipping and its own Adam numbers."""
    def __init__(self, objective, weights, learn):
        self.objective, self.buffers = objective, dict(objective.named_buffers())
        assert set(weights) == {k for k, _ in objective.named_parameters()}
        self.learned = {k: v.detach().clone().requires_grad_() for k, v in weights.items() if k.startswith(learn)}
        self.fixed = {k: v.detach() for k, v in weights.items() if not k.startswith(learn)}
        self.opt = torch.optim.Adam(list(self.learned.values()), lr=1e-3, weight_decay=1e-5)

    def losses(self, X, U, A, shared=False):
        """One loss per copy. shared: all copies get the same windows and directions."""
        call = lambda p, f, x, u, a: torch.func.functional_call(self.objective, ({**p, **f}, self.buffers), (x, u, a))
        return torch.func.vmap(call, in_dims=(0, 0, None, None, None) if shared else 0)(self.learned, self.fixed, X, U, A)

    @torch.no_grad()
    def watch(self, X, U, A):
        """Numbers per copy that explain the curve: the size of the last gradient before clipping and, for JEPA, the parts of the loss."""
        seen = dict(gradient=self.norm.tolist())
        if self.objective.kind == "jepa":
            call = lambda p, f, x, u, a: torch.func.functional_call(self.objective, ({**p, **f}, self.buffers), (x, u, a), {"parts": True})
            *numbers, cov = torch.func.vmap(call, in_dims=(0, 0, None, None, None))(self.learned, self.fixed, X, U, A)
            seen.update(zip(("prediction", "sigreg", "spread", "target_spread", "missed"), (v.tolist() for v in numbers)), rank=[effective_rank(c) for c in cov])
        return seen

    def update(self, X, U, A, lr, limit=0.5):
        """One step of Adam. lr is one learning rate for all copies, or a list with one for each."""
        each = isinstance(lr, (list, tuple))
        for g in self.opt.param_groups:
            g["lr"] = 1.0 if each else lr
        self.opt.zero_grad(set_to_none=True)
        loss = self.losses(X, U, A)
        loss.sum().backward()                              # the copies share no weight, so each gets only its own gradient
        grads = [p.grad for p in self.learned.values()]
        self.norm = norm = sum(g.flatten(1).square().sum(1) for g in grads).sqrt()
        for g in grads:
            g.mul_((limit / (norm + 1e-6)).clamp(max=1).view(-1, *[1] * (g.dim() - 1)))
        old = [p.detach().clone() for p in self.learned.values()] if each else []
        self.opt.step()
        with torch.no_grad():
            for p, q in zip(self.learned.values(), old):   # Adam's step is proportional to its rate: take it at rate 1, then keep each copy's share
                p.copy_(q + torch.tensor(lr, dtype=p.dtype, device=p.device).view(-1, *[1] * (p.dim() - 1)) * (p - q))
        return loss.detach()


def drawn(seeds, number, count, batch, width=16, directions=16):
    """The windows (seeds, batch) and SIGReg directions (seeds, T, width, directions) of overall update `number`. They depend only
    on the seed and the number, and are drawn on the CPU, so they are the same for every model and on every machine."""
    chosen, A = [], []
    for s in seeds:
        gen = torch.Generator().manual_seed(1_000_003 * (s + 1) + number)
        chosen.append(torch.randint(count, (batch,), generator=gen))
        A.append(F.normalize(torch.randn(T, width, directions, generator=gen), dim=1))
    return torch.stack(chosen), torch.stack(A)


def train(name, objective, weights, learn, data, steps, batch, rates, seeds, recipe, first=0, ckpt=None, save_every=300, log=print, checks=10, last=False, may_break=False):
    """Adam on random training windows, all seeds at once. Checks a fixed set of windows from separate flights `checks` times
    and returns every seed's weights, and the curve: (updates done, mean training loss, check loss, what watch saw), one number per
    seed in each. A seed keeps the weights with its lowest check loss or, with last=True, those
    of its last finite check: the end of training, unless it broke. A seed that was never finite is an error or, with
    may_break=True, keeps its starting weights. first is the number of updates the models had before this stage. With
    a ckpt path, continues from its last save. A save that is damaged or was made by another recipe is set aside, never used."""
    device = data["X"].device
    recipe = fingerprint(recipe, name, learn, steps, batch, list(seeds), first, [rates(k) for k in range(0, steps, max(1, steps // 97))], CODE, VERSION, last, *weights.values())
    team = Together(objective, weights, learn)
    held = next(iter(data["sets"]["check"].values()))
    few = torch.randperm(len(held["X"]), generator=torch.Generator().manual_seed(1))[:2048]
    fixed = held["X"][few].to(device), held["U"][few].to(device), F.normalize(torch.randn(T, 16, 16, generator=torch.Generator().manual_seed(3000)), dim=1).to(device)
    S = len(seeds)
    st = dict(recipe=recipe, done=0, curve=[], best=torch.full((S,), math.inf), total=torch.zeros(S))

    @torch.no_grad()
    def load(values):
        for k, p in team.learned.items():
            p.copy_(values[k])
    for file in (ckpt, f"{ckpt}.part") if ckpt else ():
        if not os.path.exists(file):
            continue
        try:
            old = load_file(file)
            fine = old["recipe"] == recipe and {k: v.shape for k, v in old["params"].items()} == {k: p.shape for k, p in team.learned.items()}
            broken = ~torch.stack([torch.isfinite(v).flatten(1).all(1) for v in old["params"].values()]).all(0)
            fine = fine and (may_break or not (broken & ~torch.isfinite(old["best"])).any())               # a seed that broke before its first good check: start again
            if fine and old["done"] < steps:
                team.opt.load_state_dict(old["opt"])
        except Exception:                                  # a damaged file can fail in many ways
            fine = False
        if fine:
            st = {**st, **old}
            load(st["params"])
            log(f"  {name}: continues from update {st['done']}/{steps}")
            break
        os.replace(file, f"{file}.unusable")
        log(f"  {name}: {os.path.basename(file)} is damaged or belongs to another recipe; it was set aside")
    starts, total, every = data["starts"].to(device), st["total"].to(device), max(1, steps // checks)
    begin, t0 = st["done"], time.time()
    saved = beaten = t0
    if begin == 0:
        st["best_params"] = {k: p.detach().cpu().clone() for k, p in team.learned.items()}
    for k in range(begin, steps):
        chosen, A = drawn(seeds, first + k, len(starts), batch)
        X, U = batch_of(data, starts[chosen.to(device).flatten()], T)
        total += team.update(X.unflatten(0, (S, batch)), U.unflatten(0, (S, batch)), A.to(device), rates(k))
        done, now = k + 1, time.time()
        if done % every == 0 or done == steps:
            with torch.no_grad():
                check = team.losses(*fixed, shared=True).cpu()
            mean = total.cpu() / (done - (st["curve"][-1][0] if st["curve"] else 0))
            sound = torch.isfinite(check) & torch.isfinite(mean) & torch.stack([torch.isfinite(p).flatten(1).all(1) for p in team.learned.values()]).all(0).cpu()
            better = sound if last else sound & (check < st["best"])
            for key, p in team.learned.items():
                st["best_params"][key][better] = p.detach().cpu()[better]
            st["best"] = torch.where(better, check, st["best"])
            st["curve"].append((done, mean.tolist(), check.tolist(), {**team.watch(*fixed), "sound": sound.tolist()}))
            total = torch.zeros_like(total)
            log(f"  {name}: update {done:6d}/{steps}  loss {mean.median():.4g}  check {check.median():.4g} (middle of {S} seeds)  about {(now - t0) / (done - begin) * (steps - done) / 60:.1f} min left"
                + ("" if sound.all() else f"  WARNING: seeds {[s for s, ok in zip(seeds, sound) if not ok]} are not finite; their last good check counts"))
        if now - beaten > 20:
            beat()
            beaten = now
        if ckpt and done < steps and now - saved >= save_every:
            save_file({**st, "done": done, "total": total.cpu(), "params": {k: p.detach().cpu() for k, p in team.learned.items()}, "opt": team.opt.state_dict()}, f"{ckpt}.part")
            saved = now
    if begin < steps:
        if not (may_break or torch.isfinite(st["best"]).all()):
            raise RuntimeError(f"{name}: a seed was not finite at every check")
        load(st["best_params"])
        if ckpt:
            save_file({"recipe": recipe, "done": steps, "curve": st["curve"], "best": st["best"], "params": st["best_params"]}, ckpt)
            if os.path.exists(f"{ckpt}.part"):
                os.remove(f"{ckpt}.part")
    return {**team.fixed, **{k: p.detach() for k, p in team.learned.items()}}, st["curve"]


def kept_update(curve, i, last=False):
    """The update whose weights seed i kept in a stage: its lowest finite check or, with last=True, its last finite one. 0: none was
    finite, and it kept its starting weights."""
    fine = [(c[2][i], c[0]) for c in curve if (c[3]["sound"][i] if len(c) > 3 else math.isfinite(c[1][i]) and math.isfinite(c[2][i]))]
    return 0 if not fine else fine[-1][1] if last else min(fine)[1]


@torch.no_grad()
def latent_health(world, X, U):
    """On the check windows, 1 s ahead: spread per latent dimension (healthy: near 1), effective rank (at most 16), and the
    share of the target latents' variance that the prediction misses (0 is perfect)."""
    s, target = world.rollout(X[:, :H + T], U[:, :H - 1 + T])[:, -1], world.encode_x(X[:, :H + T])[:, -1]
    return dict(spread=s.std(0).mean().item(), rank=effective_rank(torch.cov(s.T)),
                missed=(((s - target) ** 2).sum() / ((target - target.mean(0)) ** 2).sum().clamp(min=1e-30)).item())


def member(model, weights, s):
    """Copy number s of a team as an ordinary model. weights: {"model.<name>": (seeds, ...)}."""
    one = copy.deepcopy(model)
    with torch.no_grad():
        for k, p in one.named_parameters():
            p.copy_(weights[f"model.{k}"][s])
    return one.eval()


def stacked(make, seeds):
    """{name: (seeds, ...)}: the starting weights that make() gives for every seed, made on the CPU."""
    each = []
    for s in seeds:
        torch.manual_seed(s)
        each.append({k: p.detach() for k, p in make().named_parameters()})
    return {k: torch.stack([e[k] for e in each]) for k in each[0]}


def train_model(name, data, cfg, seeds, folder=None, share=1.0, lam=0.32, order=2, peak=5e-3, last=False, on="predicted", log=print):
    """Train one model with all its seeds: (one trained model per seed, curves, latent checks). Every stage is saved in folder, if given.
    lam is the SIGReg weight and peak the highest learning rate of the first stage: two numbers, or two lists with one value
    for each seed. on: the latents that SIGReg looks at. last: the first of two stages keeps its final weights instead of those with the lowest check loss."""
    device, stats = data["X"].device, data["stats"][share]
    data = smaller(data, share)
    w, c, p = cfg["warmup"], cfg["cosine"], cfg["probe"]
    full, w1, c1, each = w + c + p, w // 2, c // 2, isinstance(lam, (list, tuple))
    half, rest = w1 + c1, full - w1 - c1
    start = stacked(lambda: Probed(stats), seeds)                                      # the same for every model
    curves, health = {}, []
    held = next(iter(data["sets"]["check"].values()))
    Xh, Uh = held["X"].to(device), held["U"].to(device)
    model = (Predictive(stats) if name == PREDICTIVE else Probed(stats, order)).to(device)
    if name == PREDICTIVE:
        own = stacked(lambda: Predictive(stats), [9000 + s for s in seeds])
        weights = {f"model.{k}": start.get(f"world.{k}", v) if "head" not in k else v for k, v in own.items()}
    else:
        weights = {f"model.{k}": v for k, v in start.items()}
    weights = {k: v.to(device) for k, v in weights.items()}

    def go(stage, kind, learn, steps, rates, first=0, last=False):
        nonlocal weights
        objective, all_weights = Objective(model, kind, None if each else lam, on).to(device), weights
        if each and kind == "jepa":
            all_weights = {**weights, "lam": torch.tensor(lam, dtype=torch.float32, device=device)}
        if kind == "reconstruction":
            all_weights = {**weights, **{f"decoder.{k}": v.to(device) for k, v in stacked(Decoder, [5000 + s for s in seeds]).items()}}
        new, curves[stage] = train(f"{name}, {stage}", objective, all_weights, learn, data, steps, cfg["batch"], rates, seeds, dict(data=data["id"], share=share, lam=lam, order=order, on=on),
                                   first, f"{folder}/{re.sub('[^a-z0-9]+', '_', stage)}.pt" if folder else None, log=log, last=last, may_break=each)
        weights = {k: v for k, v in new.items() if k.startswith("model.")}

    def check():
        for i, s in enumerate(seeds):
            health.append(latent_health(member(model, weights, i).world, Xh, Uh))
        log(f"  {name}: latent spread per seed " + ", ".join(f"{h['spread']:.2f}" for h in health) + "; effective rank of 16 " + ", ".join(f"{h['rank']:.1f}" for h in health))
    up_to_peak = lambda k, up, down: [rate(k, up, down, q, 1e-4) for q in peak] if each else rate(k, up, down, peak, 1e-4)
    probe = lambda k: rate(k, 0, p, 1e-3, 1e-5)
    second = lambda k: rate(k, w1 // 2, rest - w1 // 2, 2e-3, 1e-4)
    if name in (SKY, REC):
        go("stage 1", "jepa" if name == SKY else "reconstruction", ("model.world.", "decoder."), w + c, lambda k: up_to_peak(k, w, c), last=last)
        if name == SKY:
            check()
    if name in (SKY, REC, UNTRAINED):
        go("probe", "state", ("model.probe.",), p, probe, w + c)
    if name in (START, RESTART):
        go("stage 1", "jepa" if name == START else "state", ("model.world.",) if name == START else ("model.",), half, lambda k: up_to_peak(k, w1, c1), last=last)
        if name == START:
            check()
        go("stage 2", "state", ("model.",), rest, second, half)
    if name in (DIRECT, PREDICTIVE):
        go("all", "state", ("model.",), full, lambda k: up_to_peak(k, w, c + p))
    return [member(model, weights, i) for i in range(len(seeds))], curves, health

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


def typical_rmse(e, group):
    """Geometric mean over the recordings of each recording's RMSE, so that no recording counts more than another."""
    ss, c = group_sums(e, group)
    return (ss / c).clamp(min=1e-24).log().mean().div(2).exp().item()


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


def without_one(a, b, group):
    """The ratio of contrast() again, leaving out each recording or vehicle in turn, and each seed in turn: (lowest, highest) of both."""
    A, B = (torch.stack([group_sums(e, group)[0] for e in z]) for z in (a, b))
    by_group = (0.5 * ((A.sum(1, keepdim=True) - A).log() - (B.sum(1, keepdim=True) - B).log()).mean(0)).exp()
    r = 0.5 * (A.sum(1).log() - B.sum(1).log())
    by_seed = ((r.sum() - r) / (len(r) - 1)).exp()
    return (by_group.min().item(), by_group.max().item()), (by_seed.min().item(), by_seed.max().item())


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


BEST = "best setting"
CONTRASTS = (                                              # (variant, model) against (variant, model); the first two, on real flights, are the main questions
    ((FOUND, SKY), (BEST, DIRECT)),
    ((OURS, SKY), (BEST, DIRECT)),
    ((OURS, SKY), (FOUND, SKY)),
    ((FOUND, SKY), ("gentler rate", DIRECT)),
    ((OURS, SKY), ("gentler rate", DIRECT)),
    ((FOUND, SKY), ("main", DIRECT)),
    ((OURS, SKY), ("main", DIRECT)),
    ((FOUND, SKY), ("main", REC)),
    ((OURS, SKY), ("main", REC)),
    ((FOUND, SKY), ("main", UNTRAINED)),
    ((OURS, SKY), ("main", UNTRAINED)),
    (("paper's weight", SKY), ("main", DIRECT)),
    (("paper's weight", SKY), ("main", UNTRAINED)),
    (("main", REC), ("main", DIRECT)),
    (("gentler rate", DIRECT), ("main", DIRECT)),
    (("starting point", START), ("starting point", RESTART)),
    (("starting point", START), ("main", DIRECT)),
    ((FOUND, SKY), ("no physics", PREDICTIVE)),
    ((OURS, SKY), ("no physics", PREDICTIVE)),
)


QUESTIONS = {CONTRASTS[0]: ("1. SkyJEPA with the paper's loss: is it better than Direct on real flights?", "SkyJEPA"),
             CONTRASTS[1]: ("2. JEPA with our change, SIGReg on the encoded latents: is it better than Direct on real flights?", "JEPA with our change")}


def best_setting(runs, model):
    """The variant of model with the lowest error on the check flights, or None until all its settings are finished.
    Validation errors play no part."""
    if any((v, model) not in runs for v in SETTINGS[model]):
        return None
    return min(SETTINGS[model], key=lambda v: runs[v, model][1]["check_error"])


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
# All on real flights, in this order.
#
# | Variant | Question | Models | Seeds |
# | --- | --- | --- | --- |
# | `search, predicted latents` | which SIGReg weight and learning rate suit the paper's loss? | SkyJEPA, eight settings | 1 each |
# | `search, encoded latents` | the same, with SIGReg on the encoded latents | SkyJEPA, eight settings | 1 each |
# | `best of search, predicted latents` | main question 1 | SkyJEPA | 10 |
# | `best of search, encoded latents` | main question 2 | JEPA with our change | 10 |
# | `starting point` | is JEPA a good start for end-to-end training? Both use the learning rate of the best setting of all, which was chosen for frozen latents, not for this | JEPA start; Direct, restarted | 5 |
# | `no physics` | how good is the paper's other rival, a model without any physics? | Predictive | 5 |
#
# Kept from the run of 22 December, ten seeds each: `main` (SkyJEPA, Direct, Reconstruction, Untrained), `paper's weight` and
# `heavier weight` (SkyJEPA), and `gentler rate` (Direct). If that run is not found, the notebook stops, unless `TRAIN_MISSING` is on.
#
# An entry is one model with all its seeds. The code can also run the simulated flights and other variants, but they are not on
# this list.

# %%
# Part 9 of 10: preparing, training and scoring one entry
EARLIER = ("real-6", "dc88578436671b25")                  # version and code of the run of 22 December, whose sound entries still count
KEPT = [("real", v, m) for v, m in (("main", DIRECT), ("gentler rate", DIRECT), ("main", REC), ("main", UNTRAINED), ("main", SKY), ("paper's weight", SKY), ("heavier weight", SKY))]
SHARES = {"real": (1.0, 0.2), "simulated": (1.0,)}         # shares of the training data that the list uses


def updates(model, cfg):
    """Training updates of one entry. All its seeds are updated together."""
    return cfg["probe"] if model == UNTRAINED else cfg["warmup"] + cfg["cosine"] + cfg["probe"]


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


def entry_folder(out, kind, variant, model):
    return f"{out}/{kind}/" + "__".join(re.sub("[^a-zA-Z0-9]+", "_", name) for name in (variant, model))


def prepare(kind, cfg, path, device, zip_path=None, log=print):
    """Make or read the flights, score the untrained methods for every data share, and save it all to one file.
    The test sets go to a separate file. Nothing here scores or prints them."""
    data = simulated_data(cfg, device=device, log=log) if kind == "simulated" else real_data(fetch_real(zip_path, log), log)
    data["id"] = fingerprint(data["X"], torch.nan_to_num(data["U"]), data["starts"], data["group"], data["stride"], data["mass"],
                             *[v for which in sorted(data["sets"]) for w in data["sets"][which].values() for v in w.values()])
    test = data["sets"].pop("test")
    save_file(test, path + ".locked_test")
    with open(path + ".locked_test", "rb") as fh:
        locked = fh.read(32).hex()
    moved = {k: v.to(device) if k in ("X", "U", "S", "L") else v for k, v in data.items()}
    physics, data["stats"] = {}, {}
    for share in SHARES[kind]:
        methods = physics_methods(smaller(moved, share))
        data["stats"][share] = {k: v.cpu() for k, v in statistics(smaller(moved, share)).items()}      # stored, so that every GPU uses the same numbers
        physics[share] = {name: score(methods, w, device) for name, w in data["sets"]["val"].items()}
        for name, e in physics[share].items():
            log(f"{kind} flights, {name}, no neural network, {share:.0%} of the training data\n{table(e, data['sets']['val'][name]['group'])}")
    cpu = lambda v: v.cpu() if torch.is_tensor(v) else {k: cpu(u) for k, u in v.items()} if isinstance(v, dict) else v
    for table_ in (data, *data["sets"]["val"].values(), *data["sets"]["check"].values()):       # true vehicles: only the physics methods needed them
        table_.pop("S", None), table_.pop("L", None)
    save_file(dict(data=cpu(data), physics=physics, code=CODE, kind=kind, cfg=cfg if kind == "simulated" else None, locked=locked), path)


def load_prepared(path, device):
    """(data, physics scores). Row tables go to the device; window sets stay on the CPU and move in pieces."""
    saved = load_file(path)
    if saved["code"] not in (CODE, EARLIER[1]):
        raise RuntimeError(f"{path} was made by other code. Move or delete that folder.")
    data = {k: v.to(device) if k in ("X", "U", "starts") else v for k, v in saved["data"].items()}
    return data, saved["physics"]


def check_prepared(path, kind, cfg):
    """Stop now if the prepared flights are damaged, or were not made with these settings."""
    saved = load_file(path)
    if saved["code"] not in (CODE, EARLIER[1]) or (saved["kind"], saved["cfg"]) != (kind, cfg if kind == "simulated" else None):
        raise RuntimeError(f"{path} was made by other code or settings. Move or delete that folder.")
    with open(path + ".locked_test", "rb") as fh:
        mark, content = fh.read(32), fh.read()
    if mark.hex() != saved["locked"] or hashlib.sha256(content).digest() != mark:
        raise RuntimeError(f"the locked test set next to {path} is damaged. Move or delete that folder.")


def identity(kind, variant, model, cfg, data, setting, made_by=None):
    """What makes a result what it is. made_by: (version, code); None means this code."""
    return fingerprint(*(made_by or (VERSION, CODE)), kind, variant, setting, model, seeds_of(kind, variant, cfg), cfg, data["id"])


def read_entry(folder, who, seeds, data):
    """(errors, info) of a finished entry, or None if it is missing, damaged or incomplete, so that it is done again. who: the
    identities that count. A sound result of something else is an error: it is never reused and never overwritten."""
    try:
        saved = load_file(f"{folder}/result.pt")
        errors, info = saved["errors"], saved["info"]
    except Exception:                                      # a damaged file can fail in many ways
        return None
    if info["identity"] not in who:
        raise RuntimeError(f"{folder} holds a result of other code, settings or data. Move that folder away.")
    shape = {name: (len(seeds), 3, len(w["X"]), w["X"].shape[1] - H) for name, w in data["sets"]["val"].items()}
    good = set(errors) == set(shape) and all(e.shape == shape[name] and e.dtype == torch.float32 and (e >= 0).all() for name, e in errors.items())      # NaN is not >= 0
    return (errors, info) if good else None


def setting_of(kind, variant, model, cfg, data, out):
    """The settings of an entry that differ from train_model's defaults, or None if they need a search that is not finished or found nothing."""
    if (variant, model) not in NEEDS_SEARCH:
        return VARIANTS[variant]
    names, keys = NEEDS_SEARCH[variant, model]
    rows = search_rows(kind, cfg, data, out, names)
    top = winner(rows) if rows else None
    return None if top is None else {**VARIANTS[variant], **{k: v for k, v in zip(("lam", "peak", "on"), rows[top]["tried"]) if k in keys}}


def search_rows(kind, cfg, data, out, names=SEARCHES):
    """One row for every setting of these searches, in the order of GRID, or None until they are finished."""
    rows = []
    for name in names:
        if not (entry := finished(kind, name, SKY, cfg, data, out)):
            return None
        first, probe = (entry[1]["curves"][stage] for stage in ("stage 1", "probe"))
        for i, tried in enumerate(HALF[name]):
            why = ("the first stage broke" if kept_update(first, i, last=True) != first[-1][0] else "the probe was never finite" if not kept_update(probe, i)
                   else "" if math.isfinite(entry[1]["check_errors"][i]) else "its rollouts were lost")
            rows.append(dict(tried=tried, error=entry[1]["check_errors"][i], typical=entry[1]["check_typical"][i], out=why, lowest=kept_update(first, i), end=first[-1][2][i], health=entry[1]["health"][i], seen={k: v[i] for k, v in first[-1][3].items()}))
    return rows


def winner(rows):
    """The place of the best setting: the lowest position error on the check flights, where every recording counts the same, among
    the copies that trained to the end, or None if there is none. The validation flights play no part."""
    fit = [i for i, row in enumerate(rows) if not row["out"]]
    return min(fit, key=lambda i: rows[i]["typical"]) if fit else None


def finished(kind, variant, model, cfg, data, out):
    """(errors, info) of an entry, or None if it still has to be done. Entries in KEPT also count if the earlier run made them."""
    setting = setting_of(kind, variant, model, cfg, data, out)
    if setting is None:
        return None
    who = [identity(kind, variant, model, cfg, data, setting, by) for by in ((None, EARLIER) if (kind, variant, model) in KEPT else (None,))]
    return read_entry(entry_folder(out, kind, variant, model), who, seeds_of(kind, variant, cfg), data)


def weights_fit(folder, info):
    """Whether the trained weights of every seed behind a result are there, undamaged, and from the same training as the result.
    Without them a result cannot be confirmed on the test flights."""
    for stage, curve in info["curves"].items():
        path = f"{folder}/{re.sub('[^a-z0-9]+', '_', stage)}.pt"
        if not os.path.exists(path) or not sound(path):
            return False
        saved = load_file(path)
        if json.dumps(saved["curve"]) != json.dumps(curve) or not saved.get("params") or any(len(v) != len(info["seeds"]) for v in saved["params"].values()):
            return False
    return True


def run_one(kind, variant, model, data, physics, cfg, out, log):
    """Train and score one entry, unless it is already there."""
    if finished(kind, variant, model, cfg, data, out):
        log(f"{kind}, {variant}, {model}: already done")
        return
    folder, seeds, setting = entry_folder(out, kind, variant, model), seeds_of(kind, variant, cfg), setting_of(kind, variant, model, cfg, data, out)
    if setting is None:
        raise RuntimeError("this entry needs the result of the search, which is not finished or found no setting that trains to the end")
    copies = [f"weight {lam:.3g}, rate {peak:g}" for lam, peak, _ in HALF[variant]] if variant in SEARCHES else [f"seed {s}" for s in seeds]
    os.makedirs(folder, exist_ok=True)
    log(f"{kind}, {variant}, {model}: start, {len(seeds)} {'settings' if variant in SEARCHES else 'seeds'} at once" + (f"; from the search: {({k: setting[k] for k in NEEDS_SEARCH[variant, model][1]})}" if (variant, model) in NEEDS_SEARCH else ""))
    t0, device = time.time(), data["X"].device
    trained, curves, health = train_model(model, data, cfg, seeds, folder, log=log, **setting)
    known, errors = physics[setting.get("share", 1.0)], {}
    held = next(iter(data["sets"]["check"].values()))
    judge = score({name: (lambda q, m=m: m(q["X"], q["U"])) for name, m in zip(copies, trained)}, held, device)
    check_typical = [typical_rmse(judge[name][0][:, at(MAIN[kind])], held["group"]) for name in copies]
    check_errors = [rmse(judge[name][0][:, at(MAIN[kind])]) for name in copies]
    check_error = sum(check_errors) / len(check_errors)
    log(f"{kind}, {variant}, {model}: position error on the check flights, {MAIN[kind]:g} s ahead: {check_error:.4g} m on average; " + "; ".join(f"{name}: {e:.4g}" for name, e in zip(copies, check_errors)))
    for name, w in data["sets"]["val"].items():
        each = score({f"{model}, {name}": (lambda q, m=m: m(q["X"], q["U"])) for name, m in zip(copies, trained)}, w, device)
        errors[name] = torch.stack(list(each.values()))
        log(f"{kind}, {variant}, {name}\n{table({**each, **known[name]}, w['group'])}")
    info = dict(identity=identity(kind, variant, model, cfg, data, setting), version=VERSION, code=CODE, kind=kind, variant=variant, model=model, setting=setting, seeds=seeds, config=cfg,
                data=data["id"], health=health, curves=curves, check_error=check_error, check_errors=check_errors, check_typical=check_typical,
                minutes=(time.time() - t0) / 60, parameters=sum(p.numel() for p in trained[0].parameters()), device=torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
                torch=str(torch.__version__))
    with open(f"{folder}/result.json", "w") as fh:         # for people; the notebook itself reads only result.pt
        json.dump(info, fh, indent=1)
    save_file(dict(errors=errors, info=info), f"{folder}/result.pt")
    if not finished(kind, variant, model, cfg, data, out):
        raise RuntimeError("the result cannot be read back")
    log(f"{kind}, {variant}, {model}: done after {info['minutes']:.0f} min")

# %% [markdown]
# ## 9. Running the list
#
# Each entry runs as its own process, one on each GPU. In Colab, the results are copied to Google Drive every five minutes.

# %%
# Part 10 of 10: the list, the report, and running it
QUEUE = [*(("real", name, SKY) for name in SEARCHES), ("real", FOUND, SKY), ("real", OURS, SKY), ("real", "starting point", START), ("real", "starting point", RESTART), ("real", "no physics", PREDICTIVE)]
MAIN_ENTRIES = [("real", FOUND, SKY), ("real", OURS, SKY), *(("real", v, DIRECT) for v in SETTINGS[DIRECT])]
DRAWS = "273cb3f06374ae42", "517dbb8e2ac627a1"       # draws() on 22 December (Colab), and the same with the rounding of torch on Windows, which differs in the last digit


def blocked(entry, unfinished):
    """Whether an entry has to wait for a search."""
    return entry[1:3] in NEEDS_SEARCH and any(q[1] in NEEDS_SEARCH[entry[1:3]][0] for q in unfinished)


def plan(queue, hours, n):
    """{entry: hours from now until it is done}, if n entries run at once in the order of run_parallel. hours: {entry: duration}."""
    now, waiting, running, end = 0.0, list(queue), {}, {}
    while waiting or running:
        while len(running) < n and (q := next((q for q in waiting if not blocked(q, [*waiting, *running])), None)):
            waiting.remove(q)
            running[q] = now + hours[q]
        q = min(running, key=running.get)
        now = end[q] = running.pop(q)
    return end


def already(folder):
    """How many updates of an unfinished entry are saved in its folder."""
    done = {}
    for name in os.listdir(folder) if os.path.isdir(folder) else ():
        if name.endswith((".pt", ".pt.part")) and not name.startswith("result"):
            stage = name.split(".")[0]
            done[stage] = max(done.get(stage, 0), progress(f"{folder}/{name}"))
    return sum(done.values())


def draws(stats):
    """A hash of the starting weights and the first training windows of the ten seeds. They come from torch's random numbers on the CPU."""
    return fingerprint(*stacked(lambda: Probed(stats), range(10)).values(), drawn(range(10), 0, 1_000_000, 64)[0])


def look_for(name, places, work):
    """Every folder called name in the given places, also inside zip files, which are unpacked into work. places: [(folder, how
    many levels to go down)]."""
    found, todo = [], [(place, depth, True) for place, depth in places if os.path.isdir(place)]
    while todo:
        place, depth, zips = todo.pop(0)
        for entry in sorted(os.scandir(place), key=lambda e: e.name):
            if entry.is_dir() and entry.name == name:
                found.append(entry.path)
            elif entry.is_dir() and depth > 0:
                todo.append((entry.path, depth - 1, zips))
            elif zips and entry.name.endswith(".zip"):
                try:
                    with zipfile.ZipFile(entry.path) as z:
                        if any(name in member.split("/")[:-1] for member in z.namelist()):
                            box = f"{work}/unpacked_{fingerprint(entry.path, entry.stat().st_size, entry.stat().st_mtime_ns)}"
                            z.extractall(box)
                            todo.append((box, 3, False))
                except Exception as err:                   # a damaged zip file can fail in many ways
                    print(f"WARNING: {entry.path} cannot be unpacked: {err}")
    return found


def bring_over(old, out):
    """Copy the flights and the entries in KEPT from the earlier run's folder into out. A sound file in out stays, a damaged one is
    replaced, and damaged files of the old folder are left there. Nothing is taken unless out uses the same flights, and an entry
    that out trained itself is left alone."""
    def take(rel):
        if os.path.exists(f"{out}/{rel}") and sound(f"{out}/{rel}"):
            return True
        if not os.path.exists(f"{old}/{rel}") or not sound(f"{old}/{rel}"):
            return False
        os.makedirs(os.path.dirname(f"{out}/{rel}"), exist_ok=True)
        shutil.copyfile(f"{old}/{rel}", f"{out}/{rel}.tmp")
        os.replace(f"{out}/{rel}.tmp", f"{out}/{rel}")
        return True
    if not (take("real.pt.locked_test") and take("real.pt") and load_file(f"{out}/real.pt")["code"] == EARLIER[1]):
        return
    for q in KEPT:
        rel = os.path.relpath(entry_folder(out, *q), out).replace(os.sep, "/")
        if not take(f"{rel}/result.pt") or not os.path.exists(f"{old}/{rel}/result.pt") or not sound(f"{old}/{rel}/result.pt") or load_file(f"{out}/{rel}/result.pt")["info"] != load_file(f"{old}/{rel}/result.pt")["info"]:
            continue
        for name in sorted(os.listdir(f"{old}/{rel}")) if os.path.isdir(f"{old}/{rel}") else ():
            if name.endswith((".pt", ".json", ".txt")):
                take(f"{rel}/{name}")


def whole(entry, cfg, data, out):
    """Whether an entry is finished and its trained weights are there."""
    found = finished(*entry, cfg, data, out)
    return bool(found) and weights_fit(entry_folder(out, *entry), found[1])


def set_aside_loose(entries, cfg, data, out):
    """Put results without their trained weights out of the way, so that they are trained again from what is left of them. Returns
    these entries."""
    loose = [q for q in entries if finished(*q, cfg, data, out) and not whole(q, cfg, data, out)]
    for q in loose:
        folder = entry_folder(out, *q)
        os.replace(f"{folder}/result.pt", f"{folder}/result_without_weights.pt")
    return loose


def kept_early(curve):
    """How many seeds had their lowest check loss in the first third of a stage that was checked at least five times."""
    return sum(kept_update(curve, i) <= curve[-1][0] / 3 for i in range(len(curve[0][2]))) if len(curve) >= 5 else 0


def report(out, prepared, queue):
    """Markdown: every finished entry of the list, averaged over seeds, and the comparisons that were fixed in advance."""
    text, answers = [], {}
    for kind in dict.fromkeys(k for k, _, _ in queue):
        if kind not in prepared:
            continue
        data, physics = load_prepared(prepared[kind][0], "cpu")
        cfg, runs = prepared[kind][1], {}
        wanted = [(v, m) for k, v, m in dict.fromkeys([*queue, *KEPT]) if k == kind]
        for v, m in wanted:
            if found := finished(kind, v, m, cfg, data, out):
                runs[v, m] = found
        missing = [", ".join(e) for e in wanted if e not in runs]
        text += ["", f"## {kind.capitalize()} flights", "", f"Finished: {len(runs)} of {len(wanted)} entries." + (f" **Missing: {'; '.join(missing)}.**" if missing else "")]
        if loose := [f"{m} ({v})" for (v, m), (_, info) in runs.items() if not weights_fit(entry_folder(out, kind, v, m), info)]:
            text.append(f"**The trained weights of {', '.join(loose)} are missing or belong to another training.** These results cannot be confirmed on the test flights.")
        if any(info["code"] == EARLIER[1] for _, info in runs.values()) and draws(data["stats"][1.0]) not in DRAWS:
            text.append("**This machine draws other random numbers than the one of 22 December.** Equal seeds of the two runs do not share their starting weights and batches.")
        for name in SEARCHES:
            runs.pop((name, SKY), None)                    # its copies differ in their settings, so they are not averaged
        picked = {}
        for name, entry in zip(SEARCHES, (FOUND, OURS)) if kind == "real" else ():
            if not (tried := search_rows(kind, cfg, data, out, (name,))):
                continue
            top, on = winner(tried), HALF[name][0][2]
            picked[entry] = "none, because no setting trained to the end" if top is None else f"weight {tried[top]['tried'][0]:.3g}, rate {tried[top]['tried'][1]:g}, SIGReg on the {on} latents"
            text += ["", f"**The search with SIGReg on the {on} latents** ({'as in the paper' if on == 'predicted' else 'our change'}): one seed for each setting, judged on the check flights, where every recording counts the same. Best: {picked[entry]}. With one seed each, settings within a few percent of each other are not really ranked.", "",
                     f"| SIGReg weight | highest learning rate | position on the check flights, {MAIN[kind]:g} s: typical recording (m) | all windows together (m) | lowest JEPA loss at update | JEPA loss at the end | prediction error | SIGReg | latent spread | target spread | variance missed | effective rank of 16 |", "| --- |" + " --- |" * 11]
            for i, r in enumerate(tried):
                text.append(f"| {r['tried'][0]:.3g} | {r['tried'][1]:g} | {r['typical']:.4g}{' **(best)**' if i == top else ' (out: ' + r['out'] + ')' if r['out'] else ''} | {r['error']:.4g} | {r['lowest']} | "
                            + " | ".join(f"{v:.4g}" for v in (r["end"], r["seen"]["prediction"], r["seen"]["sigreg"], r["seen"]["spread"], r["seen"]["target_spread"], r["seen"]["missed"], r["seen"]["rank"])) + " |")
            text.append("")
        for (v, m), (_, info) in runs.items():
            if h := info["health"]:
                sick = sum(q["spread"] < 0.1 or q["rank"] < 2 for q in h)
                text.append(f"Latents of {m} ({v}), per seed: spread " + ", ".join(f"{q['spread']:.2f}" for q in h) + "; effective rank of 16 " + ", ".join(f"{q['rank']:.1f}" for q in h) + "; share of the variance 1 s ahead that the prediction misses " + ", ".join(f"{q['missed']:.2f}" for q in h)
                            + (f". **{sick} of {len(h)} collapsed.**" if sick else "."))
            for stage, curve in info["curves"].items():
                if (early := kept_early(curve)) and not (stage == "stage 1" and info.get("setting", {}).get("last")):
                    text.append(f"**{m} ({v}), {stage}: {early} of {len(info['seeds'])} seeds kept weights from the first third of training**, where their check loss was lowest. Be careful with this row.")
            broken = sorted({info["seeds"][i] for curve in info["curves"].values() for c in curve for i in range(len(c[2])) if not (math.isfinite(c[1][i]) and math.isfinite(c[2][i]))})
            if broken:
                text.append(f"**{m} ({v}): seeds {broken} stopped being finite during training; the best check at which they still were counts.**")
        best = {m: best_setting(runs, m) for m in SETTINGS} if kind == "real" else {}
        for m, v in best.items():
            done = [z for z in SETTINGS[m] if (z, m) in runs]
            text.append(f"Settings of {m}, position error on the check flights, all windows together: " + (", ".join(f"{z} {runs[z, m][1]['check_error']:.4g} m" for z in done) or "none finished") + (f". Best: **{v}**." if v else ". Not all finished."))
        for name, w in data["sets"]["val"].items():
            marks = [s for s in MARKS if at(s) < w["X"].shape[1] - H]
            text += ["", f"**{name}**, {len(w['X'])} windows from {len(w['group'].unique())} " + ("vehicles" if kind == "simulated" else "recordings"), "",
                     "| variant | method | seeds | " + " | ".join(f"position, {s:g} s (m)" for s in marks) + " | " + " | ".join(f"rotation, {s:g} s (deg)" for s in marks)
                     + f" | velocity, {MAIN[kind]:g} s (m/s) | median position, {MAIN[kind]:g} s (m) | rollouts lost by {marks[-1]:g} s |", "| --- | --- | --- |" + " --- |" * (2 * len(marks) + 3)]
            rows = [(v, m, e[name]) for (v, m), (e, _) in runs.items()]
            rows += [("no network" + ("" if share == 1 else ", little data"), m, e[None]) for share, sets in physics.items() for m, e in sets[name].items()]
            for v, m, e in rows:
                middle, cells = (lambda q: q.double().median().item()), []
                for i, s, f in [(i, s, rmse) for i in (0, 1) for s in marks] + [(2, MAIN[kind], rmse), (0, MAIN[kind], middle)]:
                    q = torch.tensor([f(one[i][:, at(s)]) for one in e], dtype=torch.float64)
                    cells.append(f"{q.mean():.3g}" + (f" ± {q.std():.2g}" if len(q) > 1 and torch.isfinite(q).all() else ""))
                text.append(f"| {v} | {m} | {len(e) if (v, m) in runs else ''} | " + " | ".join(cells) + f" | {int(torch.isinf(e[:, 0, :, at(marks[-1])]).sum())} of {e.shape[0] * e.shape[2]} |")
            lines, shown = [], set()
            for pair in CONTRASTS:
                one, two = ((best.get(m), m) if v == BEST else (v, m) for v, m in pair)
                if one not in runs or two not in runs or BEST in (pair[0][0], pair[1][0]) and kind != "real" or (one, two) in shown:
                    continue
                shown.add((one, two))
                n = min(len(runs[one][0][name]), len(runs[two][0][name]))              # the same seeds of both
                first, second = ([e[0][:, at(MAIN[kind])] for e in runs[z][0][name][:n]] for z in (one, two))
                ratio, lo, hi = contrast(first, second, w["group"])
                span = "no interval" if math.isnan(lo) else f"{lo:.3f} to {hi:.3f}"
                label = lambda z: f"{z[1]} ({z[0]})"
                lines.append(("- main question: " if pair in QUESTIONS else "- ") + f"{label(one)} / {label(two)}: {ratio:.3f} ({span}); per seed " + ", ".join(f"{rmse(x) / max(rmse(y), 1e-12):.2f}" for x, y in zip(first, second)))
                if pair in QUESTIONS:
                    question, who = QUESTIONS[pair]
                    first_stage = runs[one][1]["curves"]["stage 1"]
                    cut_short = [s for i, s in enumerate(runs[one][1]["seeds"]) if kept_update(first_stage, i, last=True) != first_stage[-1][0]]
                    answer = (f"**{question}** Position error {MAIN[kind]:g} s ahead, {who} / Direct ({two[0]}): {ratio:.3f} (95% interval: {span}). "
                              + (f"Verdict: **{verdict(lo, hi)}** (first: {who}, second: Direct)." if n == 10 and cfg == PRESETS["full"] and not cut_short else f"No verdict: seeds {cut_short} did not reach the end of the first stage." if cut_short else f"No verdict: this needs 10 seeds and full training, not {n} seeds." if n != 10 else "No verdict: this was only a trial with short training."))
                    answer += f" Setting: {picked[one[0]]}." if one[0] in picked else ""
                    if not math.isnan(lo):
                        (g1, g2), (s1, s2) = without_one(first, second, w["group"])
                        answer += f" Leaving out any one recording gives {g1:.3f} to {g2:.3f}; leaving out any one seed gives {s1:.3f} to {s2:.3f}."
                    answers[pair] = answer
            if lines:
                text += ["", f"Position error {MAIN[kind]:g} s ahead, as a ratio with its 95% interval (below 1: the first model is better). Exploratory, except the main questions:", *lines]
    head = [answers.get(pair, f"**{question}** No answer yet.") for pair, (question, _) in QUESTIONS.items()]
    if answers:
        head += ["**Not final.** We changed the plan on 23 December after seeing results on these same flights. One comparison for each question on the locked test flights has to confirm it.",
                 "**This does not test the paper's own claim.** The paper reports a mean position error of 1.43 m for SkyJEPA, 1.53 m for Reconstruction and 8.80 m for Predictive. It does not compare with a network like Direct, and our rebuild cannot be checked against its code.",
                 "The ratios are geometric means over the seeds. The tables below average the errors themselves, so they can look a little different."]
    return "\n".join(["# Results on the validation flights", "", f"Version {VERSION}, code {CODE}. Errors are RMSE, except where a column says median: mean ± standard deviation over seeds.", "", "\n\n".join(head), *text]) + "\n"


def speed_worker(job, device):
    """Count training updates (SkyJEPA's first stage and Direct, in turn, all seeds at once) in job["seconds"], after a common start signal."""
    data, _ = load_prepared(job["prepared"], device)
    b, stats, seeds, starts = job["cfg"]["batch"], data["stats"][1.0], list(range(job["cfg"]["seeds"])), data["starts"]
    model, weights = Probed(stats).to(device), {f"model.{k}": v.to(device) for k, v in stacked(lambda: Probed(stats), seeds).items()}
    teams = [Together(Objective(model, "jepa"), weights, ("model.world.",)), Together(Objective(model, "state"), weights, ("model.",))]

    def update(k):
        chosen, A = drawn(seeds, k, len(starts), b)
        X, U = batch_of(data, starts[chosen.to(device).flatten()], T)
        teams[k % 2].update(X.unflatten(0, (len(seeds), b)), U.unflatten(0, (len(seeds), b)), A.to(device), 1e-5)
        if device == "cuda":
            torch.cuda.synchronize()
    for k in range(4):
        update(k)
    open(f"{job['folder']}/ready_{job['index']}", "w").close()
    while not os.path.exists(f"{job['folder']}/go"):
        time.sleep(0.05)
    t0, done = time.time(), 0
    while time.time() - t0 < job["seconds"]:
        update(done)
        done += 1
    with open(f"{job['folder']}/count_{job['index']}", "w") as fh:
        fh.write(str(done / (time.time() - t0)))


def code_id(text):
    """A hash of everything that can change a trained model or its score: Parts 1 to 9."""
    return fingerprint(text.split("# Part 10 of 10")[0])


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
    folder = entry_folder(job["out"], job["kind"], job["variant"], job["model"])
    os.makedirs(folder, exist_ok=True)
    data, physics = load_prepared(job["prepared"], device)
    run_one(job["kind"], job["variant"], job["model"], data, physics, job["cfg"], job["out"], make_log(folder))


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
    """Share of the GPU's memory in use, or None if that cannot be measured."""
    try:
        text = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        used, total = (float(v) for v in text.strip().splitlines()[0].split(","))
        return used / total
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def speed(n, code, prepared, cfg, work, gpu, seconds=12):
    """(updates per second of n trainings side by side, all together; highest share of GPU memory seen, None if unknown).
    Speed 0 if any of them fails."""
    folder, peak = f"{work}/speed_{n}_{time.time_ns()}", None
    os.makedirs(folder)
    ps = [launch(code, dict(do="speed", gpu=gpu, prepared=prepared, cfg=cfg, folder=folder, index=i, seconds=seconds), f"{folder}/log_{i}") for i in range(n)]
    try:
        limit = time.time() + 300
        while len([f for f in os.listdir(folder) if f.startswith("ready")]) < n:
            if time.time() > limit or any(p.poll() is not None for p in ps):
                return 0.0, peak
            time.sleep(0.2)
        open(f"{folder}/go", "w").close()
        limit = time.time() + 10 * seconds + 60
        while any(p.poll() is None for p in ps) and time.time() < limit:
            if (used := memory_used()) is not None:
                peak = max(peak or 0.0, used)
            time.sleep(0.5)
        counts = [f"{folder}/{f}" for f in os.listdir(folder) if f.startswith("count")]
        return (sum(float(open(f).read()) for f in counts) if len(counts) == n else 0.0), peak
    finally:
        stop(ps)


def sound(path):
    """False if the checksum in front of the file does not fit. Files without one count as sound. Raises OSError if the file cannot be read."""
    if not path.endswith((".pt", ".part", ".locked_test")):
        return True
    for attempt in range(3):
        try:
            with open(path, "rb") as fh:
                mark, content = fh.read(32), fh.read()
            return hashlib.sha256(content).digest() == mark
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1)


def progress(path):
    """How many updates a saved training stage has done, or -1 if the file is damaged. Raises OSError if it cannot be read."""
    return load_file(path)["done"] if sound(path) else -1


class Backup:
    """Copies results to a Google Drive folder as they appear, and compares every copy with the original.
    A problem here is logged and tried again; it never stops the training."""
    def __init__(self, out, drive_dir=None, log=print, mount=None):
        self.out, self.drive_dir, self.log, self.mount, self.copied, self.last = out, drive_dir, log, mount, {}, 0.0
        self.busy = threading.Lock()                                                               # only one copy may write at a time

    def connected(self):
        """Whether Drive is really there. If it is not, copies would land on this machine."""
        return bool(self.drive_dir) and (not self.mount or os.path.ismount(self.mount))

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
        if not sound(source):
            raise OSError("the file on this machine is damaged; the copy in Drive was left alone")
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
        if not self.busy.acquire(timeout=900 if now else 0.1):
            self.log("an earlier copy to Drive has not ended")
            return False
        try:
            fine = self.connected() and self.copy_all(now)
            if not self.connected():                                                               # also if it went away during the copy
                self.log("Google Drive is no longer connected; the copy does not count")
                return False
            return fine
        finally:
            self.busy.release()

    def copy_all(self, now):
        self.last, fine = time.time(), True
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


def further(source, target):
    """Whether the partial save source is a later state of the same training as target. A save of another recipe is no progress,
    however many updates it has: training would refuse it."""
    return progress(source) > progress(target) and load_file(source).get("recipe") == load_file(target).get("recipe")


def restore(out, drive_dir, damaged=None):
    """Bring back files that this machine lacks, that are damaged here but sound in Drive, or, for partial saves, that are
    further along in Drive. A partial save of a stage that is finished here, or one that training refused before, stays away.
    Returns how many, and adds the files it could not use to the list damaged. Raises OSError if Drive cannot be read, rather than guess."""
    back = 0

    def same(a, b):
        if not os.path.exists(b):
            return False
        with open(a, "rb") as fa, open(b, "rb") as fb:
            return fa.read() == fb.read()

    def fail(err):
        raise err
    for root, _, names in os.walk(drive_dir, onerror=fail):
        for name in sorted(names):                         # a finished stage comes before its partial save
            source = os.path.join(root, name)
            target = os.path.join(out, os.path.relpath(source, drive_dir))
            if name.endswith(".part") and (os.path.exists(target[:-5]) and sound(target[:-5]) or any(same(source, f"{path}.unusable") for path in (source, target))):
                continue
            if not name.endswith(".tmp") and not sound(source):
                if damaged is not None:
                    damaged.append(target)
                continue
            if name.endswith(".tmp") or os.path.exists(target) and sound(target) and not (name.endswith(".part") and further(source, target)):
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.copyfile(source, target + ".tmp")
            os.replace(target + ".tmp", target)
            back += 1
    return back


def lost(damaged):
    """Which of these files have nothing sound in their place: neither the file itself nor, for a partial save, its finished stage."""
    there = lambda path: os.path.exists(path) and sound(path)
    return sorted({path for path in damaged if not (there(path) or path.endswith(".part") and there(path[:-5]))})


def resumes(entry, prepared, cfg, out, code, work, gpu, limit=600):
    """(whether the training of a half-finished entry really continues from all its saves, what it said). Starts that training on a
    copy of the results, and stops it as soon as it has read every save or refused one."""
    folder, copy, text = entry_folder(out, *entry), f"{work}/resume_{time.time_ns()}", ""
    stages = {name.split(".")[0] for name in os.listdir(folder) if name.endswith((".pt", ".pt.part")) and not name.startswith("result")}
    shutil.copytree(f"{out}/{entry[0]}", f"{copy}/{entry[0]}")
    p, end = launch(code, dict(do="run", gpu=gpu, kind=entry[0], variant=entry[1], model=entry[2], cfg=cfg, out=copy, prepared=prepared), f"{copy}/log"), time.time() + limit
    accepted = lambda: text.count("continues from update") >= len(stages)
    try:
        ended = False
        while not (ended or accepted() or "it was set aside" in text) and time.time() < end:
            time.sleep(0.5)
            ended = p.poll() is not None                   # asked before reading, so that the last words are read
            with open(f"{copy}/log", errors="replace") as fh:
                text = fh.read()
    finally:
        stop([p])
        shutil.rmtree(copy, ignore_errors=True)
    if not (ended or accepted() or "it was set aside" in text):
        text += f"\nno answer within {limit / 60:.0f} minutes; this says nothing about the save"
    return accepted() and "it was set aside" not in text, text


def run_parallel(queue, prepared, out, code, work, n, gpu, own_gpu=False, attempts=3, every=600, stuck=1800, log=None, backup=None, stop_at=math.inf, pause=(60, 300)):
    """Work through the list with n processes, each on a GPU of its own if own_gpu. Entries that need the search wait for it.
    prepared: {kind: (file, cfg)}. An entry that fails is started again after a pause and
    continues from its last save, with fewer processes at once if memory ran out. Failures that would only repeat are not tried
    again. At the time stop_at everything is stopped. Returns (entries that failed, entries that were not finished in time)."""
    log = log or make_log(out)
    waiting, running, failed, shown, copier = [(*q, 1, 0.0) for q in queue], {}, [], time.time(), None       # the last number: do not start before

    def write_report(note=""):
        try:
            text = report(out, prepared, queue) + note
            with open(f"{out}/summary.tmp", "w", encoding="utf-8") as fh:
                fh.write(text)
            os.replace(f"{out}/summary.tmp", f"{out}/summary.md")
            return text
        except Exception as err:                           # a bad report must not stop the training, or look up to date
            log(f"the summary could not be written: {type(err).__name__}: {err}")
            with open(f"{out}/summary.md", "w", encoding="utf-8") as fh:
                fh.write(f"The summary could not be written: {type(err).__name__}: {err}\n{note}")
            return ""
    try:
        while (waiting or running) and time.time() < stop_at:
            while len(running) < n and (ready := [w for w in waiting if w[4] <= time.time() and not blocked(w, [*waiting, *running.values()])]):
                waiting.remove(ready[0])
                kind, v, m, k, _ = ready[0]
                path = f"{work}/{os.path.basename(entry_folder(out, kind, v, m))}_{time.time_ns()}.log"            # a new file for every attempt
                free = min(set(range(n)) - {r[6] for r in running.values()})
                p = launch(code, dict(do="run", gpu=gpu, kind=kind, variant=v, model=m, cfg=prepared[kind][1], out=out, prepared=prepared[kind][0]), path, {"CUDA_VISIBLE_DEVICES": str(free)} if own_gpu else None)
                running[p] = (kind, v, m, k, path, time.time(), free)
            time.sleep(1)
            if backup and not (copier and copier.is_alive()):                                      # a thread of its own: a slow Drive must not hold up the list
                copier = threading.Thread(target=backup.save, daemon=True)
                copier.start()
            for p, (kind, v, m, k, path, began, _) in list(running.items()):
                if p.poll() is None:
                    try:
                        alive = max(began, os.path.getmtime(path + ".beat"))
                    except OSError:
                        alive = began
                    if time.time() - alive <= stuck:
                        continue
                    log(f"{kind}, {v}, {m}: silent for {stuck / 60:.0f} minutes, stopping it")
                    stop([p])
                del running[p]
                if p.returncode == 0 and os.path.exists(f"{entry_folder(out, kind, v, m)}/result.pt"):
                    log(f"{kind}, {v}, {m}: done; {len(waiting) + len(running)} entries left")
                    write_report()
                    continue
                reason = last_line(path)
                log(f"{kind}, {v}, {m}: FAILED, attempt {k} of {attempts}: {reason}")
                os.makedirs(f"{out}/failures", exist_ok=True)
                shutil.copyfile(path, f"{out}/failures/{os.path.basename(path)}")
                memory = "out of memory" in reason.lower()
                if memory and n > 1 and not own_gpu:
                    n -= 1
                    log(f"continuing with {n} at a time, to save memory")
                if k < attempts and not any(w in reason for w in ("not finite", "other code", "KeyError", "needs the result")):
                    waiting.insert(0, (kind, v, m, k + 1, time.time() + pause[min(k, len(pause)) - 1]))
                else:
                    failed.append((kind, v, m))
            if time.time() - shown > every:
                shown = time.time()
                log("running now:\n" + "\n".join(f"  {kind}, {v}, {m}: {last_line(path)}" for kind, v, m, _, path, *_ in running.values()))
    finally:
        stop(running)
    late = [r[:3] for r in running.values()] + [w[:3] for w in waiting]
    note = (f"\nEntries that failed: {failed}\n" if failed else "") + (f"\nNot finished within the time limit: {late}\n" if late else "")
    log(f"list ended; failed: {failed or 'none'}; not finished in time: {late or 'none'}\n{write_report(note)}")
    return failed, late

# %% [markdown]
# ## Run it

# %% [run]
RUN = "full"           #@param ["quick", "full"]
MAX_HOURS = 11         #@param {type:"number"}
STOP_WHEN_DONE = True  #@param {type:"boolean"}
TRAIN_MISSING = False  #@param {type:"boolean"}
START_NEW = False      #@param {type:"boolean"}

BEGAN, CLEARED = time.time(), False                         # True once the next cell has passed all its checks
GPUS = torch.cuda.device_count() if torch.cuda.is_available() else 0
GPU = GPUS > 0
IN_COLAB, KAGGLE = "google.colab" in sys.modules, os.path.isdir("/kaggle/working")
if RUN == "full" and not GPU:
    raise SystemExit("No GPU found. Colab: Runtime > Change runtime type. Kaggle: Settings > Accelerator > GPU T4 x2. Then run all again.")
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(GPUS)] or "none", "|", os.cpu_count(), "CPU cores | PyTorch", torch.__version__)
NAME = f"{VERSION}_{RUN}"
OUT, WORK, DRIVE = os.path.abspath(f"skyjepa_real/{NAME}"), "/tmp/work_real" if KAGGLE else os.path.abspath("work_real"), None      # results stay in OUT; in Colab, a backup copies them to DRIVE
if IN_COLAB:
    from google.colab import drive
    try:
        drive.mount("/content/drive")
    except Exception as err:
        raise SystemExit(f"Google Drive did not connect ({err}). Run this cell again and tick EVERY box in the permission window.")
    DRIVE = f"/content/drive/MyDrive/skyjepa_real/{NAME}"
    os.makedirs(DRIVE, exist_ok=True)
    if shutil.disk_usage("/content/drive/MyDrive").free < 5e9:
        print("WARNING: Google Drive seems to have less than 5 GB free. This run needs about 2 GB.")
os.makedirs(OUT, exist_ok=True)
os.makedirs(WORK, exist_ok=True)
print("Results:", DRIVE or OUT)
PLACES = [("/content/drive/MyDrive/skyjepa_real", 1), ("/content", 0)] if IN_COLAB else [("/kaggle/input", 6)] if KAGGLE else [(os.path.dirname(OUT), 0), (os.getcwd(), 0)]
earlier = ([DRIVE] if DRIVE else []) + [f for f in look_for(NAME, PLACES, WORK) if os.path.normpath(f) not in (os.path.normpath(DRIVE or OUT), OUT)]      # also as a zip file, from someone else's Drive
damaged = []
print(sum(restore(OUT, folder, damaged) for folder in earlier), "files from an earlier session brought back")
old_runs = look_for(f"{EARLIER[0]}_{RUN}", PLACES, WORK)
for folder in old_runs:
    bring_over(folder, OUT)
print("The run of 22 December:", ", ".join(old_runs) or ("already among these files" if os.path.exists(f"{OUT}/real.pt") else "not found"))
if RUN == "full" and not TRAIN_MISSING and not os.path.exists(f"{OUT}/real.pt"):
    raise SystemExit("The earlier results were not found, so nothing was started. Check that the zip file with them was uploaded completely, and to the right place. "
                     "To train its seven entries here as well, about 11 more hours on an A100, set TRAIN_MISSING to True.")
if gone := lost(damaged):
    raise SystemExit(f"These saves are damaged and there is no other copy: {[os.path.relpath(path, OUT) for path in gone]}. Nothing was started, so that you can decide: "
                     "Google Drive keeps older versions of a file for some time (right-click it, Manage versions). If you delete the damaged file, that part is trained again.")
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
# The flights, then a tiny run of the whole list, to find any problem while someone is still watching.
# The tiny run's numbers mean nothing, and warnings about collapsed latents are normal in it.
def ready_file(kind, cfg, path, out):
    if not os.path.exists(path):
        p = launch(CODE_FILE, dict(do="prepare", gpu=GPU, kind=kind, cfg=cfg, prepared=path, out=out, zip=f"{WORK}/neurobem.zip"), f"{WORK}/prepare.log", {"OMP_NUM_THREADS": str(os.cpu_count())})
        try:
            failed = p.wait(timeout=3600)
        except subprocess.TimeoutExpired:
            stop([p])
            failed = True
        text = open(f"{WORK}/prepare.log", errors="replace").read()
        if failed:
            raise SystemExit(f"Preparing the {kind} flights failed:\n{text[-3000:]}")
        print(text)
    check_prepared(path, kind, cfg)                        # stops here if the file is damaged or belongs to something else
    return path

TRIAL, CLEARED = f"{WORK}/trial_{time.time_ns()}", False
os.makedirs(TRIAL)
real, cfg = ready_file("real", PRESETS[RUN], f"{OUT}/real.pt", OUT), PRESETS[RUN]
flights, _ = load_prepared(real, "cpu")
if loose := set_aside_loose(QUEUE + KEPT, cfg, flights, OUT):
    print("Results without their trained weights, to be done again:", [q[1:] for q in loose])
kept = [q for q in KEPT if whole(q, cfg, flights, OUT)]                      # read, checked and matched with these flights
TODO = QUEUE[:4] + [q for q in KEPT if q not in kept] + QUEUE[4:]
left = [q for q in TODO if not whole(q, cfg, flights, OUT)]
print(f"Kept from the run of 22 December: {len(kept)} of {len(KEPT)} entries. Still to do: {len(left)} of {len(TODO)}.")
if RUN == "full" and len(kept) < len(KEPT) and not TRAIN_MISSING:
    raise SystemExit(f"Missing or damaged: {[q[1:] for q in KEPT if q not in kept]}. Nothing was started. Upload the zip file again, and start without the output of this session. To train them here instead, set TRAIN_MISSING to True.")
half = {q: n for q in left if (n := already(entry_folder(OUT, *q))) > 0}
if RUN == "full" and not START_NEW and not half and all(q in left for q in QUEUE):
    raise SystemExit("No progress of this run was found, so nothing was started. Check that progress_so_far.zip was uploaded completely, and to the right place. To start from the beginning instead, set START_NEW to True.")
for q, n in half.items():                                  # before anything is copied to Drive
    print(f"Found: {q[1]}, {q[2]}, with {n:,} of {updates(q[2], cfg):,} updates done. Testing whether its training continues from there ...", flush=True)
    accepted, said = resumes(q, real, cfg, OUT, CODE_FILE, WORK, GPU)
    if not accepted:
        raise SystemExit(f"This training does NOT continue from its save, so nothing was started and nothing was changed in Drive. Send these lines:\n{said[-3000:]}")
    print("Yes, it continues.")
drew = draws(flights["stats"][1.0])
print("Starting weights and first windows:", "the same as on 22 December" if drew == DRAWS[0] else "as on 22 December except for the last digit" if drew in DRAWS else "NOT those of 22 December")
report(OUT, {"real": (real, cfg)}, TODO)                   # stops here if something in the folder does not belong to this run
del flights
tiny = {**PRESETS["quick"], **({k: PRESETS["full"][k] for k in ("batch", "seeds")} if GPU else {})}         # on a GPU, with the real batch size and all seeds
bad, late = run_parallel(TODO, {"real": (real, tiny)}, TRIAL, CODE_FILE, TRIAL, n=max(1, GPUS), gpu=GPU, own_gpu=GPUS > 1, pause=(5,), stop_at=time.time() + 3600)
if bad or late or "could not be written" in open(f"{TRIAL}/summary.md", encoding="utf-8").read():
    raise SystemExit(f"The self-check failed for {bad or late or 'the summary'}. Do not leave this running.")
print("Self-check passed.")
CLEARED = True

# %% [run]
if RUN == "full":
    if not CLEARED:
        raise SystemExit("The checks in the cell above have not passed, so nothing is started. Choose Runtime > Run all.")
    RATE, memory = speed(1, CODE_FILE, real, cfg, WORK, GPU)
    if not RATE:
        raise SystemExit(f"The speed test failed; its messages are in {WORK}. Do not leave this running.")
    print(f"{RATE:.1f} updates per second" + ("" if memory is None else f", {memory:.0%} of GPU memory"))
    hours = {q: max(0, updates(q[2], cfg) - already(entry_folder(OUT, *q))) / RATE / 3600 for q in left}
    ends = plan(left, hours, max(1, GPUS))
    main_hours, all_hours = max([ends[q] for q in ends if q in QUEUE[:2] + MAIN_ENTRIES], default=0), max(ends.values(), default=0)
    if DRIVE and not backup.save(now=True):
        raise SystemExit("Copying to Google Drive does not work. Do not leave this running.")
    stop_at = BEGAN + 3600 * MAX_HOURS - (1800 if DRIVE else 600)            # time for the last copy
    print("\n" + "=" * 70 + f"\nREADY TO LEAVE. {len(left)} entries left; {len(kept)} of {len(KEPT)} kept from the run of 22 December."
          f"\nRoughly {main_hours:.1f} hours to the two main answers, {all_hours:.1f} hours for everything. These are estimates from a short speed test."
          f"\nTraining stops {(stop_at - time.time()) / 3600:.1f} hours from now at the latest. Another session continues where it stopped."
          + ("\nThe main answers will NOT be ready in this session. Start another one after it." if main_hours > (stop_at - time.time()) / 3600 else "\nThe main answers fit in this session, the rest does not." if all_hours > (stop_at - time.time()) / 3600 else "")
          + ("\nThe machine is released only when every result is in Drive." if DRIVE else "") + f"\nResults go to {DRIVE or OUT}\n" + "=" * 70, flush=True)
    failed = []
    try:
        failed, late = run_parallel(TODO, {"real": (real, cfg)}, OUT, CODE_FILE, WORK, max(1, GPUS), GPU, own_gpu=GPUS > 1, backup=backup, stop_at=stop_at)
        print("Failed:", failed or "none", "| not finished in time:", late or "none")
    except Exception as err:
        print(f"The launcher stopped: {type(err).__name__}: {err}")
    try:                                                   # judged by reading every result again, not by what the list said
        flights, _ = load_prepared(real, "cpu")
        still = [q for q in QUEUE + KEPT if not whole(q, cfg, flights, OUT)]
        with open(f"{OUT}/summary.md", "w", encoding="utf-8") as fh:
            fh.write(report(OUT, {"real": (real, cfg)}, TODO))
        print("COMPLETE: every entry is finished." if not still else f"NOT COMPLETE: {len(still)} of {len(QUEUE + KEPT)} entries are still to do: {[q[1:] for q in still]}. " + ("Some of them FAILED. Send log.txt before you start another session." if failed else "Start another session."))
    except Exception as err:
        print(f"NOT COMPLETE: the results could not be read again: {type(err).__name__}: {err}")
    safe = False
    for attempt in range(6) if DRIVE else ():              # a short Drive fault must not decide
        if safe := backup.save(now=True):
            break
        if attempt < 5:
            time.sleep(300)
    print(f"Every result compared with its copy in Drive: {safe}" if DRIVE else f"The results so far are in {OUT}")
    if STOP_WHEN_DONE and IN_COLAB:
        try:
            safe = safe and backup.connected()
            if safe:
                drive.flush_and_unmount(timeout_ms=1_800_000)          # wait until Drive has received everything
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
# `summary.md` in the results folder starts with the answers to the two main questions. The rest is exploratory.
#
# - **Look at the warnings first.** "Kept weights from the first third of training" means that most of a model's training was
#   thrown away. SkyJEPA's `main` and `heavier weight` have this warning: that is the mistake described at the top.
# - **Beating Direct is about the whole recipe.** The two differ in their loss, in what stays frozen, in how long the probe
#   trains and in how many settings were tried.
# - **Every model here is told the motor forces of the future**, as measured in flight, and flies one drone. Nothing here
#   shows control, or transfer to another drone.
# - **Do not compare these numbers with the paper's.** The flights differ, and the paper does not state the horizon or test
#   data behind its main table.
# - **"No meaningful difference" and "not settled" are different answers.** The first means any gap is below 5%. The second
#   means there is not enough evidence.
# - **An interval covers the training seeds and the choice of recordings or vehicles.** It assumes that both are independent
#   draws. In 400 made-up studies each with five and with ten seeds and 14 recordings, it contained the
#   truth in 92 to 99% of them. It does not cover the choice of settings. Some real recordings repeat the same path, so the truth may be less certain than it looks.
# - **Beating the physics rows says nothing about JEPA.** Only the comparisons with Direct, Reconstruction and the untrained
#   control do.
