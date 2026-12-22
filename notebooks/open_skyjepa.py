# %% [markdown]
# # An open, runnable SkyJEPA
#
# An unofficial, from-the-paper implementation of the world model in
# *SkyJEPA: Learning Long-Horizon World Models for Zero-Shot Sim-to-Real Control of Quadrotors*
# ([arXiv 2606.23444v2](https://arxiv.org/abs/2606.23444v2)).
#
# The [official repository](https://github.com/arplaboratory/SkyJEPA) says its training, evaluation and deployment
# code "will be released soon". When this notebook was written (21 December 2026) it held a README, a licence and
# images, so nothing here is copied from it, and nothing here can be checked against it.
#
# **What this notebook does**
#
# | Part of the paper | Here |
# | --- | --- |
# | Simulated, randomised training flights (Sec. IV-E, V-B, Table I) | yes, with a simpler tracking controller |
# | JEPA world model with SIGReg (Sec. IV-A, IV-B) | yes |
# | Physics-inspired probe (Sec. IV-C) | yes |
# | Open-loop prediction test (Table III, Fig. 8) | yes, on our own simulated flights |
# | Control with MPPI (Sec. IV-D) | not yet |
# | Real flights (Tables IV and V) | no |
#
# **What it adds**
#
# 1. **The same network without JEPA.** The paper never trains its physics-inspired integrator end to end, without
#    the latent-prediction stage. That comparison says whether JEPA itself helps.
# 2. **Physics baselines with no learning:** nominal parameters, and parameters fitted to the same 0.5 s of history
#    that the networks read.
# 3. **A split by vehicle.** No test vehicle appears in training. The paper does not say how it split its data.
# 4. **Uncertainty** on every comparison, resampled over whole vehicles.
#
# **How to run:** Runtime → Change runtime type → GPU, then Runtime → Run all. When Google Drive asks for access, tick
# **every** box: Colab needs all of them. If Drive does not work, results are downloaded to your computer instead.
# The notebook first checks itself on a tiny example and measures how many trainings fit side by side on your GPU.
# When it prints **READY FOR THE NIGHT**, you can leave it. Keep the tab open and the computer awake. If Colab
# disconnects, choose Run all again: it continues from the copy in Drive. Without Drive, first upload the downloaded
# `open_skyjepa_backup` files to Colab's Files panel. When the list is done, the notebook shuts the machine down.

# %% [markdown]
# ## Choices the paper does not settle
#
# Every one of these can change the numbers. They are choices, not facts from the paper.
#
# | Item | Paper | Here |
# | --- | --- | --- |
# | TCN kernel size, latent size | not stated; "about 9K" parameters in total | kernel 5 and latent size 16, which give 9,104 |
# | Output of the state encoder | not stated | a final linear layer: a TCN ends in ReLU, and values that are never negative cannot match a Gaussian |
# | SIGReg scale | Eq. 10 to 12 have no batch-size factor | multiplied by 2,048, the paper's batch size, as in the [authors' LeJEPA code](https://github.com/rbalestr-lab/lejepa), which has the same 17 knots and weight 0.02. In our short trials the latents collapsed at factors of 1, 64 and 256, and did not at 1,024 and 2,048 |
# | Random projections | number not stated; "not highly sensitive" to it | 64, redrawn every update, for speed. That code uses 256 |
# | Probe network and schedule | not stated | 3-layer MLP, width 64; Adam, 1e-3 to 1e-5 |
# | Which latent drives which step | Eq. 14 to 16 mix two index conventions | the latent predicted for step k+1 drives the move from k to k+1 |
# | Recorded action | "motor forces" | the commanded force, before motor lag and the unknown thrust coefficient |
# | Reference amplitude and time unit | not stated | amplitude 1 to 5 m, time sped up 1 to 3 times, capped at 10 m/s and 10 m/s² |
# | Tracking controller | mix of NMPC and MPPI | a cascaded controller with random gains and motor noise |
# | Drag units, inertia, arm length | not stated | N s/m; Flightmare's inertia rule and arm length |

# %%
# Part 1 of 9: settings
import base64, io, json, math, os, shutil, subprocess, sys, time, zipfile
import torch, torch.nn as nn, torch.nn.functional as F

G = 9.81
DT = 0.05            # s: one model step, 20 Hz (paper Sec. V-B)
H, T = 10, 20        # history steps and training rollout steps (Sec. V-C)
HORIZON = 60         # steps of the open-loop test, 3 s (Fig. 8)
M_NOM, ARM = 1.3, 0.17                                   # kg (Sec. V-A); m, Flightmare
J_NOM = (0.01408875, 0.01408875, 0.021915833)            # kg m^2: m l^2 / 12 * (4.5, 4.5, 7), Flightmare's rule
KAPPA, F_MAX = 0.016, 12.75                              # yaw torque per newton (m), Flightmare; N per motor (thrust-to-weight 4:1)

PRESETS = {
    "quick": dict(domains=40, flights_per_domain=5, warmup=10, cosine=40, probe_steps=40, batch=64, eval_starts=3),
    "full": dict(domains=500, flights_per_domain=40, warmup=4000, cosine=20000, probe_steps=10000, batch=2048, eval_starts=3),
}

# %% [markdown]
# ## 1. The simulator
#
# A rigid body with linear drag and first-order motor lag, as the paper describes. The state is position, velocity,
# rotation matrix (stored column by column) and body rates: 18 numbers. The action is four commanded motor forces.
#
# For each vehicle, everything that matters reduces to 11 numbers, which is also what makes fitting possible later:
#
# $$\dot v = c_T \Big(\sum_i s_i\Big) r_z - R\,\mathrm{diag}(c_D)\,R^\top v - g e_3,\qquad
# \dot\omega = c_\omega \odot \mathrm{mix}(s) + \gamma \odot (\omega_y\omega_z,\ \omega_z\omega_x,\ \omega_x\omega_y),\qquad
# \dot s = (u - s)/\tau$$
#
# Here $c_T = k_f/m$, $c_D = D/m$, $c_\omega$ is torque per newton over inertia, and $\gamma$ holds the inertia ratios
# of the gyroscopic term.

# %%
# Part 2 of 9: the simulator
MIX = torch.tensor([[-1., -1, 1, 1], [-1, 1, 1, -1], [1, -1, 1, -1]])     # roll, pitch, yaw signs of the four motors (X layout)


def lumped(m, J, kf, km, D, tau):
    """(B, 11): c_T, c_wx, c_wy, c_wz, c_Dx, c_Dy, c_Dz, tau, gamma_x, gamma_y, gamma_z. kf and km are factors of nominal."""
    a = ARM / math.sqrt(2)
    Jx, Jy, Jz = J.unbind(-1)
    return torch.stack([kf / m, a * kf / Jx, a * kf / Jy, KAPPA * km / Jz, *(D / m[:, None]).unbind(-1), tau,
                        (Jy - Jz) / Jx, (Jz - Jx) / Jy, (Jx - Jy) / Jz], -1)


def deriv(x, s, L):
    """Time derivative of the 18-number state for motor forces s (B, 4), in commanded newtons."""
    v, rx, ry, rz, w = x[:, 3:6], x[:, 6:9], x[:, 9:12], x[:, 12:15], x[:, 15:18]
    drag = sum(L[:, 4 + i, None] * (r * v).sum(-1, keepdim=True) * r for i, r in enumerate((rx, ry, rz)))
    dv = L[:, :1] * s.sum(-1, keepdim=True) * rz - drag
    dv = torch.cat([dv[:, :2], dv[:, 2:] - G], -1)
    wx, wy, wz = w[:, :1], w[:, 1:2], w[:, 2:]
    dR = torch.cat([wz * ry - wy * rz, wx * rz - wz * rx, wy * rx - wx * ry], -1)      # R [w]x, column by column
    dw = L[:, 1:4] * (s @ MIX.to(s).T) + L[:, 8:11] * torch.cat([wy * wz, wz * wx, wx * wy], -1)
    return torch.cat([v, dv, dR, dw], -1)


def orthonormalise(x):
    """One Newton step of R towards the nearest rotation matrix: R (3 I - R^T R) / 2."""
    C = x[:, 6:15].reshape(-1, 3, 3)                                  # rows are the columns of R
    C = 1.5 * C - 0.5 * (C @ C.transpose(1, 2)) @ C
    return torch.cat([x[:, :6], C.reshape(-1, 9), x[:, 15:]], -1)


def advance(x, s, u, L, dt, substeps):
    """Hold command u for dt. Motor lag is exact; the rigid body uses RK4. Returns (x, s)."""
    h = dt / substeps
    half, full = torch.exp(-0.5 * h / L[:, 7:8]), torch.exp(-h / L[:, 7:8])
    for _ in range(substeps):
        s_half, s_full = u + (s - u) * half, u + (s - u) * full
        k1 = deriv(x, s, L)
        k2 = deriv(x + h / 2 * k1, s_half, L)
        k3 = deriv(x + h / 2 * k2, s_half, L)
        k4 = deriv(x + h * k3, s_full, L)
        x, s = orthonormalise(x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)), s_full
    return x, s


def sample_vehicles(n, gen, device="cpu"):
    """Table I: mass, thrust and torque coefficients +-50%, inertia +-30%, motor lag 0.01 to 0.1 s, drag 0.1 to 0.5."""
    r = lambda lo, hi, *shape: lo + (hi - lo) * torch.rand(n, *shape, generator=gen)
    p = dict(m=M_NOM * r(.5, 1.5), J=torch.tensor(J_NOM) * r(.7, 1.3, 3), kf=r(.5, 1.5), km=r(.5, 1.5), D=r(.1, .5, 3), tau=r(.01, .1))
    return {k: v.to(device) for k, v in p.items()}


def nominal_lumped(n, device="cpu"):
    one = torch.ones(n, device=device)
    return lumped(M_NOM * one, torch.tensor(J_NOM, device=device).expand(n, 3), one, one, 0.3 * one[:, None].expand(n, 3), 0.055 * one)

# %% [markdown]
# ## 2. The training flights
#
# Reference paths come from the paper's Gaussian process: each axis is a sum of three periodic kernels, with the stated
# length scales and periods. Such a process is an infinite sum of sines with known weights, so we can draw from it
# exactly and differentiate it exactly. A controller then flies each path at 100 Hz, on a vehicle whose parameters it
# does not know. Like a real autopilot, it has only an estimate of its hover throttle, here within 10%.

# %%
# Part 3 of 9: the training flights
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
    """Fly one random path per vehicle row of p. Returns 20 Hz states (n, 201, 18), actions (n, 200, 4), motor forces (n, 201, 4), tracking error (n,)."""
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


def make_data(domains, flights_per_domain, seed=0, device="cpu", chunk=5000):
    """All flights, split 80/10/10 by vehicle. Flights that blow up are dropped and counted."""
    gen = torch.Generator().manual_seed(seed)
    veh = sample_vehicles(domains, gen)
    dom = torch.arange(domains).repeat_interleave(flights_per_domain)
    dom = dom[torch.randperm(len(dom), generator=gen)]
    parts = [fly({k: v[d].to(device) for k, v in veh.items()}, gen, device=device) for d in dom.split(chunk)]
    X, U, S, miss = (torch.cat(z) for z in zip(*parts))
    ok = (torch.isfinite(X).all(-1).all(-1) & (X[..., 15:18].norm(dim=-1).amax(1) < 30) & (X[..., 3:6].norm(dim=-1).amax(1) < 30)).cpu()
    n_tr, n_va = round(0.8 * domains), round(0.1 * domains)          # vehicles are random draws, so take them in order
    part = torch.where(dom < n_tr, 0, torch.where(dom < n_tr + n_va, 1, 2))
    data = dict(X=X, U=U, S=S, miss=miss, dom=dom, L=lumped(**veh)[dom].to(device), dropped=int((~ok).sum()))
    data["split"] = {name: torch.nonzero(ok & (part == i))[:, 0] for i, name in enumerate(("train", "val", "test"))}
    return data

# %% [markdown]
# ## 3. The world model
#
# **Stage 1.** Two small temporal convolution networks turn the last 10 states and the last 10 actions into a latent
# state $s_t$ and a latent action $z_t$. A GRU rolls the latent state forward. Training pulls each predicted latent
# towards the encoding of the real future (Eq. 9). SIGReg keeps the latents spread out like a unit Gaussian, so the
# encoder cannot cheat by mapping everything to one point (Eq. 10 to 13).
#
# **Stage 2.** The world model is frozen. A probe reads each predicted latent and outputs a small correction to the
# linear acceleration and a 3×4 matrix that turns motor forces into angular acceleration. A simple integrator then
# produces the states (Eq. 14 to 17).

# %%
# Part 4 of 9: the world model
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


def windows_of(seq, length):
    """(B, N, C) -> (B, N - length + 1, C, length): every run of `length` steps."""
    return seq.unfold(1, length, 1)


class Backbone(nn.Module):
    """The two encoders and the GRU cell, shared by every learned model here.
    relative=True measures position from the last state of each window, so the encoder never sees where in the world it is."""
    def __init__(self, stats, latent=16, relative=False):
        super().__init__()
        self.relative = relative
        for k, v in stats.items():
            self.register_buffer(k, v)
        self.enc_x, self.enc_u = TCN(18, [8, 8, 16]), TCN(4, [4, 4, 8])
        self.to_latent, self.gru = nn.Linear(16, latent), nn.GRUCell(latent + 8, 24)

    def encode_x(self, X):
        w = windows_of((X - self.x_mean) / self.x_std, H)
        if self.relative:
            w = torch.cat([(w[:, :, :3] - w[:, :, :3, -1:]) * (self.x_std[:3] / self.rel_std)[:, None], w[:, :, 3:]], 2)
        return self.to_latent(self.enc_x(w.flatten(0, 1))).unflatten(0, w.shape[:2])

    def encode_u(self, U):
        w = windows_of((U - self.u_mean) / self.u_std, H)
        return self.enc_u(w.flatten(0, 1)).unflatten(0, w.shape[:2])


class WorldModel(Backbone):
    """Stage 1. X (B, >= H, 18) are true states, U (B, H - 1 + K, 4) the actions up to the last predicted move."""
    def __init__(self, stats, latent=16, relative=False):
        super().__init__(stats, latent, relative)
        self.head = nn.Linear(24, latent)

    def rollout(self, X, U):
        z, s = self.encode_u(U), self.encode_x(X[:, :H])[:, 0]
        h, out = s.new_zeros(len(s), 24), []
        for k in range(z.shape[1]):
            h = self.gru(torch.cat([s, z[:, k]], -1), h)
            s = self.head(h)
            out.append(s)
        return torch.stack(out, 1)                                  # predicted latents of steps 1 .. K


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


def euler_step(x, u, dv, K):
    """Eq. 15 and 16: one 0.05 s step from state x with motor forces u, correction dv (B, 3) and matrix K (B, 3, 4)."""
    p, v, R, w = x[:, :3], x[:, 3:6], x[:, 6:15].unflatten(-1, (3, 3)).transpose(1, 2), x[:, 15:18]
    acc = u.sum(-1, keepdim=True) / M_NOM * R[:, :, 2] + dv - torch.tensor([0, 0, G], device=x.device)
    w_dot = (K @ u[..., None])[..., 0]
    R_next = R @ so3_exp(w * DT)
    return torch.cat([p + v * DT, v + acc * DT, R_next.transpose(1, 2).flatten(1), w + w_dot * DT], -1)


class Probe(nn.Module):
    """Eq. 14: latent -> (dv, K), then the integrator. Outputs are scaled by data statistics, not by vehicle parameters."""
    def __init__(self, stats, d_in=16, layers=3):
        super().__init__()
        self.register_buffer("dv_scale", stats["dv_scale"])
        self.register_buffer("K_scale", stats["K_scale"])
        dims = [d_in] + [64] * (layers - 1) + [15]
        self.net = nn.Sequential(*[m for i in range(layers) for m in ([nn.Linear(dims[i], dims[i + 1])] + ([nn.ReLU()] if i < layers - 1 else []))])

    def forces(self, s):
        o = self.net(s)
        return o[..., :3] * self.dv_scale, (o[..., 3:] * self.K_scale.repeat_interleave(4)).unflatten(-1, (3, 4))

    def integrate(self, latents, x, U):
        dv, K = self.forces(latents)
        out = []
        for k in range(latents.shape[1]):
            x = euler_step(x, U[:, k], dv[:, k], K[:, k])
            out.append(x)
        return torch.stack(out, 1)


class SkyJEPA(nn.Module):
    """Frozen world model plus probe."""
    def __init__(self, world, stats):
        super().__init__()
        self.world, self.probe = world.requires_grad_(False), Probe(stats)

    def forward(self, X, U):
        with torch.no_grad():
            s = self.world.rollout(X, U)
        return self.probe.integrate(s, X[:, H - 1], U[:, H - 1:])

# %% [markdown]
# ## 4. The learned models it must beat
#
# - **Direct + physics probe.** The same encoders, GRU, probe and integrator, trained end to end on the state error in
#   one stage. No latent targets, no SIGReg. If SkyJEPA is not better than this, the JEPA stage is not what helps.
# - **Predictive.** The usual autoregressive model: the same encoders and GRU predict the change in state, which is fed
#   back in as input. This follows the paper's "Predictive" baseline, whose architecture is not stated.
# - **JEPA + fine-tuning.** Our own addition: start from the finished SkyJEPA, then train everything end to end on the state
#   error, with a learning rate falling from 1e-3 to 1e-5. It asks whether JEPA is a good starting point. It gets the most
#   training of all, so compare it with the longer-trained direct model as well.

# %%
# Part 5 of 9: the rival models
class DirectPI(nn.Module):
    def __init__(self, stats, relative=False):
        super().__init__()
        self.world, self.probe = WorldModel(stats, relative=relative), Probe(stats)

    def forward(self, X, U):
        return self.probe.integrate(self.world.rollout(X, U), X[:, H - 1], U[:, H - 1:])


class Predictive(Backbone):
    def __init__(self, stats, relative=False):
        super().__init__(stats, relative=relative)
        self.head = nn.Linear(24, 18)

    def forward(self, X, U):
        z, hist = self.encode_u(U), X[:, :H]
        h, out = X.new_zeros(len(X), 24), []
        for k in range(z.shape[1]):
            h = self.gru(torch.cat([self.encode_x(hist)[:, 0], z[:, k]], -1), h)
            x = hist[:, -1] + self.head(h) * self.dx_std
            hist = torch.cat([hist[:, 1:], x[:, None]], 1)
            out.append(x)
        return torch.stack(out, 1)

# %% [markdown]
# ## 5. Training
#
# The world model uses the paper's settings: Adam with weight decay 1e-5, gradients clipped at 0.5, a learning rate that
# rises to 5e-3 over 4,000 updates and then falls to 1e-4 over 20,000, and batches of 2,048. The two rival models get the
# same settings and the same number of updates. SkyJEPA also gets its separate probe stage, so it trains for longer than
# they do.
#
# **Watch the latent check** printed after stage 1. A healthy world model has a spread near 1 and uses most of its 16
# dimensions. In a short trial of 2,000 updates with batches of 128, ours reached a spread of 0.68 and an effective rank
# of 3. Whether the full run gets further is not known yet.

# %%
# Part 6 of 9: training
def statistics(data):
    """Means and scales from training flights only."""
    ids = data["split"]["train"][:4000]
    X, U = data["X"][ids], data["U"][ids]
    d = X[:, 1:] - X[:, :-1]
    acc = d[..., 3:6] / DT - U.sum(-1, keepdim=True) / M_NOM * X[:, :-1, 12:15] + torch.tensor([0, 0, G], device=X.device)
    flat = lambda z: z.flatten(0, 1)
    return dict(x_mean=flat(X).mean(0), x_std=flat(X).std(0), u_mean=flat(U).mean(0), u_std=flat(U).std(0), dx_std=flat(d).std(0), rel_std=flat(X[:, H - 1:, :3] - X[:, :1 - H, :3]).std(0),
                dv_scale=flat(acc).std(0), K_scale=flat(d[..., 15:18] / DT).std(0) / flat(U - U.mean(-1, keepdim=True)).std())


def batch_of(data, ids, starts, steps):
    """States (B, H + steps, 18) and actions (B, H - 1 + steps, 4) from flight ids and first steps."""
    i = starts[:, None] + torch.arange(H + steps, device=starts.device)
    return data["X"][ids[:, None], i], data["U"][ids[:, None], i[:, :-1]]


def lr_schedule(k, warmup, cosine, peak=5e-3, last=1e-4):
    if k < warmup:
        return peak * (k + 1) / warmup
    return last + 0.5 * (peak - last) * (1 + math.cos(math.pi * min(1, (k - warmup) / cosine)))


def state_loss(pred, X):
    """Eq. 17: squared error of the full state, summed over its 18 numbers, averaged over steps and batch."""
    return ((pred - X[:, H:]) ** 2).sum(-1).mean()


def jepa_loss(model, X, U, gen, lam=0.02, scale=2048):
    """Eq. 13. Targets keep their gradient, as in the paper: SIGReg, not a stop-gradient, prevents collapse."""
    pred, target = model.rollout(X, U), model.encode_x(X)[:, 1:]
    fit = ((pred - target) ** 2).sum(-1).mean()
    return fit + lam * sigreg(pred, gen, scale=scale), fit


def save_file(obj, path):
    """Write to a temporary name, then rename, so a cut during the save cannot spoil the old file."""
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def train(params, loss_fn, data, steps, batch, lr_of, seed, name, ckpt=None, save_every=300, log=print):
    """Adam on random windows of the training flights. Raises if the loss stops being finite.
    With a ckpt path, saves to ckpt.part every save_every seconds and to ckpt at the end, and continues from either."""
    params = [p for p in params if p.requires_grad]
    device, ids = data["X"].device, data["split"]["train"].to(data["X"].device)
    opt = torch.optim.Adam(params, lr=1e-3, weight_decay=1e-5)
    gen = torch.Generator(device).manual_seed(1000 + seed)
    start, curve, total, every = 0, [], torch.zeros((), device=device), max(1, steps // 10)
    saved = [f for f in (ckpt, f"{ckpt}.part") if ckpt and os.path.exists(f)]
    if saved:
        old = torch.load(saved[0], map_location="cpu", weights_only=True)
        with torch.no_grad():
            for p, v in zip(params, old["params"], strict=True):
                p.copy_(v)
        start, curve = old["done"], old["curve"]
        if start < steps:
            opt.load_state_dict(old["opt"])
            gen.set_state(old["gen"])
            total = old["total"].to(device)
        log(f"  {name}: continues from update {start}/{steps}")
    n_start, t0 = data["X"].shape[1] - (H + T) + 1, time.time()
    last = t0
    for k in range(start, steps):
        for g in opt.param_groups:
            g["lr"] = lr_of(k)
        f = ids[torch.randint(len(ids), (batch,), generator=gen, device=device)]
        loss = loss_fn(*batch_of(data, f, torch.randint(n_start, (batch,), generator=gen, device=device), T), gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 0.5)
        opt.step()
        total = total + loss.detach()
        done = k + 1
        if done % every == 0:
            curve.append((done, (total / every).item()))
            total = torch.zeros((), device=device)
            if not math.isfinite(curve[-1][1]):
                raise RuntimeError(f"{name}: loss is not finite at update {done}")
            log(f"  {name}: update {done:6d}/{steps}  loss {curve[-1][1]:.4g}  about {(time.time() - t0) / (done - start) * (steps - done) / 60:.1f} min left")
        if ckpt and (done == steps or time.time() - last >= save_every):
            state = dict(done=done, params=[p.detach().cpu() for p in params], curve=curve)
            if done < steps:
                state.update(opt=opt.state_dict(), gen=gen.get_state(), total=total.cpu())
            save_file(state, ckpt if done == steps else f"{ckpt}.part")
            if done == steps and os.path.exists(f"{ckpt}.part"):
                os.remove(f"{ckpt}.part")
            last = time.time()
    return curve


@torch.no_grad()
def latent_health(model, data, split="val", n=2000):
    """Collapse check on the model's own predictions: per-dimension spread (should be near 1), effective rank (at most 16),
    and the share of the target latents' variance that the prediction misses (0 is perfect)."""
    ids = data["split"][split].to(data["X"].device)
    ids = ids[torch.arange(n, device=ids.device) % len(ids)]
    X, U = batch_of(data, ids, torch.arange(n, device=ids.device) % (data["X"].shape[1] - H - T + 1), T)
    s, target = model.rollout(X, U)[:, -1], model.encode_x(X)[:, -1]
    ev = torch.linalg.eigvalsh(torch.cov(s.T).cpu()).clamp(min=0)
    q = ev / ev.sum().clamp(min=1e-30)
    return dict(std_mean=s.std(0).mean().item(), effective_rank=torch.exp(-(q * (q + 1e-30).log()).sum()).item(),
                unexplained=(((s - target) ** 2).sum() / ((target - target.mean(0)) ** 2).sum()).item())


def fewer_vehicles(data, share):
    """The same data with only the first share of the training vehicles (at least 4)."""
    ids = data["split"]["train"]
    keep = max(4, round(share * (int(data["dom"][ids].max()) + 1)))
    return {**data, "split": {**data["split"], "train": ids[data["dom"][ids] < keep]}}


def train_all(data, cfg, seed=0, folder=None, relative=False, lam=0.02, scale=2048, longer=1, vehicles=1.0, tune=False, only_sky=False, log=print):
    """The learned models of one run: {name: model}, training curves, latent check. Saves each stage in folder, if given."""
    if vehicles < 1:
        data = fewer_vehicles(data, vehicles)
    device, stats = data["X"].device, statistics(data)
    warmup, cosine, n = cfg["warmup"], cfg["cosine"] * longer, cfg["probe_steps"] * longer
    steps = warmup + cosine
    lr = lambda k: lr_schedule(k, warmup, cosine)
    gentle = lambda total: lambda k: 1e-5 + 0.5 * (1e-3 - 1e-5) * (1 + math.cos(math.pi * k / total))
    go = lambda name, stage, model, loss, total, rate: train(model.parameters(), loss, data, total, cfg["batch"], rate, seed, name,
                                                             f"{folder}/{stage}.pt" if folder else None, log=log)
    state = lambda m: lambda X, U, g: state_loss(m(X, U), X)
    torch.manual_seed(seed)
    world = WorldModel(stats, relative=relative).to(device)
    direct, predictive = DirectPI(stats, relative).to(device), Predictive(stats, relative).to(device)
    curves = {"world model": go("SkyJEPA stage 1", "world", world, lambda X, U, g: jepa_loss(world, X, U, g, lam, scale)[0], steps, lr)}
    health = latent_health(world, data)
    log("  latent check: " + ", ".join(f"{k} {v:.3f}" for k, v in health.items()))
    if health["std_mean"] < 0.1 or health["effective_rank"] < 2:
        log("  WARNING: the latents have collapsed. Do not read SkyJEPA's numbers below as a fair test of the method.")
    elif health["effective_rank"] < 8:
        log("  NOTE: the latents use fewer than half of their 16 dimensions, so stage 1 may be under-trained or partly collapsed.")
    torch.manual_seed(10_000 + seed)                                                    # so a resumed run starts its probe from the same weights
    sky = SkyJEPA(world, stats).to(device)
    curves["probe"] = go("SkyJEPA stage 2 (probe)", "probe", sky.probe, state(sky), n, gentle(n))
    models = {"SkyJEPA": sky}
    if tune:
        tuned = DirectPI(stats, relative).to(device)
        tuned.world.load_state_dict(world.state_dict())
        tuned.probe.load_state_dict(sky.probe.state_dict())
        curves["JEPA + fine-tuning"] = go("JEPA + fine-tuning", "tuned", tuned, state(tuned), steps, gentle(steps))
        models["JEPA + fine-tuning"] = tuned
    if not only_sky:
        for name, stage, m in (("Direct + physics probe", "direct", direct), ("Predictive", "predictive", predictive)):
            curves[name] = go(name, stage, m, state(m), steps, lr)
            models[name] = m
    return models, curves, health

# %% [markdown]
# ## 6. Physics with no training
#
# - **Nominal physics:** the simulator's equations with the nominal vehicle's numbers.
# - **Fitted physics:** the same equations, with nine vehicle numbers and the four starting motor forces fitted to the
#   same 0.5 s of history that the networks read. The only prior knowledge is the average and spread of those numbers
#   over the *training* vehicles.
# - **True parameters:** told the real vehicle numbers and motor forces. Its error comes only from averaging the 100 Hz
#   commands to 20 Hz, so no method on these inputs should be expected to beat it by much.
#
# **This favours physics.** The fit uses the same equations that made the data. On a real vehicle, the equations would
# be wrong in ways this test cannot show.

# %%
# Part 7 of 9: physics with no training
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


def fit_prior(data):
    """Mean and spread of the nine logs over training vehicles, and the one-step miss of the true parameters on training flights."""
    ids = data["split"]["train"]
    theta = fit_logs(data["L"][ids].double())
    f = ids[:2000]
    miss = one_step_miss(data["L"][f].double(), data["S"][f, 50].double(), data["X"][f, 50:50 + H].double(), data["U"][f, 50:50 + H - 1].double())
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


def physics_methods(data, prior):
    """{name: function(X, U, flight ids, first steps) -> predicted states}."""
    def nominal(X, U, f, k):
        L = nominal_lumped(len(X), X.device).double()
        s = motor_history(U[:, 0].double(), U[:, :H - 1].double(), L[:, 7:8])[:, -1]
        return physics_rollout(L, s, X[:, H - 1].double(), U[:, H - 1:].double())
    def fitted(X, U, f, k):
        L, s = fit_physics(X[:, :H], U[:, :H - 1], prior)
        return physics_rollout(L, s, X[:, H - 1].double(), U[:, H - 1:].double())
    def oracle(X, U, f, k):
        return physics_rollout(data["L"][f].double(), data["S"][f, k + H - 1].double(), X[:, H - 1].double(), U[:, H - 1:].double())
    return {"Nominal physics": nominal, "Fitted physics": fitted, "True parameters": oracle}

# %% [markdown]
# ## 7. The open-loop test
#
# Each model sees 0.5 s of real flight, then predicts the next 3 s from the actions alone. Errors are position distance
# and rotation angle, as in Eq. 31 to 34. Ranges are 95% intervals from resampling whole vehicles, because flights of the
# same vehicle are not independent.

# %%
# Part 8 of 9: the test
LEARNED = ["SkyJEPA", "JEPA + fine-tuning", "Direct + physics probe", "Predictive"]
ORDER = LEARNED + ["Nominal physics", "Fitted physics", "True parameters"]
PAIRS = (("SkyJEPA", "Direct + physics probe"), ("SkyJEPA", "Predictive"), ("SkyJEPA", "Fitted physics"),
         ("JEPA + fine-tuning", "Direct + physics probe"), ("Direct + physics probe", "Fitted physics"))


def pose_errors(pred, truth):
    """Position error (m) and rotation angle (deg), each (B, steps). The angle uses atan2, so small angles stay accurate."""
    pred, truth = pred.double(), truth.double()
    P, Q = (z[..., 6:15].unflatten(-1, (3, 3)) for z in (pred, truth))
    E = Q @ P.transpose(-1, -2)                                                        # R_true^T R_pred
    sin = 0.5 * torch.stack([E[..., 2, 1] - E[..., 1, 2], E[..., 0, 2] - E[..., 2, 0], E[..., 1, 0] - E[..., 0, 1]], -1).norm(dim=-1)
    cos = 0.5 * (E.diagonal(dim1=-2, dim2=-1).sum(-1) - 1)
    return (pred[..., :3] - truth[..., :3]).norm(dim=-1), torch.rad2deg(torch.atan2(sin, cos))


def nearest_rotation(x):
    """Replace R by the nearest rotation. Only the Predictive model needs it."""
    U, _, V = torch.linalg.svd(x[..., 6:15].double().nan_to_num(0, 0, 0).unflatten(-1, (3, 3)))
    d = torch.ones(*U.shape[:-1], dtype=U.dtype, device=U.device)
    d[..., -1] = torch.linalg.det(U @ V)
    return torch.cat([x[..., :6].double(), ((U * d[..., None, :]) @ V).flatten(-2), x[..., 15:].double()], -1)


@torch.no_grad()
def evaluate(models, data, split="val", starts=3, chunk=1000, physics=True):
    """{name: (position errors, rotation errors)}, each (windows, 60), and the vehicle of every window."""
    device = data["X"].device
    ids = data["split"][split].to(device)
    first = torch.linspace(0, data["X"].shape[1] - (H + HORIZON), starts).round().long().to(device)
    f, k = ids.repeat_interleave(starts), first.repeat(len(ids))
    methods = {**{n: (lambda X, U, f, k, m=m: m(X, U)) for n, m in models.items()}, **(physics_methods(data, fit_prior(data)) if physics else {})}
    out = {}
    for name in [n for n in ORDER if n in methods]:
        parts = []
        for fi, ki in zip(f.split(chunk), k.split(chunk)):
            X, U = batch_of(data, fi, ki, HORIZON)
            seen = X.clone()
            seen[:, H:] = float("nan")                                                 # the future is hidden from every method
            pred = methods[name](seen, U, fi, ki)
            bad = ~torch.isfinite(pred).all(-1)
            pos, ang = pose_errors(nearest_rotation(pred) if name == "Predictive" else pred, X[:, H:])
            parts.append((pos.masked_fill(bad, float("inf")).cpu(), ang.masked_fill(bad, 180.0).cpu()))
        out[name] = tuple(torch.cat(z) for z in zip(*parts))
    return out, data["dom"][f.cpu()]


def rmse(e):
    return e.pow(2).mean().sqrt().item()


def bootstrap(e, dom, other=None, n=1000, seed=0):
    """95% interval of the RMSE, or of RMSE(e) / RMSE(other) on the same windows, resampling whole vehicles."""
    gen = torch.Generator().manual_seed(seed)
    _, g = dom.unique(return_inverse=True)
    m = int(g.max()) + 1
    add = lambda v: torch.zeros(m, dtype=torch.float64).index_add_(0, g, v.double())
    pick = torch.randint(m, (n, m), generator=gen)
    a, c = add(e**2)[pick].sum(1), add(torch.ones_like(e))[pick].sum(1)
    stat = (a / c).sqrt() if other is None else (a / add(other**2)[pick].sum(1)).sqrt()
    return stat.quantile(torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()


def table(results, dom, seconds=(1, 2, 3)):
    """Markdown table of RMSE, with 95% intervals for position."""
    rows = ["| model | " + " | ".join(f"position, {s} s (m)" for s in seconds) + " | " + " | ".join(f"rotation, {s} s (deg)" for s in seconds) + " | failed |",
            "| --- |" + " --- |" * (2 * len(seconds) + 1)]
    for name in [n for n in ORDER if n in results]:
        pos, ang = results[name]
        cells = []
        for s in seconds:
            e = pos[:, round(s / DT) - 1]
            lo, hi = bootstrap(e, dom)
            cells.append(f"{rmse(e):.3g} ({lo:.3g} to {hi:.3g})")
        cells += [f"{rmse(ang[:, round(s / DT) - 1]):.3g}" for s in seconds]
        rows.append(f"| {name} | " + " | ".join(cells) + f" | {int(torch.isinf(pos[:, -1]).sum())} of {len(pos)} |")
    return "\n".join(rows)


def comparisons(results, dom, pairs=PAIRS, seconds=2):
    """Ratios of position RMSE on the same windows. Below 1 means the first model is better."""
    out = []
    for a, b in [p for p in pairs if p[0] in results and p[1] in results]:
        ea, eb = (results[n][0][:, round(seconds / DT) - 1] for n in (a, b))
        lo, hi = bootstrap(ea, dom, eb)
        verdict = f"{a} is better" if hi < 1 else f"{b} is better" if lo > 1 else "no clear difference"
        out.append(f"{a} / {b}, position error at {seconds} s: {rmse(ea) / rmse(eb):.3g} (95% interval {lo:.3g} to {hi:.3g}): {verdict}, for this training seed")
    return "\n".join(out)


STYLE = {"SkyJEPA": ("#257de0", "-"), "Direct + physics probe": ("#f47230", "-"), "Predictive": ("#00b894", "-"), "Fitted physics": ("#f2a600", "-"),
         "JEPA + fine-tuning": ("#ee7fac", "-"),
         "Nominal physics": ("#666666", (0, (6, 4))), "True parameters": ("#666666", (0, (1, 2)))}


def plot(results, title, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharex=True)
    t = DT * torch.arange(1, HORIZON + 1)
    for ax, i, unit in ((axes[0], 0, "Position error, RMSE (m)"), (axes[1], 1, "Rotation error, RMSE (deg)")):
        for name in [n for n in ORDER if n in results]:
            c, ls = STYLE[name]
            ax.plot(t, results[name][i].pow(2).mean(0).sqrt(), color=c, ls=ls, lw=2, label=name, solid_capstyle="round")
        ax.set(xlabel="Seconds ahead", title=unit, yscale="log", xlim=(0, 3))
        ax.grid(axis="y", color="#e6e6e6", lw=1)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=140)
    return fig

# %% [markdown]
# ## 8. The list of experiments
#
# Fixed on 21 December 2026, before any full-size run. The first seed of every variant comes first, so the results are
# useful wherever the session ends.
#
# | Variant | Question | Learned models |
# | --- | --- | --- |
# | `paper` | The paper's settings. Does SkyJEPA beat the same network without JEPA, and fitted physics? | all four |
# | `few vehicles` | With a tenth of the training vehicles, does JEPA need less data? | all four |
# | `relative position` | Does it help if the encoder does not see its place in the world? | all but fine-tuning |
# | `stronger SIGReg` | Does a weight of 0.1 instead of 0.02 make better use of the latent dimensions? | SkyJEPA |
# | `strongest SIGReg` | And 0.5? | SkyJEPA |
# | `SIGReg as printed` | Does the paper's equation, without the batch-size factor, collapse at full size too? | SkyJEPA |
# | `longer training` | Does the order of the models change with three times the updates? | all four |

# %%
# Part 9 of 9: the experiments
VARIANTS = {
    "paper": dict(tune=True),
    "few vehicles": dict(tune=True, vehicles=0.1),
    "relative position": dict(relative=True),
    "stronger SIGReg": dict(lam=0.1, only_sky=True),
    "strongest SIGReg": dict(lam=0.5, only_sky=True),
    "SIGReg as printed": dict(scale=1, only_sky=True),
    "longer training": dict(tune=True, longer=3),
}
SEEDS = {"paper": 5, "few vehicles": 5, "relative position": 5, "stronger SIGReg": 5, "strongest SIGReg": 3, "SIGReg as printed": 2, "longer training": 3}
QUEUE = [(v, s) for s in range(5) for v in VARIANTS if s < SEEDS[v]]
MARKS = (1, 2, 3)      # seconds ahead that the tables report


def make_log(folder):
    def log(text):
        line = time.strftime("%Y-%m-%d %H:%M:%S  ", time.gmtime()) + text              # UTC
        print(line, flush=True)
        with open(f"{folder}/log.txt", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    return log


def numbers(results):
    """What is kept of every method: the RMSE at each of the 60 steps, and how many rollouts failed."""
    return {n: dict(position=p.pow(2).mean(0).sqrt().tolist(), rotation=r.pow(2).mean(0).sqrt().tolist(), failed=int(torch.isinf(p[:, -1]).sum()), windows=len(p))
            for n, (p, r) in results.items()}


def window_errors(results, dom):
    """The error of every single rollout at the marks, (position and rotation, windows, marks), in half precision to keep files small."""
    steps = [round(s / DT) - 1 for s in MARKS]
    return {"vehicle": dom, **{n: torch.stack([p[:, steps], r[:, steps]]).half() for n, (p, r) in results.items()}}


def run_one(variant, seed, data, cfg, split, physics, out, log):
    """Train and test one entry of the list, or skip it if its result file exists. physics: (results, vehicles) of the untrained methods."""
    folder = f"{out}/{variant.replace(' ', '_')}_s{seed}"
    if os.path.exists(f"{folder}/result.json"):
        log(f"{variant}, seed {seed}: already done")
        return
    os.makedirs(folder, exist_ok=True)
    log(f"{variant}, seed {seed}: start")
    t0 = time.time()
    models, curves, health = train_all(data, cfg, seed, folder, log=log, **VARIANTS[variant])
    learned, dom = evaluate(models, data, split, cfg["eval_starts"], physics=False)
    results = {**learned, **physics[0]}
    assert torch.equal(dom, physics[1])
    save_file(window_errors(learned, dom), f"{folder}/window_errors.pt")
    title = f"{variant}, seed {seed}, {split} vehicles"
    log(f"{title}\n{table(results, dom, MARKS)}\n\n{comparisons(results, dom)}")
    import matplotlib.pyplot as plt
    plt.close(plot(results, title, f"{folder}/errors.png"))
    info = dict(variant=variant, seed=seed, split=split, config=cfg, health=health, curves=curves, results=numbers(results), minutes=(time.time() - t0) / 60,
                device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", torch=torch.__version__)
    with open(f"{folder}/result.tmp", "w") as fh:
        json.dump(info, fh)
    os.replace(f"{folder}/result.tmp", f"{folder}/result.json")
    log(f"{variant}, seed {seed}: done in {info['minutes']:.0f} min of this session")


def summary(out):
    """Markdown table over all finished runs: mean over seeds, with the sample standard deviation when there are at least two."""
    runs = []
    for d in sorted(os.listdir(out)):
        if os.path.exists(f"{out}/{d}/result.json"):
            with open(f"{out}/{d}/result.json") as fh:
                runs.append(json.load(fh))
    rows = ["| variant | model | seeds | " + " | ".join(f"position, {s} s (m)" for s in MARKS) + " | rotation, 2 s (deg) | latent spread | effective rank |",
            "| --- |" + " --- |" * (len(MARKS) + 5)]

    def cell(v):
        v = torch.tensor(v, dtype=torch.float64)
        return f"{v.mean():.3g}" + (f" ± {v.std():.2g}" if len(v) > 1 else "")

    at = lambda r, n, key, s: r["results"][n][key][round(s / DT) - 1]
    for variant in VARIANTS:
        for n in LEARNED:
            rs = [r for r in runs if r["variant"] == variant and n in r["results"]]
            if rs:
                latent = [cell([r["health"][k] for r in rs]) for k in ("std_mean", "effective_rank")] if n == "SkyJEPA" else ["", ""]
                cells = [cell([at(r, n, "position", s) for r in rs]) for s in MARKS] + [cell([at(r, n, "rotation", 2) for r in rs])] + latent
                rows.append(f"| {variant} | {n} | {len(rs)} | " + " | ".join(cells) + " |")
    if runs:
        for n in ORDER[len(LEARNED):]:
            cells = [f"{at(runs[0], n, 'position', s):.3g}" for s in MARKS] + [f"{at(runs[0], n, 'rotation', 2):.3g}", "", ""]
            rows.append(f"| no training | {n} | | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def prepare(cfg, split, path, device, log=print, out=None):
    """Make the flights, test the untrained methods, and save both to a local file that every training process reads."""
    t0 = time.time()
    data = make_data(cfg["domains"], cfg["flights_per_domain"], device=device)
    v, tr = data["X"][..., 3:6].norm(dim=-1), data["split"]["train"]
    log(f"{len(data['X'])} flights in {time.time() - t0:.0f} s, {data['dropped']} dropped, per split " + str({k: len(i) for k, i in data["split"].items()})
        + f"; median speed {v[tr].median():.2f} m/s, median tracking error {data['miss'][tr].median():.2f} m")
    physics = evaluate({}, data, split, cfg["eval_starts"])
    log("physics with no training\n" + table(*physics, MARKS))
    if out:
        save_file(window_errors(*physics), f"{out}/physics_errors.pt")
    save_file(dict(data={k: v.cpu() if torch.is_tensor(v) else v for k, v in data.items()}, physics=physics), path)


def load_prepared(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    return {k: v.to(device) if k in ("X", "U", "S", "L") else v for k, v in saved["data"].items()}, saved["physics"]


def speed_worker(job, device):
    """Count training updates (stage 1 and the direct model, in turn) in job["seconds"], after a common start signal."""
    data, _ = load_prepared(job["prepared"], device)
    cfg, stats = job["cfg"], statistics(data)
    world, direct = WorldModel(stats).to(device), DirectPI(stats).to(device)
    def updates(n):
        train(world.parameters(), lambda X, U, g: jepa_loss(world, X, U, g)[0], data, n, cfg["batch"], lambda k: 1e-4, 0, "speed", log=lambda s: None)
        train(direct.parameters(), lambda X, U, g: state_loss(direct(X, U), X), data, n, cfg["batch"], lambda k: 1e-4, 0, "speed", log=lambda s: None)
        if device == "cuda":
            torch.cuda.synchronize()
    updates(3)
    open(f"{job['folder']}/ready_{job['index']}", "w").close()
    while not os.path.exists(f"{job['folder']}/go"):
        time.sleep(0.05)
    t0, done = time.time(), 0
    while time.time() - t0 < job["seconds"]:
        updates(5)
        done += 10
    with open(f"{job['folder']}/count_{job['index']}", "w") as fh:
        fh.write(str(done / (time.time() - t0)))


def worker(job):
    """What one separate process does."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if job["do"] == "prepare":
        prepare(job["cfg"], job["split"], job["prepared"], device, make_log(job["out"]), job["out"])
        return
    torch.set_num_threads(1)
    if job["do"] == "speed":
        speed_worker(job, device)
    else:
        data, physics = load_prepared(job["prepared"], device)
        os.makedirs(f"{job['out']}/{job['variant'].replace(' ', '_')}_s{job['seed']}", exist_ok=True)
        run_one(job["variant"], job["seed"], data, job["cfg"], job["split"], physics, job["out"],
                make_log(f"{job['out']}/{job['variant'].replace(' ', '_')}_s{job['seed']}"))


def launch(code, job, log_path, env=None):
    """Start a process that runs job. Its output goes to log_path."""
    with open(log_path, "a") as fh:
        return subprocess.Popen([sys.executable, "-u", code, json.dumps(job)], stdout=fh, stderr=subprocess.STDOUT,
                                env={**os.environ, "OMP_NUM_THREADS": "1", "MPLBACKEND": "Agg", **(env or {})})


def stop(processes):
    for p in processes:
        if p.poll() is None:
            p.kill()
        p.wait()


def last_line(path):
    try:
        with open(path, errors="replace") as fh:
            lines = [line.strip() for line in fh if line.strip()]
        return lines[-1][:160] if lines else ""
    except OSError:
        return ""


def speed(n, code, prepared, cfg, work, env=None, seconds=12):
    """Updates per second of n trainings side by side, all together. 0 if any of them fails."""
    folder = f"{work}/speed_{n}_{time.time_ns()}"
    os.makedirs(folder)
    ps = [launch(code, dict(do="speed", prepared=prepared, cfg=cfg, folder=folder, index=i, seconds=seconds), f"{folder}/log_{i}", env) for i in range(n)]
    try:
        limit = time.time() + 240
        while len([f for f in os.listdir(folder) if f.startswith("ready")]) < n:
            if time.time() > limit or any(p.poll() is not None for p in ps):
                return 0.0
            time.sleep(0.2)
        open(f"{folder}/go", "w").close()
        limit = time.time() + 10 * seconds + 60
        while any(p.poll() is None for p in ps) and time.time() < limit:
            time.sleep(0.2)
        counts = [f for f in os.listdir(folder) if f.startswith("count")]
        return sum(float(open(f"{folder}/{f}").read()) for f in counts) if len(counts) == n else 0.0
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


def choose_parallel(code, prepared, cfg, work, log=print, seconds=12):
    """Try more and more trainings side by side, with and without GPU sharing. Returns (how many, environment)."""
    counts = [n for n in (1, 2, 4, 6, 8, 12, 16, 24) if n <= max(2, os.cpu_count())]
    best = (0.0, 1, None)
    def climb(env, label, start):
        nonlocal best
        for n in counts:
            if n < start:
                continue
            total = speed(n, code, prepared, cfg, work, env, seconds)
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
    log(f"using {best[1]} side by side" + (", sharing the GPU" if best[2] else ""))
    return best[1], best[2]


class Backup:
    """Copies results off this machine as they appear: to a Google Drive folder, or as zip files to the user's computer.
    send(name, data) must return "sent". A problem here is logged and tried again; it never stops the training."""
    def __init__(self, out, drive_dir=None, send=None, log=print):
        self.out, self.drive_dir, self.send, self.log = out, drive_dir, send, log
        self.copied, self.last, self.misses = {}, 0.0, 0

    def changed(self):
        """{path inside out: version} of files that are new or different since the last copy."""
        found = {}
        for root, _, names in os.walk(self.out):
            for name in names:
                path = os.path.join(root, name)
                if name.endswith(".tmp") or (name.endswith(".part") and not self.drive_dir):       # zips hold finished stages only
                    continue
                try:
                    version = (os.stat(path).st_mtime_ns, os.stat(path).st_size)
                except FileNotFoundError:                                                          # renamed a moment ago
                    continue
                rel = os.path.relpath(path, self.out).replace(os.sep, "/")
                if self.copied.get(rel) != version:
                    found[rel] = version
        return found

    def to_drive(self):
        for rel, version in self.changed().items():
            target = f"{self.drive_dir}/{rel}"
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.copyfile(f"{self.out}/{rel}", target + ".tmp")
            os.replace(target + ".tmp", target)
            self.copied[rel] = version

    def to_computer(self, limit=2_000_000):
        files, part = list(self.changed().items()), 0
        while files:
            box, inside = io.BytesIO(), {}
            with zipfile.ZipFile(box, "w", zipfile.ZIP_DEFLATED) as z:
                while files and (not inside or box.tell() + os.path.getsize(f"{self.out}/{files[0][0]}") < limit):
                    rel, version = files.pop(0)
                    z.write(f"{self.out}/{rel}", f"{os.path.basename(self.out)}/{rel}")
                    inside[rel] = version
            part += 1
            name = f"open_skyjepa_backup_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}_{part}.zip"
            if self.send(name, box.getvalue()) != "sent":
                raise RuntimeError("the browser did not answer; is the tab open?")
            self.copied.update(inside)

    def save(self, now=False):
        """Copy what is new, at most every 5 minutes to Drive or every 30 to a computer, unless now=True. Returns True if all is safe."""
        if not now and time.time() - self.last < (300 if self.drive_dir else 1800):
            return True
        self.last = time.time()
        try:
            if self.drive_dir:
                self.to_drive()
            elif self.send:
                self.to_computer()
            self.misses = 0
            return True
        except Exception as err:
            self.misses += 1
            self.log(f"backup failed, will try again: {type(err).__name__}: {err}")
            if self.drive_dir and self.send and (now or self.misses >= 3):
                self.log("Google Drive has stopped working. Sending results to your computer instead.")
                self.drive_dir, self.copied, self.misses = None, {}, 0
                return self.save(now=True)
            return False


def restore(out, drive_dir=None, uploads=None):
    """Bring back files that this machine lacks, from Drive or from uploaded backup zips. Returns how many."""
    have = {os.path.relpath(os.path.join(r, n), out).replace(os.sep, "/") for r, _, names in os.walk(out) for n in names}
    back = set()

    def put(rel, data):
        if rel in have or rel.endswith(".tmp") or ".." in rel.split("/"):
            return
        os.makedirs(os.path.dirname(f"{out}/{rel}"), exist_ok=True)
        with open(f"{out}/{rel}", "wb") as fh:
            fh.write(data)
        back.add(rel)
    for root, _, names in os.walk(drive_dir) if drive_dir else ():
        for name in names:
            path = os.path.join(root, name)
            with open(path, "rb") as fh:
                put(os.path.relpath(path, drive_dir).replace(os.sep, "/"), fh.read())
    for name in sorted(os.listdir(uploads)) if uploads else ():                                    # oldest first, so the newest copy wins
        if name.startswith("open_skyjepa_backup") and name.endswith(".zip"):
            with zipfile.ZipFile(f"{uploads}/{name}") as z:
                for item in z.namelist():
                    if item.startswith(os.path.basename(out) + "/"):
                        put(item.split("/", 1)[1], z.read(item))
    return len(back)


def send_to_browser(name, data):
    """Save data as a file on the computer whose browser shows this notebook. Returns "sent" once the browser has it.
    google.colab.files.download cannot do this: it waits until the running cell has ended."""
    from google.colab import output
    return output.eval_js("""(() => {
        const text = atob(%s), bytes = new Uint8Array(text.length);
        for (let i = 0; i < text.length; i++) bytes[i] = text.charCodeAt(i);
        const a = document.createElement("a");
        a.href = URL.createObjectURL(new Blob([bytes], {type: "application/zip"}));
        a.download = %s;
        document.body.appendChild(a);
        a.click();
        a.remove();
        return "sent";
    })()""" % (json.dumps(base64.b64encode(data).decode()), json.dumps(name)), timeout_sec=60)


def run_parallel(queue, cfg, split, out, code, prepared, work, n, env=None, attempts=3, every=600, stuck=2700, log=None, backup=None):
    """Work through the list with n processes. A failed or silent entry is started again, and continues from its last save."""
    log = log or make_log(out)
    waiting, running, failed, shown = [(v, s, 1) for v, s in queue], {}, [], time.time()
    try:
        while waiting or running:
            while waiting and len(running) < n:
                v, s, k = waiting.pop(0)
                path = f"{work}/{v.replace(' ', '_')}_s{s}.log"
                p = launch(code, dict(do="run", variant=v, seed=s, cfg=cfg, split=split, out=out, prepared=prepared), path, env)
                running[p] = (v, s, k, path)
            time.sleep(1)
            if backup:
                backup.save()
            for p, (v, s, k, path) in list(running.items()):
                if p.poll() is None and time.time() - os.path.getmtime(path) > stuck:
                    log(f"{v}, seed {s}: silent for {stuck / 60:.0f} minutes, stopping it")
                    stop([p])
                if p.poll() is None:
                    continue
                del running[p]
                if p.returncode == 0:
                    log(f"{v}, seed {s}: done; {len(waiting) + len(running)} entries left")
                    with open(f"{out}/summary.md", "w", encoding="utf-8") as fh:
                        fh.write(summary(out) + "\n")
                else:
                    log(f"{v}, seed {s}: FAILED, attempt {k} of {attempts}: {last_line(path)}")
                    if k < attempts:
                        waiting.insert(0, (v, s, k + 1))
                    else:
                        failed.append((v, s))
            if time.time() - shown > every:
                shown = time.time()
                log("running now:\n" + "\n".join(f"  {v}, seed {s}: {last_line(path)}" for v, s, _, path in running.values()))
    finally:
        stop(running)
    log(f"list finished; failed entries: {failed or 'none'}\n{summary(out)}")
    return failed

# %% [markdown]
# ## Run it
#
# Results use the **validation** vehicles. The test vehicles stay untouched until every choice is final.

# %% [run]
RUN = "full"           #@param ["quick", "full"]
SAVE_TO_DRIVE = True   #@param {type:"boolean"}
STOP_WHEN_DONE = True  #@param {type:"boolean"}

if RUN == "full" and not shutil.which("nvidia-smi"):
    raise SystemExit("No GPU found. Choose Runtime > Change runtime type > A100 (or L4), then Run all.")
if shutil.which("nvidia-smi"):
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
print(os.cpu_count(), "CPU cores; PyTorch", torch.__version__)
OUT, WORK, DRIVE = os.path.abspath(f"open_skyjepa/{RUN}_v2"), os.path.abspath("work"), None       # results stay on this machine; a backup copies them
os.makedirs(OUT, exist_ok=True)
os.makedirs(WORK, exist_ok=True)
IN_COLAB = "google.colab" in sys.modules
if SAVE_TO_DRIVE and IN_COLAB:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        DRIVE = f"/content/drive/MyDrive/open_skyjepa/{RUN}_v2"
        os.makedirs(DRIVE, exist_ok=True)
        with open(f"{DRIVE}/write_test.txt", "w") as fh:
            fh.write("ok")
        print("Results will be copied to Google Drive:", DRIVE)
    except Exception as err:
        DRIVE = None
        print(f"\nGoogle Drive is not available ({err}).\nCarrying on without it: results will be downloaded to your computer every 30 minutes."
              "\nTo use Drive instead, run this cell again and tick EVERY box in the permission window.\n")
print(restore(OUT, DRIVE, "."), "files from an earlier session brought back")
backup = Backup(OUT, DRIVE, send_to_browser if IN_COLAB else None, make_log(OUT))
if IN_COLAB and not DRIVE:
    for i in (1, 2):
        print(f"test download {i}:", send_to_browser(f"open_skyjepa_test_{i}.zip", b"test"))
    print("\nCHECK NOW: open_skyjepa_test_1.zip and open_skyjepa_test_2.zip must be in your Downloads folder."
          "\nIf your browser asks whether this site may download several files, choose Allow, then run this cell again.\n")

# The separate processes run the code cells above, exactly as you ran them.
CODE = f"{WORK}/open_skyjepa_code.py"
with open(CODE, "w", encoding="utf-8") as fh:
    fh.write("\n\n".join(c for c in In if c.startswith("# Part ")) + "\n\nif __name__ == '__main__':\n    worker(json.loads(sys.argv[1]))\n")

# %% [run]
# A tiny run of every variant first, to find any problem while someone is still watching.
# Its numbers mean nothing, and warnings about collapsed latents are normal here.
def prepared_file(cfg, name, out):
    path = f"{WORK}/{name}.pt"
    p = launch(CODE, dict(do="prepare", cfg=cfg, split="val", prepared=path, out=out), f"{WORK}/{name}.log", {"OMP_NUM_THREADS": str(os.cpu_count())})
    if p.wait():
        raise SystemExit("Making the flights failed:\n" + open(f"{WORK}/{name}.log", errors="replace").read()[-3000:])
    print(open(f"{WORK}/{name}.log", errors="replace").read())
    return path

TRIAL = f"{WORK}/trial_{time.time_ns()}"
os.makedirs(TRIAL)
small = prepared_file(PRESETS["quick"], "small", TRIAL)
bad = run_parallel([(v, 0) for v in VARIANTS], PRESETS["quick"], "val", TRIAL, CODE, small, WORK, n=min(4, os.cpu_count()), attempts=1)
if bad:
    raise SystemExit(f"The self-check failed for {bad}. Do not leave this running.")
print("Self-check passed.")

# %% [run]
if RUN == "full":
    full = prepared_file(PRESETS["full"], "full", OUT)
    N, SHARING = choose_parallel(CODE, full, PRESETS["full"], WORK)
    print("\n" + "=" * 60 + f"\nREADY FOR THE NIGHT. {len(QUEUE)} entries, {N} at a time.\nResults go to {OUT}\n" + "=" * 60, flush=True)
    run_parallel(QUEUE, PRESETS["full"], "val", OUT, CODE, full, WORK, N, SHARING, backup=backup)
    safe = backup.save(now=True)
    if STOP_WHEN_DONE and IN_COLAB and safe:
        from google.colab import drive, runtime
        if backup.drive_dir:
            drive.flush_and_unmount()      # make sure everything has reached Drive
        runtime.unassign()                 # stop using compute units
    elif not safe:
        print("The last backup did not work, so this machine is left on. Copy the open_skyjepa folder from the Files panel.")

# %% [markdown]
# ## Reading the results
#
# - **Do not compare these numbers with the paper's Table III.** The simulated flights differ, and the paper does not state
#   the horizon or test data behind that table.
# - **An interval covers the choice of vehicles, not the training seed.** Look at the summary over several seeds before
#   saying that one learned model beats another.
# - **Variants were compared on the validation vehicles,** so the best one looks slightly better than it is. The final
#   comparison needs the test vehicles.
# - **Everything here is simulated and noise-free.** It says nothing yet about real flights.
#
# ## Next
#
# 1. Control with MPPI, against the same fair baselines.
# 2. Sensor noise, wind and payload that change in flight.
# 3. Published real flight data.
