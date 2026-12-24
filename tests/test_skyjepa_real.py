"""Tests for notebooks/skyjepa_real.py: the definition cells only, on the CPU. The experiment cells never run here."""
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import shutil
import threading
import types
import zipfile

import pytest
import torch

from sim import quad

HERE = pathlib.Path(__file__).resolve().parent.parent / "notebooks"
spec = importlib.util.spec_from_file_location("notebook_build", HERE / "build.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)
SOURCE = HERE / "skyjepa_real.py"
TINY = dict(domains=30, flights=2, warmup=2, cosine=4, probe=2, batch=8, seeds=2)
close = torch.testing.assert_close


def load():
    m = types.ModuleType("skyjepa_real")
    for kind, body in build.cells(SOURCE.read_text(encoding="utf-8")):
        if kind == "code":
            exec(compile(body, "skyjepa_real.py", "exec"), m.__dict__)
    return m


@pytest.fixture(scope="module")
def nb():
    return load()


@pytest.fixture(scope="module")
def sim(nb):
    data = nb.simulated_data(TINY, seed=1, log=lambda s: None)
    data["id"], data["stats"] = "x", {s: nb.statistics(nb.smaller(data, s)) for s in (1.0, 0.2)}
    return data


def states(n, g):
    x = torch.randn(n, 18, generator=g, dtype=torch.float64) * 2
    Q = torch.linalg.qr(x[:, 6:15].reshape(n, 3, 3))[0]
    Q = Q * torch.linalg.det(Q).sign()[:, None, None]
    return torch.cat([x[:, :6], Q.transpose(1, 2).reshape(n, 9), x[:, 15:]], 1)


def test_notebook_file_matches_its_source():
    nb_file = json.loads((HERE / "skyjepa_real.ipynb").read_text(encoding="utf-8"))
    assert nb_file == build.notebook(SOURCE.read_text(encoding="utf-8"))
    parts = [b for k, b in build.cells(SOURCE.read_text(encoding="utf-8")) if k == "code"]
    assert len(parts) == 10 and all(p.startswith(f"# Part {i + 1} of 10: ") for i, p in enumerate(parts))


# ---- simulator and simulated flights ----

def test_simulator_agrees_with_the_separate_one_in_sim_quad(nb):
    n, g = 50, torch.Generator().manual_seed(0)
    veh = {k: v.double() for k, v in nb.sample_vehicles(n, g).items()}
    p = quad.load_params(n, dtype=torch.float64)
    p.mass, p.inertia, p.thrust_coeff, p.drag = veh["m"], veh["J"], veh["kf"], veh["D"]
    p.torque_coeff = nb.KAPPA * veh["km"] / veh["kf"]
    L = nb.lumped(**{**veh, "tau": torch.full_like(veh["tau"], 1e-6)})
    x = y = states(n, g)
    for _ in range(10):
        u = 12 * torch.rand(n, 4, generator=g, dtype=torch.float64)
        x, _ = nb.advance(x, u, u, L, 0.01, 5)
        y = quad.step(y, u, p)
    close(x, y, atol=1e-6, rtol=0)


def test_motor_lag_and_step_size(nb):
    n, g = 50, torch.Generator().manual_seed(1)
    L = nb.lumped(**{k: v.double() for k, v in nb.sample_vehicles(n, g).items()})
    x, s, u = states(n, g), torch.full((n, 4), 2.0, dtype=torch.float64), torch.full((n, 4), 5.0, dtype=torch.float64)
    coarse, s1 = nb.advance(x, s, u, L, 0.05, 10)
    fine, _ = nb.advance(x, s, u, L, 0.05, 80)
    close(s1, 5 - 3 * torch.exp(-0.05 / L[:, 7:8]).expand(n, 4))
    close(coarse, fine, atol=1e-5, rtol=0)


def test_every_vehicle_can_exist(nb):
    v = nb.sample_vehicles(3000, torch.Generator().manual_seed(0))
    J = v["J"] / torch.tensor(nb.J_NOM)
    assert (2 * v["J"].amax(1) <= v["J"].sum(1)).all() and J.min() >= 0.7 and J.max() <= 1.3
    for k, lo, hi in (("m", 0.65, 1.95), ("kf", .5, 1.5), ("km", .5, 1.5), ("D", .1, .5), ("tau", .01, .1)):
        assert lo <= v[k].min() < lo + 0.05 * (hi - lo) and hi - 0.05 * (hi - lo) < v[k].max() <= hi, k


def test_paths_follow_the_papers_kernel_and_their_derivatives(nb):
    t = torch.linspace(0, 30, 301, dtype=torch.float64)
    for axis in range(3):
        for k in range(3):
            p, l = nb.PERIODS[axis, k].double(), nb.LENGTHS[k].double()
            series = sum(nb.kernel_weights()[k, j] * torch.cos(2 * math.pi * j * t / p) for j in range(nb.N_HARM + 1))
            close(series, torch.exp(-2 * torch.sin(math.pi * t / p) ** 2 / l**2), atol=1e-6, rtol=0)
    p, v, a = nb.reference_paths(20, 0.01 * torch.arange(201.), torch.Generator().manual_seed(0))
    close((p[:, 2:] - p[:, :-2]) / 0.02, v[:, 1:-1], atol=5e-3, rtol=0)
    close((v[:, 2:] - v[:, :-2]) / 0.02, a[:, 1:-1], atol=5e-3, rtol=0)


def test_simulated_windows_split_and_truth(nb, sim):
    N, sets = sim["flight_rows"], sim["sets"]
    who = {"train": set(sim["group"].tolist()), **{w: set(sets[w]["as flown"]["group"].tolist()) for w in ("check", "val", "test")}}
    assert all(who.values()) and sum(len(v) for v in who.values()) == len(set().union(*who.values()))        # no vehicle is in two splits
    assert len(sim["X"]) == len(sim["U"]) == len(sim["S"]) == N * len(sim["L"]) and len(sim["starts"]) == len(sim["L"]) * (N - 29)      # the table holds training flights only
    known = {round(v, 5) for v in sim["L"][:, 0].tolist()}
    assert not known & {round(v, 5) for w in ("check", "val", "test") for v in sets[w]["as flown"]["L"][:, 0].tolist()}
    assert (sim["starts"] % N + nb.H + nb.T <= N).all()                                      # no window runs into the next flight
    assert torch.isfinite(nb.batch_of(sim, sim["starts"], nb.T)[1]).all()
    val = sets["val"]
    for name, limit in (("as flown", 0.5), ("held", 1e-3), ("changed", 1e-3)):
        close(val[name]["X"][:, :nb.H], val["as flown"]["X"][:, :nb.H])
        e = nb.score({"True parameters": nb.physics_methods(sim)["True parameters"]}, val[name], "cpu")["True parameters"]
        assert e[0].max() < limit, name                                                    # held commands replay exactly; averaged ones nearly
    close(val["held"]["U"], val["as flown"]["U"])
    assert 0.15 < (val["changed"]["U"] - val["held"]["U"])[:, nb.H - 1:].std() < 0.21 and torch.equal(val["changed"]["U"][:, :nb.H - 1], val["held"]["U"][:, :nb.H - 1])


# ---- real flights: a small file in the dataset's own format, made from known motion ----

@pytest.fixture(scope="module")
def real_zip(nb, tmp_path_factory):
    """Eight recordings plus the 13 test segments. Thrust 1.5 N per motor at 1000 rad/s, linear drag, torques from known coefficients."""
    path = tmp_path_factory.mktemp("real") / "data.zip"
    names = [f"2021-01-0{d}-00-00-00_seg_{s}" for d in range(1, 9) for s in (1, 2)] + nb.REAL_TEST + ["2021-02-18-13-44-23_seg_1"]
    g, B, n = torch.Generator().manual_seed(0), len(names), 1500
    t = torch.arange(n, dtype=torch.float64) * 0.0025 + 0.0025
    phase, w = 6.28 * torch.rand(B, 4, 3, generator=g, dtype=torch.float64), torch.tensor([2., 5, 9], dtype=torch.float64)
    f = 1.9 + 0.08 * torch.sin(t[None, :, None, None] * w + phase[:, None]).sum(-1)               # (segments, rows, motors)
    x, X, acc = states(B, g), [], []
    x[:, :6] *= 0.3
    x[:, 6:15], x[:, 15:] = torch.eye(3, dtype=torch.float64).flatten(), x[:, 15:] * 0.02
    for i in range(n):
        X.append(x)
        acc.append(truth_acceleration(nb, x, f[:, i]))
        x = nb.rk4(*[lambda y, i=i: world_derivative(nb, y, f[:, i])] * 3, x, 0.0025)
    X, acc = torch.stack(X, 1), torch.stack(acc, 1)
    C = X[..., 6:15].unflatten(-1, (3, 3)).transpose(-1, -2)                                      # body to world
    w = 0.5 * (1 + C.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True)).clamp(min=1e-9).sqrt()
    q = torch.stack([C[..., 2, 1] - C[..., 1, 2], C[..., 0, 2] - C[..., 2, 0], C[..., 1, 0] - C[..., 0, 1]], -1) / (4 * w)
    vb = nb.body(X.flatten(0, 1), X.flatten(0, 1)[:, 3:6]).view(B, n, 3)
    speed = (f / 1.5).sqrt() * 1000                                                                # front-right, rear-right, rear-left, front-left
    rows = torch.cat([t[None, :, None].expand(B, n, 1), acc[..., 3:], X[..., 15:], q, w, acc[..., :3], vb, X[..., :3], speed[..., [1, 0, 2, 3]], torch.zeros(B, n, 5, dtype=torch.float64)], -1).clone()
    others = [i for i, k in enumerate(nb.real_split(names).values()) if k != "train"]
    rows[others, :, 11:14] *= 3.0                                                                  # used for the force constant only, which must ignore these
    rows[2, 700:, 0] += 1.0                                                                        # a gap in time, in a training recording
    head = ",".join(nb.COLUMNS + ["dmot 1", "dmot 2", "dmot 3", "dmot 4", "vbat"])
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("processed_data/.merged_2021-01-01-00-00-00_seg_1.csv.swp", "junk")
        for name, row in zip(names, rows.tolist()):
            z.writestr(f"processed_data/merged_{name}.csv", head + "\n" + "\n".join(",".join(f"{v:.9g}" for v in r) for r in row))
    return str(path)


def truth_acceleration(nb, x, f):
    vb, w = nb.body(x, x[:, 3:6]), x[:, 15:18]
    m = f @ nb.MIX.double().T
    force = torch.stack([-0.3 * vb[:, 0], -0.4 * vb[:, 1], f.sum(-1) / nb.REAL_MASS - 0.0 * vb[:, 2]], -1)
    return torch.cat([force, torch.stack([12 * m[:, 0] - 2 * w[:, 0], 11 * m[:, 1] - 2 * w[:, 1], -0.6 * m[:, 2] - 0.5 * w[:, 2]], -1)], -1)


def world_derivative(nb, x, f):
    a = truth_acceleration(nb, x, f)
    return torch.cat([x[:, 3:6], nb.world(x, a[:, :3]) - torch.tensor([[0, 0, nb.G]], dtype=x.dtype), nb.turn_rate(x), a[:, 3:]], -1)


@pytest.fixture(scope="module")
def real(nb, real_zip):
    return nb.real_data(real_zip, log=lambda s: None)


def test_real_split(nb):
    names = [f"2021-01-{d:02d}-00-00-00_seg_{s}" for d in range(1, 25) for s in (1, 2)] + nb.REAL_TEST + ["2021-02-18-13-44-23_seg_1"]
    s = nb.real_split(names)
    assert [n for n in names if s[n] == "test"] == nb.REAL_TEST and len(set(nb.REAL_TEST)) == 13
    assert s["2021-02-18-13-44-23_seg_1"] == "unused"
    by = {k: {n.split("_seg_")[0] for n in names if s[n] == k} for k in ("train", "check", "val", "test")}
    assert [len(by[k]) for k in ("train", "check", "val", "test")] == [18, 2, 4, 13] and len(set().union(*by.values())) == 37


def test_real_flights_are_read_correctly(nb, real):
    w = real["sets"]["val"]["as flown"]
    assert w["X"].shape[1:] == (50, 18) and real["sets"]["check"]["as flown"]["X"].shape[1:] == (30, 18)
    assert all(torch.isfinite(s["as flown"][k]).all() for s in real["sets"].values() for k in "XU")
    who = {"train": set(real["group"].tolist()), **{k: set(s["as flown"]["group"].tolist()) for k, s in real["sets"].items()}}
    assert [len(who[k]) for k in ("train", "check", "val", "test")] == [6, 1, 1, 13] and len(set().union(*who.values())) == 21
    assert len(real["X"]) == 12 * 1500                                                      # the table holds training flights only
    X, U = nb.batch_of(real, real["starts"][::97], nb.T)
    assert torch.isfinite(U).all()                                                          # no window crosses a segment's end
    assert (real["group"] == 1).sum() == (700 - 580) + (800 - 580) + (1500 - 580)           # nor the gap in its first segment: 29 steps are 580 rows
    for X, U in ((X, U), (w["X"], w["U"])):
        close(X[:, 1:, :3], X[:, :-1, :3] + nb.DT * (X[:, 1:, 3:6] + X[:, :-1, 3:6]) / 2, atol=3e-3, rtol=0)        # velocity is in world axes
        R = X[..., 6:15].unflatten(-1, (3, 3))
        close(R @ R.transpose(-1, -2), torch.eye(3).expand_as(R), atol=1e-4, rtol=0)
        assert abs(U.mean() - 1.9) < 0.03                                                   # newtons per motor
        # the action of a step is the force averaged over that step, in the motor order of MIX: the true equations then replay the flight
        x = X[:, 0].double()
        for j in range(10):
            for _ in range(5):
                x = nb.rk4(*[lambda y: world_derivative(nb, y, U[:, j].double())] * 3, x, 0.01)
        close(x[:, :3], X[:, 10, :3].double(), atol=5e-3, rtol=0)
        close(x[:, 6:15], X[:, 10, 6:15].double(), atol=2e-2, rtol=0)


def test_regressions_recover_known_physics(nb, real):
    m = nb.physics_methods({**real, "sets": None})
    w = {k: v for k, v in real["sets"]["val"]["as flown"].items() if k != "group"}
    truth = w["X"][:, nb.H:]
    error = {n: nb.pose_errors(f(w), truth)[0][:, 19].median() for n, f in m.items()}
    assert all(error[n] < 0.05 * error["Constant velocity"] for n in ("Standard physics", "Regression physics", "Regression + recent flight"))


def steps_of(real):
    k = real["starts"][::7]
    return real["X"][k], real["X"][k + 10], real["X"][k + 20], real["U"][k]


def test_recent_flight_correction_removes_a_steady_push(nb, real):
    r = nb.Regression(nb.standard_terms, *steps_of(real))
    X, U = nb.batch_of(real, real["starts"][::501][:8], nb.T)
    push = torch.tensor([[0.5, -0.3, 0.8, 0.4, -0.2, 0.1]], dtype=torch.float64).expand(8, 6)
    pushed = torch.cat([X[:, :1].double(), r.rollout(X[:, 0], U, push)], 1)
    close(r.recent_miss(pushed[:, :10], U[:, :9]), push, atol=0.03, rtol=0)
    r.learn_shrink(real)
    assert ((r.shrink >= 0) & (r.shrink <= 1)).all()


def test_regression_stays_inside_its_training_range(nb, real):
    r = nb.Regression(nb.all_terms, *steps_of(real))
    x = real["X"][:4].double().clone()
    x[:, 3:6] = 1e4
    assert r.accelerations(x, real["U"][:4].double()).abs().max() < 1e3


# ---- networks ----

def test_sizes_and_the_gru(nb, sim):
    assert sum(p.numel() for p in nb.WorldModel(sim["stats"][1.0]).parameters()) == 9104
    torch.manual_seed(0)
    ours, theirs = nb.GRU(24, 24), torch.nn.GRUCell(24, 24)
    theirs.load_state_dict(ours.state_dict())
    x, h = torch.randn(9, 24), torch.randn(9, 24)
    close(ours(x, h), theirs(x, h))


def test_models_cannot_see_the_future(nb, sim):
    w = sim["sets"]["val"]["as flown"]
    X, U = w["X"][:4, :30].clone(), w["U"][:4, :29]
    X[:, nb.H:] = float("nan")
    U2 = U.clone()
    U2[:, nb.H - 1 + 7] += 1.0                                                              # the action of predicted move 8
    for m in (nb.Probed(sim["stats"][1.0]), nb.Predictive(sim["stats"][1.0])):
        a, b = m(X, U), m(X, U2)
        assert a.isfinite().all()
        close(a[:, :7], b[:, :7])
        assert (a[:, 7] - b[:, 7]).abs().max() > 0
        R = a[..., 6:15].unflatten(-1, (3, 3))
        close(R @ R.transpose(-1, -2), torch.eye(3).expand_as(R), atol=1e-4, rtol=0)         # rotations stay valid


def test_position_origin_does_not_matter(nb, sim):
    w, shift = sim["sets"]["val"]["as flown"], torch.tensor([30.0, -20.0, 10.0])
    X, U = w["X"][:3, :30], w["U"][:3, :29]
    moved = torch.cat([X[..., :3] + shift, X[..., 3:]], -1)
    for m in (nb.Probed(sim["stats"][1.0]), nb.Predictive(sim["stats"][1.0])):
        close(m(moved, U)[..., :3] - shift, m(X, U)[..., :3], atol=1e-4, rtol=0)


def test_integrator(nb):
    g, down = torch.Generator().manual_seed(0), torch.tensor([0, 0, 9.81])
    x, u, dv, K = states(5, g), torch.rand(5, 4, generator=g).double() * 5, torch.randn(5, 3, generator=g).double(), torch.randn(5, 3, 4, generator=g).double()
    R, acc, dw = quad.rotation(x), None, torch.einsum("bij,bj->bi", K, u)
    acc = u.sum(1, keepdim=True) / 0.8 * R[:, :, 2] + dv - down
    for order, half in ((1, 0.0), (2, 0.025)):
        y = nb.probe_step(x, u, dv, K, 0.8, down, order)
        close(y[:, :3], x[:, :3] + 0.05 * (x[:, 3:6] + half * acc))
        close(y[:, 3:6], x[:, 3:6] + 0.05 * acc)
        close(quad.rotation(y), R @ torch.linalg.matrix_exp(0.05 * quad.hat(x[:, 15:] + half * dw)))
        close(y[:, 15:], x[:, 15:] + 0.05 * dw)
    assert torch.equal(nb.probe_step(x, u, dv, K, 0.8, down), nb.probe_step(x, u, dv, K, 0.8, down, 2))


# ---- losses ----

def test_sigreg_matches_direct_integration(nb):
    S = torch.randn(64, 3, 16, generator=torch.Generator().manual_seed(0)) * 0.7 + 0.1
    A = torch.nn.functional.normalize(torch.randn(3, 16, 5, generator=torch.Generator().manual_seed(5)), dim=1)
    total = 0
    for k in range(3):
        for d in range(5):
            h = S[:, k].numpy() @ A[k, :, d].numpy()
            t = torch.linspace(-3, 3, 33).double().numpy()
            gap = [abs(sum(complex(math.cos(a * b), math.sin(a * b)) for b in h) / len(h) - math.exp(-a * a / 2)) ** 2 * math.exp(-a * a / 2) for a in t]
            total += sum((gap[i] + gap[i + 1]) / 2 * (t[i + 1] - t[i]) for i in range(32))
    assert float(nb.sigreg(S, A, scale=100)) == pytest.approx(100 * total / 15, rel=1e-4)


class Steps:
    """A stand-in world model whose latent is the first state number. Its forecast is the true one plus `off`."""
    rel_std, x_mean, x_std = torch.ones(3), torch.zeros(18), torch.ones(18)

    def __init__(self, off=0.0):
        self.off = off

    def encode_x(self, X):
        return X[:, 9:, :1]

    def rollout(self, X, U):
        return X[:, 10:, :1] + self.off


def test_first_stage_targets_are_the_next_states(nb, monkeypatch):
    X = torch.arange(30.0)[None, :, None].expand(4, 30, 18)
    monkeypatch.setitem(nb.jepa_loss.__globals__, "sigreg", lambda S, A: S.mean())
    assert nb.jepa_loss(Steps(), X, None, None, 0.0) == 0                                    # a perfect forecast of step k + 1 costs nothing
    assert nb.jepa_loss(Steps(2.0), X, None, None, 0.0) == pytest.approx(4.0)
    assert nb.jepa_loss(Steps(), X, None, None, 0.5) == pytest.approx(0.5 * 19.5)            # and SIGReg enters with its weight
    target = torch.cat([X[:, 10:, :3] - 9.0, X[:, 10:, 3:]], -1)
    assert nb.reconstruction_loss(Steps(), lambda s: torch.cat([(s - 9).expand(-1, -1, 3), s.expand(-1, -1, 15)], -1), X, None) == 0
    assert target.shape == (4, 20, 18)
    assert nb.state_loss(X[:, 10:] + 1.0, X) == pytest.approx(18.0)


def test_first_stage_gradients(nb, sim):
    """Targets and SIGReg must both train the encoder, as in the paper."""
    torch.manual_seed(0)
    m, w = nb.WorldModel(sim["stats"][1.0]), sim["sets"]["check"]["as flown"]
    X, U = w["X"][:8], w["U"][:8]

    def gradient(f):
        m.zero_grad()
        f().backward()
        return torch.cat([p.grad.flatten() for p in m.parameters()])
    A = torch.nn.functional.normalize(torch.randn(20, 16, 16), dim=1)
    whole, fit, reg = gradient(lambda: nb.jepa_loss(m, X, U, A, 0.02)), gradient(lambda: nb.jepa_loss(m, X, U, A, 0.0)), gradient(lambda: nb.sigreg(m.rollout(X, U), A))
    close(whole, fit + 0.02 * reg, atol=1e-4, rtol=1e-3)
    assert reg.abs().max() > 0
    pred, target = m.rollout(X, U), m.encode_x(X)[:, 1:]
    by_hand = gradient(lambda: ((m.rollout(X, U) - m.encode_x(X)[:, 1:]) ** 2).sum(-1).mean())
    frozen_target = gradient(lambda: ((m.rollout(X, U) - target.detach()) ** 2).sum(-1).mean())
    close(fit, by_hand)
    assert (fit - frozen_target).norm() > 0.05 * fit.norm() and pred.shape == target.shape


# ---- training ----

def test_statistics_and_physics_use_their_share_of_the_training_flights_only(nb, sim):
    N, few = sim["flight_rows"], nb.smaller(sim, 0.2)
    rows = torch.zeros(len(sim["X"]), dtype=torch.bool)
    rows[(torch.unique(few["starts"] // N)[:, None] * N + torch.arange(N)).flatten()] = True
    assert 0 < rows.sum() < 0.4 * len(rows)
    poisoned = {**few, "sets": None}
    for k in ("X", "U", "S"):
        poisoned[k] = sim[k].clone()
        poisoned[k][~rows] = float("nan")
    poisoned["L"] = sim["L"].clone()
    poisoned["L"][~rows[::N]] = float("nan")
    a, b = nb.statistics(few), nb.statistics(poisoned)
    assert all(torch.equal(a[k], b[k]) for k in a) and not torch.equal(a["x_std"], nb.statistics(sim)["x_std"])
    p, q = nb.fit_prior(few), nb.fit_prior(poisoned)
    assert all(torch.isfinite(q[k]).all() and torch.equal(p[k], q[k]) for k in p)
    assert not torch.allclose(p["mean"], nb.fit_prior(sim)["mean"])                          # little data means little data for physics too


def test_only_the_true_parameters_read_the_true_vehicle(nb, sim):
    w = {k: v[:6] for k, v in sim["sets"]["val"]["as flown"].items()}
    wrong = {**w, "L": w["L"] * 1.3, "S": w["S"] + 1}
    m = nb.physics_methods(sim)
    a, b = nb.score(m, w, "cpu"), nb.score(m, wrong, "cpu")
    assert {n for n in a if not torch.equal(a[n], b[n])} == {"True parameters"}


def test_every_model_gets_the_same_budget_weights_and_settings(nb, sim, monkeypatch):
    calls = []

    def fake(name, objective, weights, learn, data, steps, batch, rates, seeds, recipe, first=0, ckpt=None, log=print, last=False, may_break=False):
        calls.append(dict(name=name, kind=objective.kind, lam=objective.lam, on=objective.on, last=last, may_break=may_break, order=getattr(objective.model, "probe", types.SimpleNamespace(order=None)).order, learn=learn, steps=steps, first=first,
                          start=weights, rates=[rates(k) for k in range(steps)], windows=len(data["starts"]), seeds=list(seeds), recipe=recipe))
        assert any(k.startswith(learn) for k in weights)
        return {k: v + 0.25 if k.startswith(learn) else v for k, v in weights.items()}, []
    monkeypatch.setitem(nb.__dict__, "train", fake)
    cfg, runs = dict(warmup=40, cosine=200, probe=100, batch=8, seeds=3), {}

    def run(model, **k):
        calls.clear()
        members, _, health = nb.train_model(model, sim, cfg, [0, 1, 2], log=lambda s: None, **k)
        return {c["name"].split(", ")[-1]: c for c in calls}, members, health
    names = [nb.SKY, nb.REC, nb.UNTRAINED, nb.DIRECT, nb.START, nb.RESTART, nb.PREDICTIVE]
    runs = {n: run(n) for n in names}
    stages = {n: [(c["kind"], c["steps"], c["first"], pytest.approx(max(c["rates"]), rel=1e-3)) for c in r[0].values()] for n, r in runs.items()}
    assert stages == {nb.SKY: [("jepa", 240, 0, 5e-3), ("state", 100, 240, 1e-3)], nb.REC: [("reconstruction", 240, 0, 5e-3), ("state", 100, 240, 1e-3)], nb.UNTRAINED: [("state", 100, 240, 1e-3)],
                      nb.DIRECT: [("state", 340, 0, 5e-3)], nb.START: [("jepa", 120, 0, 5e-3), ("state", 220, 120, 2e-3)], nb.RESTART: [("state", 120, 0, 5e-3), ("state", 220, 120, 2e-3)],
                      nb.PREDICTIVE: [("state", 340, 0, 5e-3)]}
    same = lambda a, b: all(torch.equal(x["rates"] if False else torch.tensor(x["rates"]), torch.tensor(y["rates"])) for x, y in zip(a, b))
    c = {n: list(r[0].values()) for n, r in runs.items()}
    assert same(c[nb.SKY], c[nb.REC]) and same(c[nb.SKY][1:], c[nb.UNTRAINED]) and same(c[nb.START], c[nb.RESTART])
    first = c[nb.SKY][0]["start"]                                                           # one set of starting weights, different for every seed
    assert all(torch.equal(first[k], v) for n in names[1:-1] for k, v in c[n][0]["start"].items() if k.startswith("model.")) and not torch.equal(*first["model.world.head.weight"][:2])
    assert all(torch.equal(first["model.world." + k], c[nb.PREDICTIVE][0]["start"]["model." + k]) for k in ("gru.weight_ih", "enc_x.blocks.0.0.weight", "to_latent.bias"))
    torch.manual_seed(2)
    close(first["model.probe.net.0.weight"][2], dict(nb.Probed(sim["stats"][1.0]).named_parameters())["probe.net.0.weight"].detach())
    head, net = "model.world.head.weight", "model.probe.net.0.weight"
    moved = {n: [round(float((getattr(r[1][1], "world").head.weight - first[head][1]).mean()), 4), round(float((r[1][1].probe.net[0].weight - first[net][1]).mean()), 4)] for n, r in runs.items() if n != nb.PREDICTIVE}
    assert moved == {nb.SKY: [0.25, 0.25], nb.REC: [0.25, 0.25], nb.UNTRAINED: [0, 0.25], nb.DIRECT: [0.25, 0.25], nb.START: [0.5, 0.25], nb.RESTART: [0.5, 0.5]}       # which stage trains what
    assert all({x["lam"] for x in c[n]} == {0.32} and {x["order"] for x in c[n]} == {2} for n in names[:-1])
    assert {n: len(r[2]) for n, r in runs.items()} == {n: 3 if n in (nb.SKY, nb.START) else 0 for n in names}
    assert not any(x["last"] or x["may_break"] for n in names for x in c[n])                    # as on 22 December, unless a variant says otherwise
    assert [{x["lam"] for x in run(nb.SKY, **nb.VARIANTS[v])[0].values()} for v in ("main", "paper's weight", "heavier weight")] == [{0.32}, {0.02}, {1.28}]
    top = lambda r: [(x["kind"], x["steps"], x["last"], pytest.approx(max(x["rates"]), rel=1e-3)) for x in r.values()]
    assert top(run(nb.SKY, **nb.VARIANTS[nb.FOUND], lam=0.1, peak=2e-3)[0]) == [("jepa", 240, True, 2e-3), ("state", 100, False, 1e-3)] and calls[0]["lam"] == 0.1 and not calls[0]["may_break"]
    assert top(run(nb.START, **nb.VARIANTS["starting point"], lam=0.1, peak=5e-4)[0]) == [("jepa", 120, True, 5e-4), ("state", 220, False, 2e-3)] and calls[0]["lam"] == 0.1
    assert top(run(nb.RESTART, **nb.VARIANTS["starting point"])[0]) == [("state", 120, True, 5e-3), ("state", 220, False, 2e-3)]
    assert top(run(nb.RESTART, **nb.VARIANTS["starting point"], peak=5e-4)[0]) == [("state", 120, True, 5e-4), ("state", 220, False, 2e-3)]
    assert {x["on"] for n in names for x in c[n]} == {"predicted"} and {x["on"] for x in run(nb.START, last=True, on="encoded")[0].values()} == {"encoded"}
    for name in nb.SEARCHES:                                                                    # every copy has its own weight and rate, and the same start
        half = nb.HALF[name]
        calls.clear()
        _, _, health = nb.train_model(nb.SKY, sim, cfg, [100] * len(half), log=lambda s: None, **nb.VARIANTS[name])
        one, two = calls
        close(one["start"]["lam"], torch.tensor([lam for lam, _, _ in half]))
        assert {one["on"]} == {on for _, _, on in half} == {"predicted" if name == nb.SEARCHES[0] else "encoded"}
        assert [pytest.approx(max(r), rel=1e-3) for r in zip(*one["rates"])] == [peak for _, peak, _ in half] and one["last"] and one["may_break"] and len(health) == len(half)
        assert not two["last"] and max(two["rates"]) == pytest.approx(1e-3) and "lam" not in two["start"] and all((v == v[:1]).all() for k, v in one["start"].items() if k != "lam")
    assert max(run(nb.DIRECT, **nb.VARIANTS["gentler rate"])[0]["all"]["rates"]) == pytest.approx(2e-3, rel=1e-3)
    paper, members, _ = run(nb.SKY, **nb.VARIANTS["paper's step"])
    assert {x["order"] for x in paper.values()} == {1} and members[0].probe.order == 1
    assert {x["windows"] for x in run(nb.REC, **nb.VARIANTS["little data"])[0].values()} == {len(nb.smaller(sim, 0.2)["starts"])} and len(sim["starts"]) > 3 * calls[0]["windows"]
    recipes = [json.dumps(run(nb.SKY, **nb.VARIANTS[v])[0]["probe"]["recipe"]) for v in ("main", "little data", "paper's weight", "paper's step")]
    assert len(set(recipes)) == 4
    assert len(nb.GRID) == len(set(nb.GRID)) == 16 and {(0.02, 5e-3, "predicted"), (0.02 / 2048, 5e-3, "predicted"), (0.32, 1e-3, "encoded"), (5.12, 5e-3, "encoded")} < set(nb.GRID)
    assert len({t[:2] for t in nb.HALF[nb.SEARCHES[0]]} & {t[:2] for t in nb.HALF[nb.SEARCHES[1]]}) == 7       # both halves try the same settings, except one each


def test_the_list_and_its_seeds(nb):
    full, tiny = nb.PRESETS["full"], nb.PRESETS["quick"]
    found, ours = "best of search, predicted latents", "best of search, encoded latents"
    assert nb.QUEUE == [("real", "search, predicted latents", nb.SKY), ("real", "search, encoded latents", nb.SKY), ("real", found, nb.SKY), ("real", ours, nb.SKY), ("real", "starting point", nb.START), ("real", "starting point", nb.RESTART), ("real", "no physics", nb.PREDICTIVE)]
    assert len(set(nb.KEPT)) == 7 and not set(nb.KEPT) & set(nb.QUEUE) and set(nb.MAIN_ENTRIES) <= set(nb.KEPT) | set(nb.QUEUE) and nb.MAIN_ENTRIES == [("real", found, nb.SKY), ("real", ours, nb.SKY), ("real", "main", nb.DIRECT), ("real", "gentler rate", nb.DIRECT)]
    assert all(nb.seeds_of(k, v, full) == list(range(10)) for k, v, _ in nb.MAIN_ENTRIES + nb.KEPT)
    assert nb.seeds_of("real", nb.SEARCHES[0], full) == nb.seeds_of("real", nb.SEARCHES[1], tiny) == [100] * 8 and nb.seeds_of("real", "starting point", full) == list(range(5))
    assert nb.seeds_of("simulated", "main", full) == nb.seeds_of("real", "little data", full) == list(range(5)) and nb.seeds_of("real", "main", tiny) == [0, 1]
    assert nb.updates(nb.UNTRAINED, full) == 10000 and nb.updates(nb.SKY, full) == nb.updates(nb.DIRECT, full) == 34000
    listed = {(v, m) for _, v, m in nb.QUEUE + nb.KEPT}
    assert all(z in listed or z[0] == nb.BEST for pair in nb.CONTRASTS for z in pair) and list(nb.QUESTIONS) == [((v, nb.SKY), (nb.BEST, nb.DIRECT)) for v in (found, ours)] and len(set(nb.CONTRASTS)) == len(nb.CONTRASTS)
    assert len({nb.entry_folder("o", *q) for q in nb.QUEUE + nb.KEPT}) == 14 and all(nb.VARIANTS[v].get("share", 1.0) in nb.SHARES[k] for k, v, _ in nb.QUEUE + nb.KEPT)


def test_the_earlier_run_is_recognised(nb):
    """These identities were computed with the notebook of 22 December itself (commit af410e0)."""
    of = lambda v, m, by: nb.identity("real", v, m, nb.PRESETS["full"], {"id": "x"}, nb.VARIANTS[v], by)
    was = {("main", nb.DIRECT): "d6a8d34c82b5f0d0", ("gentler rate", nb.DIRECT): "b270417525919bf9", ("main", nb.REC): "4e63c6442b448c35", ("main", nb.UNTRAINED): "c064746b795d675b",
           ("main", nb.SKY): "88d6861d26fe462c", ("paper's weight", nb.SKY): "f44f7cdbc33a583a", ("heavier weight", nb.SKY): "76a7d03d7cd85d13"}
    assert {(v, m): of(v, m, nb.EARLIER) for _, v, m in nb.KEPT} == was
    assert not {of(v, m, None) for _, v, m in nb.KEPT} & set(was.values())


def linux_uniform(self, low=0.0, high=1.0, generator=None, plain=torch.Tensor.uniform_):
    """uniform_ as torch computes it on Linux: low + x * range, rounded once. On Windows it is rounded twice."""
    x, low, high = plain(torch.empty_like(self), 0.0, 1.0), *torch.tensor([low, high])
    with torch.no_grad():
        return self.copy_((x.detach().double() * (high - low).double() + low.double()).float())


def test_random_numbers_are_those_of_the_earlier_run(nb, sim, monkeypatch):
    """The first value of DRAWS belongs to weights that reproduce the recipe hashes which Colab saved on 22 December, for six of its
    entries. If this fails, seeds of the two runs are no longer paired, and the report says so."""
    assert nb.draws(sim["stats"][1.0]) in nb.DRAWS and nb.draws({k: v + 1 for k, v in sim["stats"][1.0].items()}) in nb.DRAWS
    monkeypatch.setattr(torch.Tensor, "uniform_", linux_uniform)
    assert nb.draws(sim["stats"][1.0]) == nb.DRAWS[0]
    monkeypatch.setattr(torch.Tensor, "uniform_", lambda self, *a, **k: self.fill_(0.1))
    assert nb.draws(sim["stats"][1.0]) not in nb.DRAWS


def plain_training(nb, sim, kind, seed, steps, first, lam=0.32, step=1e-3):
    """One seed, trained with ordinary torch: GRUCell, autograd, clip_grad_norm_ and Adam."""
    torch.manual_seed(seed)
    m = nb.Probed(sim["stats"][1.0])
    cell = torch.nn.GRUCell(24, 24)
    cell.load_state_dict(m.world.gru.state_dict())
    m.world.gru = cell
    params = list(m.world.parameters() if kind == "jepa" else m.parameters())
    opt = torch.optim.Adam(params, lr=1e-3, weight_decay=1e-5)
    for k in range(steps):
        chosen, A = nb.drawn([seed], first + k, len(sim["starts"]), 16)
        X, U = nb.batch_of(sim, sim["starts"][chosen[0]], nb.T)
        loss = nb.jepa_loss(m.world, X, U, A[0], lam) if kind == "jepa" else nb.state_loss(m(X, U), X)
        opt.param_groups[0]["lr"] = step * (k + 1)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 0.5)
        opt.step()
    return dict(m.named_parameters())


def test_the_search_trains_every_copy_with_its_own_weight_and_rate(nb, sim):
    """The same as training each setting alone with ordinary torch."""
    stats, lam, peak = sim["stats"][1.0], [0.02, 1.28, 0.32], [1e-3, 5e-4, 2e-3]
    weights = {**{f"model.{k}": v for k, v in nb.stacked(lambda: nb.Probed(stats), [100] * 3).items()}, "lam": torch.tensor(lam)}
    got, _ = nb.train("x", nb.Objective(nb.Probed(stats), "jepa", None), weights, ("model.world.",), sim, 6, 16, lambda k: [p * (k + 1) for p in peak], [100] * 3, "r", log=lambda s: None, checks=1, last=True)
    alone = [plain_training(nb, sim, "jepa", 100, 6, 0, lam=q, step=p) for q, p in zip(lam, peak)]
    for i in range(3):
        for k, p in alone[i].items():
            close(got[f"model.{k}"][i], p.detach(), atol=2e-5, rtol=2e-3, msg=lambda m: f"copy {i}, {k}: {m}")
    head = [a["world.head.weight"] for a in alone]
    assert min((head[i] - head[j]).abs().max() for i, j in ((0, 1), (0, 2), (1, 2))) > 1e-3 and torch.equal(got["lam"], torch.tensor(lam))


@pytest.mark.parametrize("kind", ["jepa", "state"])
def test_training_together_equals_training_one_by_one(nb, sim, kind):
    seeds, stats = [0, 4, 7], sim["stats"][1.0]
    weights = {f"model.{k}": v for k, v in nb.stacked(lambda: nb.Probed(stats), seeds).items()}
    learn = ("model.world.",) if kind == "jepa" else ("model.",)
    got, _ = nb.train("x", nb.Objective(nb.Probed(stats), kind), weights, learn, sim, 6, 16, lambda k: 1e-3 * (k + 1), seeds, "r", first=5, log=lambda s: None, checks=1)
    for i, s in enumerate(seeds):
        for k, p in plain_training(nb, sim, kind, s, 6, 5).items():
            close(got[f"model.{k}"][i], p.detach(), atol=2e-5, rtol=2e-3, msg=lambda m: f"seed {s}, {k}: {m}")
    if kind == "jepa":
        assert torch.equal(got["model.probe.net.0.weight"], weights["model.probe.net.0.weight"])       # what is not learned stays as it was
    one = nb.member(nb.Probed(stats), got, 1)
    X, U = nb.batch_of(sim, sim["starts"][:5], nb.T)
    out = torch.func.functional_call(nb.Probed(stats), {k[6:]: v[1] for k, v in got.items()}, (X, U))
    assert torch.equal(one(X, U), out)


def test_statistics_have_the_right_size(nb, sim):
    """Outputs of the probe are multiplied by these, so a wrong one would cripple it without any error."""
    s = nb.statistics(sim)
    X, U = nb.batch_of(sim, sim["starts"][::11], nb.T)
    d = X[:, 1:] - X[:, :-1]
    push = d[..., 3:6] / 0.05 - U.sum(-1, keepdim=True) / 1.3 * X[:, :-1, 12:15]
    close(s["dv_scale"], push.flatten(0, 1).std(0), rtol=0.1, atol=0)
    close(s["K_scale"] * (U - U.mean(-1, keepdim=True)).std(), (d[..., 15:] / 0.05).flatten(0, 1).std(0), rtol=0.1, atol=0)
    close(s["x_std"], X.flatten(0, 1).std(0), rtol=0.1, atol=0.02)
    close(s["move_std"][:3], d[..., :3].flatten(0, 1).std(0), rtol=0.1, atol=0)
    close(s["move_std"][6:9], (X[:, :-1, 15:] * 0.05).flatten(0, 1).std(0), rtol=0.15, atol=0)
    close(s["rel_std"], (X[:, 9:, :3] - X[:, :-9, :3]).flatten(0, 1).std(0), rtol=0.1, atol=0)


def test_the_same_update_uses_the_same_windows_in_every_model(nb, sim):
    a, A = nb.drawn([3, 8], 7, 1000, 50)
    b, B = nb.drawn([8], 7, 1000, 50)
    assert torch.equal(a[1], b[0]) and torch.equal(A[1], B[0]) and not torch.equal(a[0], a[1]) and not torch.equal(a[1], nb.drawn([8], 8, 1000, 50)[0][0])
    close(A.norm(dim=2), torch.ones(2, 20, 16))
    assert not torch.equal(A[0, 0], A[0, 1])                                                # every prediction step has its own directions

    class See(torch.nn.Module):
        kind = "state"

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(30, 18))

        def forward(self, X, U, A):
            return (self.w * X.mean(0)).sum()                                               # the gradient is the average window

    def windows(steps, first):
        seen, real_update = [], nb.Together.update
        try:
            nb.Together.update = lambda team, X, U, A, lr: seen.append(X.clone()) or real_update(team, X, U, A, lr)
            nb.train(f"any name {first}", See(), {"w": torch.zeros(2, 30, 18)}, ("w",), sim, steps, 16, lambda k: 1e-4, [0, 3], "r", first=first, log=lambda s: None)
        finally:
            nb.Together.update = real_update
        return seen
    one, two = windows(9, 0), windows(4, 5)
    assert all(torch.equal(p, q) for p, q in zip(one[5:], two)) and not torch.equal(one[0], one[1]) and not torch.equal(one[0][0], one[0][1])


class Pull(torch.nn.Module):
    """A one-number objective: training pulls w to `target`, the check is best at 0.5."""
    kind = "state"

    def __init__(self, target=2.0, bad=None):
        super().__init__()
        self.w, self.target, self.bad = torch.nn.Parameter(torch.zeros(1)), target, bad

    def forward(self, X, U, A):
        goal = 0.5 if not torch.is_grad_enabled() else self.target
        return ((self.w - goal) ** 2).sum()


def pull(nb, sim, objective, start, steps=300, checks=10):
    return nb.train("one", objective, {"w": torch.tensor(start)[:, None]}, ("w",), sim, steps, 4, lambda k: 0.01, list(range(len(start))), "r", log=lambda s: None, checks=checks)


def test_each_copy_gets_exactly_its_own_gradient(nb):
    class Square(torch.nn.Module):
        kind = "state"

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(2))

        def forward(self, X, U, A):
            return (X * self.w**2).sum()
    team = nb.Together(Square(), {"w": torch.tensor([[1.0, 2.0], [0.1, 0.2], [30.0, 40.0]])}, ("w",))
    X = torch.tensor([[0.01, 0.01], [1.0, 1.0], [1.0, 1.0]])
    loss = team.update(X, X, X, 1e-3)
    close(loss, torch.tensor([0.05, 0.05, 2500.0]))
    close(team.learned["w"].grad, torch.tensor([[0.02, 0.04], [0.2, 0.4], [0.3, 0.4]]), atol=1e-6, rtol=0)        # 2 x w; only the last one is longer than 0.5, and clipped


def test_every_seed_keeps_its_own_best_check(nb, sim):
    got, curve = pull(nb, sim, Pull(), [0.0, 0.35, 1.4])
    last = [c[2] for c in curve]
    for i in range(3):
        assert (got["w"][i, 0].item() - 0.5) ** 2 == pytest.approx(min(c[i] for c in last), abs=1e-6)
    assert len({round(v, 3) for v in got["w"][:, 0].tolist()}) == 3 and last[-1][0] > 1           # training itself went on to 2


def test_the_first_stage_can_keep_its_final_weights(nb, sim):
    kept = {last: nb.train("one", Pull(), {"w": torch.tensor([[0.0], [0.35]])}, ("w",), sim, 200, 4, lambda k: 0.01, [0, 1], "r", log=lambda s: None, last=last) for last in (False, True)}
    end = [c[2] for c in kept[True][1]]
    assert kept[False][1] == kept[True][1] and min(c[0] for c in end) < end[-1][0]                 # the same training; the loss was lower on the way
    for i in range(2):
        assert (kept[True][0]["w"][i, 0].item() - 0.5) ** 2 == pytest.approx(end[-1][i], abs=1e-6)
        assert (kept[False][0]["w"][i, 0].item() - 0.5) ** 2 == pytest.approx(min(c[i] for c in end), abs=1e-6)


def test_a_broken_copy_does_not_end_the_search(nb, sim, tmp_path):
    class Breaks(Pull):
        def forward(self, X, U, A):
            return super().forward(X, U, A) * torch.where(self.w[0] > 1.0, float("nan"), 1.0)      # breaks where w is above 1
    start, path = {"w": torch.tensor([[1.5], [-5.0], [0.9]])}, str(tmp_path / "w.pt")
    go = lambda **k: nb.train("one", Breaks(), start, ("w",), sim, 100, 4, lambda k: 0.01, [0, 0, 0], "r", log=lambda s: None, last=True, **k)
    got, curve = go(may_break=True, ckpt=path)
    alone, _ = nb.train("one", Breaks(), {"w": torch.tensor([[-5.0]])}, ("w",), sim, 100, 4, lambda k: 0.01, [0], "r", log=lambda s: None, last=True)
    assert got["w"][0] == 1.5 and got["w"][1] == alone["w"][0] and 0.9 < got["w"][2] <= 1.0           # never finite: its start; broke later: its last finite check
    assert math.isnan(curve[-1][2][0]) and math.isnan(curve[-1][2][2]) and math.isfinite(curve[-1][2][1])
    assert torch.equal(go(may_break=True, ckpt=path)[0]["w"], got["w"])                           # and the finished stage is loaded again
    with pytest.raises(RuntimeError, match="not finite"):
        go()


def test_one_broken_seed_does_not_harm_the_others(nb, sim):
    class Breaks(Pull):
        def forward(self, X, U, A):
            loss = super().forward(X, U, A)
            return loss * torch.where(self.w[0] > 1.0, float("nan"), 1.0)                          # breaks once w passes 1
    said = []
    got, curve = nb.train("one", Breaks(), {"w": torch.tensor([[0.0], [-5.0]])}, ("w",), sim, 300, 4, lambda k: 0.01, [0, 1], "r", log=said.append)
    alone, _ = nb.train("one", Breaks(), {"w": torch.tensor([[-5.0]])}, ("w",), sim, 300, 4, lambda k: 0.01, [1], "r", log=lambda s: None)
    assert math.isnan(curve[-1][2][0]) and torch.isfinite(got["w"]).all() and got["w"][1] == alone["w"][0] and any("seeds [0] are not finite" in s for s in said)
    with pytest.raises(RuntimeError, match="not finite"):
        nb.train("one", Breaks(), {"w": torch.tensor([[1.5]])}, ("w",), sim, 20, 4, lambda k: 0.01, [0], "r", log=lambda s: None)


def test_a_poisoned_partial_save_is_not_continued(nb, sim, tmp_path):
    path, ill = str(tmp_path / "w.pt"), [True]

    class Ill(Pull):
        def forward(self, X, U, A):
            return super().forward(X, U, A) * (float("nan") if ill[0] and torch.is_grad_enabled() else 1.0)
    def go(cut=None):
        calls = []

        def lr(k):
            if k == cut and calls.append(k) is None and len(calls) > 1:                        # once for the recipe, once in training
                raise KeyboardInterrupt
            return 0.01
        return nb.train("one", Ill(), {"w": torch.zeros(2, 1)}, ("w",), sim, 40, 4, lr, [0, 1], "r", ckpt=path, save_every=0, log=lambda s: None, checks=2)
    with pytest.raises(KeyboardInterrupt):
        go(cut=7)
    assert nb.progress(path + ".part") == 7
    ill[0] = False
    got, _ = go()
    assert torch.isfinite(got["w"]).all() and (tmp_path / "w.pt.part.unusable").exists()


def test_the_check_set_picks_the_weights_and_validation_is_never_read(nb, sim):
    poisoned = {**sim, "sets": {"check": sim["sets"]["check"], "val": {k: {n: v if n == "group" else v * float("nan") for n, v in w.items()} for k, w in sim["sets"]["val"].items()}}}
    cfg = dict(TINY)
    a, b = (nb.train_model(nb.SKY, d, cfg, [0, 1], log=lambda s: None) for d in (sim, poisoned))
    assert a[1:] == b[1:] and all(torch.equal(p, q) for x, y in zip(a[0], b[0]) for p, q in zip(x.parameters(), y.parameters()))


RATE = 1e-3


def small_train(nb, sim, ckpt=None, cut=None, recipe="r", steps=8):
    stats, seeds, calls = sim["stats"][1.0], [0, 1], []
    weights = {f"model.{k}": v for k, v in nb.stacked(lambda: nb.Probed(stats), seeds).items()}

    def lr(k):
        if k == cut and calls.append(k) is None and len(calls) > 1:                            # once for the recipe, once in training
            raise KeyboardInterrupt
        return RATE * (k + 1)
    got, curve = nb.train("world", nb.Objective(nb.Probed(stats), "jepa"), weights, ("model.world.",), sim, steps, 16, lr, seeds, recipe, 0, ckpt, save_every=0, log=lambda s: None, checks=4)
    return curve, list(got.values())


def test_a_cut_off_stage_ends_as_if_never_cut(nb, sim, tmp_path, monkeypatch):
    whole, path, part = small_train(nb, sim), str(tmp_path / "world.pt"), tmp_path / "world.pt.part"
    same = lambda r: r[0] == whole[0] and all(torch.equal(a, b) for a, b in zip(r[1], whole[1]))
    with pytest.raises(KeyboardInterrupt):
        small_train(nb, sim, path, cut=5)
    assert nb.progress(str(part)) == 5 and not (tmp_path / "world.pt").exists()
    assert same(small_train(nb, sim, path)) and same(small_train(nb, sim, path)) and not part.exists()       # continue, then load the finished stage
    good = (tmp_path / "world.pt").read_bytes()
    for i in (40, len(good) // 2, len(good) - 5):                                               # one changed byte anywhere: set aside, and trained again
        (tmp_path / "world.pt").write_bytes(good[:i] + bytes([good[i] ^ 1]) + good[i + 1:])
        assert same(small_train(nb, sim, path)) and (tmp_path / "world.pt.unusable").exists()
    def set_aside(**change):
        (tmp_path / "world.pt.unusable").unlink(missing_ok=True)
        small_train(nb, sim, path, **change)
        return (tmp_path / "world.pt.unusable").exists()
    assert not set_aside() and set_aside(recipe="other") and set_aside() and set_aside(steps=12) and set_aside()         # so is a sound file made by another recipe
    monkeypatch.setitem(small_train.__globals__, "RATE", 2e-3)
    assert set_aside()                                                                          # another learning rate is another recipe


def test_learning_rate(nb):
    r = lambda k: nb.rate(k, 4000, 20000, 5e-3, 1e-4)
    assert [r(3999), r(1999), r(14000), r(24000)] == pytest.approx([5e-3, 2.5e-3, (5e-3 + 1e-4) / 2, 1e-4])


def test_fit_recovers_a_vehicle_from_exact_history(nb, sim):
    w = {k: v[:20] for k, v in sim["sets"]["val"]["changed"].items()}
    L, s = w["L"].double(), w["S"].double()
    X = torch.cat([w["X"][:, nb.H - 1:nb.H].double(), nb.physics_rollout(L, s, w["X"][:, nb.H - 1].double(), w["U"][:, nb.H - 1:nb.H + 28].double())], 1)
    U, prior = w["U"][:, nb.H - 1:nb.H + 28].double(), nb.fit_prior(sim)
    prior["sigma"] = torch.tensor([1e-3] * 3 + [1e-2] * 3, dtype=torch.float64)
    L2, s2 = nb.fit_physics(X[:, :10], U[:, :9], prior)
    err = lambda a, b: (nb.physics_rollout(a, b, X[:, 9], U[:, 9:])[:, -1, :3] - X[:, 29, :3]).norm(dim=-1).median()
    assert err(L2, s2) < 0.03 * err(nb.nominal_lumped(len(X)).double(), U[:, 8])
    close(nb.complete(nb.fit_logs(sim["L"].double())), sim["L"].double(), atol=1e-6, rtol=1e-6)


# ---- scoring ----

def test_scoring_hides_the_future_and_lines_up_the_steps(nb, sim):
    w = {k: v[:7] for k, v in sim["sets"]["val"]["as flown"].items()}
    truth = w["X"][:, nb.H:]
    shifted = nb.score({"x": lambda q: truth + torch.tensor([0.0] * 3 + [0.0, 4.0, 3.0] + [0.0] * 12)}, w, "cpu")["x"]
    close(shifted[2], torch.full((7, 60), 5.0), atol=1e-4, rtol=0)                          # position, rotation, velocity
    assert shifted[:2].abs().max() < 1e-2
    late = truth.clone()
    late[2, 30:, 0] = float("inf")
    e = nb.score({"peeks": lambda q: q["X"][:, nb.H:], "off by 3 m": lambda q: truth[:, :] + torch.tensor([3.0] + [0.0] * 17), "lost": lambda q: late,
                  "lost once": lambda q: torch.where((torch.arange(60) == 5)[None, :, None], torch.tensor(float("nan")), truth)}, w, "cpu")
    assert torch.isinf(e["peeks"]).all()
    close(e["off by 3 m"][0], torch.full((7, 60), 3.0), atol=1e-4, rtol=0)
    assert torch.isinf(e["lost"][0, 2, 30:]).all() and (e["lost"][0, 2, :30] == 0).all()
    assert torch.isinf(e["lost once"][0][:, 5:]).all() and torch.isfinite(e["lost once"][0][:, :5]).all()         # one bad step is not forgiven later
    ramp = torch.arange(1.0, 61)[None, None].expand(3, 7, 60)
    cells = [c.split(" ")[0] for c in nb.table({"ramp": ramp}, w["group"]).splitlines()[-1].split(" | ")[1:]]
    assert cells == ["5", "10", "20", "40"] * 2 + ["0"]                                     # every column shows its own horizon
    assert "7 of 7" in nb.table({"lost once": e["lost once"]}, w["group"]) and [nb.at(s) for s in (0.25, 0.5, 1, 2)] == [4, 9, 19, 39]


def test_pose_errors(nb):
    a = torch.zeros(1, 3, 18, dtype=torch.float64)
    a[..., [6, 10, 14]] = 1
    b = a.clone()
    b[0, 0, :3] = torch.tensor([3., 4, 0])
    b[0, 1, 6:15] = torch.tensor([0., 1, 0, -1, 0, 0, 0, 0, 1])
    b[0, 2, [10, 14]] = -1
    pos, ang = nb.pose_errors(b, a)
    close(pos, torch.tensor([[5., 0, 0]], dtype=torch.float64))
    close(ang, torch.tensor([[0., 90, 180]], dtype=torch.float64))
    assert nb.rmse(torch.tensor([300.0, 400.0]).half()) == pytest.approx(math.sqrt(125000))


def test_the_comparison_names_the_right_winner(nb):
    g = torch.Generator().manual_seed(0)
    group = torch.arange(40).repeat_interleave(5)
    b = [1 + torch.rand(200, generator=g) for _ in range(5)]
    scaled = lambda *c: [k * e for k, e in zip(c * 5 if len(c) == 1 else c, b)]
    say = lambda a: nb.verdict(*nb.contrast(a, b, group)[1:])
    assert nb.contrast(scaled(0.8), b, group) == pytest.approx((0.8, 0.8, 0.8))
    assert say(scaled(0.8)) == "the first is better" and say(scaled(1.25)) == "the second is better" and say(scaled(1.02)) == "no meaningful difference"
    assert say(scaled(0.7, 1.4, 0.7, 1.4, 1.0)) == "not settled"                             # seeds disagree
    one = [e.clone() for e in b]
    for e in one:
        e[:5] = 30.0                                                                          # one bad vehicle must not settle it
    assert say(one) == "not settled"
    lost = scaled(0.8)
    lost[1] = lost[1].clone()
    lost[1][3] = math.inf
    assert say(lost) == "cannot be judged" and math.isnan(nb.contrast(scaled(0.8)[:1], b[:1], group)[1])
    for lo, hi in ((0.7, 0.9), (0.97, 1.02), (0.9, 0.98), (0.8, 1.3)):                        # swapping the models swaps the answer
        assert nb.verdict(1 / hi, 1 / lo) == nb.verdict(lo, hi).replace("first", "x").replace("second", "first").replace("x", "second")


def test_leaving_one_out(nb):
    group, b = torch.arange(4), torch.ones(4)
    a = [torch.tensor([1.0, 1, 1, 3]) * s for s in (1.0, 2.0, 4.0)]
    (g1, g2), (s1, s2) = nb.without_one(a, [b] * 3, group)
    assert (g1, g2) == pytest.approx((2.0, 2 * math.sqrt(11 / 3)), rel=1e-5) and (s1, s2) == pytest.approx((math.sqrt(3) * math.sqrt(2), math.sqrt(3) * math.sqrt(8)), rel=1e-5)


@pytest.mark.parametrize("seeds", [5, 10])
def test_the_interval_covers_the_truth_as_often_as_it_says(nb, seeds):
    """Many made-up studies with no true difference: 5 or 10 seeds, 14 recordings of unequal difficulty."""
    g, hit, n = torch.Generator().manual_seed(0), 0, 400
    group = torch.arange(14)
    for _ in range(n):
        hard = torch.exp(0.5 * torch.randn(14, generator=g))
        by_group, by_seed = 0.1 * torch.randn(14, generator=g), 0.1 * torch.randn(seeds, generator=g)
        a = [hard * torch.exp(by_group + s + 0.05 * torch.randn(14, generator=g)) for s in by_seed]
        _, lo, hi = nb.contrast(a, [hard] * seeds, group)
        hit += lo <= 1 <= hi
    assert 0.92 <= hit / n <= 0.99


def test_the_report_averages_the_right_runs(nb, sim, tmp_path, monkeypatch):
    out, cfg = tmp_path / "out", {**TINY, "seeds": 10}
    monkeypatch.setitem(nb.PRESETS, "full", cfg)
    data = {**{k: v for k, v in sim.items() if k not in ("S", "L")}, "kind": "real", "sets": {"val": {"as flown": sim["sets"]["val"]["as flown"]}}}
    W, file, mark = len(data["sets"]["val"]["as flown"]["group"]), str(tmp_path / "real.pt"), nb.at(0.5)

    def flat(v):
        """Position error v at 0.5 s. Everything else is far away from v, and would give other ratios."""
        e = torch.full((3, W, 60), 1000.0 + v * v)
        e[1], e[2] = 5000.0 + v**3, 3000.0 - v
        e[0, :, mark] = v
        return e
    nb.save_file(dict(data=data, physics={1.0: {"as flown": {"Standard physics": flat(70)}}, 0.2: {"as flown": {"Standard physics": flat(90)}}}, code=nb.CODE), file)

    def put(variant, model, values, check, identity=None, change=lambda e: e, curve=1.0, made_by=nb.EARLIER, end=1.0):
        folder = pathlib.Path(nb.entry_folder(str(out), "real", variant, model))
        folder.mkdir(parents=True, exist_ok=True)
        health = [dict(spread=0.9 if v != values[0] else 0.01, rank=9.0, missed=0.1) for v in values] if model == nb.SKY else []
        info = dict(identity=identity or nb.identity("real", variant, model, cfg, data, nb.VARIANTS[variant], made_by), health=health, check_error=check, code=nb.CODE, seeds=list(range(len(values))), curves={"stage 1" if model == nb.RESTART or variant in (nb.FOUND, nb.OURS, "main") and model == nb.SKY else "all": [(k + 1, [1.0] * len(values), [curve if k < 5 else curve * end] + [1.0 + k] * (len(values) - 1)) for k in range(6)]},
                    **(dict(setting=dict(last=True)) if variant in (nb.FOUND, nb.OURS) else {}))
        nb.save_file(dict(errors={"as flown": change(torch.stack([flat(v) for v in values]))}, info=info), str(folder / "result.pt"))
        return folder / "result.pt"

    def search(one, two, broken=(3, 4, 12)):
        """Both halves of the search, won by places `one` and `two` of GRID. Places 3, 4 and 12 look best, but must not win: a broken first stage,
        a probe that never worked, lost rollouts. All windows together would pick others."""
        for name in nb.SEARCHES:
            places = [nb.GRID.index(tried) for tried in nb.HALF[name]]
            n, a, b, c = len(places), *broken
            typical = [{one: 0.4, two: 0.3, a: 0.1, b: 0.2, c: math.inf}.get(i, 0.5 + 0.01 * i) for i in places]
            seen = dict(prediction=[2.0] * n, sigreg=[3.0] * n, spread=[0.5] * n, target_spread=[0.6] * n, missed=[0.7] * n, rank=[float(i) for i in places], gradient=[1.0] * n)
            fine = lambda bad: dict(seen, sound=[i != bad for i in places])
            first = [(1, [1.0] * n, [0.25] * n, fine(-1)), (2, [1.0] * n, [math.nan if i == a else 1.0 for i in places], fine(a))]
            folder = pathlib.Path(nb.entry_folder(str(out), "real", name, nb.SKY))
            folder.mkdir(parents=True, exist_ok=True)
            info = dict(identity=nb.identity("real", name, nb.SKY, cfg, data, nb.VARIANTS[name]), health=[dict(spread=0.5, rank=1.0, missed=0.2)] * n, check_error=0.5, check_errors=[math.inf if i == c else 0.9 - 0.01 * i for i in places], check_typical=typical,
                        seeds=[100] * n, curves={"stage 1": first, "probe": [(1, [1.0] * n, [1.0] * n, fine(b))]}, code=nb.CODE)
            nb.save_file(dict(errors={"as flown": torch.stack([flat(1.0)] * n)}, info=info), str(folder / "result.pt"))
        return [dict(last=True, on=on, lam=nb.GRID[i][0], peak=nb.GRID[i][1]) for i, on in ((one, "predicted"), (two, "encoded"))]
    report = lambda: nb.report(str(out), {"real": (file, cfg)}, nb.QUEUE)
    ten = lambda first: [first + s for s in range(10)]
    assert report().count("No answer yet.") == 2
    put("main", nb.SKY, ten(10.0), 5.0)
    put("paper's weight", nb.SKY, ten(8.0), 6.0)                                              # better on validation, worse on the check flights: must not be chosen
    put("main", nb.DIRECT, ten(30.0), 4.0)
    put("gentler rate", nb.DIRECT, ten(40.0), 3.0, curve=math.nan)                            # the other way round: must be chosen
    grid, change = search(1, 9)
    slow = lambda by=None: put("starting point", nb.RESTART, [30.0 + s for s in range(5)], 9.0, identity=nb.identity("real", "starting point", nb.RESTART, cfg, data, dict(last=True, peak=5e-3), by))
    slow()
    text = report()
    row = lambda v, m: [c.strip() for c in next(line for line in text.splitlines() if line.startswith(f"| {v} | {m} |")).split("|")]
    assert row("main", nb.SKY)[3:6] == ["10", "1.22e+03 ± 88", "14.5 ± 3"] and row("starting point", nb.RESTART)[3:6:2] == ["5", "32 ± 1.6"]
    assert row("no network", "Standard physics")[5] == "70" and row("no network, little data", "Standard physics")[5] == "90"
    assert row("main", nb.SKY)[9].startswith("8.41e+03") and row("main", nb.SKY)[12:15] == ["2.99e+03 ± 3", "14.5 ± 3", f"0 of {10 * W}"]        # rotation, velocity, median, lost
    assert "Finished: 7 of 14 entries. **Missing: best of search, predicted latents, SkyJEPA; best of search, encoded latents, SkyJEPA; starting point, JEPA start; no physics, Predictive; main," in text and "**1 of 10 collapsed.**" in text and "Verdict:" not in text and text.count("No answer yet.") == 2
    assert "gentler rate): seeds [0] stopped being finite" in text and "Best: **gentler rate**" in text and "Settings of SkyJEPA" not in text
    assert "(as in the paper): one seed for each setting, judged on the check flights, where every recording counts the same. Best: weight 0.002, rate 0.005, SIGReg on the predicted latents." in text and "(our change): one seed" in text and "Best: weight 0.02, rate 0.005, SIGReg on the encoded latents." in text
    assert "| 0.02 | 0.005 | 0.3 **(best)** | 0.81 | 1 | 1 | 2 | 3 | 0.5 | 0.6 | 0.7 | 9 |" in text and "| search, " not in text and "| 9.77e-06 | 0.005 |" in text
    assert "0.1 (out: the first stage broke) | 0.87 | 1 | nan |" in text and "0.2 (out: the probe was never finite) |" in text and "inf (out: its rollouts were lost) |" in text
    assert "The trained weights of" in text and "other random numbers" not in text
    mean = lambda a, b, n: math.exp(sum(math.log((a + s) / (b + s)) for s in range(n)) / n)
    assert f"- SkyJEPA (paper's weight) / Direct + probe (main): {mean(8, 30, 10):.3f} (" in text and f"- Direct + probe (gentler rate) / Direct + probe (main): {mean(40, 30, 10):.3f} (" in text
    ours = lambda **k: put(nb.FOUND, nb.SKY, ten(20.0), 7.0, **{"identity": nb.identity("real", nb.FOUND, nb.SKY, cfg, data, grid), **k})
    path = ours()
    text = report()
    paper, own = (next(line for line in text.splitlines() if line.startswith(f"**{i}. ")) for i in (1, 2))
    assert f"SkyJEPA / Direct (gentler rate): {mean(20, 40, 10):.3f} (95% interval: " in paper and "Verdict: **the first is better** (first: SkyJEPA, second: Direct)" in paper and "Setting: weight 0.002, rate 0.005, SIGReg on the predicted latents." in paper and "Leaving out any one recording" in paper
    assert own.endswith("No answer yet.") and "**Not final.**" in text and "does not test the paper" in text       # each question has its own answer, and `main` cannot stand in
    put(nb.OURS, nb.SKY, ten(60.0), 1.0, identity=nb.identity("real", nb.OURS, nb.SKY, cfg, data, change))
    text = report()
    assert next(line for line in text.splitlines() if line.startswith("**1. ")) == paper
    own = next(line for line in text.splitlines() if line.startswith("**2. "))
    assert f"JEPA with our change / Direct (gentler rate): {mean(60, 40, 10):.3f} (" in own and "Verdict: **the second is better** (first: JEPA with our change, second: Direct)" in own and "SIGReg on the encoded latents." in own
    assert "**SkyJEPA (main), stage 1: 10 of 10 seeds kept weights from the first third of training**" in text and "latents), stage 1:" not in text       # they keep their final weights
    assert text.count("- main question: SkyJEPA (best of search, ") == 2 and "per seed 0.50, 0.51, 0.52, 0.53" in text and text.count("SkyJEPA (best of search, predicted latents) / Direct + probe (gentler rate)") == 1
    monkeypatch.setitem(nb.PRESETS, "full", {**cfg, "warmup": 4000})
    assert "No verdict: this was only a trial" in report() and "Verdict:" not in report()
    monkeypatch.setitem(nb.PRESETS, "full", cfg)
    monkeypatch.setitem(nb.__dict__, "DRAWS", "other")
    assert "other random numbers" not in report()
    monkeypatch.setitem(nb.__dict__, "EARLIER", (nb.EARLIER[0], nb.CODE))
    monkeypatch.setitem(nb.__dict__, "finished", lambda *a, real=nb.finished, **k: real(*a, **k) if a[1] in (nb.FOUND, nb.SEARCHES[0]) else None)
    assert "other random numbers" in report()
    monkeypatch.setitem(nb.__dict__, "DRAWS", ("other", nb.draws(data["stats"][1.0])))
    assert "other random numbers" not in report()                                            # either of the two known values will do
    monkeypatch.undo()
    monkeypatch.setitem(nb.PRESETS, "full", cfg)
    answer = lambda: next(line for line in report().splitlines() if line.startswith("**1. "))
    good = path.read_bytes()
    for i in range(50, len(good), len(good) // 7):                                            # one changed byte anywhere: counts as missing
        path.write_bytes(good[:i] + bytes([good[i] ^ 64]) + good[i + 1:])
        assert "No answer yet." in answer()
    for change in (lambda e: e[:9], lambda e: e[:, :, :-1], lambda e: e[..., :-1], lambda e: e.double(), lambda e: -e, lambda e: e * float("nan")):       # so does a wrong shape or value
        ours(change=change)
        assert "No answer yet." in answer()
    ours(change=lambda e: torch.where(e == 20.0, torch.tensor(math.inf), e))
    assert "Verdict: **cannot be judged**" in answer()                                       # lost rollouts are not hidden
    ours(end=math.nan)                                                                        # one seed broke before the end of the first stage
    assert "No verdict: seeds [0] did not reach the end" in answer() and "Verdict:" not in answer()
    ours()
    search(2, 9)                                                                              # another winner: the ten seeds belong to the old one
    with pytest.raises(RuntimeError, match="other code"):
        report()
    search(1, 9)
    assert "Verdict: **the first is better**" in answer()
    for undo, spoil in ((ours, lambda: ours(identity="something else")), (slow, lambda: slow(nb.EARLIER))):      # made by something else, or by the earlier run where that does not count: refused
        spoil()
        with pytest.raises(RuntimeError, match="other code"):
            report()
        undo()
    search(1, 9, broken=(1, 9, 12))
    text = nb.report(str(out), {"real": (file, cfg)}, nb.QUEUE[:2])
    search(1, 9, broken=(0, 4, 12))
    monkeypatch.setitem(nb.__dict__, "winner", lambda rows, real=nb.winner: None if rows[0]["tried"][2] == "encoded" else real(rows))
    half = nb.report(str(out), {"real": (file, cfg)}, nb.QUEUE[:2])
    assert "Best: none, because no setting trained to the end." in half and "Best: weight 0.002, rate 0.005, SIGReg on the predicted latents." in half      # one half that broke does not hide the other
    assert "Best: weight 9.77e-06, rate 0.005, SIGReg on the predicted latents." in text and "Best: weight 0.002, rate 0.005, SIGReg on the encoded latents." in text


def test_every_recording_counts_the_same_in_the_search(nb):
    group = torch.tensor([7] * 98 + [8] * 2)
    big, small = (torch.cat([torch.full((98,), a), torch.full((2,), b)]) for a, b in ((1.0, 4.0), (1.1, 1.0)))
    assert nb.typical_rmse(big, group) == pytest.approx(2.0) and nb.typical_rmse(small, group) == pytest.approx(math.sqrt(1.1), rel=1e-5)
    assert nb.typical_rmse(torch.full((100,), math.inf), group) == math.inf


def test_early_weights_are_reported(nb):
    rows = lambda *seeds: [(10 * (k + 1), [1.0] * len(seeds), [s[k] for s in seeds]) for k in range(len(seeds[0]))]
    down, up, third, broke = [6.0, 5, 4, 3, 2, 1], [1.0, 2, 3, 4, 5, 6], [6.0, 5, 1, 5, 5, 5], [math.nan, 1.0, math.nan, math.nan, math.nan, math.nan]
    assert [nb.kept_update(rows(*[s] * 2), 1) for s in (down, up, third, broke)] == [60, 10, 30, 20] and [nb.kept_update(rows(s), 0, last=True) for s in (down, up, broke, [math.nan] * 6)] == [60, 60, 20, 0]
    assert nb.kept_early(rows(down)) == 0 and nb.kept_early(rows(up)) == 1 and nb.kept_early(rows(third)) == 0 and nb.kept_early(rows(down, up, broke, [math.nan] * 6)) == 3
    assert nb.kept_early(rows(up[:4])) == 0                                                   # a tiny trial says nothing


def test_no_verdict_without_ten_seeds(nb, sim, tmp_path, monkeypatch):
    cfg = {**TINY, "seeds": 5}
    data = {**{k: v for k, v in sim.items() if k not in ("S", "L")}, "kind": "real", "sets": {"val": {"as flown": sim["sets"]["val"]["as flown"]}}}
    nb.save_file(dict(data=data, physics={1.0: {"as flown": {}}}, code=nb.CODE), str(tmp_path / "real.pt"))
    monkeypatch.setitem(nb.__dict__, "NEEDS_SEARCH", {})                                      # without the search
    for (_, variant, m), v in zip(nb.MAIN_ENTRIES, (1.0, 3.0, 2.0, 2.0)):
        folder = pathlib.Path(nb.entry_folder(str(tmp_path), "real", variant, m))
        folder.mkdir(parents=True)
        errors = {"as flown": torch.full((5, 3, len(data["sets"]["val"]["as flown"]["group"]), 60), v)}
        nb.save_file(dict(errors=errors, info=dict(identity=nb.identity("real", variant, m, cfg, data, nb.VARIANTS[variant]), health=[], check_error=1.0, code=nb.CODE, seeds=[0, 1, 2, 3, 4], curves={"stage 1": [(1, [1.0] * 5, [1.0] * 5)]})), str(folder / "result.pt"))
    text = nb.report(str(tmp_path), {"real": (str(tmp_path / "real.pt"), cfg)}, nb.QUEUE)
    assert "SkyJEPA / Direct (main): 0.500" in text and "JEPA with our change / Direct (main): 1.500" in text and text.count("No verdict: this needs 10 seeds and full training, not 5 seeds.") == 2 and "Verdict:" not in text


def test_prepared_flights_must_match_their_settings(nb, ready):
    _, files, work = ready
    path, cfg = files["simulated"]
    nb.check_prepared(path, "simulated", cfg)
    with pytest.raises(RuntimeError, match="other code or settings"):
        nb.check_prepared(path, "simulated", {**cfg, "domains": 500})
    copy = pathlib.Path(work) / "copy.pt"
    copy.write_bytes(pathlib.Path(path).read_bytes())
    (pathlib.Path(work) / "copy.pt.locked_test").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="locked test set"):
        nb.check_prepared(str(copy), "simulated", cfg)


# ---- backup and launcher ----

def write(folder, files):
    for name, text in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text)


def read(folder):
    return {f.relative_to(folder).as_posix(): f.read_text() for f in folder.rglob("*") if f.is_file()}


def test_backup_and_restore(nb, tmp_path, monkeypatch):
    out, drive, new, said = tmp_path / "out", tmp_path / "drive", tmp_path / "new", []
    pack = lambda name, v: ((out / name).parent.mkdir(parents=True, exist_ok=True), nb.save_file({"done": v}, str(out / name)))
    write(out, {"summary.md": "s", "a/x.tmp": "t"})
    pack("a/world.pt.part", 1)
    b = nb.Backup(str(out), str(drive), said.append)
    names = lambda folder: sorted(f.relative_to(folder).as_posix() for f in folder.rglob("*") if f.is_file())
    assert b.save(now=True) and names(drive) == ["a/world.pt.part", "summary.md"]
    (out / "a/world.pt.part").unlink()
    write(out, {"summary.md": "newer"})
    pack("a/world.pt", 2)
    pack("a/result.pt", 3)
    assert b.save(now=True) and names(drive) == ["a/result.pt", "a/world.pt", "summary.md"] and (drive / "summary.md").read_text() == "newer"
    (drive / "a/world.pt").unlink()                                                          # lost or changed in Drive after it was copied
    (drive / "a/result.pt").write_bytes(b"?")
    assert b.save(now=True) and [nb.progress(str(drive / f"a/{n}.pt")) for n in ("world", "result")] == [2, 3]
    good = (out / "a/result.pt").read_bytes()
    (out / "a/result.pt").write_bytes(good[:-1] + b"!")                                      # damaged here: the good copy in Drive must survive, and nothing counts as safe
    assert not b.save(now=True) and nb.progress(str(drive / "a/result.pt")) == 3 and "left alone" in said[-1]
    assert nb.restore(str(out), str(drive)) == 1 and b.save(now=True)
    write(new, {"summary.md": "mine"})
    assert nb.restore(str(new), str(drive)) == 2 and nb.progress(str(new / "a/world.pt")) == 2 and (new / "summary.md").read_text() == "mine"
    write(out, {"summary.md": "newest"})
    monkeypatch.setattr(nb.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("Transport endpoint is not connected")))
    assert not b.save(now=True) and "not connected" in said[-1]
    monkeypatch.undo()
    assert (drive / "summary.md").read_text() == "newer" and b.save(now=True) and (drive / "summary.md").read_text() == "newest"
    monkeypatch.setattr(nb.os, "walk", lambda *a, **k: (_ for _ in ()).throw(PermissionError("no")))
    assert not b.save(now=True)                                                              # an unreadable folder is not an empty one
    monkeypatch.undo()
    assert not nb.Backup(str(out), None).save(now=True)                                       # no Drive: never "safe"
    gone = nb.Backup(str(out), str(tmp_path / "gone"), said.append, mount=str(tmp_path / "gone"))
    assert not gone.save(now=True) and not (tmp_path / "gone").exists() and "no longer connected" in said[-1]


def test_restore_prefers_the_save_that_is_further_along_or_undamaged(nb, tmp_path, monkeypatch):
    out, drive = tmp_path / "out", tmp_path / "drive"
    for folder, a, b in ((out, 100, 300), (drive, 200, 50)):
        folder.mkdir()
        nb.save_file({"done": a}, str(folder / "a.pt.part"))
        nb.save_file({"done": b}, str(folder / "b.pt.part"))
        nb.save_file({"done": b}, str(folder / "c.pt"))
        nb.save_file({"done": b, "recipe": "x"}, str(folder / "same.pt.part"))
        nb.save_file({"done": 1000 - b, "recipe": folder.name}, str(folder / "other.pt.part"))        # further along in Drive, but of another recipe
    nb.save_file({"done": 400, "recipe": "x"}, str(drive / "same.pt.part"))
    (out / "c.pt").write_bytes(b"damaged")
    assert nb.restore(str(out), str(drive)) == 3
    assert [nb.progress(str(out / n)) for n in ("a.pt.part", "b.pt.part", "c.pt", "same.pt.part", "other.pt.part")] == [200, 300, 50, 400, 700]
    real_open = open
    monkeypatch.setattr(nb.time, "sleep", lambda s: None)
    nb.save_file({"done": 900}, str(drive / "a.pt.part"))
    monkeypatch.setitem(nb.__dict__, "open", lambda p, *a: (_ for _ in ()).throw(OSError("Drive is slow")) if str(p).startswith(str(drive)) else real_open(p, *a))
    with pytest.raises(OSError, match="slow"):                                                # an unreadable save in Drive is not an old one
        nb.restore(str(out), str(drive))
    monkeypatch.delitem(nb.__dict__, "open")
    monkeypatch.setattr(nb.os, "scandir", lambda p: (_ for _ in ()).throw(PermissionError("no")))
    with pytest.raises(PermissionError):
        nb.restore(str(out), str(drive))                                                     # an unreadable Drive is not an empty one


def test_a_refused_or_outdated_partial_save_never_comes_back(nb, tmp_path):
    """Three sessions with the old zip file still there: what training refused, or has finished since, must not replace newer work."""
    out, drive, zipped, done = tmp_path / "out", tmp_path / "drive", tmp_path / "zipped", lambda folder, name: nb.progress(str(folder / name))
    for folder in (drive, zipped):
        folder.mkdir()
    for name in ("refused.pt.part", "finished.pt.part"):
        nb.save_file({"done": 7, "recipe": "x"}, str(zipped / name))
    (drive / "refused.pt.part.unusable").write_bytes((zipped / "refused.pt.part").read_bytes())
    nb.save_file({"done": 3, "recipe": "x"}, str(drive / "refused.pt.part"))                   # healthy, and not as far
    nb.save_file({"done": 9, "recipe": "x"}, str(drive / "finished.pt"))
    for session in range(3):
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir()
        assert [nb.restore(str(out), str(folder)) for folder in (drive, zipped)] == [3, 0]
        assert done(out, "refused.pt.part") == 3 and done(out, "finished.pt") == 9 and not (out / "finished.pt.part").exists()
        assert nb.Backup(str(out), str(drive)).save(now=True) and done(drive, "refused.pt.part") == 3


def test_only_one_backup_writes_at_a_time_and_drive_is_checked_again(nb, tmp_path, monkeypatch):
    out, drive = tmp_path / "out", tmp_path / "drive"
    write(out, {"a": "old"})
    b, inside, go = nb.Backup(str(out), str(drive), lambda s: None), threading.Event(), threading.Event()
    real_copy = b.copy

    def slow(rel):
        inside.set()
        go.wait(20)
        real_copy(rel)
    b.copy = slow
    first = threading.Thread(target=b.save)
    first.start()
    assert inside.wait(20)
    b.last = 0
    assert not b.save()                                                                      # the routine copy steps back
    write(out, {"a": "newer"})
    threading.Timer(0.5, go.set).start()
    assert b.save(now=True) and read(drive) == {"a": "newer"}                                # the final one waits its turn, and has the last word
    first.join()
    assert read(drive) == {"a": "newer"}
    there = iter([True, False, False])
    monkeypatch.setattr(nb.os.path, "ismount", lambda p: next(there))
    c = nb.Backup(str(out), str(drive), lambda s: None, mount="m")
    assert not c.save(now=True)                                                              # Drive went away while copying


def test_the_run_cells_never_reuse_the_name_of_a_function(nb):
    import ast
    ours = {k for k, v in nb.__dict__.items() if callable(v) and getattr(v, "__module__", None) in ("skyjepa_real", "builtins")}
    assert {"whole", "finished", "report", "plan", "restore"} <= ours
    for kind, body in build.cells(SOURCE.read_text(encoding="utf-8")):
        if kind == "run":
            stored = {n.id for n in ast.walk(ast.parse(body)) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
            assert not stored & ours


@pytest.mark.parametrize("missing, failed, says", [(0, False, "COMPLETE: every entry is finished."), (2, False, "NOT COMPLETE: 2 of 14 entries are still to do"), (2, True, "Some of them FAILED. Send log.txt")])
def test_the_last_words_tell_the_truth(nb, tmp_path, monkeypatch, capsys, missing, failed, says):
    """The last cell without Google Drive. Which entries are there is made up; everything else is the cell itself."""
    entries = nb.QUEUE + nb.KEPT
    there, seen = set(entries) if not missing else set(entries[:-missing]), []
    cell = [body for kind, body in build.cells(SOURCE.read_text(encoding="utf-8")) if kind == "run"][2]
    space = {**nb.__dict__, "CLEARED": True, "RUN": "full", "GPU": False, "GPUS": 0, "DRIVE": None, "OUT": str(tmp_path), "WORK": "w", "CODE_FILE": "c", "MAX_HOURS": 1, "STOP_WHEN_DONE": True, "IN_COLAB": False, "KAGGLE": True, "real": "r",
             "TODO": nb.QUEUE, "left": [q for q in nb.QUEUE if q not in there] or nb.QUEUE[:1], "kept": nb.KEPT, "cfg": nb.PRESETS["full"], "speed": lambda *a: (100.0, 0.5), "BEGAN": nb.time.time(), "backup": None,
             "load_prepared": lambda *a: ({}, None), "whole": lambda q, *a: seen.append(q) or q in there, "report": lambda *a: "the report", "run_parallel": lambda *a, **k: ([nb.KEPT[-1]] if failed else [], [])}
    exec(compile(cell, "last cell", "exec"), space)
    out = capsys.readouterr().out
    assert says in out and ("NOT COMPLETE" in out) == bool(missing) and ("FAILED" in out) == failed and seen == entries and "READY TO LEAVE" in out
    assert (tmp_path / "summary.md").read_text(encoding="utf-8") == "the report"


@pytest.mark.parametrize("copied, flushed, connected", [(True, True, True), (False, True, True), (True, False, True), (True, True, False)])
def test_the_machine_is_released_only_when_everything_is_in_drive(nb, tmp_path, monkeypatch, copied, flushed, connected):
    done, limits, colab = [], [], types.ModuleType("google.colab")

    def flush(timeout_ms=None):
        done.append("flush")
        if not flushed:
            raise ValueError("timed out")
    colab.runtime = types.SimpleNamespace(unassign=lambda: done.append("release"))
    monkeypatch.setitem(__import__("sys").modules, "google.colab", colab)
    monkeypatch.setitem(__import__("sys").modules, "google", types.ModuleType("google"))
    answers = iter([True, False, copied] + [False] * 9)
    monkeypatch.setattr(nb.time, "sleep", lambda s: done.append("wait") if s == 300 else None)
    cell = [body for kind, body in build.cells(SOURCE.read_text(encoding="utf-8")) if kind == "run"][2]
    space = {**nb.__dict__, "CLEARED": True, "RUN": "full", "GPU": False, "DRIVE": "d", "OUT": str(tmp_path), "WORK": "w", "CODE_FILE": "c", "MAX_HOURS": 1, "STOP_WHEN_DONE": True, "IN_COLAB": True, "real": "r",
             "TODO": nb.QUEUE, "left": nb.QUEUE, "kept": nb.KEPT, "cfg": nb.PRESETS["full"], "GPUS": 0, "speed": lambda *a: (100.0, 0.5), "backup": types.SimpleNamespace(save=lambda now: next(answers), connected=lambda: connected), "BEGAN": nb.time.time(), "KAGGLE": False,
             "drive": types.SimpleNamespace(flush_and_unmount=flush), "run_parallel": lambda *a, **k: done.append("run") or limits.append(k["stop_at"] - space["BEGAN"]) or ([], [])}
    exec(compile(cell, "last cell", "exec"), space)
    assert limits == [pytest.approx(1800)]                                                   # MAX_HOURS counts from the first cell, less half an hour for the last copy
    assert done == ["run"] + ["wait"] * (1 if copied else 5) + (["flush"] if copied and connected else []) + (["release"] if copied and flushed and connected else [])


@pytest.fixture(scope="module")
def ready(nb, tmp_path_factory):
    work = tmp_path_factory.mktemp("work")
    parts = [body for kind, body in build.cells(SOURCE.read_text(encoding="utf-8")) if kind == "code"]
    code, text = work / "code.py", "\n\n".join(parts) + "\n\nif __name__ == '__main__':\n    worker(json.loads(sys.argv[1]))\n"
    code.write_text(text, encoding="utf-8")
    nb.CODE = nb.code_id(text)
    nb.prepare("simulated", TINY, str(work / "simulated.pt"), "cpu", log=lambda s: None)
    return str(code), {"simulated": (str(work / "simulated.pt"), TINY)}, str(work)


def test_the_list_survives_a_failure_and_skips_finished_entries(nb, ready, tmp_path, capsys, monkeypatch):
    code, files, work = ready
    monkeypatch.setitem(nb.VARIANTS, "no such variant", {})                                   # known here, unknown to the separate process
    monkeypatch.setitem(nb.__dict__, "CODE", nb.code_id(pathlib.Path(code).read_text(encoding="utf-8")))
    lost, good = ("simulated", "no such variant", nb.DIRECT), ("simulated", "main", nb.SKY)
    drive = tmp_path.parent / (tmp_path.name + "_drive")
    backup = nb.Backup(str(tmp_path), str(drive))
    assert nb.run_parallel([lost, good], files, str(tmp_path), code, work, 2, False, attempts=5, backup=backup, pause=(0,)) == ([lost], [])
    out = capsys.readouterr().out
    assert "attempt 1 of 5: KeyError" in out and "attempt 2" not in out and "main, SkyJEPA: done" in out          # this failure would only repeat
    assert len(list((tmp_path / "failures").iterdir())) == 1 and backup.save(now=True) and (drive / "simulated" / "main__SkyJEPA" / "result.pt").exists()
    text = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "Entries that failed" in text and "**changed**" in text and "| main | SkyJEPA | 2 |" in text and "| no network | Fitted physics |" in text
    result = tmp_path / "simulated" / "main__SkyJEPA" / "result.pt"
    before = result.stat().st_mtime_ns
    assert nb.run_parallel([good], files, str(tmp_path), code, work, 1, False, attempts=1) == ([], []) and result.stat().st_mtime_ns == before
    locked, saved = nb.load_file(files["simulated"][0] + ".locked_test"), nb.load_file(files["simulated"][0])["data"]
    assert set(locked) == {"as flown", "held", "changed"} and set(saved["sets"]) == {"check", "val"}
    assert "L" not in saved and not any("L" in w or "S" in w for s in saved["sets"].values() for w in s.values())        # no true vehicle reaches the trainings


@pytest.fixture
def no_report(nb, monkeypatch):
    monkeypatch.setitem(nb.__dict__, "report", lambda *a: "")


def test_the_search_decides_what_is_trained_next(nb, sim, tmp_path, monkeypatch):
    """The whole list on made-up "real" flights, in one process."""
    data = {**{k: v for k, v in sim.items() if k not in ("S", "L")}, "sets": {"check": {"as flown": sim["sets"]["check"]["as flown"]}, "val": {"as flown": sim["sets"]["val"]["as flown"]}}}
    physics, said, out = {1.0: {"as flown": {}}}, [], str(tmp_path)
    run = lambda v, m: nb.run_one("real", v, m, data, physics, TINY, out, said.append)
    info = lambda v, m: nb.load_file(f"{nb.entry_folder(out, 'real', v, m)}/result.pt")["info"]
    done = lambda v, m: nb.finished("real", v, m, TINY, data, out)
    with pytest.raises(RuntimeError, match="needs the result of the search"):
        run(nb.FOUND, nb.SKY)
    run(nb.SEARCHES[1], nb.SKY)
    assert nb.search_rows("real", TINY, data, out) is None and nb.setting_of("real", "starting point", nb.RESTART, TINY, data, out) is None       # one half is not enough
    assert nb.setting_of("real", nb.FOUND, nb.SKY, TINY, data, out) is None and nb.setting_of("real", nb.OURS, nb.SKY, TINY, data, out)["on"] == "encoded"       # except for what needs only this one
    run(nb.SEARCHES[0], nb.SKY)
    rows = nb.search_rows("real", TINY, data, out)
    assert [r["tried"] for r in rows] == nb.GRID and len({r["error"] for r in rows}) == 16 and not any(r["out"] for r in rows)
    for name in nb.SEARCHES:
        assert info(name, nb.SKY)["check_errors"] == [rows[nb.GRID.index(tried)]["error"] for tried in nb.HALF[name]]
    held = data["sets"]["check"]["as flown"]
    assert all(r["typical"] == nb.search_rows("real", TINY, data, out, (nb.SEARCHES[i // 8],))[i % 8]["typical"] for i, r in enumerate(rows))
    best = min(range(16), key=lambda i: rows[i]["typical"])
    half = [min(range(k, k + 8), key=lambda i: rows[i]["typical"]) for k in (0, 8)]
    assert nb.winner(rows) == best and best in half
    for r in rows:                                                                            # the parts of the loss add up to it
        assert r["end"] == pytest.approx(r["seen"]["prediction"] + r["tried"][0] * r["seen"]["sigreg"], rel=1e-4) and 1 <= r["seen"]["rank"] <= 16 and r["seen"]["sound"]
    run(nb.FOUND, nb.SKY), run(nb.OURS, nb.SKY), run("starting point", nb.START), run("starting point", nb.RESTART)
    picked, own, top = (dict(last=True, **dict(zip(("lam", "peak", "on"), nb.GRID[i]))) for i in (*half, best))
    assert info(nb.FOUND, nb.SKY)["setting"] == picked and info(nb.OURS, nb.SKY)["setting"] == own and picked["on"] == "predicted" and own["on"] == "encoded"
    assert info("starting point", nb.START)["setting"] == top and info("starting point", nb.RESTART)["setting"] == dict(last=True, peak=top["peak"])
    again, _, _ = nb.train_model(nb.SKY, data, TINY, [0, 1], log=lambda s: None, **picked)            # what was trained is what the search found
    mine = nb.score({i: (lambda q, m=m: m(q["X"], q["U"])) for i, m in enumerate(again)}, data["sets"]["val"]["as flown"], "cpu")
    assert torch.equal(torch.stack([mine[0], mine[1]]), done(nb.FOUND, nb.SKY)[0]["as flown"])
    p = nb.score({0: lambda q: again[0](q["X"], q["U"])}, held, "cpu")[0][0][:, nb.at(0.5)]
    assert info(nb.FOUND, nb.SKY)["check_typical"][0] == nb.typical_rmse(p, held["group"]) and info(nb.FOUND, nb.SKY)["check_errors"][0] == nb.rmse(p)
    folder = nb.entry_folder(out, "real", nb.FOUND, nb.SKY)
    assert nb.weights_fit(folder, info(nb.FOUND, nb.SKY)) and not nb.weights_fit(folder, info(nb.OURS, nb.SKY))         # the weights of another training do not count
    pathlib.Path(folder, "probe.pt").rename(pathlib.Path(folder, "gone"))
    assert not nb.weights_fit(folder, info(nb.FOUND, nb.SKY)) and done(nb.FOUND, nb.SKY)
    said.clear()
    run(nb.FOUND, nb.SKY)
    assert said == ["real, best of search, predicted latents, SkyJEPA: already done"]
    assert nb.winner([{**r, "out": "it broke" if i == best else ""} for i, r in enumerate(rows)]) != best
    assert nb.winner([{**r, "out": "it broke"} for r in rows]) is None
    entry = ("real", nb.OURS, nb.SKY)
    assert nb.whole(entry, TINY, data, out) and not nb.whole(("real", "no physics", nb.PREDICTIVE), TINY, data, out) and nb.set_aside_loose([entry], TINY, data, out) == []
    place = pathlib.Path(nb.entry_folder(out, *entry))
    first, probe = (nb.load_file(str(place / f"{name}.pt")) for name in ("stage_1", "probe"))
    for spoiled in ({k: v for k, v in probe.items() if k != "params"}, {**probe, "params": {}}, {**probe, "params": {k: v[:1] for k, v in probe["params"].items()}}, {**probe, "curve": first["curve"]}):
        nb.save_file(spoiled, str(place / "probe.pt"))
        assert done(nb.OURS, nb.SKY) and not nb.whole(entry, TINY, data, out)                 # right file, wrong or no weights in it
    before = done(nb.OURS, nb.SKY)[0]["as flown"]
    (place / "probe.pt").unlink()
    assert nb.set_aside_loose([entry, ("real", nb.SEARCHES[1], nb.SKY)], TINY, data, out) == [entry] and not done(nb.OURS, nb.SKY)
    said.clear()
    run(nb.OURS, nb.SKY)                                                                      # trained again, from the first stage that is left
    assert nb.whole(entry, TINY, data, out) and torch.equal(done(nb.OURS, nb.SKY)[0]["as flown"], before) and any("stage 1: continues from update 6/6" in line for line in said)
    monkeypatch.setitem(nb.__dict__, "winner", lambda rows: None)                             # nothing in the search trained to the end: no error
    assert nb.setting_of("real", nb.FOUND, nb.SKY, TINY, data, out) is None and done(nb.FOUND, nb.SKY) is None
    with pytest.raises(RuntimeError, match="needs the result"):
        run(nb.FOUND, nb.SKY)


def test_the_parts_of_the_jepa_loss(nb, sim):
    """Compared with the finished model's own numbers, and with a predictor that knows nothing."""
    X, U = nb.batch_of(sim, sim["starts"][:64], nb.T)
    A = nb.drawn([0], 0, 10, 4)[1][0]
    torch.manual_seed(0)
    world = nb.Probed(sim["stats"][1.0]).world
    with torch.no_grad():
        prediction, sig, spread, target_spread, missed, cov = nb.jepa_parts(world, X, U, A)
        health = nb.latent_health(world, X, U)
        close(nb.jepa_loss(world, X, U, A, 0.7), prediction + 0.7 * sig)
        close(sig, nb.sigreg(world.rollout(X, U), A))
        ours = nb.jepa_parts(world, X, U, A, "encoded")
        close(ours[1], nb.sigreg(world.encode_x(X)[:, 1:], A))                                # our change moves SIGReg to the targets, and nothing else
        close(nb.jepa_loss(world, X, U, A, 0.7, "encoded"), prediction + 0.7 * ours[1])
        assert ours[1] != sig and all(torch.equal(a, b) for i, (a, b) in enumerate(zip(ours, nb.jepa_parts(world, X, U, A))) if i != 1)
        assert [spread.item(), missed.item(), nb.effective_rank(cov)] == pytest.approx([health["spread"], health["missed"], health["rank"]], rel=1e-3)
        close(target_spread, world.encode_x(X)[:, -1].std(0).mean())
        for p in (*world.gru.parameters(), world.head.weight):
            p.zero_()                                                                         # a constant prediction
        close(nb.jepa_parts(world, X, U, A)[2], torch.tensor(0.0), atol=1e-6, rtol=0)
        assert nb.jepa_parts(world, X, U, A)[4] >= 1


def test_a_lost_latent_does_not_stop_the_diagnosis(nb):
    assert nb.effective_rank(torch.eye(16)) == pytest.approx(16) and nb.effective_rank(torch.diag(torch.tensor([1.0, 1, 0, 0]))) == pytest.approx(2)
    assert math.isnan(nb.effective_rank(torch.full((16, 16), math.nan))) and math.isnan(nb.effective_rank(torch.full((3, 3), math.inf)))


def test_the_time_plan_follows_the_waiting_rules(nb):
    a, b, found, ours, start, restart, alone = nb.QUEUE
    hours = {a: 3.0, b: 2.0, found: 4.0, ours: 4.0, start: 3.0, restart: 3.0, alone: 1.0}
    six = nb.QUEUE[:6]
    assert nb.plan(six, hours, 1) == {a: 3, b: 5, found: 9, ours: 13, start: 16, restart: 19}
    assert nb.plan(six, hours, 2) == {b: 2, a: 3, ours: 6, found: 7, start: 9, restart: 10}                 # each `best of search` waits for its own half only
    assert nb.plan([a, b, start, alone], hours, 2) == {b: 2, a: 3, alone: 3, start: 6}                      # what needs no search does not wait for one
    assert not nb.blocked(ours, [a, ours]) and nb.blocked(ours, [b]) and nb.blocked(restart, [a]) and nb.blocked(restart, [b])
    assert nb.plan([], {}, 2) == {} and not nb.blocked(found, [found, start]) and not nb.blocked(nb.KEPT[0], [a, b])


def test_earlier_folders_are_found_also_in_zip_files(nb, tmp_path, capsys):
    place, work = tmp_path / "input", tmp_path / "work"
    write(place, {"data/one/real-6_full/real.pt": "1", "data/one/real-6_full/deep/real-6_full/x": "2", "other/notes.txt": "3"})
    with zipfile.ZipFile(place / "download.zip", "w") as z:
        z.writestr("real-6_full/real.pt", "4")
    with zipfile.ZipFile(place / "unrelated.zip", "w") as z:
        z.writestr("a.txt", "real-6_full")
    (place / "torn.zip").write_bytes((place / "download.zip").read_bytes()[:60] + b"x" * 30 + (place / "download.zip").read_bytes()[90:])
    found = nb.look_for("real-6_full", [(str(place), 6), (str(tmp_path / "nowhere"), 3)], str(work))
    (place / "half.zip").write_bytes((place / "download.zip").read_bytes()[:-30])
    nb.look_for("real-6_full", [(str(place), 0)], str(work))
    assert "half.zip cannot be unpacked" in capsys.readouterr().out                           # an upload that broke off is not passed over in silence
    (place / "half.zip").unlink()
    assert sorted(pathlib.Path(f, "real.pt").read_text() for f in found) == ["1", "4"] and len([f for f in found if "unpacked" in f]) == 1
    assert nb.look_for("real-6_full", [(str(place), 0)], str(work)) == [f for f in found if "unpacked" in f]        # not too deep
    with zipfile.ZipFile(place / "download.zip", "w") as z:
        z.writestr("real-6_full/real.pt", "newer")
    assert [pathlib.Path(f, "real.pt").read_text() for f in nb.look_for("real-6_full", [(str(place), 0)], str(work))] == ["newer"]      # not what was unpacked before


@pytest.mark.parametrize("in_drive, in_zip, wins", [(None, 5197, 5197), (3379, 5197, 5197), (9000, 5197, 9000), (None, None, None)])
def test_the_progress_can_move_to_another_account(nb, tmp_path, monkeypatch, capsys, in_drive, in_zip, wins):
    """The first run cell in a pretended Colab: only paths and the GPU are replaced. The progress is a folder in this Drive, a zip file from another one, or both."""
    base, saved = tmp_path / "content", "real/search_predicted_latents__SkyJEPA/stage_1.pt.part"
    ours = base / "drive/MyDrive/skyjepa_real"
    ours.mkdir(parents=True)

    def progress_in(folder, done):
        write(folder, {"log.txt": f"{done}"})
        (folder / saved).parent.mkdir(parents=True)
        nb.save_file(dict(done=done), str(folder / saved))
        nb.save_file(dict(done=0), str(folder / "real.pt"))
        nb.save_file(dict(done=0), str(folder / "real.pt.locked_test"))
    if in_drive:
        progress_in(ours / "real-7_full", in_drive)
    if in_zip:
        progress_in(tmp_path / "other/real-7_full", in_zip)
        with zipfile.ZipFile(ours / "real-7_full-20261224T063200Z-1-001.zip", "w") as z:
            for f in (tmp_path / "other").rglob("*"):
                z.write(f, f.relative_to(tmp_path / "other"))
    colab = types.ModuleType("google.colab")
    colab.drive = types.SimpleNamespace(mount=lambda path: None)
    for name, module in (("google.colab", colab), ("google", types.ModuleType("google"))):
        monkeypatch.setitem(__import__("sys").modules, name, module)
    for name, value in (("is_available", True), ("device_count", 1), ("get_device_name", "a GPU")):
        monkeypatch.setattr(torch.cuda, name, lambda *a, value=value: value)
    monkeypatch.chdir(base)
    kinds = [(kind, body) for kind, body in build.cells(SOURCE.read_text(encoding="utf-8")) if kind != "markdown"]
    cell = [body for kind, body in kinds if kind == "run"][0].replace("/content", base.as_posix())
    space = {**nb.__dict__, "In": [body for kind, body in kinds if kind == "code"]}
    monkeypatch.setattr(nb.shutil, "disk_usage", lambda path: types.SimpleNamespace(free=9e9))
    if wins is None:
        with pytest.raises(SystemExit, match="nothing was started"):
            exec(compile(cell, "first cell", "exec"), space)
        return
    exec(compile(cell, "first cell", "exec"), space)
    out = capsys.readouterr().out
    assert nb.progress(str(base / "skyjepa_real/real-7_full" / saved)) == wins and "already among these files" in out
    assert f"{4 if not (in_drive and in_zip) else 5 if in_zip > in_drive else 4} files from an earlier session" in out
    assert len(space["earlier"]) == (2 if in_zip else 1)                                   # the folder in Drive counts once


@pytest.mark.parametrize("half, finished, new, accepts, says", [
    (0, 0, False, True, "No progress of this run was found"), (0, 0, True, True, None), (0, 1, False, True, None), (5197, 0, False, True, None), (5197, 0, True, False, "does NOT continue"), (5197, 0, False, False, "does NOT continue")])
def test_nothing_starts_unless_the_progress_is_really_used(nb, tmp_path, capsys, half, finished, new, accepts, says):
    """The second run cell up to the self-check. What is there, and what training says about it, is made up."""
    cell = [body for kind, body in build.cells(SOURCE.read_text(encoding="utf-8")) if kind == "run"][1].split("tiny = {")[0]
    (tmp_path / "real.pt").write_text("x")
    there, first, asked = nb.KEPT + nb.QUEUE[:finished], nb.QUEUE[finished], []
    space = {**nb.__dict__, "RUN": "full", "START_NEW": new, "TRAIN_MISSING": False, "GPU": False, "OUT": str(tmp_path), "WORK": str(tmp_path), "CODE_FILE": "c", "check_prepared": lambda *a: None, "set_aside_loose": lambda *a: [],
             "load_prepared": lambda *a: ({"stats": {1.0: None}}, None), "whole": lambda q, *a: q in there, "draws": lambda stats: nb.DRAWS[0], "report": lambda *a: "", "already": lambda folder: half if folder == nb.entry_folder(str(tmp_path), *first) else 0,
             "resumes": lambda q, *a: asked.append(q) or (accepts, "the reason")}
    if says:
        with pytest.raises(SystemExit, match=says) as stopped:
            exec(compile(cell, "second cell", "exec"), space)
        assert accepts or "the reason" in str(stopped.value)
        space.update(speed=lambda *a: pytest.fail("the last cell went on"), backup=None)
        last = [body for kind, body in build.cells(SOURCE.read_text(encoding="utf-8")) if kind == "run"][2]
        with pytest.raises(SystemExit, match="have not passed"):                             # also if someone runs the last cell anyway
            exec(compile(last, "last cell", "exec"), space)
    else:
        exec(compile(cell, "second cell", "exec"), space)
        assert ("5,197 of 34,000 updates done" in (out := capsys.readouterr().out)) == bool(half) == ("Yes, it continues." in out) and "windows: the same as on 22 December" in out
    assert asked == ([first] if half else [])


def test_an_interrupted_training_really_moves_to_another_account(nb, real_zip, tmp_path, monkeypatch, capsys):
    """From one pretended Colab to the next, with the notebook's own first two cells (up to the self-check), its real worker and made-up
    flights: training is cut off, its folder arrives as a zip file, is accepted, reaches the new Drive, and goes on from there."""
    kinds = [(kind, body) for kind, body in build.cells(SOURCE.read_text(encoding="utf-8")) if kind != "markdown"]
    parts, runs = [body for kind, body in kinds if kind == "code"], [body for kind, body in kinds if kind == "run"]
    monkeypatch.setattr(nb, "CODE", nb.code_id("\n\n".join(parts)), raising=False)
    monkeypatch.setitem(nb.__dict__, "REAL_SHA256", hashlib.sha256(pathlib.Path(real_zip).read_bytes()).hexdigest())
    theirs, base, entry, train, said = tmp_path / "theirs/real-7_full", tmp_path / "content", nb.QUEUE[0], nb.train, []
    theirs.mkdir(parents=True)
    ours = base / "drive/MyDrive/skyjepa_real"
    ours.mkdir(parents=True)
    nb.prepare("real", TINY, str(theirs / "real.pt"), "cpu", real_zip, log=lambda line: None)
    data, physics = nb.load_prepared(str(theirs / "real.pt"), "cpu")
    with monkeypatch.context() as m:
        def cut(line):
            if "stage 1: update 4/6" in " ".join(line.split()):
                raise KeyboardInterrupt
        m.setitem(nb.__dict__, "train", lambda *a, **k: train(*a, **{**k, "save_every": 0}))
        with pytest.raises(KeyboardInterrupt):
            nb.run_one(*entry, data, physics, TINY, str(theirs), cut)
    saved = pathlib.Path(nb.entry_folder("", *entry).lstrip("/")) / "stage_1.pt.part"
    bytes_then = (theirs / saved).read_bytes()
    assert nb.progress(str(theirs / saved)) == 3
    shutil.make_archive(str(ours / "progress_so_far"), "zip", theirs.parent, "real-7_full")

    colab = types.ModuleType("google.colab")
    colab.drive = types.SimpleNamespace(mount=lambda path: None)
    for name, module in (("google.colab", colab), ("google", types.ModuleType("google"))):
        monkeypatch.setitem(__import__("sys").modules, name, module)
    monkeypatch.setattr(nb.shutil, "disk_usage", lambda path: types.SimpleNamespace(free=9e9))
    first, second = runs[0], runs[1].split("tiny = {")[0]
    for old, new in (('if RUN == "full" and not GPU:', "if False:"), ('"/content/drive" if IN_COLAB else None', "None"), ("/content", base.as_posix()), ("TRAIN_MISSING = False", "TRAIN_MISSING = True")):
        assert old in first
        first = first.replace(old, new)
    monkeypatch.chdir(base)
    for session in range(2):                                                                 # the second one without the zip file: only from the new Drive
        space = {**nb.__dict__, "In": parts, "PRESETS": {**nb.PRESETS, "full": TINY}}
        exec(compile(first, "first cell", "exec"), space)
        exec(compile(second, "second cell", "exec"), space)
        out = capsys.readouterr().out
        assert "with 3 of 8 updates done" in out and "Yes, it continues." in out and (base / "skyjepa_real/real-7_full" / saved).read_bytes() == bytes_then
        assert space["backup"].save(now=True) and (ours / "real-7_full" / saved).read_bytes() == bytes_then
        if session == 0:
            (ours / "progress_so_far.zip").unlink()
            shutil.rmtree(base / "skyjepa_real")
    nb.run_one(*entry, data, physics, TINY, str(base / "skyjepa_real/real-7_full"), said.append)
    assert any("stage 1: continues from update 3/6" in line for line in said) and nb.finished(*entry, TINY, data, str(base / "skyjepa_real/real-7_full"))

    broken = bytearray(bytes_then)                                                           # a later session whose only save is damaged in Drive must not start that part again in silence
    broken[len(broken) // 2] ^= 1
    (ours / "real-7_full" / saved).write_bytes(broken)
    shutil.rmtree(base / "skyjepa_real")
    with pytest.raises(SystemExit, match="damaged and there is no other copy.*stage_1.pt.part"):
        exec(compile(first, "first cell", "exec"), {**nb.__dict__, "In": parts})


def test_the_trial_asks_the_real_training_whether_it_accepts_the_saves(nb, ready, tmp_path, monkeypatch):
    code, files, _ = ready
    (file, cfg), out, work, entry = files["simulated"], tmp_path / "out", tmp_path / "work", ("simulated", "main", nb.SKY)
    data, physics = nb.load_prepared(file, "cpu")
    folder, train = pathlib.Path(nb.entry_folder(str(out), *entry)), nb.train
    work.mkdir()
    monkeypatch.setitem(nb.__dict__, "train", lambda *a, **k: train(*a, **{**k, "save_every": 0}))

    def cut_at(text):
        def log(line):
            if text in " ".join(line.split()):
                raise KeyboardInterrupt
        with pytest.raises(KeyboardInterrupt):
            nb.run_one(*entry, data, physics, cfg, str(out), log)

    def ask():
        before = {f: f.read_bytes() for f in out.rglob("*") if f.is_file()}
        answer = nb.resumes(entry, file, cfg, str(out), code, str(work), False, limit=120)
        assert {f: f.read_bytes() for f in out.rglob("*") if f.is_file()} == before       # a trial changes nothing
        assert os.name == "nt" or not list(work.iterdir())                                    # Windows holds on to files of a stopped process
        return answer
    cut_at("stage 1: update 4/6")
    fine, said = ask()
    assert fine and "stage 1: continues from update 3/6" in said
    cut_at("probe: update 2/2")
    fine, said = ask()
    assert fine and "stage 1: continues from update 6/6" in said and "probe: continues from update 1/2" in said and nb.already(str(folder)) == 7
    part = str(folder / "probe.pt.part")
    nb.save_file({**nb.load_file(part), "recipe": "another"}, part)
    fine, said = ask()
    assert not fine and "set aside" in said
    fine, said = nb.resumes(entry, str(tmp_path / "missing.pt"), cfg, str(out), code, str(work), False, limit=120)        # it cannot even start
    assert not fine and "Error" in said


def test_saved_progress_counts(nb, tmp_path):
    assert nb.already(str(tmp_path / "nothing")) == 0
    nb.save_file(dict(done=24000), str(tmp_path / "stage_1.pt"))
    nb.save_file(dict(done=23800), str(tmp_path / "stage_1.pt.part"))                          # an older save of a finished stage counts once
    nb.save_file(dict(done=700), str(tmp_path / "probe.pt.part"))
    nb.save_file(dict(done=5), str(tmp_path / "result.pt"))
    (tmp_path / "all.pt").write_bytes(b"x" * 100)
    assert nb.already(str(tmp_path)) == 24700


def test_results_of_the_earlier_run_are_brought_over(nb, tmp_path):
    old, out = tmp_path / "old", tmp_path / "out"

    def fill(folder, code=nb.EARLIER[1], entries=nb.KEPT):
        folder.mkdir()
        nb.save_file(dict(code=code, data=1), str(folder / "real.pt"))
        nb.save_file(2, str(folder / "real.pt.locked_test"))
        for q in entries:
            place = pathlib.Path(nb.entry_folder(str(folder), *q))
            place.mkdir(parents=True)
            nb.save_file(dict(info=list(q)), str(place / "result.pt"))
            (place / "result.json").write_text("{}")
            nb.save_file(0, str(place / "stage_1.pt"))
    out.mkdir()
    place = lambda folder, q, name="result.pt": pathlib.Path(nb.entry_folder(str(folder), *q)) / name
    there = lambda folder: [q for q in nb.KEPT if place(folder, q).exists()]
    nb.bring_over(str(old), str(out))
    assert not list(out.iterdir())                                                           # no earlier run
    fill(old)
    broken = place(old, nb.KEPT[2])
    broken.write_bytes(broken.read_bytes()[:-1] + b"?")
    nb.bring_over(str(old), str(out))
    assert there(out) == [q for q in nb.KEPT if q != nb.KEPT[2]]                              # a damaged result stays behind
    assert nb.load_file(str(place(out, nb.KEPT[0])))["info"] == list(nb.KEPT[0]) and place(out, nb.KEPT[0], "stage_1.pt").exists() and place(out, nb.KEPT[0], "result.json").exists()
    assert (out / "real.pt").read_bytes() == (old / "real.pt").read_bytes() and (out / "real.pt.locked_test").exists() and not list(out.rglob("*.tmp"))
    nb.save_file(dict(info="mine"), str(place(out, nb.KEPT[0])))
    place(out, nb.KEPT[0], "stage_1.pt").unlink()
    place(out, nb.KEPT[3], "stage_1.pt").unlink()
    place(out, nb.KEPT[1]).write_bytes(b"torn")
    place(old, nb.KEPT[4]).write_bytes(b"torn")                                              # a torn original does not stop the rest
    nb.bring_over(str(old), str(out))
    assert nb.load_file(str(place(out, nb.KEPT[0])))["info"] == "mine" and nb.load_file(str(place(out, nb.KEPT[1])))["info"] == list(nb.KEPT[1])      # a sound file stays, a damaged one is repaired
    assert not place(out, nb.KEPT[0], "stage_1.pt").exists() and place(out, nb.KEPT[3], "stage_1.pt").exists()      # weights only join the result they belong to
    other = tmp_path / "other"
    fill(other, code=nb.CODE, entries=[])                                                    # flights that this code prepared itself: the old results do not belong to them
    nb.bring_over(str(old), str(other))
    assert not there(other) and nb.load_file(str(other / "real.pt"))["code"] == nb.CODE
    strange = tmp_path / "strange"
    fill(strange, code="something else")
    (tmp_path / "new").mkdir()
    nb.bring_over(str(strange), str(tmp_path / "new"))
    assert not there(tmp_path / "new")


def test_only_silent_entries_are_stopped_and_time_is_limited(nb, no_report, tmp_path, capsys):
    (tmp_path / "beats.py").write_text("import json,os,sys,time\nj=json.loads(sys.argv[1])\nfor _ in range(8):\n    open(os.environ['HEARTBEAT'],'w').close(); time.sleep(.5)\n"
                                       "d=f\"{j['out']}/{j['kind']}/{j['variant']}__{j['model']}\"; os.makedirs(d); open(d+'/result.pt','w').close()")
    (tmp_path / "sleeps.py").write_text("import time; time.sleep(60)")
    (tmp_path / "nothing.py").write_text("pass")
    (tmp_path / "memory.py").write_text("raise RuntimeError('CUDA out of memory')")
    one, other = ("k", "main", "a"), ("k", "main", "b")

    def go(name, n=1, queue=(one,), **k):
        (tmp_path / f"out_{name}").mkdir(exist_ok=True)
        return nb.run_parallel(list(queue), {"k": ("x", {})}, str(tmp_path / f"out_{name}"), str(tmp_path / f"{name}.py"), str(tmp_path), n, False, **{"attempts": 1, "stuck": 2, **k})
    assert go("beats") == ([], []) and go("sleeps") == ([one], []) and go("nothing") == ([one], [])       # ending without a result is a failure
    began = __import__("time").time()
    assert go("sleeps", stuck=50, stop_at=began + 2, queue=(one, other)) == ([], [one, other]) and __import__("time").time() - began < 20
    (tmp_path / "gpu.py").write_text("import json,os,sys,time\nj=json.loads(sys.argv[1]); time.sleep(1.5)\n"
                                     "d=f\"{j['out']}/{j['kind']}/{j['variant']}__{j['model']}\"; os.makedirs(d); open(d+'/result.pt','w').write(str(os.environ.get('CUDA_VISIBLE_DEVICES')))")
    assert go("gpu", n=2, own_gpu=True, queue=(one, other)) == ([], [])
    assert sorted((tmp_path / "out_gpu" / "k" / f"main__{m}" / "result.pt").read_text() for m in "ab") == ["0", "1"]      # each on a GPU of its own
    capsys.readouterr()
    began = __import__("time").time()
    assert go("memory", n=3, attempts=3, pause=(2, 3)) == ([one], []) and __import__("time").time() - began > 5
    out = capsys.readouterr().out
    assert "continuing with 2 at a time" in out and "attempt 3 of 3" in out


def test_the_ten_seeds_wait_for_both_halves_of_the_search(nb, no_report, tmp_path):
    """Two at once, and the second half fails the first time: nothing that needs the search may start before it is there."""
    (tmp_path / "stub.py").write_text("""import json, os, re, sys, time
j = json.loads(sys.argv[1])
place = lambda v: f"{j['out']}/{j['kind']}/" + "__".join(re.sub("[^a-zA-Z0-9]+", "_", name) for name in (v, j["model"]))
halves = [os.path.exists(place(f"search, {i} latents") + "/result.pt") for i in ("predicted", "encoded")]
if j["variant"] == "search, encoded latents" and not os.path.exists(j["out"] + "/tried"):
    open(j["out"] + "/tried", "w").close()
    sys.exit("RuntimeError: a passing fault")
if j["variant"].startswith("best of search") and not halves["encoded" in j["variant"]]:
    sys.exit("RuntimeError: started too early; needs the result")
time.sleep(0.5)
os.makedirs(place(j["variant"]))
open(place(j["variant"]) + "/result.pt", "w").close()
""")
    out = tmp_path / "out"
    out.mkdir()
    assert nb.run_parallel(nb.QUEUE[:4], {"real": ("x", {})}, str(out), str(tmp_path / "stub.py"), str(tmp_path), 2, False, pause=(3,)) == ([], [])


def test_speed_test_counts_and_reports_failure(nb, ready, tmp_path):
    code, files, _ = ready
    assert nb.speed(2, code, files["simulated"][0], TINY, str(tmp_path), False, seconds=1)[0] > 0
    (tmp_path / "broken.py").write_text("raise SystemExit(1)")
    assert nb.speed(2, str(tmp_path / "broken.py"), "x", TINY, str(tmp_path), False, seconds=1)[0] == 0
