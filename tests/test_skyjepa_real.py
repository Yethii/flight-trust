"""Tests for notebooks/skyjepa_real.py: the definition cells only, on the CPU. The experiment cells never run here."""
import importlib.util
import json
import math
import pathlib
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
TINY = dict(domains=30, flights=2, warmup=2, cosine=4, probe=2, batch=8)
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
    N = sim["flight_rows"]
    train, val = set(sim["group"].tolist()), set(sim["sets"]["val"]["logged"]["group"].tolist())
    test = set(sim["sets"]["test"]["logged"]["group"].tolist())
    assert train and val and test and not (train & val or train & test or val & test)
    assert (sim["starts"] % N + nb.H + nb.T <= N).all()                                      # no window runs into the next flight
    assert torch.isfinite(nb.batch_of(sim, sim["starts"], nb.T)[1]).all()
    for name, limit in (("logged", 0.5), ("what if", 1e-3)):
        w = sim["sets"]["val"][name]
        close(w["X"][:, :nb.H], sim["sets"]["val"]["logged"]["X"][:, :nb.H])
        e = nb.score({"True parameters": nb.physics_methods(sim)["True parameters"]}, w, "cpu")["True parameters"]
        assert e[0].max() < limit, name                                                    # held commands replay exactly; averaged ones nearly
    a, b = (sim["sets"]["val"][n]["U"] for n in ("logged", "what if"))
    close(a[:, :nb.H - 1], b[:, :nb.H - 1])
    assert 0.4 < (a - b)[:, nb.H - 1:].std() < 0.7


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
    rows[0, 700:, 0] += 1.0                                                                        # a gap in time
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
    by = {k: {n.split("_seg_")[0] for n in names if s[n] == k} for k in ("train", "val", "test")}
    assert len(by["val"]) == 4 and len(by["train"]) == 20 and not (by["train"] & by["val"] or by["train"] & by["test"] or by["val"] & by["test"])


def test_real_flights_are_read_correctly(nb, real):
    w = real["sets"]["val"]["logged"]
    assert w["X"].shape[1:] == (50, 18) and torch.isfinite(w["X"]).all() and torch.isfinite(w["U"]).all()
    X, U = nb.batch_of(real, real["starts"][::97], nb.T)
    assert torch.isfinite(U).all()                                                          # no window crosses a segment's end
    assert (real["group"] == 0).sum() == (700 - 580) + (800 - 580) + (1500 - 580)           # nor the gap in its first segment: 29 steps are 580 rows
    close(X[:, 1:, :3], X[:, :-1, :3] + nb.DT * (X[:, 1:, 3:6] + X[:, :-1, 3:6]) / 2, atol=3e-3, rtol=0)        # velocity is in world axes
    R = X[..., 6:15].unflatten(-1, (3, 3))
    close(R @ R.transpose(-1, -2), torch.eye(3).expand_as(R), atol=1e-4, rtol=0)
    assert abs(U.mean() - 1.9) < 0.03                                                       # newtons per motor
    k = real["starts"][5]
    f = real["labels"]
    assert f.shape[1] == 10
    # the action of a step is the force averaged over that step, in the motor order of MIX: the true equations then replay the flight
    x = X[:, 0].double()
    for j in range(10):
        for _ in range(5):
            x = nb.rk4(*[lambda y: world_derivative(nb, y, U[:, j].double())] * 3, x, 0.01)
    close(x[:, :3], X[:, 10, :3].double(), atol=5e-3, rtol=0)
    close(x[:, 6:15], X[:, 10, 6:15].double(), atol=2e-2, rtol=0)
    assert k >= 0


def test_regressions_recover_known_physics(nb, real):
    data = {**real, "sets": None}
    m = nb.physics_methods(data)
    w = {k: v for k, v in real["sets"]["val"]["logged"].items() if k != "group"}
    truth = w["X"][:, nb.H:]
    for name in ("Standard physics", "Regression physics", "Regression + recent flight"):
        assert nb.pose_errors(m[name](w), truth)[0][:, 19].median() < 0.05 * nb.pose_errors(m["Constant velocity"](w), truth)[0][:, 19].median(), name


def test_recent_flight_correction_removes_a_steady_push(nb, real):
    x, labels = real["X"][real["label_rows"]], real["labels"]
    r = nb.Regression(nb.standard_terms, x, labels)
    X, U = nb.batch_of(real, real["starts"][::501][:8], nb.T)
    push = torch.tensor([[0.5, -0.3, 0.8, 0.4, -0.2, 0.1]], dtype=torch.float64).expand(8, 6)
    pushed = torch.cat([X[:, :1].double(), r.rollout(X[:, 0], U, push)], 1)
    close(r.recent_miss(pushed[:, :10], U[:, :9]), push, atol=0.03, rtol=0)
    r.learn_shrink(real)
    assert ((r.shrink >= 0) & (r.shrink <= 1)).all()


def test_regression_stays_inside_its_training_range(nb, real):
    r = nb.Regression(nb.all_terms, real["X"][real["label_rows"]], real["labels"])
    x = real["X"][:4].double().clone()
    x[:, 3:6] = 1e4
    assert r.accelerations(x, real["labels"][:4, 6:].double()).abs().max() < 1e3


# ---- networks ----

def test_sizes_and_shared_starting_weights(nb, sim):
    s = sim["stats"][1.0]
    assert sum(p.numel() for p in nb.WorldModel(s).parameters()) == 9104


def test_models_cannot_see_the_future(nb, sim):
    w = sim["sets"]["val"]["logged"]
    X, U = w["X"][:4, :30].clone(), w["U"][:4, :29]
    X[:, nb.H:] = float("nan")
    U2 = U.clone()
    U2[:, nb.H - 1 + 7] += 1.0                                                              # the action of predicted move 8
    for m in (nb.Probed(sim["stats"][1.0], True), nb.Predictive(sim["stats"][1.0])):
        a, b = m(X, U), m(X, U2)
        assert a.isfinite().all()
        close(a[:, :7], b[:, :7])
        assert (a[:, 7] - b[:, 7]).abs().max() > 0
        R = a[..., 6:15].unflatten(-1, (3, 3))
        close(R @ R.transpose(-1, -2), torch.eye(3).expand_as(R), atol=1e-4, rtol=0)         # rotations stay valid


def test_position_origin_does_not_matter(nb, sim):
    w, shift = sim["sets"]["val"]["logged"], torch.tensor([30.0, -20.0, 10.0])
    X, U = w["X"][:3, :30], w["U"][:3, :29]
    moved = torch.cat([X[..., :3] + shift, X[..., 3:]], -1)
    for m in (nb.Probed(sim["stats"][1.0], False), nb.Predictive(sim["stats"][1.0])):
        close(m(moved, U)[..., :3] - shift, m(X, U)[..., :3], atol=1e-4, rtol=0)


def test_integrator(nb):
    g = torch.Generator().manual_seed(0)
    x, u, dv, K = states(5, g), torch.rand(5, 4, generator=g).double() * 5, torch.randn(5, 3, generator=g).double(), torch.randn(5, 3, 4, generator=g).double()
    y, R = nb.euler_step(x, u, dv, K, 0.8), quad.rotation(x)
    close(y[:, :3], x[:, :3] + 0.05 * x[:, 3:6])
    close(y[:, 3:6], x[:, 3:6] + 0.05 * (u.sum(1, keepdim=True) / 0.8 * R[:, :, 2] + dv - torch.tensor([0, 0, 9.81])))
    close(quad.rotation(y), R @ torch.linalg.matrix_exp(0.05 * quad.hat(x[:, 15:])))
    close(y[:, 15:], x[:, 15:] + 0.05 * torch.einsum("bij,bj->bi", K, u))


# ---- losses ----

def test_sigreg_matches_direct_integration(nb):
    g = torch.Generator().manual_seed(0)
    S = torch.randn(64, 3, 16, generator=g) * 0.7 + 0.1
    A = torch.randn(16, 5, generator=torch.Generator().manual_seed(5))
    A = (A / A.norm(dim=0)).numpy()
    total = 0
    for k in range(3):
        for d in range(5):
            h = S[:, k].numpy() @ A[:, d]
            t = torch.linspace(-3, 3, 33).double().numpy()
            gap = [abs(sum(complex(math.cos(a * b), math.sin(a * b)) for b in h) / len(h) - math.exp(-a * a / 2)) ** 2 * math.exp(-a * a / 2) for a in t]
            total += sum((gap[i] + gap[i + 1]) / 2 * (t[i + 1] - t[i]) for i in range(32))
    assert float(nb.sigreg(S, torch.Generator().manual_seed(5), projections=5, scale=100)) == pytest.approx(100 * total / 15, rel=1e-4)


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
    monkeypatch.setitem(nb.jepa_loss.__globals__, "sigreg", lambda S, gen: S.mean())
    assert nb.jepa_loss(Steps(), X, None, None, 0.0) == 0                                    # a perfect forecast of step k + 1 costs nothing
    assert nb.jepa_loss(Steps(2.0), X, None, None, 0.0) == pytest.approx(4.0)
    assert nb.jepa_loss(Steps(), X, None, None, 0.5) == pytest.approx(0.5 * 19.5)            # and SIGReg enters with its weight
    target = torch.cat([X[:, 10:, :3] - 9.0, X[:, 10:, 3:]], -1)
    assert nb.reconstruction_loss(Steps(), lambda s: torch.cat([(s - 9).expand(-1, -1, 3), s.expand(-1, -1, 15)], -1), X, None) == 0
    assert target.shape == (4, 20, 18)
    assert nb.state_loss(X[:, 10:] + 1.0, X) == pytest.approx(18.0)


# ---- training ----

def test_statistics_and_physics_use_training_flights_only(nb, sim):
    N, poisoned = sim["flight_rows"], {k: v for k, v in sim.items()}
    rows = torch.zeros(len(sim["X"]), dtype=torch.bool)
    rows[(torch.unique(sim["starts"] // N)[:, None] * N + torch.arange(N)).flatten()] = True
    assert 0 < (~rows).sum() < len(rows)
    for k in ("X", "U", "S"):
        poisoned[k] = sim[k].clone()
        poisoned[k][~rows] = float("nan")
    poisoned["L"] = sim["L"].clone()
    poisoned["L"][~rows[::N]] = float("nan")
    poisoned["sets"] = None
    a, b = nb.statistics(sim), nb.statistics(poisoned)
    assert all(torch.equal(a[k], b[k]) for k in a)
    p, q = nb.fit_prior(sim), nb.fit_prior(poisoned)
    assert all(torch.isfinite(q[k]).all() and torch.equal(p[k], q[k]) for k in p)
    few = nb.fit_prior(nb.smaller(sim, 0.2))
    assert not torch.allclose(few["mean"], p["mean"])                                        # little data means little data for physics too


def test_only_the_true_parameters_read_the_true_vehicle(nb, sim):
    w = {k: v[:6] for k, v in sim["sets"]["val"]["logged"].items()}
    wrong = {**w, "L": w["L"] * 1.3, "S": w["S"] + 1}
    m = nb.physics_methods(sim)
    a, b = nb.score(m, w, "cpu"), nb.score(m, wrong, "cpu")
    assert {n for n in a if not torch.equal(a[n], b[n])} == {"True parameters"}


def test_every_model_gets_the_same_budget_weights_and_settings(nb, sim, monkeypatch):
    calls = []

    def fake(name, module, loss, data, steps, batch, rates, seed, recipe, ckpt=None, log=print, **k):
        w = sim["sets"]["val"]["logged"]
        loss(w["X"][:8, :30], w["U"][:8, :29], torch.Generator().manual_seed(0))
        calls.append(dict(name=name, steps=steps, start={n: v.clone() for n, v in module.state_dict().items()}, peak=max(rates(k) for k in range(steps)), last=rates(steps - 1),
                          windows=len(data["starts"])))
        with torch.no_grad():
            for p in module.parameters():
                if p.requires_grad:
                    p.add_(0.25)
        return []
    used = []
    real_sigreg, real_jepa = nb.sigreg, nb.jepa_loss
    monkeypatch.setitem(nb.__dict__, "train", fake)
    monkeypatch.setitem(nb.__dict__, "jepa_loss", lambda world, X, U, gen, lam: used.append(lam) or real_jepa(world, X, U, gen, lam))
    assert real_sigreg
    cfg = dict(warmup=40, cosine=200, probe=100, batch=8)
    models, _, health = nb.train_models(sim, cfg, 0, log=lambda s: None)
    by = {c["name"]: c for c in calls}
    total = lambda *n: sum(by[k]["steps"] for k in n)
    assert total("SkyJEPA, stage 1", "SkyJEPA, stage 2") == total("Reconstruction, stage 1", "Reconstruction, stage 2") == total("Direct") \
        == total("JEPA start, stage 1", "JEPA start, stage 2") == total("Predictive") == 340
    assert total("Untrained, probe") == by["SkyJEPA, stage 2"]["steps"] == 100
    close(models["Untrained encoder + probe"].world.head.weight, by["SkyJEPA, stage 1"]["start"]["head.weight"])        # its encoder never learns
    assert by["SkyJEPA, stage 1"]["steps"] == 240 and by["SkyJEPA, stage 1"]["peak"] == pytest.approx(5e-3) and by["Direct"]["peak"] == pytest.approx(5e-3)
    first = by["SkyJEPA, stage 1"]["start"]
    assert all(torch.equal(first[k], by["JEPA start, stage 1"]["start"][k]) and torch.equal(first[k], by["Direct"]["start"]["world." + k])
               and torch.equal(first[k], by["Reconstruction, stage 1"]["start"]["0." + k]) for k in first)
    assert torch.equal(first["gru.weight_ih"], by["Predictive"]["start"]["gru.weight_ih"])
    assert torch.equal(by["JEPA start, stage 2"]["start"]["world.head.weight"], first["head.weight"] + 0.25)      # it builds on its own first stage
    close(models["SkyJEPA"].world.head.weight, first["head.weight"] + 0.25)                    # stage 2 left the world model alone
    close(models["Reconstruction + probe"].world.head.weight, first["head.weight"] + 0.25)
    assert set(used) == {0.02} and set(health) == {"SkyJEPA", "JEPA start"} and list(models) == nb.LEARNED
    calls.clear(); used.clear()
    nb.train_models(sim, cfg, 0, log=lambda s: None, **nb.VARIANTS["LeJEPA balance"])
    assert set(used) == {0.32} and {c["name"].split(",")[0] for c in calls} == {"SkyJEPA", "JEPA start"}
    calls.clear()
    nb.train_models(sim, cfg, 0, log=lambda s: None, **nb.VARIANTS["little data"])
    assert {c["windows"] for c in calls} == {len(nb.smaller(sim, 0.2)["starts"])} and len(sim["starts"]) > 3 * calls[0]["windows"]


def small_train(nb, sim, ckpt=None, cut=None, recipe="r", steps=8):
    torch.manual_seed(0)
    m = nb.WorldModel(sim["stats"][1.0])

    def lr(k):
        if k == cut:
            raise KeyboardInterrupt
        return 1e-3 * (k + 1)
    curve = nb.train("world", m, lambda X, U, g: nb.jepa_loss(m, X, U, g, 0.02), sim, steps, 16, lr, 0, recipe, ckpt, save_every=0, log=lambda s: None, checks=4)
    return curve, [p.detach().clone() for p in m.parameters()]


def test_a_cut_off_stage_ends_as_if_never_cut(nb, sim, tmp_path):
    whole, path = small_train(nb, sim), str(tmp_path / "world.pt")
    with pytest.raises(KeyboardInterrupt):
        small_train(nb, sim, path, cut=5)
    assert (tmp_path / "world.pt.part").exists() and not (tmp_path / "world.pt").exists()
    for again in (small_train(nb, sim, path), small_train(nb, sim, path)):                    # continue, then load the finished stage
        assert again[0] == whole[0] and all(torch.equal(a, b) for a, b in zip(again[1], whole[1]))
    assert not (tmp_path / "world.pt.part").exists()
    with pytest.raises(RuntimeError, match="another recipe"):
        small_train(nb, sim, path, recipe="other")
    with pytest.raises(RuntimeError, match="another recipe"):
        small_train(nb, sim, path, steps=12)


def test_training_minimises_the_loss_it_is_given_and_keeps_the_best_check(nb, sim):
    class One(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(0.0))
    m, seen = One(), []

    def loss(X, U, g):
        if not torch.is_grad_enabled():
            seen.append(m.w.item())
            return (m.w - 0.5) ** 2                                                         # validation is best at 0.5
        return (m.w - 2.0) ** 2                                                             # training pulls to 2
    nb.train("one", m, loss, sim, 300, 4, lambda k: 0.01, 0, "r", log=lambda s: None)
    assert seen[-1] > 1 and m.w.item() == pytest.approx(min(seen, key=lambda w: abs(w - 0.5)))
    m2 = One()
    with pytest.raises(RuntimeError, match="not finite"):
        nb.train("bad", m2, lambda X, U, g: m2.w * float("nan"), sim, 20, 4, lambda k: 0.01, 0, "r", log=lambda s: None)


def test_learning_rate(nb):
    r = lambda k: nb.rate(k, 4000, 20000, 5e-3, 1e-4)
    assert [r(3999), r(1999), r(14000), r(24000)] == pytest.approx([5e-3, 2.5e-3, (5e-3 + 1e-4) / 2, 1e-4])


def test_fit_recovers_a_vehicle_from_exact_history(nb, sim):
    w = {k: v[:20] for k, v in sim["sets"]["val"]["what if"].items()}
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
    w = {k: v[:7] for k, v in sim["sets"]["val"]["logged"].items()}
    truth = w["X"][:, nb.H:]
    late = truth.clone()
    late[2, 30:, 0] = float("inf")
    e = nb.score({"peeks": lambda q: q["X"][:, nb.H:], "off by 3 m": lambda q: truth[:, :] + torch.tensor([3.0] + [0.0] * 17), "lost": lambda q: late,
                  "lost once": lambda q: torch.where((torch.arange(60) == 5)[None, :, None], torch.tensor(float("nan")), truth)}, w, "cpu")
    assert torch.isinf(e["peeks"]).all()
    close(e["off by 3 m"][0], torch.full((7, 60), 3.0), atol=1e-4, rtol=0)
    assert torch.isinf(e["lost"][0, 2, 30:]).all() and (e["lost"][0, 2, :30] == 0).all()
    assert torch.isinf(e["lost once"][0][:, 5:]).all() and torch.isfinite(e["lost once"][0][:, :5]).all()         # one bad step is not forgiven later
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
    scaled = lambda c: [c * e for e in b]
    ratio, lo, hi, verdict = nb.contrast(scaled(0.8), b, group)
    assert (ratio, lo, hi) == pytest.approx((0.8, 0.8, 0.8)) and verdict == "the first is better"
    assert nb.contrast(scaled(1.25), b, group)[3] == "the second is better"
    assert nb.contrast(scaled(1.02), b, group)[3] == "no meaningful difference"
    assert nb.contrast(scaled(0.8)[:2], b[:2], group)[3] == "too few seeds to judge"
    lost = scaled(0.8)
    lost[1] = lost[1].clone()
    lost[1][3] = math.inf
    assert "failed" in nb.contrast(lost, b, group)[3]
    mixed = [b[0] * 0.7, b[1] * 1.4, b[2] * 0.7, b[3] * 1.4, b[4]]                             # seeds disagree
    assert nb.contrast(mixed, b, group)[3] == "not settled"
    one = [e.clone() for e in b]
    for e in one:
        e[:5] = 30.0                                                                          # one bad vehicle must not settle it
    assert nb.contrast(one, b, group)[3] == "not settled"


def test_the_report_averages_the_right_runs(nb, sim, tmp_path, monkeypatch):
    out, cfg = tmp_path / "out", dict(TINY)
    data = {**{k: v for k, v in sim.items() if k not in ("S", "L")}, "sets": {"val": {"logged": sim["sets"]["val"]["logged"]}}}
    W = len(data["sets"]["val"]["logged"]["group"])
    flat = lambda v: torch.full((2, W, 60), float(v))
    file = str(tmp_path / "simulated.pt")
    torch.save(dict(data=data, physics={1.0: {"logged": {"Fitted physics": flat(7)}}, 0.2: {"logged": {"Fitted physics": flat(9)}}}, version=nb.VERSION), file)
    queue = [("simulated", v, s) for v in ("main", "little data") for s in range(4)]
    for variant, base in (("main", 1.0), ("little data", 3.0)):
        for s in range(3):
            folder = pathlib.Path(nb.entry_folder(str(out), "simulated", variant, s))
            folder.mkdir(parents=True)
            torch.save({"errors": {"logged": {n: flat(base + s + i) for i, n in enumerate(nb.LEARNED)}}}, folder / "errors.pt")
            health = {"SkyJEPA": dict(spread=0.9 if s else 0.01, rank=9.0, missed=0.1)}
            (folder / "result.json").write_text(json.dumps(dict(identity=nb.identity("simulated", variant, s, cfg, data), health=health)))
    text = nb.report(str(out), {"simulated": (file, cfg)}, queue)
    main, little = text.split("## simulated flights, little data")
    assert "| SkyJEPA | 2 ± 1 |" in main and "| Direct + probe | 5 ± 1 |" in main and "| Fitted physics | 7 |" in main and "| SkyJEPA | 4 ± 1 |" in little and "| Fitted physics | 9 |" in little
    assert "**Missing: [3].**" in main and "**1 of 3 collapsed.**" in main
    exact = math.exp(sum(math.log((1 + s) / (4 + s)) for s in range(3)) / 3)
    assert f"- SkyJEPA / Direct + probe: {exact:.3f} (0.250 to 0.500): the first is better" in main
    folder = pathlib.Path(nb.entry_folder(str(out), "simulated", "main", 1))
    (folder / "result.json").write_text(json.dumps(dict(identity="something else", health={})))
    with pytest.raises(RuntimeError, match="another version"):
        nb.report(str(out), {"simulated": (file, cfg)}, queue)


# ---- backup and launcher ----

def write(folder, files):
    for name, text in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text)


def read(folder):
    return {f.relative_to(folder).as_posix(): f.read_text() for f in folder.rglob("*") if f.is_file()}


def test_backup_and_restore(nb, tmp_path, monkeypatch):
    out, drive, new, said = tmp_path / "out", tmp_path / "drive", tmp_path / "new", []
    write(out, {"summary.md": "s", "a/world.pt.part": "p", "a/x.tmp": "t"})
    b = nb.Backup(str(out), str(drive), said.append)
    assert b.save(now=True) and read(drive) == {"summary.md": "s", "a/world.pt.part": "p"}
    (out / "a/world.pt.part").unlink()
    write(out, {"a/world.pt": "done", "summary.md": "newer"})
    assert b.save(now=True) and read(drive) == {"summary.md": "newer", "a/world.pt": "done"}
    write(new, {"summary.md": "mine"})
    assert nb.restore(str(new), str(drive)) == 1 and read(new) == {"summary.md": "mine", "a/world.pt": "done"}
    write(out, {"summary.md": "newest"})
    monkeypatch.setattr(nb.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("Transport endpoint is not connected")))
    assert not b.save(now=True) and "not connected" in said[-1]
    monkeypatch.undo()
    assert read(drive)["summary.md"] == "newer" and b.save(now=True) and read(drive)["summary.md"] == "newest"
    assert not nb.Backup(str(out), None).save(now=True)                                       # no Drive: never "safe"


@pytest.fixture(scope="module")
def ready(nb, tmp_path_factory):
    work = tmp_path_factory.mktemp("work")
    parts = [body for kind, body in build.cells(SOURCE.read_text(encoding="utf-8")) if kind == "code"]
    code = work / "code.py"
    code.write_text("\n\n".join(parts) + "\n\nif __name__ == '__main__':\n    worker(json.loads(sys.argv[1]))\n", encoding="utf-8")
    nb.prepare("simulated", TINY, str(work / "simulated.pt"), "cpu", log=lambda s: None)
    return str(code), {"simulated": (str(work / "simulated.pt"), TINY)}, str(work)


def test_the_list_survives_a_failure_and_skips_finished_entries(nb, ready, tmp_path, capsys):
    code, files, work = ready
    queue = [("simulated", "no such variant", 0), ("simulated", "main", 0)]
    monkey = nb.VARIANTS
    monkey["no such variant"] = {}                                                            # known here, unknown to the separate process
    try:
        assert nb.run_parallel(queue, files, str(tmp_path), code, work, 2, False, attempts=2) == [("simulated", "no such variant", 0)]
    finally:
        del monkey["no such variant"]
    out = capsys.readouterr().out
    assert "attempt 2 of 2: KeyError" in out and "main, seed 0: done" in out
    text = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "Given up after 2 attempts" in text and "what if" in text and all(f"| {n} |" in text for n in nb.LEARNED + ["Fitted physics"])
    result = tmp_path / "simulated" / "main_s0" / "result.json"
    before = result.stat().st_mtime_ns
    assert nb.run_parallel(queue[1:], files, str(tmp_path), code, work, 1, False, attempts=1) == [] and result.stat().st_mtime_ns == before
    locked = torch.load(files["simulated"][0] + ".locked_test", weights_only=True)
    assert set(locked) == {"logged", "what if"} and "test" not in torch.load(files["simulated"][0], weights_only=True)["data"]["sets"]


@pytest.fixture
def no_report(nb, monkeypatch):
    monkeypatch.setitem(nb.__dict__, "report", lambda *a: "")


def test_only_silent_entries_are_stopped(nb, no_report, tmp_path):
    (tmp_path / "beats.py").write_text("import json,os,sys,time\nj=json.loads(sys.argv[1])\nfor _ in range(8):\n    open(os.environ['HEARTBEAT'],'w').close(); time.sleep(.5)\n"
                                       "d=f\"{j['out']}/{j['kind']}/{j['variant']}_s{j['seed']}\"; os.makedirs(d); open(d+'/result.json','w').close()")
    (tmp_path / "sleeps.py").write_text("import time; time.sleep(60)")
    (tmp_path / "nothing.py").write_text("pass")
    go = lambda name: nb.run_parallel([("k", "main", 0)], {"k": ("x", {})}, str(tmp_path / f"out_{name}"), str(tmp_path / f"{name}.py"), str(tmp_path), 1, False, attempts=1, stuck=2)
    for name, expected in (("beats", []), ("sleeps", [("k", "main", 0)]), ("nothing", [("k", "main", 0)])):       # finishing without a result is a failure
        (tmp_path / f"out_{name}").mkdir()
        assert go(name) == expected, name


def test_speed_test_counts_and_reports_failure(nb, ready, tmp_path):
    code, files, _ = ready
    assert nb.speed(2, code, files["simulated"][0], TINY, str(tmp_path), False, seconds=1) > 0
    (tmp_path / "broken.py").write_text("raise SystemExit(1)")
    assert nb.speed(2, str(tmp_path / "broken.py"), "x", TINY, str(tmp_path), False, seconds=1) == 0
