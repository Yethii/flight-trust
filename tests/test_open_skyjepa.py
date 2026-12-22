"""Tests for notebooks/open_skyjepa.py: the definition cells only, on the CPU. The experiment cells never run here."""
import importlib.util
import json
import math
import pathlib
import types

import pytest
import torch

from sim import quad

HERE = pathlib.Path(__file__).resolve().parent.parent / "notebooks"
spec = importlib.util.spec_from_file_location("notebook_build", HERE / "build.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


@pytest.fixture(scope="module")
def nb():
    m = types.ModuleType("open_skyjepa")
    for kind, body in build.cells((HERE / "open_skyjepa.py").read_text(encoding="utf-8")):
        if kind == "code":
            exec(compile(body, "open_skyjepa.py", "exec"), m.__dict__)
    return m


@pytest.fixture(scope="module")
def data(nb):
    return nb.make_data(20, 3, seed=1)


def test_notebook_file_matches_its_source():
    src = (HERE / "open_skyjepa.py").read_text(encoding="utf-8")
    assert json.loads((HERE / "open_skyjepa.ipynb").read_text(encoding="utf-8")) == build.notebook(src)


def random_states(n, g):
    x = torch.randn(n, 18, generator=g, dtype=torch.float64) * 2
    Q = torch.linalg.qr(x[:, 6:15].reshape(n, 3, 3))[0]
    Q = Q * torch.linalg.det(Q).sign()[:, None, None]
    return torch.cat([x[:, :6], Q.transpose(1, 2).reshape(n, 9), x[:, 15:]], 1)


def test_simulator_agrees_with_the_separate_one_in_sim_quad(nb):
    """With almost no motor lag, 0.1 s of flight must match sim/quad.py for randomised vehicles."""
    n, g = 50, torch.Generator().manual_seed(0)
    veh = {k: v.double() for k, v in nb.sample_vehicles(n, g).items()}
    p = quad.load_params(n, dtype=torch.float64)
    p.mass, p.inertia, p.thrust_coeff, p.drag = veh["m"], veh["J"], veh["kf"], veh["D"]
    p.torque_coeff = nb.KAPPA * veh["km"] / veh["kf"]            # sim/quad.py: yaw torque per newton actually made
    veh["tau"] = torch.full_like(veh["tau"], 1e-6)
    x = y = random_states(n, g)
    for _ in range(10):
        u = 12 * torch.rand(n, 4, generator=g, dtype=torch.float64)
        x, _ = nb.advance(x, u, u, nb.lumped(**veh), 0.01, 5)
        y = quad.step(y, u, p)
    assert (y - random_states(n, torch.Generator().manual_seed(0))).abs().max() > 0.5     # it did move
    torch.testing.assert_close(x, y, atol=1e-6, rtol=0)


def test_motor_lag_and_step_size(nb):
    n, g = 50, torch.Generator().manual_seed(1)
    L = nb.lumped(**{k: v.double() for k, v in nb.sample_vehicles(n, g).items()})
    x, s, u = random_states(n, g), torch.full((n, 4), 2.0, dtype=torch.float64), torch.full((n, 4), 5.0, dtype=torch.float64)
    coarse, s1 = nb.advance(x, s, u, L, 0.01, 2)
    fine, _ = nb.advance(x, s, u, L, 0.01, 40)
    torch.testing.assert_close(s1, 5 - 3 * torch.exp(-0.01 / L[:, 7:8]).expand(n, 4))
    torch.testing.assert_close(coarse, fine, atol=1e-6, rtol=0)


def test_paths_follow_the_papers_kernel(nb):
    t = torch.linspace(0, 30, 301, dtype=torch.float64)
    for axis in range(3):
        for k in range(3):
            p, l = nb.PERIODS[axis, k].double(), nb.LENGTHS[k].double()
            series = sum(nb.kernel_weights()[k, j] * torch.cos(2 * math.pi * j * t / p) for j in range(nb.N_HARM + 1))
            torch.testing.assert_close(series, torch.exp(-2 * torch.sin(math.pi * t / p) ** 2 / l**2), atol=1e-7, rtol=0)


def test_path_derivatives(nb):
    t = 0.01 * torch.arange(201.)
    p, v, a = nb.reference_paths(20, t, torch.Generator().manual_seed(0))
    torch.testing.assert_close((p[:, 2:] - p[:, :-2]) / 0.02, v[:, 1:-1], atol=5e-3, rtol=0)
    torch.testing.assert_close((v[:, 2:] - v[:, :-2]) / 0.02, a[:, 1:-1], atol=5e-3, rtol=0)
    assert v.norm(dim=-1).max() <= 10.001 and a.norm(dim=-1).max() <= 10.001


def test_split_is_by_vehicle(data):
    d = {k: set(data["dom"][v].tolist()) for k, v in data["split"].items()}
    assert all(d.values()) and not (d["train"] & d["val"] or d["train"] & d["test"] or d["val"] & d["test"])


def test_recorded_flights_replay(nb, data):
    """The stored states, actions and true parameters belong together: one 0.05 s step from each true state lands close to the next."""
    f = data["split"]["train"]
    X, U, S = (data[k][f].double() for k in "XUS")
    L = data["L"][f].double().repeat_interleave(200, 0)
    pred, _ = nb.advance(X[:, :-1].flatten(0, 1), S[:, :-1].flatten(0, 1), U.flatten(0, 1), L, nb.DT, 5)
    e = pred - X[:, 1:].flatten(0, 1)
    assert e[:, :3].norm(dim=-1).median() < 1e-3 and e[:, 3:6].norm(dim=-1).median() < 0.03
    shifted, _ = nb.advance(X[:, 1:-1].flatten(0, 1), S[:, 1:-1].flatten(0, 1), U[:, :-1].flatten(0, 1), data["L"][f].double().repeat_interleave(199, 0), nb.DT, 5)
    assert (shifted - X[:, 2:].flatten(0, 1))[:, 15:].norm(dim=-1).median() > 1.5 * e[:, 15:].norm(dim=-1).median()      # one step out of line is worse


def make(nb, data):
    stats = nb.statistics(data)
    world = nb.WorldModel(stats)
    return world, {"SkyJEPA": nb.SkyJEPA(world, stats), "Direct": nb.DirectPI(stats), "Predictive": nb.Predictive(stats)}


def test_size_is_about_nine_thousand(nb, data):
    assert sum(p.numel() for p in make(nb, data)[0].parameters()) == 9104


def test_models_cannot_see_the_future(nb, data):
    f, k = data["split"]["val"][:4], torch.tensor([0, 10, 50, 100])[: len(data["split"]["val"][:4])]
    X, U = nb.batch_of(data, f, k, 20)
    hidden = X.clone()
    hidden[:, nb.H:] = float("nan")
    U2 = U.clone()
    U2[:, nb.H - 1 + 7] += 1.0                                    # the action of predicted move 8
    for name, m in make(nb, data)[1].items():
        a, b = m(hidden, U), m(hidden, U2)
        assert a.isfinite().all(), name
        torch.testing.assert_close(a[:, :7], b[:, :7], msg=name)
        assert (a[:, 7] - b[:, 7]).abs().max() > 0, name


def reference_sigreg(proj, A, knots=17):
    """The example in the LeJEPA README (rbalestr-lab/lejepa), with the projections passed in."""
    t = torch.linspace(0, 3, knots)
    dt = 3 / (knots - 1)
    weights = torch.full((knots,), 2 * dt)
    weights[[0, -1]] = dt
    phi = torch.exp(-t.square() / 2.0)
    x_t = (proj @ A).unsqueeze(-1) * t
    err = (x_t.cos().mean(-3) - phi).square() + x_t.sin().mean(-3).square()
    return ((err @ (weights * phi)) * proj.size(-2)).mean()


def test_sigreg(nb):
    g = torch.Generator().manual_seed(0)
    S = torch.randn(512, 20, 16, generator=g) * 0.7 + 0.1
    A = torch.randn(16, 256, generator=torch.Generator().manual_seed(5))
    torch.testing.assert_close(nb.sigreg(S, torch.Generator().manual_seed(5), projections=256, scale=512), reference_sigreg(S.transpose(0, 1), A / A.norm(dim=0)))
    good, collapsed = nb.sigreg(torch.randn(512, 20, 16, generator=g), g, scale=512), nb.sigreg(torch.zeros(512, 20, 16), g, scale=512)
    assert good < 3 and collapsed > 50 * good


def test_probe_integrator(nb):
    g = torch.Generator().manual_seed(0)
    phi = torch.randn(20, 3, generator=g, dtype=torch.float64)
    torch.testing.assert_close(nb.so3_exp(phi), torch.linalg.matrix_exp(quad.hat(phi)))
    assert nb.so3_exp(torch.zeros(1, 3, requires_grad=True)).sum().backward() is None
    x, u, dv, K = random_states(5, g), torch.rand(5, 4, generator=g).double() * 5, torch.randn(5, 3, generator=g).double(), torch.randn(5, 3, 4, generator=g).double()
    y = nb.euler_step(x, u, dv, K)
    R = quad.rotation(x)
    torch.testing.assert_close(y[:, :3], x[:, :3] + 0.05 * x[:, 3:6])
    torch.testing.assert_close(y[:, 3:6], x[:, 3:6] + 0.05 * (u.sum(1, keepdim=True) / 1.3 * R[:, :, 2] + dv - torch.tensor([0, 0, 9.81])))
    torch.testing.assert_close(quad.rotation(y), R @ torch.linalg.matrix_exp(0.05 * quad.hat(x[:, 15:])))
    torch.testing.assert_close(y[:, 15:], x[:, 15:] + 0.05 * torch.einsum("bij,bj->bi", K, u))


def test_training_moves_what_it_should(nb, data):
    world, models = make(nb, data)
    lr = lambda k: 1e-3
    start = [p.clone() for p in world.parameters()]
    nb.train(models["SkyJEPA"].probe.parameters(),
             lambda X, U, g: nb.state_loss(models["SkyJEPA"](X, U), X), data, 3, 16, lr, 0, "probe")
    assert all(torch.equal(a, b) for a, b in zip(start, world.parameters()))              # stage 2 leaves the world model alone
    fresh = nb.WorldModel(nb.statistics(data))
    before = [p.clone() for p in fresh.parameters()]
    nb.train(fresh.parameters(), lambda X, U, g: nb.jepa_loss(fresh, X, U, g)[0], data, 3, 16, lr, 0, "world")
    assert all(not torch.equal(a, b) for a, b in zip(before, fresh.parameters()))         # stage 1 trains every weight


def test_a_cut_off_stage_ends_as_if_never_cut(nb, data, tmp_path):
    def go(ckpt, cut=None):
        torch.manual_seed(0)
        m = nb.WorldModel(nb.statistics(data))

        def lr(k):
            if k == cut:
                raise KeyboardInterrupt
            return 1e-3 * (k + 1)
        curve = nb.train(m.parameters(), lambda X, U, g: nb.jepa_loss(m, X, U, g)[0], data, 6, 16, lr, 0, "world", ckpt, save_every=0)
        return curve, [p.detach().clone() for p in m.parameters()]
    whole = go(None)
    path = str(tmp_path / "world.pt")
    with pytest.raises(KeyboardInterrupt):
        go(path, cut=4)
    assert torch.load(path + ".part")["done"] == 4 and not (tmp_path / "world.pt").exists()
    for again in (go(path), go(path)):                              # continue, then load the finished stage
        assert again[0] == whole[0] and all(torch.equal(a, b) for a, b in zip(again[1], whole[1]))
        assert (tmp_path / "world.pt").exists() and not (tmp_path / "world.pt.part").exists()


def test_relative_position_ignores_the_place_in_the_world(nb, data):
    X, U = nb.batch_of(data, data["split"]["val"][:3], torch.tensor([0, 20, 40]), 20)
    moved = X.clone()
    moved[..., :3] += torch.tensor([30.0, -20.0, 10.0])
    for relative in (False, True):
        torch.manual_seed(0)
        m = nb.DirectPI(nb.statistics(data), relative)
        gap = (m(moved, U) - m(X, U))[..., :3] - torch.tensor([30.0, -20.0, 10.0])
        assert (gap.abs().max() < 1e-4) == relative


TINY = dict(domains=20, flights_per_domain=2, warmup=1, cosine=2, probe_steps=2, batch=8, eval_starts=1)


@pytest.fixture(scope="module")
def ready(nb, tmp_path_factory):
    """The code file and the prepared flights that separate processes read, as the notebook writes them."""
    work = tmp_path_factory.mktemp("work")
    parts = [body for kind, body in build.cells((HERE / "open_skyjepa.py").read_text(encoding="utf-8")) if kind == "code"]
    assert len(parts) == 9 and all(p.startswith(f"# Part {i + 1} of 9") for i, p in enumerate(parts))
    code = work / "code.py"
    code.write_text("\n\n".join(parts) + "\n\nif __name__ == '__main__':\n    worker(json.loads(sys.argv[1]))\n", encoding="utf-8")
    nb.prepare(TINY, "val", str(work / "flights.pt"), "cpu", log=lambda s: None)
    return str(code), str(work / "flights.pt"), str(work)


def test_the_list_survives_a_failure_and_skips_finished_entries(nb, ready, tmp_path, capsys):
    code, flights, work = ready
    queue = [("no such variant", 0), ("stronger SIGReg", 0), ("paper", 0)]
    drive = tmp_path.parent / (tmp_path.name + "_drive")
    backup = nb.Backup(str(tmp_path), str(drive))
    assert nb.run_parallel(queue, TINY, "val", str(tmp_path), code, flights, work, n=2, attempts=2, backup=backup) == [("no such variant", 0)]
    assert backup.save(now=True) and (drive / "paper_s0" / "result.json").exists()
    out = capsys.readouterr().out
    assert "attempt 2 of 2: KeyError" in out and "paper, seed 0: done" in out
    text = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "| paper | JEPA + fine-tuning | 1 |" in text and "| stronger SIGReg | SkyJEPA | 1 |" in text and "Fitted physics" in text
    result = tmp_path / "paper_s0" / "result.json"
    before = result.stat().st_mtime_ns
    assert nb.run_parallel(queue[2:], TINY, "val", str(tmp_path), code, flights, work, n=1, attempts=1) == []
    assert result.stat().st_mtime_ns == before


def write(folder, files):
    for name, text in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text)


def read(folder):
    return {f.relative_to(folder).as_posix(): f.read_text() for f in folder.rglob("*") if f.is_file()}


FILES = {"summary.md": "s", "paper_s0/world.pt": "w", "paper_s0/direct.pt.part": "p", "paper_s0/x.tmp": "t"}


def test_backup_to_drive_and_back(nb, tmp_path):
    out, drive, new = tmp_path / "full_v2", tmp_path / "drive", tmp_path / "again"
    write(out, FILES)
    b = nb.Backup(str(out), str(drive), None)
    assert b.save() and read(drive) == {k: v for k, v in FILES.items() if k != "paper_s0/x.tmp"}
    write(out, {"summary.md": "newer"})
    assert b.save() and read(drive)["summary.md"] == "s"                     # too soon
    assert b.save(now=True) and read(drive)["summary.md"] == "newer" and b.changed() == {}
    write(new, {"summary.md": "mine"})
    assert nb.restore(str(new), str(drive)) == 2
    assert read(new) == {"summary.md": "mine", "paper_s0/world.pt": "w", "paper_s0/direct.pt.part": "p"}


def test_backup_to_a_computer_and_back(nb, tmp_path):
    out, uploads, new = tmp_path / "full_v2", tmp_path / "uploads", tmp_path / "new" / "full_v2"
    uploads.mkdir()
    write(out, {**FILES, "big_a": "a" * 1500, "big_b": "b" * 1500})
    answers = iter([None] + ["sent"] * 20)

    def send(name, data):
        reply = next(answers)
        if reply == "sent":
            (uploads / name).write_bytes(data)
        return reply
    said = []
    b = nb.Backup(str(out), None, send, said.append)
    assert not b.save(now=True) and "browser did not answer" in said[0] and not list(uploads.iterdir())      # nothing is marked as copied
    b.to_computer(limit=1000)
    names = sorted(f.name for f in uploads.iterdir())
    assert len(names) >= 2 and all(n.startswith("open_skyjepa_backup_") for n in names) and b.changed() == {}
    new.mkdir(parents=True)
    nb.restore(str(new), None, str(uploads))
    assert read(new) == {k: v for k, v in read(out).items() if not k.endswith((".tmp", ".part"))}


def test_backup_moves_to_the_computer_when_drive_fails(nb, tmp_path, monkeypatch):
    out, sent, said = tmp_path / "full_v2", [], []
    write(out, FILES)
    b = nb.Backup(str(out), str(tmp_path / "drive"), lambda name, data: sent.append(name) or "sent", said.append)

    def broken(*a):
        raise OSError("Transport endpoint is not connected")
    monkeypatch.setattr(nb.shutil, "copyfile", broken)
    for _ in range(3):
        b.last = 0
        b.save()
    assert b.drive_dir is None and len(sent) == 1 and "Drive has stopped working" in said[-1]


def test_a_silent_entry_is_stopped(nb, ready, tmp_path, monkeypatch):
    code, flights, work = ready
    sleeper = tmp_path / "sleep.py"
    sleeper.write_text("import time; time.sleep(60)")
    assert nb.run_parallel([("paper", 1)], TINY, "val", str(tmp_path), str(sleeper), flights, work, n=1, attempts=1, stuck=2) == [("paper", 1)]


def test_speed_test_counts_and_reports_failure(nb, ready, tmp_path):
    code, flights, _ = ready
    assert nb.speed(2, code, flights, TINY, str(tmp_path), seconds=1) > 0
    broken = tmp_path / "broken.py"
    broken.write_text("raise SystemExit(1)")
    assert nb.speed(2, str(broken), flights, TINY, str(tmp_path), seconds=1) == 0


def test_fewer_vehicles_changes_only_the_training_split(nb, data):
    few = nb.fewer_vehicles(data, 0.25)
    assert set(data["dom"][few["split"]["train"]].tolist()) == {0, 1, 2, 3}
    assert all(torch.equal(few["split"][k], data["split"][k]) for k in ("val", "test"))


def test_learning_rate_schedule(nb):
    assert nb.lr_schedule(3999, 4000, 20000) == pytest.approx(5e-3)
    assert nb.lr_schedule(1999, 4000, 20000) == pytest.approx(2.5e-3)
    assert nb.lr_schedule(14000, 4000, 20000) == pytest.approx((5e-3 + 1e-4) / 2)
    assert nb.lr_schedule(24000, 4000, 20000) == pytest.approx(1e-4)


def test_fit_recovers_a_vehicle_from_exact_history(nb, data):
    """Commands held for 0.05 s, so the fit's equations are exact: its 1 s forecast must be far better than nominal physics."""
    n, g = 40, torch.Generator().manual_seed(3)
    f = data["split"]["train"][torch.arange(n) % len(data["split"]["train"])]
    L = data["L"][f].double()
    x, s = data["X"][f, 40].double(), data["S"][f, 40].double()
    U = data["U"][f, 40:69].double() + 0.5 * torch.randn(n, 29, 4, generator=g, dtype=torch.float64)
    X = torch.cat([x[:, None], nb.physics_rollout(L, s, x, U)], 1)
    prior = nb.fit_prior(data)
    prior["sigma"] = torch.tensor([1e-3] * 3 + [1e-2] * 3, dtype=torch.float64)
    L_fit, s_fit = nb.fit_physics(X[:, :10], U[:, :9], prior)
    fitted = nb.physics_rollout(L_fit, s_fit, X[:, 9], U[:, 9:])
    nominal = nb.physics_rollout(nb.nominal_lumped(n).double(), U[:, 8], X[:, 9], U[:, 9:])
    err = lambda p: (p[:, -1, :3] - X[:, 29, :3]).norm(dim=-1).median()
    assert err(fitted) < 0.02 * err(nominal)
    assert (L_fit[:, 0] / L[:, 0] - 1).abs().median() < 0.01


def test_fit_numbers_describe_the_vehicle_exactly(nb, data):
    L = data["L"].double()
    torch.testing.assert_close(nb.complete(nb.fit_logs(L)), L, atol=1e-6, rtol=1e-6)


def test_pose_errors(nb):
    a = torch.zeros(1, 3, 18, dtype=torch.float64)
    a[..., [6, 10, 14]] = 1
    b = a.clone()
    b[0, 0, :3] = torch.tensor([3., 4, 0])
    b[0, 1, 6:15] = torch.tensor([0., 1, 0, -1, 0, 0, 0, 0, 1])     # 90 degrees about z
    b[0, 2, [10, 14]] = -1                                          # 180 degrees about x
    pos, ang = nb.pose_errors(b, a)
    torch.testing.assert_close(pos, torch.tensor([[5., 0, 0]], dtype=torch.float64))
    torch.testing.assert_close(ang, torch.tensor([[0., 90, 180]], dtype=torch.float64))


def test_bootstrap(nb):
    dom = torch.arange(50).repeat_interleave(10)
    e = torch.rand(500, generator=torch.Generator().manual_seed(0)) + 1
    lo, hi = nb.bootstrap(e, dom)
    assert lo < nb.rmse(e) < hi
    lo, hi = nb.bootstrap(2 * e, dom, e)
    assert lo == pytest.approx(2) and hi == pytest.approx(2)
