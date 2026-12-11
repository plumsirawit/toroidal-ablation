"""D0 mathematical correctness tests for Phase II Branch D.

Acceptance criteria follow PHASE2_BRANCH_D.md section 3.1. Monte Carlo checks use
20,000 draws from fixed seeds and require |difference| <= max(5 SE, 0.005) for moments
and a Kolmogorov-Smirnov distance <= 0.02 for radial laws.
"""

import math
import unittest

import mpmath as mp
import numpy as np
import torch

from toroidal.phase2.d import kernels as K
from toroidal.phase2.d.diffusion import SCHEDULE, Diffusion
from toroidal.phase2.d.groups import F64, ProductGroup, qangle_axis, qexp, qinv, qmul


DRAWS = 20000
TEST_TIMES = (0.001, 0.01, 0.1, 0.5, 1.0)


def generator(seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def moment_ok(sample, expected):
    se = float(sample.std()) / math.sqrt(len(sample))
    return abs(float(sample.mean()) - expected) <= max(5 * se, 0.005), float(sample.mean()), se


def ks_distance(sample, cdf):
    x = np.sort(np.asarray(sample, dtype=np.float64))
    f = cdf(x)
    n = len(x)
    return max(np.max(np.arange(1, n + 1) / n - f), np.max(f - np.arange(n) / n))


def su2_reference(theta, t):
    """High-precision log K_t(theta) and score from the character series."""
    mp.mp.dps = 60 + int(math.pi ** 2 / (2 * t) / math.log(10)) + 20
    theta, tt = mp.mpf(theta), mp.mpf(t)
    terms = int(math.sqrt(2 * (math.pi ** 2 / (2 * t) + 120) / t)) + 20
    k = dk = mp.mpf(0)
    s, c = mp.sin(theta), mp.cos(theta)
    for j in range(terms):
        e = (j + 1) * mp.exp(-j * (j + 2) * tt / 2)
        a = (j + 1) * theta
        k += e * mp.sin(a) / s
        dk += e * ((j + 1) * mp.cos(a) * s - mp.sin(a) * c) / s ** 2
    return float(mp.log(k)), float(dk / k)


class Quaternions(unittest.TestCase):
    def test_group_axioms_and_exp(self):
        g = generator(1)
        q = torch.randn(64, 4, dtype=F64, generator=g)
        q = q / q.norm(dim=-1, keepdim=True)
        r = torch.randn(64, 4, dtype=F64, generator=g)
        r = r / r.norm(dim=-1, keepdim=True)
        s = torch.randn(64, 4, dtype=F64, generator=g)
        s = s / s.norm(dim=-1, keepdim=True)
        identity = torch.tensor([1.0, 0, 0, 0], dtype=F64)
        torch.testing.assert_close(qmul(qmul(q, r), s), qmul(q, qmul(r, s)), rtol=0, atol=1e-14)
        torch.testing.assert_close(qmul(q, qinv(q)), identity.expand_as(q), rtol=0, atol=1e-14)
        torch.testing.assert_close(qmul(identity.expand_as(q), q), q, rtol=0, atol=0)
        # i * j = k with the standard Hamilton convention; bracket [i, j] = 2k
        i, j, k = (torch.eye(4, dtype=F64)[n] for n in (1, 2, 3))
        torch.testing.assert_close(qmul(i, j), k)
        torch.testing.assert_close(qmul(i, j) - qmul(j, i), 2 * k)
        # exp: one-parameter subgroup, unit speed, zero limit
        eta = torch.randn(64, 3, dtype=F64, generator=g)
        torch.testing.assert_close(qmul(qexp(0.3 * eta), qexp(0.5 * eta)), qexp(0.8 * eta), rtol=0, atol=1e-14)
        torch.testing.assert_close(qexp(torch.zeros(3, dtype=F64)), identity)
        tiny = torch.tensor([1e-9, -2e-9, 3e-9], dtype=F64)
        torch.testing.assert_close(qexp(tiny), torch.cat([torch.ones(1, dtype=F64), tiny]), rtol=0, atol=1e-17)
        unit = eta[:1] / eta[:1].norm()
        h = 1e-6
        speed = (qexp(h * unit) - qexp(-h * unit)).norm() / (2 * h)
        self.assertAlmostEqual(float(speed), 1.0, places=9)
        # exp(pi n) = -1 is distinct from the identity: SU(2) is not quotiented by sign
        torch.testing.assert_close(qexp(math.pi * unit)[0], -identity, rtol=0, atol=1e-15)
        theta, _ = qangle_axis(-identity)
        self.assertAlmostEqual(float(theta), math.pi)

    def test_right_multiplication_convention(self):
        group = ProductGroup("Q3")
        g = generator(2)
        q = torch.randn(8, 4, dtype=F64, generator=g)
        q = q / q.norm(dim=-1, keepdim=True)
        v = 0.4 * torch.randn(8, 3, dtype=F64, generator=g)
        right, _ = group.right_apply(q, v)
        torch.testing.assert_close(right, qmul(q, qexp(v)), rtol=0, atol=1e-15)
        self.assertGreater(float((right - qmul(qexp(v), q)).abs().max()), 1e-3)

    def test_product_layout_and_features(self):
        group = ProductGroup("M04")
        self.assertEqual((group.intrinsic_dim, group.storage_dim, group.feature_dim), (12, 12, 16))
        q12 = ProductGroup("Q12")
        self.assertEqual((q12.intrinsic_dim, q12.storage_dim, q12.feature_dim), (12, 16, 16))
        t12 = ProductGroup("T12")
        self.assertEqual(t12.feature_dim, 24)
        g = generator(3)
        x = torch.cat([torch.randn(5, 8, dtype=F64, generator=g), torch.rand(5, 4, dtype=F64, generator=g)], -1)
        shifted = x.clone()
        shifted[:, 8:] += torch.tensor([1.0, -2.0, 3.0, 5.0], dtype=F64)
        torch.testing.assert_close(group.features(x), group.features(shifted), rtol=0, atol=1e-13)
        # circle features have unit local derivative norm in turns
        v = torch.tensor([[0.3]], dtype=F64)
        t1 = ProductGroup("T3")
        h = 1e-6
        e = torch.zeros(1, 3, dtype=F64)
        e[0, 0] = h
        base = torch.cat([v, torch.zeros(1, 2, dtype=F64)], -1)
        speed = (t1.features(base + e) - t1.features(base - e)).norm() / (2 * h)
        self.assertAlmostEqual(float(speed), 1.0, places=8)


class Kernels(unittest.TestCase):
    def test_su2_kernel_against_high_precision(self):
        worst_log, worst_score = 0.0, 0.0
        for t in (0.01, 0.08, 0.5, 0.99, 1.01, 10.0):
            for theta in (1e-7, 1e-3, 0.3, 1.2, math.pi / 2, 2.0, 3.0, math.pi - 1e-3):
                lk, sc = K.su2_log_kernel_and_score(torch.tensor(theta, dtype=F64), torch.tensor(t, dtype=F64))
                rl, rs = su2_reference(theta, t)
                worst_log = max(worst_log, abs(float(lk) - rl) / max(1.0, abs(rl)))
                worst_score = max(worst_score, abs(float(sc) - rs) / (1e-4 + 1e-3 * abs(rs)))
        self.assertLess(worst_log, 1e-10)
        self.assertLess(worst_score, 1.0)

    def test_su2_endpoints_and_positivity(self):
        for t in (0.01, 0.3, 1.0, 5.0, 10.0):
            _, sc = K.su2_log_kernel_and_score(torch.tensor([0.0, math.pi], dtype=F64), torch.tensor(t, dtype=F64))
            self.assertLess(float(sc.abs().max()), 1e-12)
            theta = torch.linspace(0, math.pi, 2001, dtype=F64)
            lk, sc = K.su2_log_kernel_and_score(theta, torch.tensor(t, dtype=F64))
            self.assertTrue(bool(torch.isfinite(lk).all() and torch.isfinite(sc).all()))
        # regimes agree on both sides of the switches (theta = pi/2 and t = 1)
        a = K.su2_log_kernel_and_score(torch.tensor([math.pi / 2 - 1e-12, math.pi / 2 + 1e-12], dtype=F64),
                                       torch.tensor(0.4, dtype=F64))
        self.assertLess(float((a[0][0] - a[0][1]).abs()), 1e-9)
        self.assertLess(float((a[1][0] - a[1][1]).abs()), 1e-8)
        theta = torch.linspace(0.01, math.pi - 0.01, 50, dtype=F64)
        lo = K.su2_log_kernel_and_score(theta, torch.tensor(1.0, dtype=F64))
        hi = K._su2_character(theta, torch.full_like(theta, 1.0))
        torch.testing.assert_close(lo[0], hi[0], rtol=0, atol=1e-12)
        torch.testing.assert_close(lo[1], hi[1], rtol=0, atol=1e-10)

    def test_su2_left_trivialized_score_finite_differences(self):
        diffusion = Diffusion("Q3")
        g = generator(4)
        worst = 0.0
        for t_u in (0.003, 0.02, 0.1, 0.5):
            u = torch.full((32,), t_u, dtype=F64)
            q0 = torch.randn(32, 4, dtype=F64, generator=g)
            q0 = q0 / q0.norm(dim=-1, keepdim=True)
            t = SCHEDULE.su2_rate * t_u
            # well-resolved points: angle within the bulk of the law
            theta = (0.2 + 2.6 * torch.rand(32, dtype=F64, generator=g)) * min(1.0, math.sqrt(t))
            axis = torch.randn(32, 3, dtype=F64, generator=g)
            axis = axis / axis.norm(dim=-1, keepdim=True)
            qu = qmul(q0, torch.cat([torch.cos(theta)[:, None], torch.sin(theta)[:, None] * axis], -1))
            score = diffusion.conditional_score(q0, qu, u)
            h = 1e-6
            for e in torch.eye(3, dtype=F64):
                plus = qmul(qu, qexp(h * e).expand(32, 4))
                minus = qmul(qu, qexp(-h * e).expand(32, 4))
                def logk(q):
                    th, _ = qangle_axis(qmul(qinv(q0), q))
                    return K.su2_log_kernel_and_score(th, torch.full_like(th, t))[0]
                fd = (logk(plus) - logk(minus)) / (2 * h)
                target = score @ e
                worst = max(worst, float(((fd - target).abs() / (1e-4 + 1e-3 * target.abs())).max()))
        self.assertLess(worst, 1.0)

    def test_torus_kernel_representations_and_invariance(self):
        for t in (0.0006, 0.005, 0.06, 0.6):
            delta = torch.linspace(-0.5, 0.49, 999, dtype=F64)
            lk, sc = K.torus_log_kernel_and_score(delta, torch.tensor(t, dtype=F64))
            kf, dkf = K.torus_fourier_kernel_and_derivative(delta, torch.tensor(t, dtype=F64))
            bulk = kf > 1e-6
            torch.testing.assert_close(lk.exp()[bulk], kf[bulk], rtol=1e-9, atol=1e-13)
            torch.testing.assert_close(sc[bulk], (dkf / kf)[bulk], rtol=1e-7, atol=1e-7)
            # normalization over one period
            grid = torch.linspace(-0.5, 0.5, 200001, dtype=F64)[:-1]
            mass = float(K.torus_log_kernel_and_score(grid, torch.tensor(t, dtype=F64))[0].exp().mean())
            self.assertLess(abs(mass - 1.0), 1e-6)
            # finite differences of log K
            h = 1e-6
            d = torch.linspace(-0.45, 0.45, 37, dtype=F64)
            fd = (K.torus_log_kernel_and_score(d + h, torch.tensor(t, dtype=F64))[0]
                  - K.torus_log_kernel_and_score(d - h, torch.tensor(t, dtype=F64))[0]) / (2 * h)
            target = K.torus_log_kernel_and_score(d, torch.tensor(t, dtype=F64))[1]
            self.assertLess(float(((fd - target).abs() / (1e-4 + 1e-3 * target.abs())).max()), 1.0)
        # conditional score is invariant under integer shifts of either argument
        diffusion = Diffusion("T3")
        g = generator(5)
        v0, vu = torch.rand(16, 3, dtype=F64, generator=g), torch.rand(16, 3, dtype=F64, generator=g)
        u = torch.full((16,), 0.3, dtype=F64)
        base = diffusion.conditional_score(v0, vu, u)
        shifted = diffusion.conditional_score(v0 + 3.0, vu - 2.0, u)
        torch.testing.assert_close(base, shifted, rtol=0, atol=1e-12)

    def test_radial_tables_whole_grid(self):
        diffusion = Diffusion("Q3")
        table = diffusion.table
        self.assertLess(table.integration_error(), 1e-6)
        worst_nodes = worst_off = 0.0
        off = np.linspace(0.0, math.pi, 4 * 4097)
        for i, t in enumerate(table.times):
            terms = K.su2_character_terms_needed(t)
            worst_nodes = max(worst_nodes, np.abs(table.cdf[i] - K.su2_character_cdf(table.theta, t, terms)).max())
            interp = np.interp(off, table.theta, table.cdf[i])
            worst_off = max(worst_off, np.abs(interp - K.su2_character_cdf(off, t, terms)).max())
        self.assertLess(worst_nodes, 1e-10)
        self.assertLess(worst_off, 1e-4)
        # independent high-precision quadrature at selected rows and angles
        mp.mp.dps = 30
        for t in (table.times[0], table.times[40], table.times[-1]):
            for theta in (0.05, 0.4, 1.5, 3.0):
                f = lambda x: (2 / mp.pi) * mp.sin(x) ** 2 * mp.e ** float(K.su2_log_kernel_and_score(
                    torch.tensor(float(x), dtype=F64), torch.tensor(float(t), dtype=F64))[0])
                reference = float(mp.quad(f, [0, min(theta, 3 * math.sqrt(t)), theta]))
                self.assertLess(abs(np.interp(theta, table.theta, table.cdf[list(table.times).index(t)]) - reference), 1e-4)

    def test_terminal_prior_bounds(self):
        for name in ("T12", "M04", "M08", "Q12", "T3", "Q3"):
            bounds = Diffusion(name).prior_bounds()
            self.assertLessEqual(bounds["compact_total_tv_bound"], 1e-3)
        x0 = torch.full((1, 12), 3.0, dtype=F64)
        kl = K.ou_conditional_kl(x0, torch.tensor(1.0, dtype=F64), SCHEDULE.ou_rate)
        self.assertLess(float(kl) / 12, 1e-3)


class ForwardLaws(unittest.TestCase):
    def test_su2_heat_law_moments_and_radial_ks(self):
        g = generator(6)
        for u in TEST_TIMES:
            t = SCHEDULE.su2_rate * u
            table = K.RadialTable([t])
            theta = table.sample(torch.zeros(DRAWS, dtype=torch.long), torch.rand(DRAWS, dtype=F64, generator=g))
            for j in (1, 2):
                chi = torch.sin((j + 1) * theta) / torch.sin(theta)
                chi = torch.where(theta < 1e-12, torch.full_like(theta, j + 1.0), chi)
                ok, mean, se = moment_ok((chi / (j + 1)).numpy(), K.su2_character_moment(j, t))
                self.assertTrue(ok, f"u={u} j={j} mean={mean} expected={K.su2_character_moment(j, t)} se={se}")
            terms = K.su2_character_terms_needed(t)
            self.assertLess(ks_distance(theta.numpy(), lambda x: K.su2_character_cdf(x, t, terms)), 0.02)

    def test_su2_forward_axis_and_semigroup(self):
        diffusion = Diffusion("Q3")
        g = generator(7)
        identity = diffusion.group.identity((DRAWS,))
        j1, j2 = 40, 90
        n1, u1 = diffusion.draw_noise(DRAWS, g)
        q1, _, _ = diffusion.forward(identity, torch.full((DRAWS,), j1, dtype=torch.long), n1, u1)
        n2, u2 = diffusion.draw_noise(DRAWS, g)
        q2, _, _ = diffusion.forward(q1, torch.full((DRAWS,), j2, dtype=torch.long), n2, u2)
        t = SCHEDULE.su2_rate * float(diffusion.u[j1] + diffusion.u[j2])
        theta, axis = qangle_axis(q2)
        for j in (1, 2):
            chi = torch.sin((j + 1) * theta) / torch.sin(theta) / (j + 1)
            ok, mean, se = moment_ok(chi.numpy(), K.su2_character_moment(j, t))
            self.assertTrue(ok, f"semigroup j={j} mean={mean}")
        # uniform axis: mean zero and covariance I/3
        for c in range(3):
            ok, mean, se = moment_ok(axis[:, c].numpy(), 0.0)
            self.assertTrue(ok)
            ok, mean, se = moment_ok((axis[:, c] ** 2).numpy(), 1 / 3)
            self.assertTrue(ok)
        # quaternion sign: at large time the law approaches Haar, so w has mean ~0 and q, -q both occur
        self.assertTrue(bool((q2[:, 0] < 0).any() and (q2[:, 0] > 0).any()))

    def test_su2_small_increment_random_walk(self):
        g = generator(8)
        diffusion = Diffusion("Q3")
        for u in (0.01, 0.1):
            t = SCHEDULE.su2_rate * u
            steps = 400
            q = diffusion.group.identity((DRAWS,))
            for _ in range(steps):
                xi = torch.randn(DRAWS, 3, dtype=F64, generator=g)
                q, _ = diffusion.group.right_apply(q, math.sqrt(t / steps) * xi)
            theta, _ = qangle_axis(q)
            for j in (1, 2):
                chi = torch.sin((j + 1) * theta) / torch.sin(theta) / (j + 1)
                ok, mean, se = moment_ok(chi.numpy(), K.su2_character_moment(j, t))
                self.assertTrue(ok, f"random walk u={u} j={j} mean={mean} expected={K.su2_character_moment(j, t)}")

    def test_torus_and_ou_marginals_and_semigroup(self):
        g = generator(9)
        for name in ("T3", "R3"):
            diffusion = Diffusion(name)
            x0 = diffusion.group.identity((DRAWS,))
            x0[:, 0] = 0.25 if name == "T3" else 1.5
            for j in (0, 6, 40, 128, 256):
                n, uu = diffusion.draw_noise(DRAWS, g)
                xu, _, u = diffusion.forward(x0, torch.full((DRAWS,), j, dtype=torch.long), n, uu)
                uval = float(u[0])
                if name == "T3":
                    t = SCHEDULE.torus_rate * uval
                    expected = math.exp(-2 * math.pi ** 2 * t)   # E cos(2 pi (v - v0))
                    ok, mean, se = moment_ok(torch.cos(2 * math.pi * (xu[:, 0] - 0.25)).numpy(), expected)
                else:
                    m = math.exp(-SCHEDULE.ou_rate * uval / 2)
                    ok, mean, se = moment_ok(xu[:, 0].numpy(), m * 1.5)
                    ok2, _, _ = moment_ok((xu[:, 0] ** 2).numpy(), (m * 1.5) ** 2 + 1 - math.exp(-SCHEDULE.ou_rate * uval))
                    self.assertTrue(ok2)
                self.assertTrue(ok, f"{name} j={j} mean={mean}")
            # composing exact transitions reproduces the marginal (semigroup)
            n1, uu1 = diffusion.draw_noise(DRAWS, g)
            mid, _, _ = diffusion.forward(x0, torch.full((DRAWS,), 30, dtype=torch.long), n1, uu1)
            if name == "T3":
                n2, uu2 = diffusion.draw_noise(DRAWS, g)
                end, _, _ = diffusion.forward(mid, torch.full((DRAWS,), 50, dtype=torch.long), n2, uu2)
                t = SCHEDULE.torus_rate * float(diffusion.u[30] + diffusion.u[50])
                ok, mean, se = moment_ok(torch.cos(2 * math.pi * (end[:, 0] - 0.25)).numpy(),
                                         math.exp(-2 * math.pi ** 2 * t))
                self.assertTrue(ok)

    def test_scaled_targets_match_conditional_scores(self):
        g = generator(10)
        for name in ("R3", "T3", "Q3", "M04", "Q12"):
            diffusion = Diffusion(name)
            g0 = diffusion.prior(256, g)
            index = torch.randint(0, 257, (256,), generator=g)
            n, uu = diffusion.draw_noise(256, g)
            gu, target, u = diffusion.forward(g0, index, n, uu)
            diffusion.group.validate(gu)
            recomputed = diffusion.sqrt_weights(u) * diffusion.conditional_score(g0, gu, u)
            torch.testing.assert_close(target, recomputed, rtol=1e-6, atol=1e-8)
            self.assertEqual(target.shape, (256, diffusion.group.intrinsic_dim))
        # Euclidean scaled target is exactly -xi
        diffusion = Diffusion("R3")
        g0 = diffusion.prior(64, g)
        n, uu = diffusion.draw_noise(64, g)
        _, target, _ = diffusion.forward(g0, torch.randint(0, 257, (64,), generator=g), n, uu)
        torch.testing.assert_close(target, -n, rtol=1e-12, atol=1e-12)


class Reverse(unittest.TestCase):
    def test_ou_reverse_drift_sign_with_exact_gaussian_score(self):
        """Data N(mu, s^2): the exact marginal is N(m mu, m^2 s^2 + sigma^2)."""
        diffusion = Diffusion("R3")
        mu, s2 = torch.tensor([1.0, -0.5, 2.0], dtype=F64), 0.09

        def score(x, u):
            m = math.exp(-SCHEDULE.ou_rate * u / 2)
            var = m * m * s2 + (1 - math.exp(-SCHEDULE.ou_rate * u))
            return -(x - m * mu) / var

        x, _ = diffusion.sample(score, DRAWS, 256, generator(11))
        m = math.exp(-SCHEDULE.ou_rate * SCHEDULE.epsilon / 2)
        var = m * m * s2 + (1 - math.exp(-SCHEDULE.ou_rate * SCHEDULE.epsilon))
        torch.testing.assert_close(x.mean(0), m * mu, rtol=0, atol=0.02)
        torch.testing.assert_close(x.var(0), torch.full((3,), var, dtype=F64), rtol=0.1, atol=0)
        # flipping the score sign must fail visibly
        bad, _ = diffusion.sample(lambda x, u: -score(x, u), 4000, 256, generator(12))
        self.assertGreater(float((bad.mean(0) - m * mu).abs().max()), 0.2)

    def test_compact_reverse_from_heat_kernel_target(self):
        """A point mass evolved to tau: the exact marginal score transports Haar back to K_{tau+a eps}."""
        for name in ("T3", "Q3"):
            diffusion = Diffusion(name)
            tau = 0.005 if name == "T3" else 0.08
            rate = SCHEDULE.torus_rate if name == "T3" else SCHEDULE.su2_rate
            center = diffusion.group.identity((1,))

            def score(g, u):
                time = torch.full((g.shape[0],), tau + rate * u, dtype=F64)
                if name == "T3":
                    return K.torus_log_kernel_and_score(K.wrap_centered(g), time[:, None].expand_as(g))[1]
                theta, axis = qangle_axis(g)
                return K.su2_log_kernel_and_score(theta, time)[1][:, None] * axis

            x, _ = diffusion.sample(score, DRAWS, 256, generator(13))
            t = tau + rate * SCHEDULE.epsilon
            if name == "T3":
                ok, mean, se = moment_ok(torch.cos(2 * math.pi * x[:, 0]).numpy(), math.exp(-2 * math.pi ** 2 * t))
            else:
                theta, _ = qangle_axis(x)
                ok, mean, se = moment_ok((torch.sin(2 * theta) / torch.sin(theta) / 2).numpy(),
                                         K.su2_character_moment(1, t))
            self.assertTrue(ok, f"{name} reverse mean={mean}")


class Replay(unittest.TestCase):
    def test_exact_resume_cpu_and_cuda(self):
        import json
        import tempfile
        from pathlib import Path
        from toroidal.phase2.d import d0
        config = {**json.loads(d0.CONFIG.read_text()), "evaluation_bank": 512, "bandwidth_reference": 256}
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        quiet = lambda *args: None
        for device in devices:
            for geometry in ("T3", "Q3"):
                with tempfile.TemporaryDirectory() as folder:
                    root = Path(folder)
                    straight, _, _ = d0.train(root / "a", config, geometry, 1, device, steps=40,
                                              milestones=[0, 20, 40], log=quiet)
                    d0.train(root / "b", config, geometry, 1, device, steps=20, milestones=[0, 20], log=quiet)
                    resumed, _, _ = d0.train(root / "b", config, geometry, 1, device, steps=40,
                                             milestones=[0, 20, 40], log=quiet)
                    for a, b in zip(straight.model.state_dict().values(), resumed.model.state_dict().values()):
                        self.assertTrue(torch.equal(a, b), f"{device} {geometry} weights differ after resume")
                    for name in straight.generators:
                        self.assertTrue(torch.equal(straight.generators[name].get_state(),
                                                    resumed.generators[name].get_state()))
                    index = [json.loads(line) for line in (root / "b/runs" / f"{geometry}-s1/index.jsonl").open()]
                    for row in index:
                        self.assertEqual(row["sha256"], d0.file_hash(root / "b/runs" / f"{geometry}-s1" / row["path"]))


class D1Pipeline(unittest.TestCase):
    def test_data_split_and_test_lock(self):
        from toroidal.phase2.d.data import Dataset, TestLocked
        data = Dataset("mnist")
        self.assertEqual(len(np.intersect1d(data.indices["train"], data.indices["validation"])), 0)
        self.assertEqual(len(data.indices["train"]) + len(data.indices["validation"]), 60000)
        self.assertEqual(sorted(np.bincount(data.split("validation")[1])) [0] > 0, True)
        with self.assertRaises(TestLocked):
            data.split("test")
        with self.assertRaises(TestLocked):
            data.unlock_test(False)

    def test_autoencoder_group_map_and_parameter_rules(self):
        from toroidal.phase2.d.autoencoder import algebra_to_group, build_autoencoder, count
        for name in ("E12", "M04", "M08", "T12", "Q12"):
            group = ProductGroup(name)
            v = torch.randn(7, 12)
            from toroidal.phase2.d.d1 import canonical
            group.validate(canonical(group, algebra_to_group(group, v).double()))
            ae = build_autoencoder(name, 3)
            self.assertEqual(ae(torch.rand(2, 1, 28, 28)).shape, (2, 1, 28, 28))
            self.assertLess(abs(count(ae) - count(build_autoencoder("E12", 3))) / count(build_autoencoder("E12", 3)), 0.05)
        # torus codes: integer shifts of encoder output do not change the decoded image
        ae = build_autoencoder("T12", 4)
        g = torch.rand(3, 12)
        torch.testing.assert_close(ae.decode(g), ae.decode(g + 2.0), rtol=0, atol=1e-5)

    def test_standardization_inverse_and_exact_resume(self):
        import json
        import tempfile
        from pathlib import Path
        from toroidal.phase2.d import d1
        config = json.loads(d1.CONFIG.read_text())
        config["autoencoder"] = {**config["autoencoder"], "milestones": [0, 10, 20], "validate_every": 10}
        config["score"] = {**config["score"], "milestones": [0, 10, 20], "log_every": 10, "kid_milestones": [20]}
        overrides = {"autoencoder_steps": 20, "score_steps": 20, "kid_milestones": [20]}
        quiet = lambda *args: None
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            space = d1.load_evaluator(d1.Path("/tmp/toroidal-ablation-spongn/phase2d/d1"), "mnist", "cpu")
            straight = d1.Pipeline(root / "a", config, "mnist", "M04", 0, "cpu", overrides)
            straight.run(space, quiet)
            short = {**overrides, "autoencoder_steps": 10}
            partial = d1.Pipeline(root / "b", config, "mnist", "M04", 0, "cpu", short)
            partial.train_autoencoder(d1.Dataset("mnist"), quiet)
            resumed = d1.Pipeline(root / "b", config, "mnist", "M04", 0, "cpu", overrides)
            resumed.run(space, quiet)
            for name in ("ae-000020.pt", "score-000020.pt"):
                a = torch.load(root / "a/runs/mnist-M04-s0" / name, weights_only=False)["model"]
                b = torch.load(root / "b/runs/mnist-M04-s0" / name, weights_only=False)["model"]
                for key in a:
                    self.assertTrue(torch.equal(a[key], b[key]), f"{name} {key} differs after resume")
            codes = torch.load(root / "a/runs/mnist-M04-s0/codes.pt", weights_only=False)
            mask = codes["euclidean_mask"]
            self.assertTrue(bool(mask[:8].all()) and not bool(mask[8:].any()))
            raw = straight.unstandardize(codes, codes["train"])
            torch.testing.assert_close(((raw - codes["mean"]) / codes["sd"])[:, mask], codes["train"][:, mask])
            self.assertLess(float(codes["train"][:, mask].mean(0).abs().max()), 1e-6)


class D1Statistics(unittest.TestCase):
    def test_contrast_labels_and_intervals(self):
        import json
        from scipy import stats
        from toroidal.phase2.d import d1, d1_eval
        config = json.loads(d1.CONFIG.read_text())
        self.assertEqual(d1_eval.classify(0.006, 0.02, 0.005), "practical gain supported")
        self.assertEqual(d1_eval.classify(-0.03, -0.001, 0.005), "harm supported")
        self.assertEqual(d1_eval.classify(-0.002, 0.004, 0.005), "practical gain excluded")
        self.assertEqual(d1_eval.classify(-0.01, 0.02, 0.005), "inconclusive")
        rng = np.random.default_rng(0)
        rows = []
        for dataset in config["datasets"]:
            for seed in range(8):
                base = 0.05 + 0.01 * rng.standard_normal()
                for geometry in config["geometries"]:
                    shift = {"E12": 0.0, "M04": 0.02, "M08": 0.0, "T12": -0.03, "Q12": 0.0}[geometry]
                    value = base - shift + 0.001 * rng.standard_normal()
                    rows.append({"dataset": dataset, "geometry": geometry, "seed": seed,
                                 "endpoints": {"terminal": {"kid_mean": value}}})
        out = {(c["dataset"], c["candidate"]): c for c in d1_eval.contrasts(rows, config, "terminal", replicates=2000)}
        self.assertEqual(len(out), 8)
        self.assertEqual(out["mnist", "M04"]["outcome"], "practical gain supported")
        self.assertEqual(out["mnist", "T12"]["outcome"], "harm supported")
        c = out["mnist", "M08"]
        gains = np.array(list(c["per_seed"].values()))
        half = stats.t.ppf(1 - 0.05 / 16, 7) * gains.std(ddof=1) / math.sqrt(8)
        self.assertAlmostEqual(c["simultaneous_95"][1] - c["mean_gain"], half, places=12)


if __name__ == "__main__":
    unittest.main()
