// warmstartの有無はカーネル生成時に決まるので、createの直前にsetenvする(Usage: test_solver_warmstart <model.xml> [tol] [steps] [iters] [perturb_scale])
#include "test_utils.h"
#include <chrono>
#include <random>
#include <vector>

static const int B = 8;

struct Run { std::vector<float> q, v; bool finite = true; double ms = 0; };

static Run run_sim(const MjmlxModel* model, int steps, int iters, int ws, bool gpu, const std::vector<float>& q0, const std::vector<float>& v0, unsigned seed) {
    setenv("MJMLX_SOLVER_WARMSTART", ws ? "1" : "0", 1);
    auto info = mjmlx_model_info(model);
    int nq = info.nq, nv = info.nv, nu = info.nu;
    MjmlxBatchedConfig c = {};
    c.num_envs = B; c.use_gpu = gpu; c.integrator = MJMLX_INTEGRATOR_EULER; c.solver_iterations = iters;
    auto* sim = mjmlx_batched_create(model, &c);
    mjmlx_batched_set_state(sim, q0.data(), v0.data());
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<float> ctrl(B * nu), q(B * nq), v(B * nv);
    Run r;
    auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < steps; t++) {
        if (t == 3) { mjmlx_batched_eval_state(sim); t0 = std::chrono::steady_clock::now(); }  // 最初の数stepはシェーダコンパイルを含むので時間から除く
        for (int e = 0; e < B / 2; e++) for (int j = 0; j < nu; j++) { ctrl[e * nu + j] = 0.1f * u(rng); ctrl[(e + B / 2) * nu + j] = ctrl[e * nu + j]; }
        mjmlx_batched_step(sim, nu ? ctrl.data() : nullptr);
    }
    int a, b;
    mjmlx_batched_get_state(sim, q.data(), v.data(), &a, &b);
    r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    for (float x : q) r.finite &= std::isfinite(x);
    for (float x : v) r.finite &= std::isfinite(x);
    r.q = q; r.v = v;
    mjmlx_batched_free(sim);
    return r;
}

static double maxdiff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0;
    for (size_t i = 0; i < a.size(); i++) { if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY; m = std::max(m, std::fabs((double)a[i] - b[i])); }
    return m;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s model.xml [tol] [steps] [iters]\n", argv[0]); return 2; }
    double tol = argc > 2 ? atof(argv[2]) : 5e-2;
    int steps = argc > 3 ? atoi(argv[3]) : 200;
    int iters = argc > 4 ? atoi(argv[4]) : 2;
    float pscale = argc > 5 ? (float)atof(argv[5]) : 1.f;
    printf("=== test_solver_warmstart (%s, steps=%d, iters=%d) ===\n", argv[1], steps, iters);
    auto* model = mjmlx_load_model(argv[1]);
    if (!model) { fprintf(stderr, "FAIL: load\n"); return 1; }
    auto info = mjmlx_model_info(model);
    int nq = info.nq, nv = info.nv;

    // 初期状態: reset後に小さな摂動。env i と i+B/2 は同一(決定性チェック)。
    MjmlxBatchedConfig c = {}; c.num_envs = B; c.use_gpu = 0; c.integrator = MJMLX_INTEGRATOR_EULER;
    auto* tmp = mjmlx_batched_create(model, &c);
    std::vector<int> mask(B, 1);
    mjmlx_batched_reset(tmp, mask.data());
    std::vector<float> q0(B * nq), v0(B * nv);
    int a, b;
    mjmlx_batched_get_state(tmp, q0.data(), v0.data(), &a, &b);
    mjmlx_batched_free(tmp);
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for (int e = 0; e < B / 2; e++) {
        for (int j = 0; j < nq; j++) if (j < 3 || j >= 7) q0[e * nq + j] += 0.01f * pscale * u(rng);
        for (int j = 0; j < nv; j++) v0[e * nv + j] = 0.05f * pscale * u(rng);
        for (int j = 0; j < nq; j++) q0[(e + B / 2) * nq + j] = q0[e * nq + j];
        for (int j = 0; j < nv; j++) v0[(e + B / 2) * nv + j] = v0[e * nv + j];
    }

    run_sim(model, 5, iters, 0, true, q0, v0, 7);  // シェーダコンパイル・GPU起動の影響を時間比較から除く
    Run cpu = run_sim(model, steps, 0, 1, false, q0, v0, 7);   // CPU(MuJoCo C)基準
    Run w0 = run_sim(model, steps, iters, 0, true, q0, v0, 7);
    Run w1 = run_sim(model, steps, iters, 1, true, q0, v0, 7);
    Run w1b = run_sim(model, steps, iters, 1, true, q0, v0, 7);
    Run f1 = run_sim(model, steps, 0, 1, true, q0, v0, 7);     // XML既定の反復数

    double e1 = maxdiff(w1.q, cpu.q), e0 = maxdiff(w0.q, cpu.q), ef = maxdiff(f1.q, cpu.q);
    double det = 0;
    for (int e = 0; e < B / 2; e++) for (int j = 0; j < nq; j++) det = std::max(det, (double)std::fabs(w1.q[e * nq + j] - w1.q[(e + B / 2) * nq + j]));
    double rep = maxdiff(w1.q, w1b.q);
    printf("qpos vs CPU: iters=%d warm=%.3e nowarm=%.3e | XML既定iters warm=%.3e\n", iters, e1, e0, ef);
    printf("determinism(同一env)=%.3e  rerun差=%.3e  time(ms): warm=%.1f nowarm=%.1f\n", det, rep, w1.ms, w0.ms);

    TEST_BEGIN("warmstart_finite");
    CHECK(w1.finite && f1.finite && w0.finite, "GPU state has NaN/Inf");
    TEST_END();

    TEST_BEGIN("warmstart_vs_cpu");
    CHECK_LT(e1, tol, "warmstart有(少反復)のqposがCPUから離れすぎ");
    CHECK_LT(ef, tol, "warmstart有(XML既定反復)のqposがCPUから離れすぎ");
    TEST_END();

    TEST_BEGIN("warmstart_not_worse_than_cold");
    CHECK(e1 <= 1.5 * e0 + 1e-3, "warmstartで収束が悪化(同反復数でCPUとの差が増えた)");
    TEST_END();

    TEST_BEGIN("warmstart_time_not_much_slower");
    CHECK(w1.ms <= 1.5 * w0.ms + 50, "warmstartで1step当たりの時間が大きく悪化");
    TEST_END();

    TEST_BEGIN("warmstart_determinism");
    CHECK_LT(det, 1e-5, "同一envが分岐");
    CHECK_LT(rep, 1e-6, "同条件の再実行が一致しない");
    TEST_END();

    TEST_EXIT();
}
