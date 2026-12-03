// --toggle 1: 等式のactiveを途中stepで切り替える(env別に別タイミング。env0は切替なし)。MuJoCo Cはd->eq_activeを同じstepで変更し、GPUはmjmlx_batched_set_eq_activeで変更して比較する。
//   各envは flip_a で現在の状態を反転、flip_b で再度反転する(MJCFのactiveが初期値)。--min-effect は toggleなしのMuJoCo Cとの差の下限になる。
// --min-effect は、等式を無効化したMuJoCo Cとの差の下限(GPUが拘束を無視していないことの確認)。active=falseのモデルでは0にする。
#include "test_utils.h"
#include <algorithm>
#include <random>

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "Usage: test_equality_gpu <model.xml> [--steps N] [--tol-q x] [--tol-v x] [--min-effect x] [--perturb s]\n"); return 1; }
    int steps = 300;
    bool toggle = false;
    double ctrl_val = 0, tol_q = 1e-2, tol_v = 5e-2, min_effect = 0, perturb = 0.15;
    for (int i = 2; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--steps") steps = atoi(argv[i + 1]);
        else if (a == "--tol-q") tol_q = atof(argv[i + 1]);
        else if (a == "--tol-v") tol_v = atof(argv[i + 1]);
        else if (a == "--min-effect") min_effect = atof(argv[i + 1]);
        else if (a == "--ctrl") ctrl_val = atof(argv[i + 1]);  // 全アクチュエータに一定のctrl(拘束の有無が定常状態に効くようにする)
        else if (a == "--toggle") toggle = atoi(argv[i + 1]) != 0;
        else if (a == "--perturb") perturb = atof(argv[i + 1]);
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }
    printf("=== test_equality_gpu (%s) steps=%d ===\n", argv[1], steps);
    auto* model = mjmlx_load_model(argv[1]);
    if (!model) { fprintf(stderr, "FAIL: load\n"); return 1; }
    const mjModel* m = (const mjModel*)mjmlx_get_mj_model(model);
    const int nq = m->nq, nv = m->nv, nu = m->nu, B = 4;

    // env別の初期状態: qpos0に一様ノイズを足し、free/ballのクォータニオンは正規化する。envごとに別の姿勢。
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::vector<float> q0(B * nq), v0(B * nv);
    for (int e = 0; e < B; e++) {
        for (int j = 0; j < nq; j++) q0[e * nq + j] = (float)(m->qpos0[j] + (e == 0 ? 0.0 : perturb * u(rng)));
        for (int j = 0; j < m->njnt; j++) {
            if (m->jnt_type[j] != mjJNT_FREE && m->jnt_type[j] != mjJNT_BALL) continue;
            float* qq = &q0[e * nq + m->jnt_qposadr[j] + (m->jnt_type[j] == mjJNT_FREE ? 3 : 0)];
            double n = std::sqrt((double)qq[0] * qq[0] + (double)qq[1] * qq[1] + (double)qq[2] * qq[2] + (double)qq[3] * qq[3]);
            for (int k = 0; k < 4; k++) qq[k] = (float)(qq[k] / n);
        }
        for (int j = 0; j < nv; j++) v0[e * nv + j] = (float)(0.3 * perturb * u(rng));
    }

    // MuJoCo C(等式有効 / 無効)。envごとに独立に走らせて全stepのqpos/qvelを持つ(最終stepのみ比較)。
    // envごとの切替step(<0=切替なし)。stepの先頭(mj_step/mjmlx_batched_stepの前)で反転する。
    const int flip_a[4] = {-1, 100, 50, 150};
    const int flip_b[4] = {-1, 200, 300, -1};
    auto run_cpu = [&](bool disable_eq, bool do_toggle, std::vector<double>& q, std::vector<double>& v) {
        mjModel* mm = mj_copyModel(nullptr, m);
        if (disable_eq) mm->opt.disableflags |= mjDSBL_EQUALITY;
        mjData* d = mj_makeData(mm);
        q.assign(B * nq, 0.0); v.assign(B * nv, 0.0);
        for (int e = 0; e < B; e++) {
            mj_resetData(mm, d);
            for (int j = 0; j < mm->nu; j++) d->ctrl[j] = ctrl_val;
            for (int j = 0; j < nq; j++) d->qpos[j] = q0[e * nq + j];
            for (int j = 0; j < nv; j++) d->qvel[j] = v0[e * nv + j];
            for (int t = 0; t < steps; t++) {
                if (do_toggle && (t == flip_a[e] || t == flip_b[e])) for (int k = 0; k < mm->neq; k++) d->eq_active[k] = !d->eq_active[k];
                mj_step(mm, d);
            }
            for (int j = 0; j < nq; j++) q[e * nq + j] = d->qpos[j];
            for (int j = 0; j < nv; j++) v[e * nv + j] = d->qvel[j];
        }
        mj_deleteData(d); mj_deleteModel(mm);
    };
    std::vector<double> cq, cv, nq_, nv_;
    run_cpu(false, toggle, cq, cv);
    // 比較の基準(effect用): 通常はMuJoCo Cで等式を無効にした結果、toggle時は切り替えなしの結果。
    if (toggle) run_cpu(false, false, nq_, nv_); else run_cpu(true, false, nq_, nv_);

    MjmlxBatchedConfig cg = {};
    cg.num_envs = B; cg.use_gpu = 1; cg.eq_toggle = toggle ? 1 : 0; cg.integrator = MJMLX_INTEGRATOR_EULER;
    auto* gpu = mjmlx_batched_create(model, &cg);
    std::vector<int> mask(B, 1);
    mjmlx_batched_reset(gpu, mask.data());
    mjmlx_batched_set_state(gpu, q0.data(), v0.data());
    std::vector<float> ctrl(B * std::max(nu, 1), (float)ctrl_val), gq(B * nq), gv(B * nv);
    int a, b;
    for (int t = 0; t < steps; t++) {
        if (toggle) for (int e = 0; e < B; e++) if (t == flip_a[e] || t == flip_b[e])
            for (int k = 0; k < m->neq; k++) mjmlx_batched_set_eq_active(gpu, e, k, !mjmlx_batched_get_eq_active(gpu, e, k));
        mjmlx_batched_step(gpu, nu ? ctrl.data() : nullptr);
    }
    mjmlx_batched_get_state(gpu, gq.data(), gv.data(), &a, &b);

    bool finite = true;
    double dq = 0, dv = 0, effect = 0, gpu_vs_noeq = 0;
    for (int e = 0; e < B; e++) {
        for (int j = 0; j < nq; j++) {
            finite &= std::isfinite(gq[e * nq + j]);
            dq = std::max(dq, std::fabs(gq[e * nq + j] - cq[e * nq + j]));
            effect = std::max(effect, std::fabs(cq[e * nq + j] - nq_[e * nq + j]));
            gpu_vs_noeq = std::max(gpu_vs_noeq, std::fabs(gq[e * nq + j] - nq_[e * nq + j]));
        }
        for (int j = 0; j < nv; j++) { finite &= std::isfinite(gv[e * nv + j]); dv = std::max(dv, std::fabs(gv[e * nv + j] - cv[e * nv + j])); }
    }
    if (getenv("EQ_VERBOSE")) for (int e = 0; e < B; e++) {
        double a = 0, b = 0;
        for (int j = 0; j < nq; j++) a = std::max(a, (double)std::fabs(gq[e * nq + j] - cq[e * nq + j]));
        for (int j = 0; j < nv; j++) b = std::max(b, (double)std::fabs(gv[e * nv + j] - cv[e * nv + j]));
        printf("  env%d: dq=%.3e dv=%.3e\n", e, a, b);
    }
    printf("GPU vs CPU: dq=%.3e dv=%.3e | 等式無効のCPUとの差: CPU(有効)=%.3e GPU=%.3e\n", dq, dv, effect, gpu_vs_noeq);

    TEST_BEGIN("finite");
    CHECK(finite, "GPUの状態にNaN/Inf");
    TEST_END();
    TEST_BEGIN("gpu_vs_cpu_qpos");
    CHECK_LT(dq, tol_q, "qpos差");
    TEST_END();
    TEST_BEGIN("gpu_vs_cpu_qvel");
    CHECK_LT(dv, tol_v, "qvel差");
    TEST_END();
    if (min_effect > 0) {
        TEST_BEGIN("constraint_is_active");
        CHECK_GT(effect, min_effect, "等式を無効化してもCPUが変わらない(テスト条件が拘束を試せていない)");
        CHECK_GT(gpu_vs_noeq, min_effect, "GPUが等式無効のCPUと同じ(GPUが拘束を無視している)");
        TEST_END();
    }
    mjmlx_batched_free(gpu);
    TEST_EXIT();
}
