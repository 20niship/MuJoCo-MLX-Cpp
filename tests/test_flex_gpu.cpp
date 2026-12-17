// flex(布/ソリッド)のGPUバッチ実装をMuJoCo 4.0.1 CPUと同じ初期状態から数百step回して比較する。
// 使い方: test_flex_gpu <model.xml> [--steps N] [--tol-q x] [--tol-v x] [--perturb s]
#include "test_utils.h"
#include <algorithm>
#include <random>

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "Usage: test_flex_gpu <model.xml> [--steps N] [--tol-q x] [--tol-v x] [--perturb s]\n"); return 1; }
    int steps = 400;
    double tol_q = 1e-4, tol_v = 2e-3, perturb = 0.02;
    for (int i = 2; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--steps") steps = atoi(argv[i + 1]);
        else if (a == "--tol-q") tol_q = atof(argv[i + 1]);
        else if (a == "--tol-v") tol_v = atof(argv[i + 1]);
        else if (a == "--perturb") perturb = atof(argv[i + 1]);
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }
    printf("=== test_flex_gpu (%s) steps=%d ===\n", argv[1], steps);
    auto* model = mjmlx_load_model(argv[1]);
    if (!model) { fprintf(stderr, "FAIL: load\n"); return 1; }
    const mjModel* m = (const mjModel*)mjmlx_get_mj_model(model);
    const int nq = m->nq, nv = m->nv, B = 4;

    // env別の初期状態: 頂点を乱数で動かす(env0は摂動なし)
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::vector<float> q0(B * nq), v0(B * nv);
    for (int e = 0; e < B; e++) {
        for (int j = 0; j < nq; j++) q0[e * nq + j] = (float)(m->qpos0[j] + (e == 0 ? 0.0 : perturb * u(rng)));
        for (int j = 0; j < nv; j++) v0[e * nv + j] = (float)(e == 0 ? 0.0 : 0.1 * u(rng));
    }
    std::vector<double> cq(B * nq), cv(B * nv), q_init(B * nq);
    mjData* d = mj_makeData(m);
    for (int e = 0; e < B; e++) {
        mj_resetData(m, d);
        for (int j = 0; j < nq; j++) d->qpos[j] = q0[e * nq + j];
        for (int j = 0; j < nv; j++) d->qvel[j] = v0[e * nv + j];
        for (int t = 0; t < steps; t++) mj_step(m, d);
        for (int j = 0; j < nq; j++) cq[e * nq + j] = d->qpos[j];
        for (int j = 0; j < nv; j++) cv[e * nv + j] = d->qvel[j];
    }
    mj_deleteData(d);

    MjmlxBatchedConfig cg = {};
    cg.num_envs = B; cg.use_gpu = 1; cg.integrator = MJMLX_INTEGRATOR_EULER;
    auto* gpu = mjmlx_batched_create(model, &cg);
    std::vector<int> mask(B, 1);
    mjmlx_batched_reset(gpu, mask.data());
    mjmlx_batched_set_state(gpu, q0.data(), v0.data());
    std::vector<float> gq(B * nq), gv(B * nv);
    int a, b;
    for (int t = 0; t < steps; t++) mjmlx_batched_step(gpu, nullptr);
    mjmlx_batched_get_state(gpu, gq.data(), gv.data(), &a, &b);

    bool finite = true;
    double dq = 0, dv = 0, mq = 0;
    for (int e = 0; e < B; e++) {
        for (int j = 0; j < nq; j++) {
            finite &= std::isfinite(gq[e * nq + j]);
            dq = std::max(dq, std::fabs(gq[e * nq + j] - cq[e * nq + j]));
            mq = std::max(mq, std::fabs(cq[e * nq + j] - q0[e * nq + j]));
        }
        for (int j = 0; j < nv; j++) { finite &= std::isfinite(gv[e * nv + j]); dv = std::max(dv, std::fabs(gv[e * nv + j] - cv[e * nv + j])); }
    }
    if (getenv("FLEX_VERBOSE")) for (int j = 0; j < nv && j < 12; j++) printf("  v[%d] gpu=%.5g cpu=%.5g\n", j, gv[j], cv[j]);
    printf("GPU vs CPU: max|dq|=%.3e max|dv|=%.3e (CPUの最大変位=%.3e)\n", dq, dv, mq);

    TEST_BEGIN("finite");
    CHECK(finite, "GPUの状態にNaN/Inf");
    TEST_END();
    TEST_BEGIN("flex_moves");
    CHECK_GT(mq, 1e-3, "CPUの頂点がほぼ動かない(テスト条件が弱い)");
    TEST_END();
    TEST_BEGIN("gpu_vs_cpu_qpos");
    CHECK_LT(dq, tol_q, "qpos差");
    TEST_END();
    TEST_BEGIN("gpu_vs_cpu_qvel");
    CHECK_LT(dv, tol_v, "qvel差");
    TEST_END();
    mjmlx_batched_free(gpu);
    TEST_EXIT();
}
