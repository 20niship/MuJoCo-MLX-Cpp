// min_ratio: GPU-CPU(Euler)誤差がGPU-CPU(RK4)誤差の何倍以上かを要求する(RK4が実際に効いている確認)
#include "test_utils.h"
#include <algorithm>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s model.xml steps tol_rk4 min_ratio [vel_scale]\n", argv[0]); return 2; }
    const int T = atoi(argv[2]);
    const double tol = atof(argv[3]), min_ratio = atof(argv[4]);
    const float vel_scale = argc > 5 ? (float)atof(argv[5]) : 0.6f;
    constexpr int B = 3;
    printf("=== test_rk4_batched %s ===\n", argv[1]);
    auto* model = mjmlx_load_model(argv[1]);
    char err[256] = "";
    mjModel* mj = mj_loadXML(argv[1], nullptr, err, sizeof err);
    if (!model || !mj) { fprintf(stderr, "FAIL: load (%s)\n", err); return 1; }
    mjModel* mj_euler = mj_copyModel(nullptr, mj);
    mj_euler->opt.integrator = mjINT_EULER;
    const int nq = mj->nq, nv = mj->nv;
    TEST_BEGIN("model uses RK4");
    CHECK(mj->opt.integrator == mjINT_RK4, "integrator=RK4");
    TEST_END();

    MjmlxBatchedConfig cfg = {};
    cfg.num_envs = B; cfg.use_gpu = 1; cfg.integrator = MJMLX_INTEGRATOR_RK4;
    if (argc > 6) cfg.solver_iterations = atoi(argv[6]);
    auto* sim = mjmlx_batched_create(model, &cfg);
    if (!sim) { fprintf(stderr, "FAIL: create\n"); return 1; }

    // envごとに異なる初期速度(qpos0 + qvel摂動)。同じ値(float)をCPUにも与える。
    std::vector<float> qp(B * nq), qv(B * nv);
    for (int e = 0; e < B; e++) {
        for (int j = 0; j < nq; j++) qp[e * nq + j] = (float)mj->qpos0[j];
        for (int j = 0; j < nv; j++) qv[e * nv + j] = vel_scale * (e + 1) * std::sin(1.7f * j + e);
    }
    mjmlx_batched_set_state(sim, qp.data(), qv.data());

    std::vector<mjData*> dr(B), de(B);
    for (int e = 0; e < B; e++) {
        dr[e] = mj_makeData(mj); de[e] = mj_makeData(mj_euler);
        for (int j = 0; j < nq; j++) dr[e]->qpos[j] = de[e]->qpos[j] = qp[e * nq + j];
        for (int j = 0; j < nv; j++) dr[e]->qvel[j] = de[e]->qvel[j] = qv[e * nv + j];
    }
    std::vector<float> gq(B * nq), gv(B * nv);
    double worst_rk4 = 0, worst_euler = 0;
    for (int s = 1; s <= T; s++) {
        mjmlx_batched_step(sim, nullptr);
        for (int e = 0; e < B; e++) { mj_step(mj, dr[e]); mj_step(mj_euler, de[e]); }
        mjmlx_batched_get_state(sim, gq.data(), gv.data(), nullptr, nullptr);
        for (int e = 0; e < B; e++) {
            for (int j = 0; j < nq; j++) {
                if (!std::isfinite(gq[e * nq + j])) { worst_rk4 = INFINITY; continue; }
                worst_rk4 = std::max(worst_rk4, std::fabs(gq[e * nq + j] - dr[e]->qpos[j]));
                worst_euler = std::max(worst_euler, std::fabs(gq[e * nq + j] - de[e]->qpos[j]));
            }
            for (int j = 0; j < nv; j++) {
                worst_rk4 = std::max(worst_rk4, std::fabs(gv[e * nv + j] - dr[e]->qvel[j]));
                worst_euler = std::max(worst_euler, std::fabs(gv[e * nv + j] - de[e]->qvel[j]));
            }
        }
    }
    printf("  max|GPU RK4 - CPU RK4| = %.3e, max|GPU RK4 - CPU Euler| = %.3e (ratio %.1f)\n", worst_rk4, worst_euler, worst_euler / std::max(worst_rk4, 1e-12));
    TEST_BEGIN("GPU RK4 matches mj_step(RK4)");
    CHECK(worst_rk4 < tol, "qpos/qvel within tol over all steps");
    TEST_END();
    TEST_BEGIN("RK4 differs from Euler (RK4 is actually used)");
    CHECK(worst_euler > min_ratio * worst_rk4, "GPU is much closer to CPU RK4 than to CPU Euler");
    TEST_END();

    for (int e = 0; e < B; e++) { mj_deleteData(dr[e]); mj_deleteData(de[e]); }
    TEST_EXIT();
}
