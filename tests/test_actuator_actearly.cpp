// 引数: actuator_actearly.xml。actearlyを無効化したmj_stepと違うこと(感度)も確認する。
#include "test_utils.h"
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s actuator_actearly.xml\n", argv[0]); return 2; }
    printf("=== test_actuator_actearly ===\n");
    constexpr int B = 4, T = 300;
    auto* model = mjmlx_load_model(argv[1]);
    char err[256] = "";
    mjModel* mj = mj_loadXML(argv[1], nullptr, err, sizeof err);
    if (!model || !mj) { fprintf(stderr, "FAIL: load (%s)\n", err); return 1; }
    const int nq = mj->nq, nv = mj->nv, nu = mj->nu, na = mj->na;
    mjModel* mj_late = mj_copyModel(nullptr, mj);
    for (int i = 0; i < nu; i++) mj_late->actuator_actearly[i] = 0;

    MjmlxBatchedConfig cfg = {};
    cfg.num_envs = B; cfg.use_gpu = 1; cfg.integrator = MJMLX_INTEGRATOR_EULER;
    auto* sim = mjmlx_batched_create(model, &cfg);
    if (!sim) { fprintf(stderr, "FAIL: create\n"); return 1; }
    std::vector<mjData*> ds(B), dl(B);
    for (int e = 0; e < B; e++) { ds[e] = mj_makeData(mj); dl[e] = mj_makeData(mj_late); }

    std::vector<float> ctrl(B * nu), qp(B * nq), qv(B * nv), ac(B * na);
    double dq = 0, dv = 0, da = 0, dq_late = 0;
    for (int s = 0; s < T; s++) {
        for (int e = 0; e < B; e++)
            for (int a = 0; a < nu; a++) {
                float amp = (e == 3) ? 3.0f : 0.4f + 0.3f * e;
                ctrl[e * nu + a] = amp * std::sin(0.02f * s * (1 + a) + 0.7f * e + a) + (a == 2 ? 0.5f * (e - 1) : 0.f);
                ds[e]->ctrl[a] = dl[e]->ctrl[a] = ctrl[e * nu + a];
            }
        mjmlx_batched_step(sim, ctrl.data());
        for (int e = 0; e < B; e++) { mj_step(mj, ds[e]); mj_step(mj_late, dl[e]); }
        mjmlx_batched_get_state(sim, qp.data(), qv.data(), nullptr, nullptr);
        mjmlx_batched_get_act(sim, ac.data());
        for (int e = 0; e < B; e++) {
            for (int j = 0; j < nq; j++) { dq = std::max(dq, std::fabs(qp[e * nq + j] - ds[e]->qpos[j])); dq_late = std::max(dq_late, std::fabs(qp[e * nq + j] - dl[e]->qpos[j])); }
            for (int j = 0; j < nv; j++) dv = std::max(dv, std::fabs(qv[e * nv + j] - ds[e]->qvel[j]));
            for (int j = 0; j < na; j++) da = std::max(da, std::fabs(ac[e * na + j] - ds[e]->act[j]));
        }
    }
    printf("  after %d steps: qpos %.2e qvel %.2e act %.2e | vs actearly-disabled qpos %.2e\n", T, dq, dv, da, dq_late);
    TEST_BEGIN("GPU vs mj_step (actearly)");
    CHECK(std::isfinite(dq) && dq < 2e-2, "qpos"); CHECK(dv < 1e-1, "qvel"); CHECK(da < 1e-3, "act");
    TEST_END();
    TEST_BEGIN("actearly changes the trajectory (GPU matches early, not late)");
    CHECK(dq_late > 10 * dq && dq_late > 1e-3, "late vs early differ more than GPU error");
    TEST_END();
    for (int e = 0; e < B; e++) { mj_deleteData(ds[e]); mj_deleteData(dl[e]); }
    TEST_EXIT();
}
