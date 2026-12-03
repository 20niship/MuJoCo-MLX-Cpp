// 引数: tendon_arm26_muscle.xml。MUSCLE(gain/bias/dyntype、tendon+joint伝達、tausmooth)のGPUバッチ vs mj_step。
#include "test_utils.h"
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s tendon_arm26_muscle.xml\n", argv[0]); return 2; }
    printf("=== test_actuator_muscle ===\n");
    constexpr int B = 4, T = 400;
    auto* model = mjmlx_load_model(argv[1]);
    char err[256] = "";
    mjModel* mj = mj_loadXML(argv[1], nullptr, err, sizeof err);
    if (!model || !mj) { fprintf(stderr, "FAIL: load (%s)\n", err); return 1; }
    const int nq = mj->nq, nv = mj->nv, nu = mj->nu, na = mj->na;
    // MUSCLEを無視した参照: gainをFIXED(1)、biasをNONEに差し替える
    mjModel* mj_ign = mj_copyModel(nullptr, mj);
    for (int i = 0; i < nu; i++) { mj_ign->actuator_gaintype[i] = mjGAIN_FIXED; mj_ign->actuator_gainprm[i * mjNGAIN] = 1; mj_ign->actuator_biastype[i] = mjBIAS_NONE; }

    MjmlxBatchedConfig cfg = {};
    cfg.num_envs = B; cfg.use_gpu = 1; cfg.integrator = MJMLX_INTEGRATOR_EULER;
    auto* sim = mjmlx_batched_create(model, &cfg);
    if (!sim) { fprintf(stderr, "FAIL: create\n"); return 1; }
    std::vector<mjData*> ds(B), di(B);
    for (int e = 0; e < B; e++) { ds[e] = mj_makeData(mj); di[e] = mj_makeData(mj_ign); }

    std::vector<float> ctrl(B * nu), qp(B * nq), qv(B * nv), ac(B * na);
    double dq[2] = {0, 0}, dv = 0, da = 0, df = 0, fmax = 0, dq_ign = 0, act_max = 0;
    for (int s = 0; s < T; s++) {
        for (int e = 0; e < B; e++)
            for (int a = 0; a < nu; a++) {
                ctrl[e * nu + a] = std::min(1.0f, std::max(0.0f, 0.5f + 0.6f * std::sin(0.05f * s * (1 + 0.1f * e) + a + e)));
                ds[e]->ctrl[a] = di[e]->ctrl[a] = ctrl[e * nu + a];
            }
        mjmlx_batched_step(sim, ctrl.data());
        for (int e = 0; e < B; e++) { mj_step(mj, ds[e]); mj_step(mj_ign, di[e]); }
        mjmlx_batched_get_state(sim, qp.data(), qv.data(), nullptr, nullptr);
        mjmlx_batched_get_act(sim, ac.data());
        int n = 0;
        const float* qf = mjmlx_batched_get_qfrc_actuator(sim, &n);
        const int ph = s < 50 ? 0 : 1;
        for (int e = 0; e < B; e++) {
            for (int j = 0; j < nq; j++) { dq[ph] = std::max(dq[ph], (double)std::fabs(qp[e * nq + j] - ds[e]->qpos[j])); dq_ign = std::max(dq_ign, (double)std::fabs(qp[e * nq + j] - di[e]->qpos[j])); }
            for (int j = 0; j < nv; j++) {
                dv = std::max(dv, (double)std::fabs(qv[e * nv + j] - ds[e]->qvel[j]));
                if (qf && n == B * nv) { df = std::max(df, (double)std::fabs(qf[e * nv + j] - ds[e]->qfrc_actuator[j])); fmax = std::max(fmax, std::fabs(ds[e]->qfrc_actuator[j])); }
            }
            for (int j = 0; j < na; j++) { da = std::max(da, std::fabs(ac[e * na + j] - ds[e]->act[j])); act_max = std::max(act_max, (double)std::fabs(ac[e * na + j])); }
        }
    }
    printf("  qpos(<50) %.2e qpos(all) %.2e qvel %.2e act %.2e qfrc_actuator %.2e (max %.1f) | vs muscle-ignored qpos %.2e\n", dq[0], dq[1], dv, da, df, fmax, dq_ign);
    TEST_BEGIN("GPU vs mj_step (MUSCLE gain/bias/dyn)");
    CHECK(std::isfinite(dq[1]) && dq[0] < 1e-3, "qpos early"); CHECK(dq[1] < 1e-3, "qpos"); CHECK(dv < 1e-2, "qvel"); CHECK(da < 1e-3, "act");
    CHECK(fmax > 10.0 && df < 0.02 * fmax, "qfrc_actuator relative");
    TEST_END();
    TEST_BEGIN("MUSCLE is exercised and differs from muscle-ignored model");
    CHECK(act_max > 0.5, "act moved"); CHECK(dq_ign > 100 * dq[1] && dq_ign > 0.05, "ignored-muscle trajectory is far from GPU");
    TEST_END();
    for (int e = 0; e < B; e++) { mj_deleteData(ds[e]); mj_deleteData(di[e]); }
    TEST_EXIT();
}
