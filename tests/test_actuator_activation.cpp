// 引数: actuator_activation.xml, na==0のモデルxml
#include "test_utils.h"
#include <vector>

namespace {
constexpr int B = 4, T = 500;
// qvelの許容が大きいのは、GPUのEuler/Cholesky側が質量行列の対角に1e-6を足す(この腕のMは~5e-3)ため。actの許容は全checkpointで別に1e-4。
constexpr double TOL_QPOS[3] = {1e-5, 1e-3, 2e-2}, TOL_QVEL[3] = {2e-3, 5e-3, 5e-2}, TOL_ACT = 1e-4;

// env/actuator/時刻ごとに決定的なctrl。env 3はintegratorを飽和(actrange)させる大きな値、filterはctrlrange(±1)を越える値を混ぜる。
void make_ctrl(int step, int nu, std::vector<float>& c) {
    for (int e = 0; e < B; e++)
        for (int a = 0; a < nu; a++) {
            float amp = (e == 3) ? 3.0f : 0.4f + 0.3f * e;
            c[e * nu + a] = amp * std::sin(0.02f * step * (1 + a) + 0.7f * e + a);
        }
    for (int e = 0; e < B; e++) c[e * nu + 2] = (e == 3 ? 4.0f : 0.5f * (e - 1)) + 0.3f * c[e * nu + 2];  // integratorはバイアスを持たせてactrangeに到達させる(env 3は+側、env 0は-側へ)
}

double max_diff(const std::vector<float>& g, const std::vector<double>& c) {
    double m = 0;
    for (size_t i = 0; i < g.size(); i++) {
        if (!std::isfinite(g[i])) return INFINITY;
        m = std::max(m, std::fabs((double)g[i] - c[i]));
    }
    return m;
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s activation.xml no_act.xml\n", argv[0]); return 2; }
    printf("=== test_actuator_activation ===\n");
    auto* model = mjmlx_load_model(argv[1]);
    char err[256] = "";
    mjModel* mj = mj_loadXML(argv[1], nullptr, err, sizeof err);
    if (!model || !mj) { fprintf(stderr, "FAIL: load (%s)\n", err); return 1; }
    const int nq = mj->nq, nv = mj->nv, nu = mj->nu, na = mj->na;

    MjmlxBatchedConfig cfg = {};
    cfg.num_envs = B; cfg.use_gpu = 1; cfg.integrator = MJMLX_INTEGRATOR_EULER;
    auto* sim = mjmlx_batched_create(model, &cfg);
    if (!sim) { fprintf(stderr, "FAIL: create\n"); return 1; }
    std::vector<mjData*> ds(B);
    for (int e = 0; e < B; e++) ds[e] = mj_makeData(mj);

    TEST_BEGIN("num_act matches mjModel.na");
    CHECK(na == 3, "model has 3 stateful actuators");
    CHECK(mjmlx_batched_num_act(sim) == na, "mjmlx_batched_num_act");
    TEST_END();

    std::vector<float> ctrl(B * nu), qp(B * nq), qv(B * nv), ac(B * na);
    std::vector<double> rq(B * nq), rv(B * nv), ra(B * na);
    double worst[3][3] = {};  // [checkpoint][qpos,qvel,act]
    double act_max[3] = {0, 0, 0};
    int cp_steps[3] = {1, 10, T};
    for (int s = 1; s <= T; s++) {
        make_ctrl(s - 1, nu, ctrl);
        mjmlx_batched_step(sim, ctrl.data());
        for (int e = 0; e < B; e++) {
            for (int a = 0; a < nu; a++) ds[e]->ctrl[a] = ctrl[e * nu + a];
            mj_step(mj, ds[e]);
        }
        mjmlx_batched_get_state(sim, qp.data(), qv.data(), nullptr, nullptr);
        mjmlx_batched_get_act(sim, ac.data());
        for (int e = 0; e < B; e++) {
            for (int j = 0; j < nq; j++) rq[e * nq + j] = ds[e]->qpos[j];
            for (int j = 0; j < nv; j++) rv[e * nv + j] = ds[e]->qvel[j];
            for (int j = 0; j < na; j++) { ra[e * na + j] = ds[e]->act[j]; act_max[j] = std::max(act_max[j], (double)std::fabs(ac[e * na + j])); }
        }
        for (int c = 0; c < 3; c++)
            if (s == cp_steps[c]) { worst[c][0] = max_diff(qp, rq); worst[c][1] = max_diff(qv, rv); worst[c][2] = max_diff(ac, ra); }
    }
    for (int c = 0; c < 3; c++) {
        char nm[64]; snprintf(nm, sizeof nm, "GPU vs mj_step after %d steps (qpos,qvel,act)", cp_steps[c]);
        printf("  step %3d: qpos %.2e qvel %.2e act %.2e\n", cp_steps[c], worst[c][0], worst[c][1], worst[c][2]);
        TEST_BEGIN(nm);
        CHECK(worst[c][0] < TOL_QPOS[c], "qpos"); CHECK(worst[c][1] < TOL_QVEL[c], "qvel"); CHECK(worst[c][2] < TOL_ACT, "act");
        TEST_END();
    }

    TEST_BEGIN("act is exercised (non-trivial) and integrator hits actrange");
    CHECK(act_max[0] > 0.05, "filter act moved"); CHECK(act_max[1] > 0.05, "filterexact act moved");
    CHECK_CLOSE(act_max[2], 0.6, 1e-5, "integrator act clamped to actrange");
    TEST_END();

    TEST_BEGIN("set_act / reset");
    std::vector<float> a0(B * na, 0.25f), got(B * na);
    mjmlx_batched_set_act(sim, a0.data());
    mjmlx_batched_get_act(sim, got.data());
    CHECK_CLOSE(got[0], 0.25, 1e-7, "set_act roundtrip");
    std::vector<int> mask(B, 0); mask[1] = 1;
    mjmlx_batched_reset(sim, mask.data());
    mjmlx_batched_get_act(sim, got.data());
    CHECK_CLOSE(got[1 * na], 0.0, 0, "reset env act zero");
    CHECK_CLOSE(got[0], 0.25, 1e-7, "other env act kept");
    TEST_END();

    TEST_BEGIN("na==0 model has no activation state");
    auto* m0 = mjmlx_load_model(argv[2]);
    CHECK(m0 != nullptr, "load no-act model");
    if (m0) {
        auto* s0 = mjmlx_batched_create(m0, &cfg);
        CHECK(s0 && mjmlx_batched_num_act(s0) == 0, "num_act==0");
    }
    TEST_END();

    for (auto* d : ds) mj_deleteData(d);
    TEST_EXIT();
}
