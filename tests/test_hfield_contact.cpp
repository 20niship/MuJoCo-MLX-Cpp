// hfield接触(batched GPU衝突カーネル)をMuJoCo Cのmj_stepと比較する。
#include "test_utils.h"
#include <algorithm>
#include <cmath>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s model.xml [--steps N] [--tol-pos m] [--tol-vel m/s]\n", argv[0]); return 2; }
    int steps = 500;
    double tol_pos = 0.05, tol_vel = 0.3;
    for (int i = 2; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--steps")) steps = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--tol-pos")) tol_pos = atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--tol-vel")) tol_vel = atof(argv[i + 1]);
    }
    printf("=== test_hfield_contact (%s) ===\n", argv[1]);
    auto* model = mjmlx_load_model(argv[1]);
    char err[256] = "";
    mjModel* m = mj_loadXML(argv[1], nullptr, err, sizeof err);
    if (!model || !m) { fprintf(stderr, "FAIL: load %s: %s\n", argv[1], err); return 1; }
    auto info = mjmlx_model_info(model);
    const int nq = info.nq, nv = info.nv, B = 2;

    MjmlxBatchedConfig cfg = {};
    cfg.num_envs = B; cfg.use_gpu = 1; cfg.integrator = MJMLX_INTEGRATOR_EULER;
    auto* sim = mjmlx_batched_create(model, &cfg);
    if (!sim) { fprintf(stderr, "FAIL: create\n"); return 1; }
    mjData* d = mj_makeData(m);
    const double z0 = d->qpos[2], g = -m->opt.gravity[2], t_end = steps * m->opt.timestep;
    const double freefall_z = z0 - 0.5 * g * t_end * t_end;

    double max_dp = 0, max_dv = 0, final_dv = 0, max_dr = 0, min_z = 1e9;
    bool finite = true;
    for (int s = 1; s <= steps; s++) {
        mjmlx_batched_step(sim, nullptr);
        mj_step(m, d);
        int n;
        const float* q = mjmlx_batched_get_qpos(sim, &n);
        const float* v = mjmlx_batched_get_qvel(sim, &n);
        final_dv = 0;
        for (int e = 0; e < B; e++) {
            for (int i = 0; i < nq; i++) finite &= std::isfinite(q[e * nq + i]);
            for (int i = 0; i < 3; i++) max_dp = std::max(max_dp, (double)std::fabs(q[e * nq + i] - d->qpos[i]));
            for (int i = 0; i < 3; i++) final_dv = std::max(final_dv, (double)std::fabs(v[e * nv + i] - d->qvel[i]));
            max_dv = std::max(max_dv, final_dv);
            // 姿勢: クォータニオン内積から回転角差
            double dot = 0;
            for (int i = 0; i < 4; i++) dot += (double)q[e * nq + 3 + i] * d->qpos[3 + i];
            max_dr = std::max(max_dr, 2 * std::acos(std::min(1.0, std::fabs(dot))));
            min_z = std::min(min_z, (double)q[e * nq + 2]);
        }
        if (s % 100 == 0 || s == steps)
            printf("step %4d: dpos=%.3e m  dvel=%.3e m/s  drot=%.3e rad  (gpu z=%.4f, mujoco z=%.4f)\n", s, max_dp, max_dv, max_dr, q[2], d->qpos[2]);
    }
    int n;
    const float* q = mjmlx_batched_get_qpos(sim, &n);
    printf("max over trajectory: dpos=%.3e (tol %.1e)  dvel(peak, incl. impact)=%.3e  dvel(final)=%.3e (tol %.1e)  drot=%.3e  min z=%.4f  free-fall z=%.3f\n", max_dp, tol_pos, max_dv, final_dv, tol_vel, max_dr, min_z, freefall_z);

    TEST_BEGIN("finite");
    CHECK(finite, "NaN/Inf in GPU state");
    TEST_END();
    TEST_BEGIN("matches_mujoco_c");
    CHECK_LT(max_dp, tol_pos, "GPU vs MuJoCo C position");
    CHECK_LT(final_dv, tol_vel, "GPU vs MuJoCo C final velocity");
    TEST_END();
    // hfield接触を無視すると自由落下する(MuJoCoの値からも明確に離れる)。接触が効いている証拠として、自由落下位置より十分高いこと。
    TEST_BEGIN("not_free_fall");
    CHECK(q[2] > freefall_z + 0.5, "GPU object fell through the hfield");
    CHECK(min_z > -0.05, "GPU object sank below the hfield bottom");
    TEST_END();

    mj_deleteData(d); mj_deleteModel(m);
    mjmlx_batched_free(sim); mjmlx_free_model(model);
    TEST_EXIT();
}
