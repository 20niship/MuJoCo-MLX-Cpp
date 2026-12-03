// ball関節limit(range[1]=最大角のcone)のGPUバッチをMuJoCo C(limit有/無)と比較する。
#include "test_utils.h"
#include <mujoco/mujoco.h>
#include <cmath>
#include <vector>

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "tests/models/ball_limit.xml";
    auto* model = mjmlx_load_model(path);
    if (!model) { fprintf(stderr, "FAIL: load\n"); return 1; }
    const mjModel* m = (const mjModel*)mjmlx_get_mj_model(model);
    const int nq = m->nq, nv = m->nv, B = 2, steps = 300;

    // 水平から始めて重力で垂れ下がらせる。elbowは初期に少し回して非自明な軸にする。
    std::vector<float> q0(B * nq), v0(B * nv, 0.f);
    for (int e = 0; e < B; e++) {
        const float q[8] = {1, 0, 0, 0, 0.995f, 0.0f, 0.0998f, 0.0f};
        for (int j = 0; j < nq; j++) q0[e * nq + j] = q[j];
    }

    // MuJoCo C(limit有効 / 無効)。戻り値は qpos, qvel, 各ballの最大角。
    auto run_cpu = [&](bool disable_limit) {
        mjModel* mm = mj_copyModel(nullptr, m);
        if (disable_limit) mm->opt.disableflags |= mjDSBL_LIMIT;
        mjData* d = mj_makeData(mm);
        for (int j = 0; j < nq; j++) d->qpos[j] = q0[j];
        std::vector<double> maxang(2, 0.0);
        for (int t = 0; t < steps; t++) {
            mj_step(mm, d);
            for (int k = 0; k < 2; k++) {
                double w[4] = {d->qpos[4 * k], d->qpos[4 * k + 1], d->qpos[4 * k + 2], d->qpos[4 * k + 3]}, ang[3];
                mju_normalize4(w);
                mju_quat2Vel(ang, w, 1);
                maxang[k] = std::max(maxang[k], mju_norm3(ang));
            }
        }
        std::vector<double> out(d->qpos, d->qpos + nq);
        out.insert(out.end(), d->qvel, d->qvel + nv);
        out.insert(out.end(), maxang.begin(), maxang.end());
        mj_deleteData(d); mj_deleteModel(mm);
        return out;
    };
    auto ref = run_cpu(false), nolim = run_cpu(true);

    MjmlxBatchedConfig cg = {};
    cg.num_envs = B; cg.use_gpu = 1; cg.integrator = MJMLX_INTEGRATOR_EULER;
    auto* gpu = mjmlx_batched_create(model, &cg);
    std::vector<int> mask(B, 1);
    mjmlx_batched_reset(gpu, mask.data());
    mjmlx_batched_set_state(gpu, q0.data(), v0.data());
    std::vector<float> q(B * nq), v(B * nv);
    int a, b;
    for (int t = 0; t < steps; t++) mjmlx_batched_step(gpu, nullptr);
    mjmlx_batched_get_state(gpu, q.data(), v.data(), &a, &b);

    double dq = 0, dv = 0, dq_nolim = 0;
    for (int e = 0; e < B; e++) {
        for (int j = 0; j < nq; j++) { dq = std::max(dq, std::fabs(q[e * nq + j] - ref[j])); dq_nolim = std::max(dq_nolim, std::fabs(q[e * nq + j] - nolim[j])); }
        for (int j = 0; j < nv; j++) dv = std::max(dv, (double)std::fabs(v[e * nv + j] - ref[nq + j]));
    }
    printf("GPU vs CPU: dq=%.3e dv=%.3e | GPU vs CPU(limit無効): dq=%.3e | CPU最大角 %.3f %.3f (limit無効 %.3f %.3f)\n",
           dq, dv, dq_nolim, ref[nq + nv], ref[nq + nv + 1], nolim[nq + nv], nolim[nq + nv + 1]);

    TEST_BEGIN("ball_limit_hits");
    CHECK(nolim[nq + nv] > 1.0 && ref[nq + nv] > 0.7 && ref[nq + nv] < 1.1, "リミット(0.8rad)に当たる条件になっていない");
    TEST_END();
    TEST_BEGIN("ball_limit_gpu_vs_cpu");
    CHECK_LT(dq, 2e-2, "qpos差");
    CHECK_LT(dv, 1e-1, "qvel差");
    TEST_END();
    TEST_BEGIN("ball_limit_differs_from_no_limit");
    CHECK_GT(dq_nolim, 0.2, "limit無効のCPUと変わらない(GPUがlimitを無視している)");
    TEST_END();

    mjmlx_batched_free(gpu);
    TEST_EXIT();
}
