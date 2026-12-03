// cfrc_ext(トルク含む)のGPUバッチ vs MuJoCo C。同じkeyframe状態から1step後を比較し、従来(法線力のみ)との差で摩擦・トルクが効いていることも確認する。
#include "test_utils.h"
#include <algorithm>

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "Usage: test_cfrc_wrench_gpu <model.xml> [--tol x] [--min-effect x]\n"); return 1; }
    double tol = 0.05, min_effect = 0;  // tol: 最大絶対誤差 / cpuの最大|cfrc|
    for (int i = 2; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--tol") tol = atof(argv[i + 1]);
        else if (a == "--min-effect") min_effect = atof(argv[i + 1]);
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }
    printf("=== test_cfrc_wrench_gpu (%s) ===\n", argv[1]);
    auto* model = mjmlx_load_model(argv[1]);
    if (!model) { fprintf(stderr, "FAIL: load\n"); return 1; }
    const mjModel* m = (const mjModel*)mjmlx_get_mj_model(model);
    if (m->nkey < 1) { fprintf(stderr, "FAIL: keyframeが無い\n"); return 1; }
    const int nq = m->nq, nv = m->nv, nu = m->nu, nb = m->nbody, B = 3;
    const double vscale[3] = {1.0, 0.5, -1.0};

    std::vector<float> q0(B * nq), v0(B * nv);
    for (int e = 0; e < B; e++) {
        for (int j = 0; j < nq; j++) q0[e * nq + j] = (float)m->key_qpos[j];
        for (int j = 0; j < nv; j++) v0[e * nv + j] = (float)(vscale[e] * m->key_qvel[j]);
    }

    // MuJoCo C: 1step後にmj_rnePostConstraint(cfrc_extはセンサが要るときしか計算されないので明示的に呼ぶ)
    std::vector<double> ref(B * nb * 6, 0.0);
    {
        mjData* d = mj_makeData(m);
        for (int e = 0; e < B; e++) {
            mj_resetData(m, d);
            for (int j = 0; j < nq; j++) d->qpos[j] = q0[e * nq + j];
            for (int j = 0; j < nv; j++) d->qvel[j] = v0[e * nv + j];
            mj_step(m, d);
            mj_rnePostConstraint(m, d);
            for (int k = 0; k < nb * 6; k++) ref[e * nb * 6 + k] = d->cfrc_ext[k];
        }
        mj_deleteData(d);
    }

    auto run_gpu = [&](int wrench, std::vector<float>& out) {
        MjmlxBatchedConfig cg = {};
        cg.num_envs = B; cg.use_gpu = 1; cg.integrator = MJMLX_INTEGRATOR_EULER; cg.solver_iterations = 50; cg.cfrc_wrench = wrench;
        auto* gpu = mjmlx_batched_create(model, &cg);
        std::vector<int> mask(B, 1);
        mjmlx_batched_reset(gpu, mask.data());
        mjmlx_batched_set_state(gpu, q0.data(), v0.data());
        std::vector<float> ctrl(B * std::max(nu, 1), 0.f);
        mjmlx_batched_step(gpu, nu ? ctrl.data() : nullptr);
        int n = 0;
        const float* c = mjmlx_batched_get_cfrc_ext(gpu, &n);
        out.assign(c, c + B * nb * 6);
        mjmlx_batched_free(gpu);
    };
    std::vector<float> gw, gl;
    run_gpu(1, gw);
    run_gpu(0, gl);

    double scale = 1e-9, err_w = 0, err_l = 0, tq_ref = 0, tq_gpu = 0, tq_legacy = 0;
    bool finite = true;
    for (int e = 0; e < B; e++)
        for (int b = 1; b < nb; b++)
            for (int k = 0; k < 6; k++) {
                int i = (e * nb + b) * 6 + k;
                finite &= std::isfinite(gw[i]);
                scale = std::max(scale, std::fabs(ref[i]));
                err_w = std::max(err_w, std::fabs(gw[i] - ref[i]));
                err_l = std::max(err_l, std::fabs(gl[i] - ref[i]));
                if (k < 3) { tq_ref = std::max(tq_ref, std::fabs(ref[i])); tq_gpu = std::max(tq_gpu, (double)std::fabs(gw[i])); tq_legacy = std::max(tq_legacy, (double)std::fabs(gl[i])); }
            }
    printf("max|cfrc_ext(cpu)|=%.4g  torque成分の最大: cpu=%.4g wrench=%.4g 従来=%.4g\n", scale, tq_ref, tq_gpu, tq_legacy);
    printf("最大絶対誤差: wrench=%.4g (相対%.3e)  従来(法線力のみ)=%.4g (相対%.3e)\n", err_w, err_w / scale, err_l, err_l / scale);

    if (getenv("CFRC_DUMP"))
        for (int e = 0; e < B; e++) for (int b = 1; b < nb; b++) {
            printf("env%d body%d cpu:", e, b); for (int k = 0; k < 6; k++) printf(" %9.4f", ref[(e * nb + b) * 6 + k]);
            printf("\n          gpu:"); for (int k = 0; k < 6; k++) printf(" %9.4f", gw[(e * nb + b) * 6 + k]); printf("\n          old:"); for (int k = 0; k < 6; k++) printf(" %9.4f", gl[(e * nb + b) * 6 + k]); printf("\n");
        }
    TEST_BEGIN("finite");
    CHECK(finite, "cfrc_extにNaN/Inf");
    TEST_END();
    TEST_BEGIN("cfrc_ext_matches_cpu");
    CHECK_LT(err_w / scale, tol, "cfrc_ext(トルク含む)がMuJoCo Cと一致しない");
    TEST_END();
    TEST_BEGIN("torque_is_nonzero");
    CHECK_GT(tq_ref, 1e-3, "テスト条件がトルクを生んでいない");
    CHECK_GT(tq_gpu, 1e-3, "GPUのトルクが0");
    TEST_END();
    TEST_BEGIN("default_has_no_torque");
    CHECK_LT(tq_legacy, 1e-6, "従来経路(cfrc_wrench=0)にトルクが出ている");
    TEST_END();
    if (min_effect > 0) {
        TEST_BEGIN("wrench_is_effective");
        CHECK_GT(err_l / scale, min_effect, "従来経路との差が小さい(摩擦力・トルクが効いていない)");
        TEST_END();
    }
    TEST_EXIT();
}
