// implicit/implicitfastのGPUバッチ vs MuJoCo C(mj_step)。同じ初期状態・ctrl列でCPUをimplicit(XMLの積分器)とEulerで走らせ、GPUが前者に一致し後者と違う(陰的項が効いている)ことを確認する。
// ctrlはサーボ(biasprm[1]!=0)なら qpos0 の actuator_length 中心の正弦波、gain2等は正の一定値(ctrl依存の速度微分の符号を固定するため)。
#include "test_utils.h"
#include <algorithm>
#include <random>

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "Usage: test_implicit_gpu <model.xml> [--steps N] [--tol-q x] [--tol-v x] [--min-effect x] [--integrator implicit|implicitfast]\n"); return 1; }
    int steps = 300;
    double tol_q = 1e-2, tol_v = 5e-2, min_effect = 0.01;
    std::string integ_override;
    for (int i = 2; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--steps") steps = atoi(argv[i + 1]);
        else if (a == "--tol-q") tol_q = atof(argv[i + 1]);
        else if (a == "--tol-v") tol_v = atof(argv[i + 1]);
        else if (a == "--min-effect") min_effect = atof(argv[i + 1]);
        else if (a == "--integrator") integ_override = argv[i + 1];
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }
    printf("=== test_implicit_gpu (%s) steps=%d integrator=%s ===\n", argv[1], steps, integ_override.empty() ? "(XML)" : integ_override.c_str());

    auto* model = mjmlx_load_model(argv[1]);
    if (!model) { fprintf(stderr, "FAIL: load\n"); return 1; }
    const mjModel* m = (const mjModel*)mjmlx_get_mj_model(model);
    const int nq = m->nq, nv = m->nv, nu = m->nu, B = 4;
    if (!integ_override.empty()) {
        int want = integ_override == "implicit" ? mjINT_IMPLICIT : mjINT_IMPLICITFAST;
        if (m->opt.integrator != want) { fprintf(stderr, "FAIL: XMLのintegratorが--integratorと違う\n"); return 1; }
    }
    if (m->opt.integrator != mjINT_IMPLICIT && m->opt.integrator != mjINT_IMPLICITFAST) { fprintf(stderr, "FAIL: XMLのintegratorがimplicit/implicitfastでない\n"); return 1; }

    // env別の初期状態
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::vector<float> q0(B * nq), v0(B * nv);
    for (int e = 0; e < B; e++) {
        for (int j = 0; j < nq; j++) q0[e * nq + j] = (float)(m->qpos0[j] + 0.1 * (e == 0 ? 1.0 : (0.5 + 0.5 * u(rng))));
        for (int j = 0; j < nv; j++) v0[e * nv + j] = (float)(0.3 * u(rng));
    }

    // ctrlの中心: qpos0でのactuator_length
    std::vector<double> base(std::max(nu, 1), 0.0);
    {
        mjData* d0 = mj_makeData(m);
        for (int j = 0; j < nq; j++) d0->qpos[j] = m->qpos0[j];
        mj_forward(m, d0);
        for (int a = 0; a < nu; a++) base[a] = d0->actuator_length[a];
        mj_deleteData(d0);
    }
    auto ctrl_at = [&](int e, int a, int t) -> float {
        bool servo = m->actuator_biasprm[mjNBIAS * a + 1] != 0;
        if (!servo) return (float)(0.5 + 0.2 * (1 + std::sin(0.3 * a + e)));  // gain2等: 正値(ctrl依存の速度微分の符号を固定)
        return (float)(base[a] + 0.1 + 0.05 * std::sin(0.1 * t + 0.7 * a + e));
    };

    auto run_cpu = [&](bool euler, std::vector<double>& q, std::vector<double>& v) {
        mjModel* mm = mj_copyModel(nullptr, m);
        if (euler) mm->opt.integrator = mjINT_EULER;
        mjData* d = mj_makeData(mm);
        q.assign(B * nq, 0.0); v.assign(B * nv, 0.0);
        for (int e = 0; e < B; e++) {
            mj_resetData(mm, d);
            for (int j = 0; j < nq; j++) d->qpos[j] = q0[e * nq + j];
            for (int j = 0; j < nv; j++) d->qvel[j] = v0[e * nv + j];
            for (int t = 0; t < steps; t++) {
                for (int a = 0; a < nu; a++) d->ctrl[a] = ctrl_at(e, a, t);
                mj_step(mm, d);
            }
            for (int j = 0; j < nq; j++) q[e * nq + j] = d->qpos[j];
            for (int j = 0; j < nv; j++) v[e * nv + j] = d->qvel[j];
        }
        mj_deleteData(d); mj_deleteModel(mm);
    };
    std::vector<double> cq, cv, eq_, ev_;
    run_cpu(false, cq, cv);
    run_cpu(true, eq_, ev_);

    MjmlxBatchedConfig cg = {};
    cg.num_envs = B; cg.use_gpu = 1; cg.integrator = MJMLX_INTEGRATOR_EULER;  // 実際の積分器はモデルのXMLが決める
    auto* gpu = mjmlx_batched_create(model, &cg);
    std::vector<int> mask(B, 1);
    mjmlx_batched_reset(gpu, mask.data());
    mjmlx_batched_set_state(gpu, q0.data(), v0.data());
    std::vector<float> ctrl(B * std::max(nu, 1), 0.f), gq(B * nq), gv(B * nv);
    int a_, b_;
    for (int t = 0; t < steps; t++) {
        for (int e = 0; e < B; e++) for (int a = 0; a < nu; a++) ctrl[e * nu + a] = ctrl_at(e, a, t);
        mjmlx_batched_step(gpu, nu ? ctrl.data() : nullptr);
    }
    mjmlx_batched_get_state(gpu, gq.data(), gv.data(), &a_, &b_);

    bool finite = true;
    double dq = 0, dv = 0, effect_q = 0, gpu_vs_euler = 0;
    for (int e = 0; e < B; e++) {
        for (int j = 0; j < nq; j++) {
            double g = gq[e * nq + j];
            finite &= std::isfinite(g);
            dq = std::max(dq, std::fabs(g - cq[e * nq + j]));
            effect_q = std::max(effect_q, std::fabs(cq[e * nq + j] - eq_[e * nq + j]));
            gpu_vs_euler = std::max(gpu_vs_euler, std::fabs(g - eq_[e * nq + j]));
        }
        for (int j = 0; j < nv; j++) { finite &= std::isfinite(gv[e * nv + j]); dv = std::max(dv, std::fabs(gv[e * nv + j] - cv[e * nv + j])); }
    }
    printf("GPU vs CPU(implicit): dq=%.3e dv=%.3e | CPU(implicit) vs CPU(Euler)=%.3e  GPU vs CPU(Euler)=%.3e\n", dq, dv, effect_q, gpu_vs_euler);

    TEST_BEGIN("finite");
    CHECK(finite, "GPUの状態にNaN/Inf");
    TEST_END();
    TEST_BEGIN("gpu_vs_cpu_qpos");
    CHECK_LT(dq, tol_q, "qpos差");
    TEST_END();
    TEST_BEGIN("gpu_vs_cpu_qvel");
    CHECK_LT(dv, tol_v, "qvel差");
    TEST_END();
    TEST_BEGIN("implicit_is_active");
    CHECK_GT(effect_q, min_effect, "implicitとEulerのCPUが同じ(テスト条件が陰的項を試せていない)");
    CHECK_GT(gpu_vs_euler, min_effect, "GPUがEulerのCPUと同じ(GPUが陰的項を無視している)");
    TEST_END();
    mjmlx_batched_free(gpu);
    TEST_EXIT();
}
