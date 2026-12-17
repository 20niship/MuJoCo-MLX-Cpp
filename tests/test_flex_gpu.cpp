// flex(布/ソリッド)のGPUバッチ実装をMuJoCo 4.0.1 CPUと同じ初期状態から数百step回して比較する。
// 使い方: test_flex_gpu <model.xml> [--steps N] [--tol-q x] [--tol-v x] [--perturb s]
#include "test_utils.h"
#include <algorithm>
#include <random>

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "Usage: test_flex_gpu <model.xml> [--steps N] [--tol-q x] [--tol-v x] [--perturb s]\n"); return 1; }
    int steps = 400;
    double tol_q = 1e-4, tol_v = 2e-3, perturb = 0.02;
    int iters = 0, max_con = 0, max_efc = 0;
    double min_effect = 0;
    for (int i = 2; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--steps") steps = atoi(argv[i + 1]);
        else if (a == "--tol-q") tol_q = atof(argv[i + 1]);
        else if (a == "--tol-v") tol_v = atof(argv[i + 1]);
        else if (a == "--perturb") perturb = atof(argv[i + 1]);
        else if (a == "--iters") iters = atoi(argv[i + 1]);  // GPUソルバのNewton反復数(0=既定)
        else if (a == "--min-effect") min_effect = atof(argv[i + 1]);  // 接触・等式を無効にしたCPUとの差の下限(GPUが接触を無視していない確認)
        else if (a == "--max-con") max_con = atoi(argv[i + 1]);
        else if (a == "--max-efc") max_efc = atoi(argv[i + 1]);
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
        for (int j = 0; j < m->njnt; j++) {  // free/ballのクォータニオンは正規化する
            if (m->jnt_type[j] != mjJNT_FREE && m->jnt_type[j] != mjJNT_BALL) continue;
            float* qq = &q0[e * nq + m->jnt_qposadr[j] + (m->jnt_type[j] == mjJNT_FREE ? 3 : 0)];
            double n = std::sqrt((double)qq[0] * qq[0] + (double)qq[1] * qq[1] + (double)qq[2] * qq[2] + (double)qq[3] * qq[3]);
            for (int k = 0; k < 4; k++) qq[k] = (float)(qq[k] / n);
        }
        for (int j = 0; j < nv; j++) v0[e * nv + j] = (float)(e == 0 ? 0.0 : 0.1 * u(rng));
    }
    std::vector<double> cq(B * nq), cv(B * nv), nq_(B * nq);
    auto run_cpu = [&](bool no_contact, std::vector<double>& q, std::vector<double>& v) {
        mjModel* mm = mj_copyModel(nullptr, m);
        if (no_contact) mm->opt.disableflags |= mjDSBL_CONTACT | mjDSBL_EQUALITY;
        mjData* d = mj_makeData(mm);
        for (int e = 0; e < B; e++) {
            mj_resetData(mm, d);
            for (int j = 0; j < nq; j++) d->qpos[j] = q0[e * nq + j];
            for (int j = 0; j < nv; j++) d->qvel[j] = v0[e * nv + j];
            for (int t = 0; t < steps; t++) { mj_step(mm, d); if (getenv("FLEX_VERBOSE") && t == 0 && !no_contact) printf("  cpu env%d ncon(after step1)=%d\n", e, d->ncon); }
            for (int j = 0; j < nq; j++) q[e * nq + j] = d->qpos[j];
            for (int j = 0; j < nv; j++) v[e * nv + j] = d->qvel[j];
        }
        mj_deleteData(d); mj_deleteModel(mm);
    };
    run_cpu(false, cq, cv);
    std::vector<double> nv_(B * nv);
    if (min_effect > 0) run_cpu(true, nq_, nv_);

    MjmlxBatchedConfig cg = {};
    cg.num_envs = B; cg.use_gpu = 1; cg.integrator = MJMLX_INTEGRATOR_EULER;
    cg.solver_iterations = iters; cg.max_contacts = max_con; cg.max_constraints = max_efc;
    auto* gpu = mjmlx_batched_create(model, &cg);
    std::vector<int> mask(B, 1);
    mjmlx_batched_reset(gpu, mask.data());
    mjmlx_batched_set_state(gpu, q0.data(), v0.data());
    std::vector<float> gq(B * nq), gv(B * nv);
    int a, b;
    for (int t = 0; t < steps; t++) mjmlx_batched_step(gpu, nullptr);
    mjmlx_batched_get_state(gpu, gq.data(), gv.data(), &a, &b);

    bool finite = true;
    double dq = 0, dv = 0, mq = 0, effect = 0, gpu_vs_noc = 0;
    for (int e = 0; e < B; e++) {
        for (int j = 0; j < nq; j++) {
            finite &= std::isfinite(gq[e * nq + j]);
            dq = std::max(dq, std::fabs(gq[e * nq + j] - cq[e * nq + j]));
            mq = std::max(mq, std::fabs(cq[e * nq + j] - q0[e * nq + j]));
            if (min_effect > 0) { effect = std::max(effect, std::fabs(cq[e * nq + j] - nq_[e * nq + j])); gpu_vs_noc = std::max(gpu_vs_noc, std::fabs(gq[e * nq + j] - nq_[e * nq + j])); }
        }
        for (int j = 0; j < nv; j++) { finite &= std::isfinite(gv[e * nv + j]); dv = std::max(dv, std::fabs(gv[e * nv + j] - cv[e * nv + j])); }
    }
    if (getenv("FLEX_VERBOSE")) for (int j = 0; j < nv && j < 12; j++) printf("  q[%d] gpu=%.5g cpu=%.5g  v gpu=%.5g cpu=%.5g\n", j, gq[j], cq[j], gv[j], cv[j]);
    if (getenv("FLEX_VERBOSE")) for (int e = 0; e < B; e++) {
        double a = 0, b2 = 0; int ja = 0, jb = 0;
        for (int j = 0; j < nq; j++) if (std::fabs(gq[e * nq + j] - cq[e * nq + j]) > a) { a = std::fabs(gq[e * nq + j] - cq[e * nq + j]); ja = j; }
        for (int j = 0; j < nv; j++) if (std::fabs(gv[e * nv + j] - cv[e * nv + j]) > b2) { b2 = std::fabs(gv[e * nv + j] - cv[e * nv + j]); jb = j; }
        printf("  env%d: dq=%.3e (j=%d) dv=%.3e (j=%d: gpu %.5g cpu %.5g)\n", e, a, ja, b2, jb, gv[e * nv + jb], cv[e * nv + jb]);
    }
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
    if (min_effect > 0) {
        printf("接触無効のCPUとの差: CPU(接触有効)=%.3e GPU=%.3e\n", effect, gpu_vs_noc);
        TEST_BEGIN("contact_is_active");
        CHECK_GT(effect, min_effect, "接触を無効にしてもCPUが変わらない(テスト条件が接触を試せていない)");
        CHECK_GT(gpu_vs_noc, min_effect, "GPUが接触無効のCPUと同じ(GPUが接触を無視している)");
        TEST_END();
    }
    mjmlx_batched_free(gpu);
    TEST_EXIT();
}
