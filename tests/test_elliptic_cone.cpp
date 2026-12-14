// 楕円錐のGPUソルバをCPU(楕円)と比べる。ピラミッド錐の既存GPUソルバの誤差(接触点の置き方などの衝突側の差)を基準に、それより悪化しないことと、CPUのピラミッド錐とは区別できること(楕円が効いていること)も確かめる。
#include "test_utils.h"
#include <algorithm>
#include <fstream>
#include <random>
#include <sstream>

static std::string replace_first(std::string s, const std::string& from, const std::string& to) {
    size_t p = s.find(from);
    if (p != std::string::npos) s.replace(p, from.size(), to);
    return s;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "Usage: test_elliptic_cone <model.xml> [--steps N] [--tol-q x] [--tol-v x] [--min-effect x] [--perturb s] [--iters n] [--force-elliptic] [--static-max x] [--envs B] [--rel x]\n"); return 1; }
    int steps = 300, iters = 0, B = 4;
    double tol_q = 2e-2, tol_v = 1e-1, min_effect = 0, perturb = 0.1, static_max = -1, rel = 1.5;
    bool force_ell = false, legacy = false;  // legacy: 高速経路(island等、自由関節14個以上で自動on)を使わず従来のNewtonソルバにする
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--force-elliptic") { force_ell = true; continue; }
        if (a == "--legacy") { legacy = true; continue; }
        if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); return 1; }
        if (a == "--steps") steps = atoi(argv[++i]);
        else if (a == "--tol-q") tol_q = atof(argv[++i]);
        else if (a == "--tol-v") tol_v = atof(argv[++i]);
        else if (a == "--min-effect") min_effect = atof(argv[++i]);
        else if (a == "--perturb") perturb = atof(argv[++i]);
        else if (a == "--iters") iters = atoi(argv[++i]);
        else if (a == "--static-max") static_max = atof(argv[++i]);
        else if (a == "--envs") B = atoi(argv[++i]);
        else if (a == "--rel") rel = atof(argv[++i]);
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }
    std::ifstream f(argv[1]);
    std::stringstream ss; ss << f.rdbuf();
    std::string xml_ell = ss.str();
    if (force_ell) xml_ell = replace_first(xml_ell, "<option ", "<option cone=\"elliptic\" ");  // contact_stress.xml等、ピラミッド既定のモデル用
    std::string xml_pyr = replace_first(xml_ell, "cone=\"elliptic\"", "cone=\"pyramidal\"");
    std::string p_ell = write_temp_xml(xml_ell.c_str()), p_pyr = write_temp_xml(xml_pyr.c_str());
    printf("=== test_elliptic_cone (%s) steps=%d envs=%d ===\n", argv[1], steps, B);
    auto* model = mjmlx_load_model(p_ell.c_str());
    auto* model_pyr = mjmlx_load_model(p_pyr.c_str());
    unlink(p_ell.c_str()); unlink(p_pyr.c_str());
    if (!model || !model_pyr) { fprintf(stderr, "FAIL: load\n"); return 1; }
    const mjModel* m = (const mjModel*)mjmlx_get_mj_model(model);
    const int nq = m->nq, nv = m->nv, nu = m->nu;
    if (m->opt.cone != mjCONE_ELLIPTIC) { fprintf(stderr, "FAIL: model is not elliptic\n"); return 1; }

    // env別の初期状態: env0は無摂動、他は自由関節の水平方向の位置と、水平速度・角速度に摂動を足す(鉛直には動かさず落下/跳ね返りの衝突差を入れない)。
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::vector<float> q0(B * nq), v0(B * nv, 0.f);
    for (int e = 0; e < B; e++) {
        for (int j = 0; j < nq; j++) q0[e * nq + j] = (float)m->qpos0[j];
        if (e == 0) continue;
        for (int j = 0; j < m->njnt; j++) {
            if (m->jnt_type[j] != mjJNT_FREE) continue;
            int qa = m->jnt_qposadr[j], da = m->jnt_dofadr[j];
            for (int k = 0; k < 2; k++) { q0[e * nq + qa + k] += (float)(0.05 * u(rng)); v0[e * nv + da + k] = (float)(3.0 * perturb * u(rng)); }
            for (int k = 3; k < 6; k++) v0[e * nv + da + k] = (float)(3.0 * perturb * u(rng));
        }
    }

    auto run_cpu = [&](bool pyramidal, std::vector<double>& q, std::vector<double>& v) {
        mjModel* mm = mj_copyModel(nullptr, m);
        if (pyramidal) mm->opt.cone = mjCONE_PYRAMIDAL;
        mjData* d = mj_makeData(mm);
        q.assign(B * nq, 0.0); v.assign(B * nv, 0.0);
        for (int e = 0; e < B; e++) {
            mj_resetData(mm, d);
            for (int j = 0; j < nq; j++) d->qpos[j] = q0[e * nq + j];
            for (int j = 0; j < nv; j++) d->qvel[j] = v0[e * nv + j];
            for (int t = 0; t < steps; t++) mj_step(mm, d);
            for (int j = 0; j < nq; j++) q[e * nq + j] = d->qpos[j];
            for (int j = 0; j < nv; j++) v[e * nv + j] = d->qvel[j];
        }
        mj_deleteData(d); mj_deleteModel(mm);
    };
    std::vector<double> eq, ev, pq, pv;
    run_cpu(false, eq, ev);
    run_cpu(true, pq, pv);

    auto run_gpu = [&](MjmlxModel* mdl, std::vector<float>& gq, std::vector<float>& gv) {
        MjmlxBatchedConfig cg = {};
        cg.legacy = legacy ? 1 : 0;
        cg.num_envs = B; cg.use_gpu = 1; cg.integrator = MJMLX_INTEGRATOR_EULER; cg.solver_iterations = iters;
        auto* gpu = mjmlx_batched_create(mdl, &cg);
        std::vector<int> mask(B, 1);
        mjmlx_batched_reset(gpu, mask.data());
        mjmlx_batched_set_state(gpu, q0.data(), v0.data());
        std::vector<float> ctrl(B * std::max(nu, 1), 0.f);
        gq.assign(B * nq, 0.f); gv.assign(B * nv, 0.f);
        int a, b;
        for (int t = 0; t < steps; t++) mjmlx_batched_step(gpu, nu ? ctrl.data() : nullptr);
        mjmlx_batched_get_state(gpu, gq.data(), gv.data(), &a, &b);
        mjmlx_batched_free(gpu);
    };
    std::vector<float> gq, gv, gpq, gpv;
    run_gpu(model, gq, gv);
    run_gpu(model_pyr, gpq, gpv);

    bool finite = true;
    double dq = 0, dv = 0, dq_pyr = 0, effect = 0, moved = 0, base_q = 0, base_v = 0;
    for (int e = 0; e < B; e++) {
        for (int j = 0; j < nq; j++) {
            finite &= std::isfinite(gq[e * nq + j]);
            if (getenv("ELL_DEBUG") && std::fabs((double)gq[e * nq + j] - eq[e * nq + j]) > 1e-2) printf("  env%d q[%d]: gpu=%.5f cpu_ell=%.5f cpu_pyr=%.5f q0=%.5f\n", e, j, gq[e * nq + j], eq[e * nq + j], pq[e * nq + j], q0[e * nq + j]);
            dq = std::max(dq, std::fabs((double)gq[e * nq + j] - eq[e * nq + j]));
            dq_pyr = std::max(dq_pyr, std::fabs((double)gq[e * nq + j] - pq[e * nq + j]));
            effect = std::max(effect, std::fabs(eq[e * nq + j] - pq[e * nq + j]));
            moved = std::max(moved, std::fabs((double)gq[e * nq + j] - q0[e * nq + j]));
            base_q = std::max(base_q, std::fabs((double)gpq[e * nq + j] - pq[e * nq + j]));
        }
        for (int j = 0; j < nv; j++) {
            finite &= std::isfinite(gv[e * nv + j]);
            if (getenv("ELL_DEBUG") && std::fabs((double)gv[e * nv + j] - ev[e * nv + j]) > 5e-2) printf("  env%d v[%d]: gpu=%.5f cpu_ell=%.5f cpu_pyr=%.5f\n", e, j, gv[e * nv + j], ev[e * nv + j], pv[e * nv + j]);
            dv = std::max(dv, std::fabs((double)gv[e * nv + j] - ev[e * nv + j]));
            base_v = std::max(base_v, std::fabs((double)gpv[e * nv + j] - pv[e * nv + j]));
        }
    }
    printf("GPU(elliptic) vs CPU(elliptic): dq=%.3e dv=%.3e | 基準 GPU(pyramidal) vs CPU(pyramidal): dq=%.3e dv=%.3e\n", dq, dv, base_q, base_v);
    printf("GPU(elliptic) vs CPU(pyramidal): dq=%.3e | CPU ell vs pyr: %.3e | GPU max|q-q0|=%.3e\n", dq_pyr, effect, moved);

    TEST_BEGIN("finite");
    CHECK(finite, "GPUの状態にNaN/Inf");
    TEST_END();
    TEST_BEGIN("gpu_vs_cpu_elliptic");
    CHECK_LT(dq, tol_q, "qpos差");
    CHECK_LT(dv, tol_v, "qvel差");
    TEST_END();
    TEST_BEGIN("elliptic_not_worse_than_pyramidal_baseline");
    CHECK_LT(dq, rel * base_q + 1e-4, "楕円錐のGPU-CPU差が、ピラミッド錐のGPU-CPU差(基準)より悪い");
    CHECK_LT(dv, rel * base_v + 1e-3, "楕円錐のGPU-CPU差(qvel)が基準より悪い");
    TEST_END();
    if (min_effect > 0) {
        TEST_BEGIN("elliptic_is_effective");
        CHECK_GT(effect, min_effect, "CPUの楕円錐とピラミッド錐が変わらない(テスト条件が錐の違いを試せていない)");
        CHECK_GT(dq_pyr, dq, "GPUがCPUのピラミッド錐より楕円錐に近くない(GPUが楕円錐を解いていない)");
        TEST_END();
    }
    if (static_max >= 0) {
        TEST_BEGIN("static_friction_holds");
        CHECK_LT(moved, static_max, "静止摩擦で止まるはずの物体が動いた");
        TEST_END();
    }
    TEST_EXIT();
}
