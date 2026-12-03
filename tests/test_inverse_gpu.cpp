// GPUのinverseは拘束力を含まないため、接触/拘束が無い自由空間の状態だけで mj_inverse と比較する。
#include "test_utils.h"
#include <algorithm>
#include <random>

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "Usage: test_inverse_gpu <model.xml> [--perturb s] [--lift z] [--tol rel] [--samples n]\n"); return 1; }
    double perturb = 0.1, lift = 0, tol = 1e-4;
    int samples = 3;
    for (int i = 2; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--perturb") perturb = atof(argv[i + 1]);
        else if (a == "--lift") lift = atof(argv[i + 1]);  // 先頭がfree jointならz[m]を足して床との接触を避ける
        else if (a == "--tol") tol = atof(argv[i + 1]);
        else if (a == "--samples") samples = atoi(argv[i + 1]);
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }
    printf("=== test_inverse_gpu (%s) ===\n", argv[1]);
    auto* model = mjmlx_load_model(argv[1]);
    if (!model) { fprintf(stderr, "FAIL: load\n"); return 1; }
    const mjModel* m = (const mjModel*)mjmlx_get_mj_model(model);
    const int nq = m->nq, nv = m->nv, nu = m->nu, B = 8;
    mjData* d = mj_makeData(m);
    std::mt19937 rng(11);
    std::normal_distribution<double> g(0.0, 1.0);

    MjmlxBatchedConfig cfg = {};
    cfg.num_envs = B; cfg.use_gpu = 1; cfg.integrator = MJMLX_INTEGRATOR_EULER;
    auto* gpu = mjmlx_batched_create(model, &cfg);
    if (!gpu) { fprintf(stderr, "FAIL: create\n"); return 1; }
    std::vector<int> mask(B, 1);
    mjmlx_batched_reset(gpu, mask.data());

    double worst_inv = 0, worst_rt = 0;
    int bad_env = 0;
    for (int s = 0; s < samples; s++) {
        std::vector<float> q(B * nq), v(B * nv), qacc(B * nv), ref(B * nv), rt(B * nv), qacc_fwd(B * nv);
        for (int e = 0; e < B; e++) {
            // 接触も拘束も無い状態(ncon==0 && nefc==0)が出るまでサンプルし直す(試行が進むほど摂動を小さくする)
            bool ok = false;
            for (int tries = 0; tries < 500 && !ok; tries++) {
                mj_resetData(m, d);
                for (int j = 0; j < nq; j++) d->qpos[j] = m->qpos0[j] + perturb * g(rng) * (1.0 / (1 + tries / 50));
                if (lift != 0 && m->njnt > 0 && m->jnt_type[0] == mjJNT_FREE) d->qpos[2] += lift;
                for (int j = 0; j < m->njnt; j++) {
                    if (m->jnt_type[j] != mjJNT_FREE && m->jnt_type[j] != mjJNT_BALL) continue;
                    double* qq = &d->qpos[m->jnt_qposadr[j] + (m->jnt_type[j] == mjJNT_FREE ? 3 : 0)];
                    double n = std::sqrt(qq[0] * qq[0] + qq[1] * qq[1] + qq[2] * qq[2] + qq[3] * qq[3]);
                    for (int k = 0; k < 4; k++) qq[k] /= n;
                }
                for (int j = 0; j < nv; j++) d->qvel[j] = 0.5 * g(rng);
                for (int j = 0; j < nu; j++) d->ctrl[j] = 0.3 * g(rng);
                mj_forward(m, d);
                ok = d->ncon == 0 && d->nefc == 0;
            }
            if (!ok) bad_env++;
            for (int j = 0; j < nq; j++) q[e * nq + j] = (float)d->qpos[j];
            for (int j = 0; j < nv; j++) v[e * nv + j] = (float)d->qvel[j];
            // (2) forwardのqaccとqfrc_actuator(appliedは0)
            for (int j = 0; j < nv; j++) { qacc_fwd[e * nv + j] = (float)d->qacc[j]; rt[e * nv + j] = (float)d->qfrc_actuator[j]; }
            // (1) 任意のqacc
            for (int j = 0; j < nv; j++) { d->qacc[j] = 2.0 * g(rng); qacc[e * nv + j] = (float)d->qacc[j]; }
            mj_inverse(m, d);
            for (int j = 0; j < nv; j++) ref[e * nv + j] = (float)d->qfrc_inverse[j];
        }
        mjmlx_batched_set_state(gpu, q.data(), v.data());
        std::vector<float> out(B * nv), out_rt(B * nv);
        mjmlx_batched_inverse(gpu, qacc.data(), out.data());
        mjmlx_batched_inverse(gpu, qacc_fwd.data(), out_rt.data());
        for (int e = 0; e < B; e++) {
            double scale = 1e-3, scale_rt = 1e-3;
            for (int j = 0; j < nv; j++) { scale = std::max(scale, (double)std::fabs(ref[e * nv + j])); scale_rt = std::max(scale_rt, (double)std::fabs(rt[e * nv + j])); }
            for (int j = 0; j < nv; j++) {
                worst_inv = std::max(worst_inv, std::fabs(out[e * nv + j] - ref[e * nv + j]) / scale);
                worst_rt = std::max(worst_rt, std::fabs(out_rt[e * nv + j] - rt[e * nv + j]) / scale_rt);
            }
        }
    }
    printf("max rel err: inverse vs mj_inverse=%.3e, roundtrip vs qfrc_actuator=%.3e (自由空間でない試行 %d)\n", worst_inv, worst_rt, bad_env);

    TEST_BEGIN("free_space_states_found");
    CHECK(bad_env == 0, "接触/拘束の無い状態が作れなかった(--perturb/--liftを調整)");
    TEST_END();
    TEST_BEGIN("inverse_vs_mj_inverse");
    CHECK_LT(worst_inv, tol, "qfrc_inverseの相対誤差");
    TEST_END();
    TEST_BEGIN("forward_inverse_roundtrip");
    CHECK_LT(worst_rt, tol * 3, "forwardのqaccをinverseに入れた結果がqfrc_actuatorと一致しない");
    TEST_END();
    mjmlx_batched_free(gpu);
    mj_deleteData(d);
    TEST_EXIT();
}
