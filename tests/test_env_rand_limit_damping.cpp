// env別のJOINT_LIMIT / TENDON_DAMPING / ACT_DAMPING を、同じ値に編集した個別のmjModel(MuJoCo C)の軌道と比べる。
#include "test_utils.h"
#include <algorithm>
#include <functional>

namespace {
constexpr int B = 5;
constexpr int STEPS = 400;
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "Usage: test_env_rand_limit_damping <model.xml>\n"); return 1; }
    printf("=== test_env_rand_limit_damping (%s) ===\n", argv[1]);
    auto* model = mjmlx_load_model(argv[1]);
    if (!model) { fprintf(stderr, "FAIL: load\n"); return 1; }
    const mjModel* m = (const mjModel*)mjmlx_get_mj_model(model);
    const int nq = m->nq, nv = m->nv, nu = m->nu;
    const int jh1 = mj_name2id(m, mjOBJ_JOINT, "h1");

    std::vector<double> q0(nq, 0.0), v0(nv, 0.0);
    q0[1] = 0.8; q0[2] = 0.8; v0[1] = 1.0;  // h2, h3は傾けて振る。h2に初速
    std::vector<float> fq(B * nq), fv(B * nv);
    for (int e = 0; e < B; e++) { for (int i = 0; i < nq; i++) fq[e * nq + i] = (float)q0[i]; for (int i = 0; i < nv; i++) fv[e * nv + i] = (float)v0[i]; }

    auto make = [&](int flags) {
        MjmlxBatchedConfig cfg = {};
        cfg.num_envs = B; cfg.use_gpu = 1; cfg.integrator = MJMLX_INTEGRATOR_EULER; cfg.domain_rand = flags; cfg.solver_iterations = 50;
        auto* s = mjmlx_batched_create(model, &cfg);
        if (s) mjmlx_batched_set_state(s, fq.data(), fv.data());
        return s;
    };
    const std::vector<float> ctrl(B * nu, 0.6f);
    auto run_gpu = [&](MjmlxBatchedSim* s, std::vector<float>& q, std::vector<float>& v) {
        for (int t = 0; t < STEPS; t++) mjmlx_batched_step(s, ctrl.data());
        q.resize(B * nq); v.resize(B * nv);
        int a, b; mjmlx_batched_get_state(s, q.data(), v.data(), &a, &b);
    };
    auto run_cpu = [&](int e, const std::function<void(mjModel*, int)>& edit, std::vector<double>& q, std::vector<double>& v) {
        mjModel* mm = mj_copyModel(nullptr, m);
        edit(mm, e);
        mjData* d = mj_makeData(mm);
        for (int i = 0; i < nq; i++) d->qpos[i] = q0[i];
        for (int i = 0; i < nv; i++) d->qvel[i] = v0[i];
        for (int t = 0; t < STEPS; t++) { for (int a = 0; a < nu; a++) d->ctrl[a] = 0.6; mj_step(mm, d); }
        q.assign(d->qpos, d->qpos + nq); v.assign(d->qvel, d->qvel + nv);
        mj_deleteData(d); mj_deleteModel(mm);
    };

    // env別の値。env0は名目値(恒等)
    const float lsr[B][2] = {{0.02f, 1.f}, {0.06f, 1.f}, {0.02f, 0.4f}, {0.04f, 2.f}, {0.1f, 0.7f}};
    const float lsi[B][5] = {{0.9f, 0.95f, 0.001f, 0.5f, 2.f}, {0.9f, 0.95f, 0.001f, 0.5f, 2.f}, {0.5f, 0.8f, 0.01f, 0.5f, 2.f}, {0.9f, 0.95f, 0.001f, 0.5f, 2.f}, {0.7f, 0.9f, 0.005f, 0.3f, 3.f}};
    const float tds[B] = {1.0f, 2.5f, 0.3f, 4.0f, 0.0f};
    const float ads[B] = {1.0f, 3.0f, 0.2f, 0.0f, 2.0f};

    struct Item { const char* name; int flag; int joint; };  // joint: 比べる関節(qposのindex)
    const Item items[] = {{"joint_limit", MJMLX_DR_JOINT_LIMIT, 0}, {"tendon_damping", MJMLX_DR_TENDON_DAMPING, 1}, {"act_damping", MJMLX_DR_ACT_DAMPING, 2}};
    for (const auto& it : items) {
        auto* sim = make(it.flag);
        if (!sim) { fprintf(stderr, "FAIL: create %s\n", it.name); return 1; }
        MjmlxEnvParamsEx p = {};
        std::vector<float> sr(B * 2), si(B * 5), td(B * m->ntendon), ad(B * nu);
        for (int e = 0; e < B; e++) {
            std::copy(lsr[e], lsr[e] + 2, sr.begin() + e * 2); std::copy(lsi[e], lsi[e] + 5, si.begin() + e * 5);
            td[e * m->ntendon] = tds[e]; ad[e * nu] = ads[e];
        }
        if (it.flag == MJMLX_DR_JOINT_LIMIT) { p.joint_limit_solref = sr.data(); p.joint_limit_solimp = si.data(); }
        if (it.flag == MJMLX_DR_TENDON_DAMPING) p.tendon_damping_scale = td.data();
        if (it.flag == MJMLX_DR_ACT_DAMPING) p.actuator_damping_scale = ad.data();
        int rc = mjmlx_batched_set_env_params_ex(sim, nullptr, B, &p);
        std::vector<float> gq, gv; run_gpu(sim, gq, gv);
        double worst = 0, worst_v = 0, eff = 0;
        for (int e = 0; e < B; e++) {
            auto edit = [&](mjModel* mm, int ee) {
                if (it.flag == MJMLX_DR_JOINT_LIMIT) { for (int k = 0; k < 2; k++) mm->jnt_solref[jh1 * 2 + k] = lsr[ee][k]; for (int k = 0; k < 5; k++) mm->jnt_solimp[jh1 * mjNIMP + k] = lsi[ee][k]; }
                if (it.flag == MJMLX_DR_TENDON_DAMPING) mm->tendon_damping[0] *= tds[ee];
                if (it.flag == MJMLX_DR_ACT_DAMPING) mm->actuator_biasprm[0 * mjNBIAS + 2] *= ads[ee];
            };
            std::vector<double> cq, cv, bq, bv;
            run_cpu(e, edit, cq, cv);
            run_cpu(e, [](mjModel*, int) {}, bq, bv);
            worst = std::max(worst, std::fabs(gq[e * nq + it.joint] - cq[it.joint]));
            worst_v = std::max(worst_v, std::fabs(gv[e * nv + it.joint] - cv[it.joint]));
            eff = std::max(eff, std::fabs(cq[it.joint] - bq[it.joint]));
            printf("  %s env%d: gpu q=%.5f cpu q=%.5f (名目 %.5f)\n", it.name, e, gq[e * nq + it.joint], cq[it.joint], bq[it.joint]);
        }
        printf("%-16s: worst qpos diff vs MuJoCo C = %.3e, qvel = %.3e (編集の効果 %.3e)\n", it.name, worst, worst_v, eff);
        char nm[96]; snprintf(nm, sizeof nm, "%s matches MuJoCo C", it.name);
        TEST_BEGIN(nm);
        CHECK(rc == 0, "set_env_params_ex rc");
        CHECK_LT(worst, 1e-3, "qpos [rad]");
        CHECK_LT(worst_v, 1e-2, "qvel [rad/s]");
        CHECK_GT(eff, 0.01, "テスト条件が項目の効果を試せている");
        TEST_END();
        mjmlx_batched_free(sim);
    }

    // 全項目を有効にして値を名目のまま(set_env_params_exを呼ばない)なら、domain_rand=0の素のGPUと同じ結果で、MuJoCo Cの名目とも一致する
    {
        auto* plain = make(0);
        auto* rnd = make(MJMLX_DR_JOINT_LIMIT | MJMLX_DR_TENDON_DAMPING | MJMLX_DR_ACT_DAMPING);
        std::vector<float> pq, pv, rq, rv; run_gpu(plain, pq, pv); run_gpu(rnd, rq, rv);
        double d = 0, dc = 0;
        for (int i = 0; i < B * nq; i++) d = std::max(d, (double)std::fabs(pq[i] - rq[i]));
        std::vector<double> cq, cv; run_cpu(0, [](mjModel*, int) {}, cq, cv);
        for (int e = 0; e < B; e++) for (int i = 0; i < nq; i++) dc = std::max(dc, std::fabs(rq[e * nq + i] - cq[i]));
        printf("nominal: DR有効(値は名目) vs DR無効 = %.3e, vs MuJoCo C = %.3e\n", d, dc);
        TEST_BEGIN("nominal values == plain GPU == MuJoCo C");
        CHECK_LT(d, 1e-6, "DR有効(名目値) vs DR無効");
        CHECK_LT(dc, 1e-3, "vs MuJoCo C");
        TEST_END();
        // 無効な項目の設定は拒否
        MjmlxEnvParamsEx p = {}; std::vector<float> g(B, 1.f); p.tendon_damping_scale = g.data();
        auto* lim_only = make(MJMLX_DR_JOINT_LIMIT);
        TEST_BEGIN("disabled item rejected");
        CHECK(mjmlx_batched_set_env_params_ex(plain, nullptr, B, &p) == -1, "plain sim");
        CHECK(mjmlx_batched_set_env_params_ex(lim_only, nullptr, B, &p) == -1, "TENDON_DAMPING not enabled");
        TEST_END();
        mjmlx_batched_free(plain); mjmlx_batched_free(rnd); mjmlx_batched_free(lim_only);
    }
    mjmlx_free_model(model);
    TEST_EXIT();
}
