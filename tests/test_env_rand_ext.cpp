// env別ランダム化の拡張項目を、同じ編集を施したmjModelのMuJoCo Cと比べる。
#include "test_utils.h"
#include <algorithm>
#include <functional>

namespace {
constexpr int B = 5;
int g_steps = 300;

// MuJoCo C: envごとにmjModelを編集して同じ初期状態から走らせる。zminは箱のz最小値(めり込み/バウンス)。
std::vector<double> cpu_run(const mjModel* m, const std::vector<double>& q0, const std::vector<double>& v0, int e, const std::function<void(mjModel*, int)>& edit, std::vector<double>& qv, double* zmin = nullptr) {
    mjModel* mm = mj_copyModel(nullptr, m);
    edit(mm, e);
    mjData* d = mj_makeData(mm);
    for (int i = 0; i < mm->nq; i++) d->qpos[i] = q0[i];
    for (int i = 0; i < mm->nv; i++) d->qvel[i] = v0[i];
    double zm = 1e9;
    for (int t = 0; t < g_steps; t++) { mj_step(mm, d); zm = std::min(zm, d->qpos[2]); }
    std::vector<double> q(d->qpos, d->qpos + mm->nq);
    qv.assign(d->qvel, d->qvel + mm->nv);
    if (zmin) *zmin = zm;
    mj_deleteData(d); mj_deleteModel(mm);
    return q;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "Usage: test_env_rand_ext <env_rand_ext.xml> [--steps N]\n"); return 1; }
    for (int i = 2; i + 1 < argc; i += 2) if (std::string(argv[i]) == "--steps") g_steps = atoi(argv[i + 1]);
    printf("=== test_env_rand_ext (%s) steps=%d ===\n", argv[1], g_steps);
    auto* model = mjmlx_load_model(argv[1]);
    if (!model) { fprintf(stderr, "FAIL: load\n"); return 1; }
    const mjModel* m = (const mjModel*)mjmlx_get_mj_model(model);
    const int nq = m->nq, nv = m->nv, nb = m->nbody;
    const int a1 = nv - 2;  // アームのdof(h1,h2)

    std::vector<double> q0(m->qpos0, m->qpos0 + nq), v0(nv, 0.0);
    q0[2] = 0.13; q0[nq - 2] = 0.9; q0[nq - 1] = -0.5; v0[a1] = 1.0; v0[a1 + 1] = -0.7;
    std::vector<float> fq(B * nq), fv(B * nv);
    for (int e = 0; e < B; e++) { for (int i = 0; i < nq; i++) fq[e * nq + i] = (float)q0[i]; for (int i = 0; i < nv; i++) fv[e * nv + i] = (float)v0[i]; }

    auto make = [&](int flags) {
        MjmlxBatchedConfig cfg = {};
        cfg.num_envs = B; cfg.use_gpu = 1; cfg.integrator = MJMLX_INTEGRATOR_EULER; cfg.domain_rand = flags; cfg.solver_iterations = 50;
        auto* s = mjmlx_batched_create(model, &cfg);
        if (s) mjmlx_batched_set_state(s, fq.data(), fv.data());
        return s;
    };
    // 箱のz最小値を毎stepで取りつつ走らせる
    auto run_gpu = [&](MjmlxBatchedSim* s, std::vector<float>& q, std::vector<float>& v, std::vector<double>& gzmin) {
        q.resize(B * nq); v.resize(B * nv); gzmin.assign(B, 1e9);
        for (int t = 0; t < g_steps; t++) {
            mjmlx_batched_step(s, nullptr);
            int a, b; mjmlx_batched_get_state(s, q.data(), v.data(), &a, &b);
            for (int e = 0; e < B; e++) gzmin[e] = std::min(gzmin[e], (double)q[e * nq + 2]);
        }
    };

    struct Item { const char* name; int flag; };
    const Item items[] = {{"damping", MJMLX_DR_DAMPING}, {"armature", MJMLX_DR_ARMATURE}, {"stiffness", MJMLX_DR_STIFFNESS}, {"gravity", MJMLX_DR_GRAVITY},
                          {"all_dof_and_gravity", MJMLX_DR_DAMPING | MJMLX_DR_ARMATURE | MJMLX_DR_STIFFNESS | MJMLX_DR_GRAVITY}};
    const float sc[B] = {1.0f, 2.5f, 0.3f, 1.7f, 0.0f};
    const float gz[B] = {-9.81f, -4.0f, -15.0f, -9.81f, 0.0f};
    const float gx[B] = {0.0f, 0.0f, 3.0f, -5.0f, 2.0f};
    for (const auto& it : items) {
        const int f = it.flag;
        auto* sim = make(f);
        if (!sim) { fprintf(stderr, "FAIL: create %s\n", it.name); return 1; }
        std::vector<float> dsc(B * nv, 1.f), asc(B * nv, 1.f), ksc(B * nv, 1.f), grav(B * 3);
        for (int e = 0; e < B; e++) {
            for (int d = a1; d < nv; d++) { dsc[e * nv + d] = sc[e] * (d == a1 ? 1.0f : 0.6f + 0.4f * e); asc[e * nv + d] = sc[e] + (d - a1) * 0.5f; ksc[e * nv + d] = 3.0f - sc[e] * (d == a1 ? 1 : 0.5f); }
            grav[e * 3 + 0] = gx[e]; grav[e * 3 + 1] = 0.0f; grav[e * 3 + 2] = gz[e];
        }
        MjmlxEnvParamsEx p = {};
        if (f & MJMLX_DR_DAMPING) p.dof_damping_scale = dsc.data();
        if (f & MJMLX_DR_ARMATURE) p.dof_armature_scale = asc.data();
        if (f & MJMLX_DR_STIFFNESS) p.dof_stiffness_scale = ksc.data();
        if (f & MJMLX_DR_GRAVITY) p.gravity = grav.data();
        int rc = mjmlx_batched_set_env_params_ex(sim, nullptr, B, &p);
        std::vector<float> gq, gv; std::vector<double> gzmin;
        run_gpu(sim, gq, gv, gzmin);
        double worst = 0, eff = 0;
        for (int e = 0; e < B; e++) {
            auto edit = [&](mjModel* mm, int ee) {
                for (int d = a1; d < nv; d++) {
                    if (f & MJMLX_DR_DAMPING) mm->dof_damping[d] *= dsc[ee * nv + d];
                    if (f & MJMLX_DR_ARMATURE) mm->dof_armature[d] *= asc[ee * nv + d];
                    if (f & MJMLX_DR_STIFFNESS) mm->jnt_stiffness[d - a1 + (m->njnt - 2)] *= ksc[ee * nv + d];
                }
                if (f & MJMLX_DR_GRAVITY) for (int k = 0; k < 3; k++) mm->opt.gravity[k] = grav[ee * 3 + k];
            };
            std::vector<double> cv, bv;
            auto cq = cpu_run(m, q0, v0, e, edit, cv);
            auto base = cpu_run(m, q0, v0, e, [](mjModel*, int) {}, bv);
            for (int i = nq - 2; i < nq; i++) { worst = std::max(worst, std::fabs(gq[e * nq + i] - cq[i])); eff = std::max(eff, std::fabs(cq[i] - base[i])); }
            for (int i = a1; i < nv; i++) worst = std::max(worst, 0.1 * std::fabs(gv[e * nv + i] - cv[i]));
        }
        printf("%-22s: worst arm diff vs MuJoCo C = %.3e (編集の効果 %.3e)\n", it.name, worst, eff);
        char nm[96]; snprintf(nm, sizeof nm, "%s matches MuJoCo C", it.name);
        TEST_BEGIN(nm);
        CHECK(rc == 0, "set_env_params_ex rc");
        CHECK_LT(worst, 2e-3, "arm qpos/qvel");
        CHECK_GT(eff, 0.02, "テスト条件が項目の効果を試せている");
        TEST_END();
        mjmlx_batched_free(sim);
    }

    {
        auto* sim = make(MJMLX_DR_DAMPING);
        std::vector<float> g(B * 3, 0.f);
        MjmlxEnvParamsEx p = {}; p.gravity = g.data();
        TEST_BEGIN("disabled item rejected");
        CHECK(mjmlx_batched_set_env_params_ex(sim, nullptr, B, &p) == -1, "gravity not enabled");
        CHECK(mjmlx_batched_set_env_params(sim, nullptr, B, nullptr, nullptr, nullptr, nullptr) == -1, "BASE not enabled");
        TEST_END();
        mjmlx_batched_free(sim);
        TEST_BEGIN("invweight needs base"); CHECK(make(MJMLX_DR_INVWEIGHT) == nullptr, "MJMLX_DR_INVWEIGHT without BASE"); TEST_END();
    }

    // GPUソルバ単体の既存の接触精度(柔らかい接触でMuJoCo Cと大きくずれる)と切り離すため、接触項目は「同じ値をXMLに書いた(コンパイル時定数の)GPUシム」と比べる。
    // MuJoCo Cとの差は参考値として表示する(domain_rand=0の素のGPUでも同じだけずれる)。
    std::string xml_text;
    { FILE* fp = fopen(argv[1], "rb"); char buf[4096]; size_t n; while ((n = fread(buf, 1, sizeof buf, fp)) > 0) xml_text.append(buf, n); fclose(fp); }
    auto replace_all = [](std::string s, const std::string& a, const std::string& b) { for (size_t i = s.find(a); i != std::string::npos; i = s.find(a, i + b.size())) s.replace(i, a.size(), b); return s; };
    auto native_gpu_z = [&](const std::string& xml, std::vector<float>& q) {  // 1envのGPUシム(素の経路)で走らせたqpos
        auto* mdl = mjmlx_load_model_from_string(xml.c_str());
        MjmlxBatchedConfig cfg = {}; cfg.num_envs = 1; cfg.use_gpu = 1; cfg.integrator = MJMLX_INTEGRATOR_EULER; cfg.solver_iterations = 50;
        auto* s = mjmlx_batched_create(mdl, &cfg);
        mjmlx_batched_set_state(s, fq.data(), fv.data());
        double zmin = 1e9; std::vector<float> v(nv); q.resize(nq);
        for (int t = 0; t < g_steps; t++) { mjmlx_batched_step(s, nullptr); int a, b; mjmlx_batched_get_state(s, q.data(), v.data(), &a, &b); zmin = std::min(zmin, (double)q[2]); }
        mjmlx_batched_free(s); mjmlx_free_model(mdl);
        return zmin;
    };

    {
        const float sr[B][2] = {{0.02f, 1.f}, {0.05f, 1.f}, {0.02f, 0.4f}, {0.03f, 2.f}, {-2000.f, -40.f}};
        const float si[B][5] = {{0.9f, 0.95f, 0.001f, 0.5f, 2.f}, {0.9f, 0.95f, 0.001f, 0.5f, 2.f}, {0.9f, 0.95f, 0.001f, 0.5f, 2.f}, {0.5f, 0.8f, 0.01f, 0.5f, 2.f}, {0.9f, 0.95f, 0.001f, 0.5f, 2.f}};
        auto* sim = make(MJMLX_DR_CONTACT);
        MjmlxEnvParamsEx p = {}; p.contact_solref = &sr[0][0]; p.contact_solimp = &si[0][0];
        int rc = mjmlx_batched_set_env_params_ex(sim, nullptr, B, &p);
        std::vector<float> zq, zv; std::vector<double> gzmin;
        run_gpu(sim, zq, zv, gzmin);
        double worst_native = 0, worst_cpu = 0, eff = 0;
        for (int e = 0; e < B; e++) {
            char attr[256];
            snprintf(attr, sizeof attr, " solref=\"%.9g %.9g\" solimp=\"%.9g %.9g %.9g %.9g %.9g\"", sr[e][0], sr[e][1], si[e][0], si[e][1], si[e][2], si[e][3], si[e][4]);
            std::string xml = replace_all(xml_text, "size=\"5 5 0.1\"/>", std::string("size=\"5 5 0.1\"") + attr + "/>");
            xml = replace_all(xml, "size=\"0.1 0.1 0.1\" mass=\"2\"/>", std::string("size=\"0.1 0.1 0.1\" mass=\"2\"") + attr + "/>");
            std::vector<float> nq_;
            double nzmin = native_gpu_z(xml, nq_);
            worst_native = std::max(worst_native, std::max(std::fabs(nzmin - gzmin[e]), (double)std::fabs(nq_[2] - zq[e * nq + 2])));
            auto edit = [&](mjModel* mm, int ee) {
                for (int g = 0; g < mm->ngeom; g++) { for (int k = 0; k < 2; k++) mm->geom_solref[g * 2 + k] = sr[ee][k]; for (int k = 0; k < 5; k++) mm->geom_solimp[g * mjNIMP + k] = si[ee][k]; }
            };
            std::vector<double> cv, bv; double czmin, bzmin;
            auto cq = cpu_run(m, q0, v0, e, edit, cv, &czmin);
            cpu_run(m, q0, v0, e, [](mjModel*, int) {}, bv, &bzmin);
            worst_cpu = std::max(worst_cpu, std::fabs(gzmin[e] - czmin));
            eff = std::max(eff, std::fabs(gzmin[e] - gzmin[0]));
            printf("  env%d zmin: rand-GPU %.4f native-GPU %.4f | MuJoCo C %.4f (cpu z_end %.4f, gpu z_end %.4f)\n", e, gzmin[e], nzmin, czmin, cq[2], zq[e * nq + 2]);
        }
        printf("contact solref/solimp: vs native GPU %.3e, vs MuJoCo C (参考) %.3e\n", worst_native, worst_cpu);
        TEST_BEGIN("contact solref/solimp == GPU with the same values in the XML");
        CHECK(rc == 0, "rc"); CHECK_LT(worst_native, 1e-4, "zmin/z_end vs native GPU"); CHECK_GT(eff, 1e-3, "パラメータが結果を変えている");
        TEST_END();
        mjmlx_batched_free(sim);
    }

    // invweight近似: 全bodyに一様な質量スケールsをかけると、MuJoCoのmj_setConstが再計算するinvweight0は厳密に1/sになる。
    // XMLの質量をs倍したGPUシム(invweight0はMuJoCoのコンパイルで厳密に計算される)と比べる。近似なしの場合のずれも出す。
    {
        const float ms[B] = {1.0f, 3.0f, 0.4f, 2.0f, 0.7f};
        const float srs[2] = {0.05f, 1.f}, sis[5] = {0.5f, 0.8f, 0.01f, 0.5f, 2.f};
        std::vector<float> mass(B * nb, 1.f), sr_all(B * 2), si_all(B * 5);
        for (int e = 0; e < B; e++) { for (int b = 0; b < nb; b++) mass[e * nb + b] = ms[e]; std::copy(srs, srs + 2, sr_all.begin() + e * 2); std::copy(sis, sis + 5, si_all.begin() + e * 5); }
        double err[2] = {0, 0}, spread = 0;
        for (int mode = 0; mode < 2; mode++) {
            auto* sim = make(MJMLX_DR_BASE | MJMLX_DR_CONTACT | (mode ? MJMLX_DR_INVWEIGHT : 0));
            mjmlx_batched_set_env_params(sim, nullptr, B, mass.data(), nullptr, nullptr, nullptr);
            MjmlxEnvParamsEx p = {}; p.contact_solref = sr_all.data(); p.contact_solimp = si_all.data();
            mjmlx_batched_set_env_params_ex(sim, nullptr, B, &p);
            std::vector<float> zq, zv; std::vector<double> gzmin;
            run_gpu(sim, zq, zv, gzmin);
            for (int e = 0; e < B; e++) {
                char attr[256];
                snprintf(attr, sizeof attr, " solref=\"%.9g %.9g\" solimp=\"%.9g %.9g %.9g %.9g %.9g\"", srs[0], srs[1], sis[0], sis[1], sis[2], sis[3], sis[4]);
                std::string xml = replace_all(xml_text, "size=\"5 5 0.1\"/>", std::string("size=\"5 5 0.1\"") + attr + "/>");
                char geomattr[320]; snprintf(geomattr, sizeof geomattr, "size=\"0.1 0.1 0.1\" mass=\"%.9g\"%s/>", 2.0f * ms[e], attr);
                xml = replace_all(xml, "size=\"0.1 0.1 0.1\" mass=\"2\"/>", geomattr);
                xml = replace_all(xml, "mass=\"1\"", std::string("mass=\"") + std::to_string(1.0f * ms[e]) + "\"");
                xml = replace_all(xml, "mass=\"0.7\"", std::string("mass=\"") + std::to_string(0.7f * ms[e]) + "\"");
                std::vector<float> nq_;
                double nzmin = native_gpu_z(xml, nq_);
                err[mode] = std::max(err[mode], std::fabs(nzmin - gzmin[e]));
                if (mode == 0) spread = std::max(spread, std::fabs(gzmin[e] - gzmin[0]));
            }
            mjmlx_batched_free(sim);
        }
        printf("invweight (uniform mass scale): zmin vs native GPU(質量をXMLでs倍): 近似なし=%.3e 近似あり(1/mass_scale)=%.3e\n", err[0], err[1]);
        TEST_BEGIN("invweight approx == recomputed invweight0 (uniform scale)");
        CHECK_LT(err[1], 1e-3, "zmin vs native GPU");
        CHECK_GT(err[0], 3.0 * err[1], "近似により改善している");
        TEST_END();
    }

    // 連鎖での invweight0 近似(1/mass_scale)の、mj_setConst再計算に対する相対誤差(情報表示のみ)
    {
        mjModel* mm = mj_copyModel(nullptr, m);
        const double ms[3] = {1.0, 3.0, 0.4};
        std::vector<double> nominal(mm->body_invweight0, mm->body_invweight0 + 2 * nb);
        for (int b = 1; b < nb; b++) { double s = ms[b % 3]; mm->body_mass[b] *= s; for (int k = 0; k < 3; k++) mm->body_inertia[b * 3 + k] *= s; }
        mjData* d = mj_makeData(mm); mj_setConst(mm, d);
        for (int b = 1; b < nb; b++) {
            double approx = nominal[2 * b] / ms[b % 3], exact = mm->body_invweight0[2 * b];
            printf("  body %d (scale %.1f): invweight0 trans exact %.4f approx %.4f (rel err %.1f%%)\n", b, ms[b % 3], exact, approx, 100.0 * std::fabs(approx - exact) / std::max(exact, 1e-9));
        }
        mj_deleteData(d); mj_deleteModel(mm);
    }
    mjmlx_free_model(model);
    TEST_EXIT();
}
