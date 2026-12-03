// MJMLX_DR_GEOM_SIZE: sphere/capsule/boxのsizeをenv別にして床へ落とし、(1)同じsizeをXMLに書いたGPUシム (2)同じ編集を施したmjModelのMuJoCo C と比べる。
#include "test_utils.h"
#include <algorithm>
#include <cstdio>
#include <string>

namespace {
constexpr int B = 5;
int g_steps = 300;
constexpr int NG = 4;  // 0=plane 1=sphere 2=capsule(横置き) 3=box

struct Sizes { float sph, cap_r, cap_h, box[3]; };

std::string make_xml(const Sizes& s) {
    char buf[2048];
    snprintf(buf, sizeof buf,
             "<mujoco><option timestep=\"0.002\" integrator=\"Euler\" solver=\"Newton\" iterations=\"50\"/><worldbody>"
             "<geom type=\"plane\" size=\"5 5 0.1\"/>"
             "<body pos=\"0 0 0.3\"><freejoint/><inertial pos=\"0 0 0\" mass=\"1\" diaginertia=\"0.004 0.004 0.004\"/><geom type=\"sphere\" size=\"%.9g\"/></body>"
             "<body pos=\"0.6 0 0.3\"><freejoint/><inertial pos=\"0 0 0\" mass=\"1\" diaginertia=\"0.004 0.004 0.004\"/><geom type=\"capsule\" size=\"%.9g %.9g\" euler=\"0 90 0\"/></body>"
             "<body pos=\"1.2 0 0.3\"><freejoint/><inertial pos=\"0 0 0\" mass=\"1\" diaginertia=\"0.004 0.004 0.004\"/><geom type=\"box\" size=\"%.9g %.9g %.9g\"/></body>"
             "</worldbody></mujoco>",
             s.sph, s.cap_r, s.cap_h, s.box[0], s.box[1], s.box[2]);
    return buf;
}

// geom_size[NG*3]へ書く(nominalのXMLと同じ並び)
void fill_gsize(const Sizes& s, float* g) {
    for (int i = 0; i < NG * 3; i++) g[i] = 0.f;
    g[0] = 5; g[1] = 5; g[2] = 0.1f;
    g[3] = s.sph;
    g[6] = s.cap_r; g[7] = s.cap_h;
    g[9] = s.box[0]; g[10] = s.box[1]; g[11] = s.box[2];
}

void edit_model(mjModel* mm, const Sizes& s) {
    float g[NG * 3]; fill_gsize(s, g);
    for (int i = 0; i < NG * 3; i++) mm->geom_size[i] = g[i];
    mm->geom_rbound[1] = s.sph;
    mm->geom_rbound[2] = s.cap_r + s.cap_h;
    mm->geom_rbound[3] = std::sqrt(s.box[0] * s.box[0] + s.box[1] * s.box[1] + s.box[2] * s.box[2]);
    const double ab[4][3] = {{0, 0, 0}, {s.sph, s.sph, s.sph}, {s.cap_r, s.cap_r, s.cap_r + s.cap_h}, {s.box[0], s.box[1], s.box[2]}};
    for (int gg = 1; gg < NG; gg++) for (int k = 0; k < 3; k++) { mm->geom_aabb[gg * 6 + k] = 0; mm->geom_aabb[gg * 6 + 3 + k] = ab[gg][k]; }
}

void run_cpu(const mjModel* m, const Sizes* s, std::vector<double>& q) {
    mjModel* mm = mj_copyModel(nullptr, m);
    if (s) edit_model(mm, *s);
    mjData* d = mj_makeData(mm);
    for (int t = 0; t < g_steps; t++) mj_step(mm, d);
    q.assign(d->qpos, d->qpos + mm->nq);
    mj_deleteData(d); mj_deleteModel(mm);
}

void run_gpu(MjmlxModel* mdl, int nenv, int flags, const Sizes* sz, std::vector<float>& q, bool* ok) {
    MjmlxBatchedConfig cfg = {};
    cfg.num_envs = nenv; cfg.use_gpu = 1; cfg.integrator = MJMLX_INTEGRATOR_EULER; cfg.domain_rand = flags; cfg.solver_iterations = 50;
    auto* s = mjmlx_batched_create(mdl, &cfg);
    if (!s) { *ok = false; return; }
    if (flags & MJMLX_DR_GEOM_SIZE) {
        std::vector<float> g((size_t)nenv * NG * 3);
        for (int e = 0; e < nenv; e++) fill_gsize(sz[e], &g[(size_t)e * NG * 3]);
        MjmlxEnvParamsEx p = {}; p.geom_size = g.data();
        if (mjmlx_batched_set_env_params_ex(s, nullptr, nenv, &p) != 0) *ok = false;
    }
    for (int t = 0; t < g_steps; t++) mjmlx_batched_step(s, nullptr);
    auto info = mjmlx_model_info(mdl);
    std::vector<float> v((size_t)nenv * info.nv); q.resize((size_t)nenv * info.nq);
    int a, b; mjmlx_batched_get_state(s, q.data(), v.data(), &a, &b);
    mjmlx_batched_free(s);
}
}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i + 1 < argc; i += 2) if (std::string(argv[i]) == "--steps") g_steps = atoi(argv[i + 1]);
    printf("=== test_env_rand_geom_size steps=%d ===\n", g_steps);
    const Sizes sz[B] = {{0.05f, 0.04f, 0.10f, {0.08f, 0.06f, 0.05f}},
                         {0.09f, 0.06f, 0.05f, {0.05f, 0.10f, 0.09f}},
                         {0.03f, 0.02f, 0.15f, {0.12f, 0.04f, 0.03f}},
                         {0.12f, 0.08f, 0.02f, {0.04f, 0.04f, 0.12f}},
                         {0.07f, 0.05f, 0.08f, {0.10f, 0.10f, 0.10f}}};
    auto* nom_model = mjmlx_load_model_from_string(make_xml(sz[0]).c_str());
    auto info = mjmlx_model_info(nom_model);
    const int nq = info.nq;

    bool ok = true;
    std::vector<float> rq;
    run_gpu(nom_model, B, MJMLX_DR_GEOM_SIZE, sz, rq, &ok);

    double worst_native = 0, worst_cpu = 0, worst_sph = 0, spread = 0;
    for (int e = 0; e < B; e++) {
        auto* mdl = mjmlx_load_model_from_string(make_xml(sz[e]).c_str());
        std::vector<float> nq_; run_gpu(mdl, 1, 0, nullptr, nq_, &ok);
        const mjModel* m0 = (const mjModel*)mjmlx_get_mj_model(nom_model);
        std::vector<double> cq; run_cpu(m0, &sz[e], cq);
        // z(各freejointの3番目): 7*i+2。姿勢も含めてqpos全体を比べる
        double dn = 0, dc = 0;
        for (int i = 0; i < nq; i++) { dn = std::max(dn, (double)std::fabs(rq[(size_t)e * nq + i] - nq_[i])); dc = std::max(dc, std::fabs(rq[(size_t)e * nq + i] - cq[i])); }
        worst_sph = std::max(worst_sph, (double)std::fabs(rq[(size_t)e * nq + 2] - cq[2]));
        worst_native = std::max(worst_native, dn); worst_cpu = std::max(worst_cpu, dc);
        spread = std::max(spread, (double)std::fabs(rq[(size_t)e * nq + 2] - rq[2]));
        printf("    MuJoCo C z: sphere %.4f capsule %.4f box %.4f\n", cq[2], cq[9], cq[16]);
        printf("  env%d: z sphere %.4f(r=%.3f) capsule %.4f(r=%.3f) box %.4f(hz=%.3f) | vs native %.2e vs MuJoCo C %.2e\n", e, rq[(size_t)e * nq + 2], sz[e].sph, rq[(size_t)e * nq + 9], sz[e].cap_r, rq[(size_t)e * nq + 16], sz[e].box[2], dn, dc);
        mjmlx_free_model(mdl);
    }
    printf("worst vs native GPU %.3e, vs MuJoCo C %.3e\n", worst_native, worst_cpu);
    TEST_BEGIN("geom_size env別 == sizeをXMLに書いたGPU");
    CHECK(ok, "create/set_env_params_ex");
    CHECK_LT(worst_native, 1e-4, "qpos vs native GPU");
    CHECK_GT(spread, 0.01, "sizeがenv間で結果を変えている");
    TEST_END();
    TEST_BEGIN("geom_size env別 vs MuJoCo C(同じ編集のmjModel)");
    // 球は1点接触で厳密に合う。capsule/boxは平面との接触が1点しか作られず(多点接触は#78/#80)、MuJoCo Cより数mm〜2cm沈む既知の差なので緩い。
    CHECK_LT(worst_sph, 1e-3, "sphere z vs MuJoCo C");
    CHECK_LT(worst_cpu, 3e-2, "qpos(capsule/box含む) vs MuJoCo C");
    TEST_END();
    {
        auto* s = [&] { MjmlxBatchedConfig cfg = {}; cfg.num_envs = B; cfg.use_gpu = 1; cfg.domain_rand = MJMLX_DR_DAMPING; return mjmlx_batched_create(nom_model, &cfg); }();
        float g[B * NG * 3] = {}; MjmlxEnvParamsEx p = {}; p.geom_size = g;
        TEST_BEGIN("geom_size without bit rejected");
        CHECK(mjmlx_batched_set_env_params_ex(s, nullptr, B, &p) == -1, "bit not enabled");
        TEST_END();
        mjmlx_batched_free(s);
    }
    mjmlx_free_model(nom_model);
    TEST_EXIT();
}
