// MJMLX_SOLVER_SPARSE=1(ヤコビアンを(列番号,値)の疎リストで持つ)が、密のヤコビアン(MJMLX_TREE_PAR=1,MJMLX_BLOCK_M=1の従来経路)と同じ結果になること。
// 箱を密に並べて落とし(接触が多い)、関節つきのアーム(関節limit・等式拘束つき)が箱を叩く。楕円錐とピラミッド錐の両方。物体が11個以上なのでfast経路になる。
#include "test_utils.h"
#include <algorithm>
#include <cmath>
#include <sstream>

static std::string scene(const char* cone) {
    std::ostringstream x;
    x << "<mujoco><option timestep='0.002' cone='" << cone << "' impratio='10'/><worldbody><geom type='plane' size='3 3 .1'/>";
    for (int i = 0; i < 14; i++) x << "<body pos='" << 0.041 * (i % 4) << " " << 0.041 * (i / 4) << " " << 0.0205 + 0.03 * (i % 3) << "'><freejoint/><geom type='box' size='.02 .02 .02' mass='.05'/></body>";
    x << "<body pos='-0.15 0.05 0.04'><joint name='a' type='hinge' axis='0 1 0' range='-1 1' limited='true' damping='0.01'/><geom type='capsule' fromto='0 0 0 0.12 0 0' size='.01' mass='.1'/>"
         "<body pos='0.12 0 0'><joint name='b' type='slide' axis='1 0 0' range='0 0.05' limited='true'/><geom type='sphere' size='.012' mass='.02'/></body>"
         "<body pos='0.0 0.02 0'><joint name='c' type='slide' axis='1 0 0' range='-0.02 0.05' limited='true'/><geom type='sphere' size='.008' mass='.02'/></body></body>"
         "</worldbody><equality><joint joint1='b' joint2='c' polycoef='0 -1 0 0 0'/></equality>"
         "<actuator><position joint='a' kp='3' kv='0.05'/></actuator></mujoco>";
    return x.str();
}

static std::vector<float> run(bool sparse, const char* cone, int steps, int* nvout) {
    setenv("MJMLX_TREE_PAR", "1", 1);
    setenv("MJMLX_BLOCK_M", "1", 1);
    setenv("MJMLX_SOLVER_SPARSE", sparse ? "1" : "0", 1);
    auto* model = mjmlx_load_model_from_string(scene(cone).c_str());
    if (!model) { printf("FAIL: load\n"); exit(1); }
    const auto info = mjmlx_model_info(model);
    MjmlxBatchedConfig cfg = {};
    cfg.num_envs = 3; cfg.use_gpu = 1; cfg.integrator = MJMLX_INTEGRATOR_EULER;
    auto* sim = mjmlx_batched_create(model, &cfg);
    const int B = 3, nq = info.nq, nv = info.nv, nu = info.nu;
    *nvout = nv;
    std::vector<float> q(B * nq, 0.f), v(B * nv, 0.f), ctrl(B * nu, 0.f);
    for (int e = 0; e < B; e++) {
        for (int i = 0; i < 14; i++) {
            float* p = &q[e * nq + 7 * i];
            p[0] = 0.041f * (i % 4) + 0.004f * e; p[1] = 0.041f * (i / 4); p[2] = 0.0205f + 0.03f * (i % 3) + 0.01f * e; p[3] = 1.f;
        }
        v[e * nv + 6 * 13 + 0] = 0.3f * e;
    }
    mjmlx_batched_set_state(sim, q.data(), v.data());
    for (int t = 0; t < steps; t++) { ctrl[0] = ctrl[1] = ctrl[2] = (t < 150 ? 0.8f : -0.4f); mjmlx_batched_step(sim, ctrl.data()); }
    std::vector<float> out(B * nq);
    int a, b;
    mjmlx_batched_get_state(sim, out.data(), v.data(), &a, &b);
    mjmlx_batched_free(sim);
    mjmlx_free_model(model);
    return out;
}

int main() {
    for (const char* cone : {"elliptic", "pyramidal"}) {
        int nv = 0;
        const auto s = run(true, cone, 400, &nv), d = run(false, cone, 400, &nv);
        const std::string name = std::string("solver_sparse_matches_dense_") + cone;
        TEST_BEGIN(name.c_str());
        double maxd = 0;
        for (size_t i = 0; i < s.size(); i++) maxd = std::max(maxd, (double)std::fabs(s[i] - d[i]));
        printf("  nv=%d max |qpos差| = %g\n", nv, maxd);
        CHECK(nv > 32, "nvが32以下(fast経路にならない)");
        CHECK(std::isfinite(maxd) && maxd < 1e-3, "sparseと密でqposが1e-3以上ずれた");
        TEST_END();
    }
    TEST_EXIT();
}
