// MJMLX_SOLVER_ISLAND=1(木ごとのブロックPGS)が、従来のNewtonソルバと近い結果になり、箱が床にめり込まず発散しないこと。PGSは反復解なので厳密一致ではなく緩い許容(楕円錐のみ対応)。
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

static std::vector<float> run(bool island, const char* cone, int steps, int* nvout) {
    setenv("MJMLX_TREE_PAR", "1", 1);
    setenv("MJMLX_BLOCK_M", "1", 1);
    setenv("MJMLX_SOLVER_ISLAND", island ? "1" : "0", 1);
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
    int nv = 0;
    const auto s = run(true, "elliptic", 400, &nv), d = run(false, "elliptic", 400, &nv);
    TEST_BEGIN("solver_island_close_to_newton");
    double maxd = 0, sumd = 0, maxabs = 0, minz = 1e9;
    for (size_t i = 0; i < s.size(); i++) { maxd = std::max(maxd, (double)std::fabs(s[i] - d[i])); sumd += std::fabs(s[i] - d[i]); maxabs = std::max(maxabs, (double)std::fabs(s[i])); }
    const int nq = (int)s.size() / 3;
    for (int e = 0; e < 3; e++) for (int i = 0; i < 14; i++) minz = std::min(minz, (double)s[e * nq + 7 * i + 2]);
    const double meand = sumd / s.size();
    printf("  nv=%d max|差|=%g mean|差|=%g 箱の最低z=%g\n", nv, maxd, meand, minz);
    CHECK(nv > 32, "nvが32以下(fast経路にならない)");
    CHECK(std::isfinite(maxd) && maxabs < 5.0, "islandが発散した");
    CHECK(meand < 0.02, "islandとNewtonでqposの平均差が2cm以上(PGSは接触が多いと積み上がりの崩れ方が変わるので最大差ではなく平均で見る)");
    CHECK(minz > 0.015, "箱が床にめり込んだ");
    TEST_END();
    TEST_EXIT();
}
