// MJMLX_BROADPHASE=1(衝突をレーン並列で回す)が、従来経路と(接触の並びが違うだけで)ほぼ同じ軌道になること。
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

static std::vector<float> run(bool island, const char* w, const char* cone, int steps, int* nvout) {
    setenv("MJMLX_BROADPHASE", island ? "1" : "0", 1);
    setenv("MJMLX_BP_W", w, 1);
    setenv("MJMLX_BP_CAP", w[0] == '1' && w[1] == 0 ? "256" : "24", 1);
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
    const auto d = run(false, "1", "elliptic", 100, &nv);
    const auto s1 = run(true, "1", "elliptic", 100, &nv);  // 1レーン: 接触の並びも従来と同じなので一致する
    const auto s32 = run(true, "32", "elliptic", 100, &nv);  // 32レーン: 並びが変わるだけ(Newton反復の打ち切りで差が育つので緩い許容)
    TEST_BEGIN("collision_broadphase_matches_legacy");
    double d1 = 0, d32 = 0, sum32 = 0, minz = 1e9;
    for (size_t i = 0; i < d.size(); i++) { d1 = std::max(d1, (double)std::fabs(s1[i] - d[i])); d32 = std::max(d32, (double)std::fabs(s32[i] - d[i])); sum32 += std::fabs(s32[i] - d[i]); }
    const int nq = (int)d.size() / 3;
    for (int e = 0; e < 3; e++) for (int i = 0; i < 14; i++) minz = std::min(minz, (double)s32[e * nq + 7 * i + 2]);
    printf("  1レーン max|差|=%g / 32レーン max|差|=%g mean=%g 箱の最低z=%g\n", d1, d32, sum32 / d.size(), minz);
    CHECK(d1 < 1e-6, "1レーンが従来と一致しない(接触の詰め替えにバグ)");
    CHECK(std::isfinite(d32) && sum32 / d.size() < 5e-3, "32レーンと従来でqposの平均差が大きい");
    CHECK(minz > 0.015, "箱が床にめり込んだ");
    TEST_END();
    TEST_EXIT();
}
