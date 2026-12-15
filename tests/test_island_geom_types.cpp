// 自由関節が多いシーン(新経路=高速経路が自動on。SDF geomを含むモデルは新経路が非対応なので自動で従来経路)で、頂点数の多い凸meshとSDF geomを落としたとき、
// 既定とMjmlxBatchedConfig.legacy=1で、床にめり込まず発散せず、最終姿勢が近いこと(SDFは新経路が非対応なら自動で従来経路に戻る)。
// Usage: test_island_geom_types [libsdf_plugin.so]   プラグインを渡すとSDF(torus)のシーンも試す
#include "test_utils.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <sstream>

static std::string mesh_scene() {  // 120頂点の凸mesh(フィボナッチ球)を24個
    std::ostringstream x;
    x << "<mujoco><option timestep='0.002' cone='elliptic' impratio='10'/><asset><mesh name='ball' vertex='";
    const double r = 0.02;
    for (int i = 0; i < 120; i++) {
        const double z = 1 - 2 * (i + 0.5) / 120, a = i * 2.399963229728653, rr = std::sqrt(1 - z * z);
        x << r * rr * std::cos(a) << " " << r * rr * std::sin(a) << " " << r * z << " ";
    }
    x << "'/></asset><worldbody><geom type='plane' size='3 3 .1'/>";
    for (int i = 0; i < 24; i++) x << "<body pos='" << 0.05 * (i % 5) << " " << 0.05 * (i / 5) << " " << 0.03 + 0.03 * (i % 3) << "'><freejoint/><geom type='mesh' mesh='ball' mass='.05'/></body>";
    x << "</worldbody></mujoco>";
    return x.str();
}
static std::string sdf_scene() {  // torus SDFを20個
    std::ostringstream x;
    x << "<mujoco><extension><plugin plugin='mujoco.sdf.torus'><instance name='torus'><config key='radius1' value='0.03'/><config key='radius2' value='0.01'/></instance></plugin></extension>"
         "<option timestep='0.002' sdf_iterations='3' sdf_initpoints='10'/><asset><mesh name='torus'><plugin instance='torus'/></mesh></asset><worldbody><geom type='plane' size='3 3 .1'/>";
    for (int i = 0; i < 20; i++) x << "<body pos='" << 0.1 * (i % 5) << " " << 0.1 * (i / 5) << " " << 0.04 + 0.04 * (i % 3) << "'><freejoint/><geom type='sdf' mesh='torus' mass='.05'><plugin instance='torus'/></geom></body>";
    x << "</worldbody></mujoco>";
    return x.str();
}

struct Out { std::vector<float> q; double steps_per_s; };
static Out run(const std::string& xml, bool legacy, int B, int T) {
    auto* model = mjmlx_load_model_from_string(xml.c_str());
    if (!model) { printf("FAIL: load\n"); exit(1); }
    const auto info = mjmlx_model_info(model);
    MjmlxBatchedConfig cfg = {};
    cfg.legacy = legacy ? 1 : 0; cfg.num_envs = B; cfg.use_gpu = 1; cfg.integrator = MJMLX_INTEGRATOR_EULER;
    auto* sim = mjmlx_batched_create(model, &cfg);
    std::vector<int> mask(B, 1);
    mjmlx_batched_reset(sim, mask.data());
    const auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < T; t++) mjmlx_batched_step(sim, nullptr);
    std::vector<float> q(B * info.nq), v(B * info.nv);
    int a, b;
    mjmlx_batched_get_state(sim, q.data(), v.data(), &a, &b);
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    mjmlx_batched_free(sim);
    mjmlx_free_model(model);
    return {q, (double)B * T / dt};
}
static void compare(const char* name, const std::string& xml, int nobj) {
    const int B = 4, T = 400;
    const Out n = run(xml, false, B, T), l = run(xml, true, B, T);
    const int nq = (int)n.q.size() / B;
    double sumd = 0, minz = 1e9, minz_l = 1e9; bool fin = true;
    int cnt = 0;
    for (int e = 0; e < B; e++) for (int i = 0; i < nobj; i++) {
        const float* pn = &n.q[e * nq + 7 * i]; const float* pl = &l.q[e * nq + 7 * i];
        for (int k = 0; k < 3; k++) { fin = fin && std::isfinite(pn[k]); sumd += std::fabs(pn[k] - pl[k]); cnt++; }
        minz = std::min(minz, (double)pn[2]); minz_l = std::min(minz_l, (double)pl[2]);
    }
    printf("  %s: 位置の平均差=%.4f m, 新経路の最低z=%.4f (legacy %.4f), 速度 既定=%.0f legacy=%.0f env-steps/s(%d env)\n", name, sumd / cnt, minz, minz_l, n.steps_per_s, l.steps_per_s, B);
    TEST_BEGIN(name);
    CHECK(fin, "既定(新経路)でNaN/Inf");
    CHECK(minz > -0.005, "既定(新経路)で床にめり込んだ/落ちた");
    CHECK(sumd / cnt < 0.03, "既定とlegacy=1の位置の平均差が3cm以上");
    TEST_END();
}

int main(int argc, char** argv) {
    compare("island_convex_mesh_120verts", mesh_scene(), 24);
    if (argc > 1) { mj_loadPluginLibrary(argv[1]); compare("island_sdf_torus", sdf_scene(), 20); }
    TEST_EXIT();
}
