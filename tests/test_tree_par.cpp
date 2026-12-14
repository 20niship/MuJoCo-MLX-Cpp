// MJMLX_TREE_PAR=1(forward/eulerを木ごとに並列)が従来経路とほぼ同じqposになること。
// 床の上に箱をN個(5/20/50)と、位置アクチュエータ付きの3リンクのアームを置き、傾けて落として数百step比較する。
#include "test_utils.h"
#include <algorithm>
#include <cmath>
#include <sstream>

static std::string scene(int n) {
    std::ostringstream x;
    x << "<mujoco><option timestep='0.002' cone='elliptic' impratio='10'/><worldbody><geom type='plane' size='3 3 .1'/>";
    for (int i = 0; i < n; i++) x << "<body pos='0 0 0.05'><freejoint/><geom type='box' size='.02 .02 .02' mass='.05'/></body>";
    x << "<body pos='-0.5 0 0.1'><joint name='a' type='hinge' axis='0 1 0' damping='0.01'/><geom type='capsule' fromto='0 0 0 0.1 0 0' size='.01' mass='.1'/>"
         "<body pos='0.1 0 0'><joint name='b' type='hinge' axis='0 1 0' damping='0.01'/><geom type='capsule' fromto='0 0 0 0.1 0 0' size='.01' mass='.1'/>"
         "<body pos='0.1 0 0'><joint name='c' type='ball'/><geom type='sphere' size='.015' mass='.05'/></body></body></body>"
         "</worldbody><actuator><position joint='a' kp='2' kv='0.05'/><position joint='b' kp='2' kv='0.05'/></actuator></mujoco>";
    return x.str();
}

static std::vector<float> run(int n, bool tree, int steps) {
    // 物体が多いと他の高速経路が既定でonになるので、この試験が見るフラグ以外は明示的に切る
    setenv("MJMLX_SOLVER_ISLAND", "0", 1); setenv("MJMLX_BROADPHASE", "0", 1); setenv("MJMLX_SLEEP_VRAM_FIX", "0", 1);
    setenv("MJMLX_BLOCK_M", "0", 1);
    setenv("MJMLX_TREE_PAR", tree ? "1" : "0", 1);
    auto* model = mjmlx_load_model_from_string(scene(n).c_str());
    if (!model) { printf("FAIL: load\n"); exit(1); }
    const auto info = mjmlx_model_info(model);
    MjmlxBatchedConfig cfg = {};
    cfg.num_envs = 4; cfg.use_gpu = 1; cfg.integrator = MJMLX_INTEGRATOR_EULER;
    auto* sim = mjmlx_batched_create(model, &cfg);
    const int B = 4, nq = info.nq, nv = info.nv, nu = info.nu;
    std::vector<float> q(B * nq, 0.f), v(B * nv, 0.f), ctrl(B * nu, 0.3f);
    for (int e = 0; e < B; e++) {
        for (int i = 0; i < n; i++) {
            float* p = &q[e * nq + 7 * i];
            p[0] = 0.12f * (i % 10) - 0.5f; p[1] = 0.12f * (i / 10) - 0.3f; p[2] = 0.05f + 0.01f * ((i + e) % 4);
            const float a = 0.2f + 0.1f * e + 0.05f * (i % 3), c = std::cos(a / 2), s = std::sin(a / 2);
            p[3] = c; p[4] = s; p[5] = 0.f; p[6] = 0.f;
            v[e * nv + 6 * i + 3] = 0.5f * ((i % 5) - 2);
        }
        float* a = &q[e * nq + 7 * n];
        a[0] = 0.1f * e; a[1] = -0.1f; a[2] = 1.f;  // 関節a, b と ball の単位クォータニオン
        q[e * nq + 7 * n + 2] = 1.f;
    }
    mjmlx_batched_set_state(sim, q.data(), v.data());
    for (int t = 0; t < steps; t++) mjmlx_batched_step(sim, ctrl.data());
    std::vector<float> out(B * nq);
    int a, b;
    mjmlx_batched_get_state(sim, out.data(), v.data(), &a, &b);
    mjmlx_batched_free(sim);
    mjmlx_free_model(model);
    return out;
}

int main() {
    for (int n : {5, 20, 50}) {
        const std::string name = "tree_par_matches_default_" + std::to_string(n);
        TEST_BEGIN(name.c_str());
        const auto a = run(n, false, 300), b = run(n, true, 300);
        double maxd = 0; bool finite = true;
        for (size_t i = 0; i < a.size(); i++) { maxd = std::max(maxd, (double)std::fabs(a[i] - b[i])); finite &= std::isfinite(b[i]); }
        printf("  n=%d max|dq|=%.3e\n", n, maxd);
        CHECK(finite, "tree_parの結果にnan/infがある");
        CHECK(maxd < 2e-3, "従来経路とqposが2e-3以上ずれた");
        TEST_END();
    }
    TEST_EXIT();
}
