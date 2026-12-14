// MJMLX_BLOCK_M=1(質量行列を木ごとのブロックで持つ)が従来経路・MJMLX_TREE_PAR=1(密なM)とほぼ同じqposになること。
// 床の上に箱をN個(5/20/50)と、位置アクチュエータ付きの3リンクのアームを置く。箱は3段ずつ積んで落とし(接触・積み上がり)、数百step比較する。
// 5個はnv<=80でeulerが木ごと並列にならないためブロック形式は使われず(密のまま)、20/50個で実際にブロック形式になる(MJMLX_PROF=1で確認できる)。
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

// mode 0=従来 1=TREE_PAR 2=TREE_PAR+BLOCK_M
static std::vector<float> run(int n, int mode, int steps) {
    // 物体が多いと他の高速経路が既定でonになるので、この試験が見るフラグ以外は明示的に切る
    setenv("MJMLX_SOLVER_ISLAND", "0", 1); setenv("MJMLX_BROADPHASE", "0", 1); setenv("MJMLX_SLEEP_VRAM_FIX", "0", 1);
    setenv("MJMLX_TREE_PAR", mode >= 1 ? "1" : "0", 1);
    setenv("MJMLX_BLOCK_M", mode == 2 ? "1" : "0", 1);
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
            const int col = i / 3, lv = i % 3;  // 3段ずつ積む(接触・積み上がり)
            p[0] = 0.1f * (col % 10) - 0.5f + 0.003f * lv; p[1] = 0.1f * (col / 10) - 0.3f; p[2] = 0.03f + 0.045f * lv + 0.002f * e;
            const float a = 0.2f + 0.1f * e + 0.05f * (i % 3), c = std::cos(a / 2), s = std::sin(a / 2);
            p[3] = c; p[4] = s; p[5] = 0.f; p[6] = 0.f;
            v[e * nv + 6 * i + 3] = 0.5f * ((i % 5) - 2);
        }
        float* a = &q[e * nq + 7 * n];
        a[0] = 0.1f * e; a[1] = -0.1f; a[2] = 1.f;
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

static double maxdiff(const std::vector<float>& a, const std::vector<float>& b, bool& finite) {
    double m = 0;
    for (size_t i = 0; i < a.size(); i++) { m = std::max(m, (double)std::fabs(a[i] - b[i])); finite &= std::isfinite(b[i]); }
    return m;
}

int main() {
    for (int fast : {-1, 0}) {  // -1=ソルバ既定(物体11個以上はfast版)、0=非fast版を強制(ブロックMを任意の要素で引く経路)
        if (fast >= 0) setenv("MJMLX_SOLVER_FAST", "0", 1); else unsetenv("MJMLX_SOLVER_FAST");
        for (int n : fast >= 0 ? std::vector<int>{14} : std::vector<int>{5, 20, 50}) {
            const std::string name = "block_m_matches_default_" + std::to_string(n) + (fast >= 0 ? "_nofast" : "");
            TEST_BEGIN(name.c_str());
            const auto a = run(n, 0, 300), b = run(n, 1, 300), c = run(n, 2, 300);
            bool finite = true;
            const double d_def = maxdiff(a, c, finite), d_tree = maxdiff(b, c, finite);
            printf("  n=%d max|dq| block-vs-default=%.3e block-vs-tree_par=%.3e\n", n, d_def, d_tree);
            CHECK(finite, "block_mの結果にnan/infがある");
            CHECK(d_def < 2e-3, "従来経路とqposが2e-3以上ずれた");
            CHECK(d_tree < 2e-3, "TREE_PAR(密なM)とqposが2e-3以上ずれた");
            TEST_END();
        }
    }
    TEST_EXIT();
}
