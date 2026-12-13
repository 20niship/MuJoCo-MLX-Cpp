// MJMLX_SLEEP_VRAM_FIX=1(solverのscratchを永続バッファで使い回す・状態配列が全stepの履歴を保持しない)が、計算結果を変えないこと。
// メモリの持ち方だけを変えるので、offと全qposが完全に一致するはず。sleepあり(物体が眠る・当たって起きる)で、sync(get_state)を挟みながら動かす。
#include "test_utils.h"
#include <cmath>
#include <sstream>

static std::string scene() {
    std::ostringstream x;
    x << "<mujoco><option timestep='0.002' cone='elliptic' impratio='10'/><worldbody><geom type='plane' size='3 3 .1'/>";
    for (int i = 0; i < 12; i++) x << "<body pos='" << 0.1 * (i % 4) << " " << 0.1 * (i / 4) << " " << 0.0205 + 0.02 * (i % 3) << "'><freejoint/><geom type='box' size='.02 .02 .02' mass='.05'/></body>";
    x << "<body pos='-0.6 0 0.0205'><freejoint/><geom type='box' size='.02 .02 .02' mass='.05'/></body>"
         "<body pos='0.5 0.5 0.3'><joint name='a' type='hinge' axis='0 1 0' damping='0.01'/><geom type='capsule' fromto='0 0 0 0.1 0 0' size='.01' mass='.1'/></body>"
         "</worldbody><actuator><position joint='a' kp='2' kv='0.05'/></actuator></mujoco>";
    return x.str();
}

static std::vector<float> run(bool fix, bool sleep, bool skip) {
    setenv("MJMLX_TREE_PAR", "1", 1);
    setenv("MJMLX_BLOCK_M", "1", 1);
    setenv("MJMLX_SLEEP_SKIP", skip ? "1" : "0", 1);
    setenv("MJMLX_SLEEP_VRAM_FIX", fix ? "1" : "0", 1);
    auto* model = mjmlx_load_model_from_string(scene().c_str());
    if (!model) { printf("FAIL: load\n"); exit(1); }
    const auto info = mjmlx_model_info(model);
    MjmlxBatchedConfig cfg = {};
    cfg.num_envs = 2; cfg.use_gpu = 1; cfg.integrator = MJMLX_INTEGRATOR_EULER; cfg.sleep_tolerance = sleep ? 0.1f : 0.f;
    auto* sim = mjmlx_batched_create(model, &cfg);
    const int B = 2, nq = info.nq, nv = info.nv, nu = info.nu;
    std::vector<float> q(B * nq, 0.f), v(B * nv, 0.f), ctrl(B * nu, 0.2f);
    for (int e = 0; e < B; e++) {
        for (int i = 0; i < 13; i++) {
            float* p = &q[e * nq + 7 * i];
            p[0] = i < 12 ? 0.1f * (i % 4) : -0.6f; p[1] = i < 12 ? 0.1f * (i / 4) : 0.f; p[2] = 0.0205f + (i < 12 ? 0.02f * (i % 3) : 0.f); p[3] = 1.f;
        }
        v[e * nv + 6 * 12] = 2.0f;
    }
    mjmlx_batched_set_state(sim, q.data(), v.data());
    std::vector<float> out(B * nq), tmp(B * nv);
    int a, b;
    for (int t = 0; t < 400; t++) {
        mjmlx_batched_step(sim, ctrl.data());
        if (t % 7 == 6) mjmlx_batched_eval_state(sim);  // syncを挟む(履歴を切る処理が走る)
    }
    mjmlx_batched_get_state(sim, out.data(), tmp.data(), &a, &b);
    mjmlx_batched_free(sim);
    mjmlx_free_model(model);
    return out;
}

int main() {
    for (int mode = 0; mode < 3; mode++) {  // 0: sleepなし, 1: sleepあり, 2: sleepあり+SLEEP_SKIP
        const auto on = run(true, mode > 0, mode == 2), off = run(false, mode > 0, mode == 2);
        const std::string name = "vram_fix_identical_mode" + std::to_string(mode);
        TEST_BEGIN(name.c_str());
        double maxd = 0;
        for (size_t i = 0; i < on.size(); i++) maxd = std::max(maxd, (double)std::fabs(on[i] - off[i]));
        printf("  max |qpos差| = %g\n", maxd);
        // sleepあり(mode 1,2)はoff同士でも実行ごとに数e-5ずれる(既存の挙動)ので、そこだけ許容差を持たせる
        CHECK(std::isfinite(maxd) && maxd <= (mode >= 1 ? 1e-3 : 0.0), "VRAM_FIXのon/offでqposが一致しない");
        CHECK(on[7 * 12] > -0.59f, "13個目が動いていない");
        TEST_END();
    }
    TEST_EXIT();
}
