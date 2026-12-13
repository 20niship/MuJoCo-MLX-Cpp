// MJMLX_COLL_AWAKE=1(衝突は常に処理するペアと起きている物体に関わるペアだけ回し、眠った物体どうしのペアは引かない)が、全ペアを回す従来の衝突(sleepあり)と同じ結果になること。
// 接触の並び順が変わるので完全一致はしない(許容差内)。眠る・当たって起きるの流れ、armが眠った箱を起こす場合も含めて比べる。
// (以下はtest_sleep_skip.cppの説明) MJMLX_SLEEP_SKIP=1(眠った木のkin/forward/euler/衝突を飛ばす)が、飛ばさない経路(MJMLX_TREE_PAR=1のsleepあり)と同じ結果になること。
// 箱を格子に置く(一部は少し浮かせて落とす)→着地して眠る→遠くから飛ばした13個目が当たって眠っていた箱が起きる、の流れを両方で動かして比べる。
// arm(関節あり、眠れない木)も同居させて、起きている木と眠った木が混ざっても壊れないことを見る。BLOCK_Mは有り・無しの両方。
#include "test_utils.h"
#include <algorithm>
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

struct Out { std::vector<float> q; std::vector<float> asleep_mid, asleep_end; int slots = 0; };

static Out run(bool awake, bool block, int steps_mid, int steps_end) {
    setenv("MJMLX_TREE_PAR", "1", 1);
    setenv("MJMLX_BLOCK_M", "1", 1);
    setenv("MJMLX_SLEEP_SKIP", block ? "1" : "0", 1);
    setenv("MJMLX_COLL_AWAKE", awake ? "1" : "0", 1);
    auto* model = mjmlx_load_model_from_string(scene().c_str());
    if (!model) { printf("FAIL: load\n"); exit(1); }
    const auto info = mjmlx_model_info(model);
    MjmlxBatchedConfig cfg = {};
    cfg.num_envs = 2; cfg.use_gpu = 1; cfg.integrator = MJMLX_INTEGRATOR_EULER; cfg.sleep_tolerance = 0.1f;
    auto* sim = mjmlx_batched_create(model, &cfg);
    const int B = 2, nq = info.nq, nv = info.nv, nu = info.nu;
    std::vector<float> q(B * nq, 0.f), v(B * nv, 0.f), ctrl(B * nu, 0.2f);
    for (int e = 0; e < B; e++) {
        for (int i = 0; i < 13; i++) {
            float* p = &q[e * nq + 7 * i];
            p[0] = i < 12 ? 0.1f * (i % 4) : -0.6f; p[1] = i < 12 ? 0.1f * (i / 4) : 0.f; p[2] = 0.0205f + (i < 12 ? 0.02f * (i % 3) : 0.f); p[3] = 1.f;
        }
        q[e * nq + 7 * 13] = 0.f;
        v[e * nv + 6 * 12] = 2.0f;  // 13個目を+x方向へ
    }
    mjmlx_batched_set_state(sim, q.data(), v.data());
    Out o;
    std::vector<float> buf(B * 13, -1.f);
    for (int t = 0; t < steps_mid; t++) mjmlx_batched_step(sim, ctrl.data());
    o.slots = mjmlx_batched_sleep_state(sim, buf.data(), B * 13);
    o.asleep_mid = buf;
    for (int t = 0; t < steps_end; t++) mjmlx_batched_step(sim, ctrl.data());
    mjmlx_batched_sleep_state(sim, buf.data(), B * 13);
    o.asleep_end = buf;
    o.q.resize(B * nq);
    int a, b;
    mjmlx_batched_get_state(sim, o.q.data(), v.data(), &a, &b);
    mjmlx_batched_free(sim);
    mjmlx_free_model(model);
    return o;
}

int main() {
    for (int block = 0; block < 2; block++) {
        // 120step(0.24秒)時点: 落とした箱は眠り、13個目はまだ手前を動いている(0.6m手前から2m/s、衝突は0.3秒後)
        const Out s = run(true, block, 120, 1500);
        const Out n = run(false, block, 120, 1500);
        const std::string tag = block ? "_skip" : "_noskip";
        const std::string n1 = "coll_awake_slots" + tag, n2 = "coll_awake_matches_all_pairs" + tag;
        TEST_BEGIN(n1.c_str());
        CHECK(s.slots == 13 && n.slots == 13, "眠れる物体の数が13でない");
        int mid = 0;
        for (int i = 0; i < 12; i++) mid += s.asleep_mid[i] > 0.5f;
        CHECK(mid == 12, "衝突前に12個とも眠っていない");
        TEST_END();

        TEST_BEGIN(n2.c_str());
        // 全qposの最大差(眠った箱が当たられて起きたあとの動きまで含む)。起こすのが1step遅れるぶんだけ軌道がずれるので数mm〜1cmまで許す
        double maxd = 0;
        for (size_t i = 0; i < s.q.size(); i++) maxd = std::max(maxd, (double)std::fabs(s.q[i] - n.q[i]));
        printf("  max |qpos差| = %.6f\n", maxd);
        CHECK(std::isfinite(maxd) && maxd < 0.01, "COLL_AWAKEのon/offでqposが1cm以上ずれた");
        CHECK(s.q[7 * 12] > -0.55, "13個目が動いていない");
        // 遠い列の箱(y=0.2)は当たられないので、ちょうど同じ位置にいる
        double far = 0;
        for (int i = 8; i < 12; i++) far = std::max(far, (double)std::hypot(s.q[7 * i] - n.q[7 * i], s.q[7 * i + 1] - n.q[7 * i + 1]));
        CHECK(far < 1e-4, "遠い列の箱の位置がCOLL_AWAKEで変わった");
        TEST_END();
    }
    TEST_EXIT();
}
