// GPUのsleep(sleep_tolerance>0): 静止した物体は眠って動かず、近づいてきた物体に起こされ、sleepなしと同じ所に落ち着く。
// 12個の箱を格子に置き、13個目を速度付きで1つ目の列に向けて飛ばす(遠い列の箱は眠ったまま、ぶつかられた箱は動く)。
#include "test_utils.h"
#include <algorithm>
#include <sstream>

static std::string scene(bool xml_sleep = false) {
    std::ostringstream x;
    x << "<mujoco><option timestep='0.002' cone='elliptic' impratio='10'" << (xml_sleep ? " sleep_tolerance='0.1'><flag sleep='enable'/></option>" : "/>") << "<worldbody><geom type='plane' size='2 2 .1'/>";
    for (int i = 0; i < 12; i++) x << "<body pos='" << 0.1 * (i % 4) << " " << 0.1 * (i / 4) << " 0.0205'><freejoint/><geom type='box' size='.02 .02 .02' mass='.05'/></body>";
    x << "<body pos='-0.3 0 0.0205'><freejoint/><geom type='box' size='.02 .02 .02' mass='.05'/></body></worldbody></mujoco>";
    return x.str();
}

struct Out { std::vector<float> q, asleep_mid, asleep_end; int slots = 0; };

static Out run(float tol, int steps_mid, int steps_end, bool xml_sleep = false) {
    auto* model = mjmlx_load_model_from_string(scene(xml_sleep).c_str());
    if (!model) { printf("FAIL: load\n"); exit(1); }
    const auto info = mjmlx_model_info(model);
    MjmlxBatchedConfig cfg = {};
    cfg.num_envs = 2; cfg.use_gpu = 1; cfg.integrator = MJMLX_INTEGRATOR_EULER; cfg.sleep_tolerance = tol;
    auto* sim = mjmlx_batched_create(model, &cfg);
    const int B = 2, nq = info.nq, nv = info.nv;
    std::vector<float> q(B * nq, 0.f), v(B * nv, 0.f);
    for (int e = 0; e < B; e++)
        for (int i = 0; i < 13; i++) {
            float* p = &q[e * nq + 7 * i];
            const float x = i < 12 ? 0.1f * (i % 4) : -0.3f, y = i < 12 ? 0.1f * (i / 4) : 0.f;
            p[0] = x; p[1] = y; p[2] = 0.0205f; p[3] = 1.f;
        }
    for (int e = 0; e < B; e++) v[e * nv + 6 * 12] = 1.5f;  // 13個目を+x方向へ
    mjmlx_batched_set_state(sim, q.data(), v.data());
    Out o;
    std::vector<float> buf(B * 13, -1.f);
    for (int t = 0; t < steps_mid; t++) mjmlx_batched_step(sim, nullptr);
    o.slots = mjmlx_batched_sleep_state(sim, buf.data(), B * 13);
    o.asleep_mid = buf;
    for (int t = 0; t < steps_end; t++) mjmlx_batched_step(sim, nullptr);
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
    const int nq = 13 * 7;
    // 0.05秒後: 飛ばした箱はまだ手前を動いている。その間に動いていない12個は眠る(25step=0.05秒)
    const Out s = run(0.1f, 40, 1500);
    const Out n = run(0.f, 40, 1500);
    TEST_BEGIN("sleep_slots_and_off_by_default");
    CHECK(s.slots == 13, "眠れる物体の数が13でない");
    CHECK(n.slots == 0, "sleep無効なのに眠れる物体がある");
    TEST_END();

    TEST_BEGIN("sleep_from_mjcf_flag");  // <flag sleep="enable"/> + <option sleep_tolerance>だけで(Configのsleep_tolerance=0でも)sleepが有効になる
    const Out x = run(0.f, 40, 1500, true);
    CHECK(x.slots == 13, "MJCFのsleep指定でsleepが有効にならない");
    TEST_END();

    TEST_BEGIN("sleep_far_boxes_sleep_and_stay");
    int asleep_end = 0;
    for (int i = 0; i < 13; i++) asleep_end += s.asleep_end[i] > 0.5f;
    CHECK(asleep_end >= 12, "落ち着いたあとに眠っていない物体が2個以上ある");
    // 遠い列(y=0.2の箱8..11)はぶつからないので、最初の位置から動かない
    double drift = 0;
    for (int i = 8; i < 12; i++) drift = std::max(drift, (double)std::hypot(s.q[7 * i] - 0.1 * (i % 4), s.q[7 * i + 1] - 0.2));
    CHECK(drift < 1e-3, "遠い列の箱が動いた");
    TEST_END();

    TEST_BEGIN("sleep_hit_box_wakes_and_matches_no_sleep");
    // 飛ばした箱(13個目)は動いた先で止まる。sleepなしと同じ所(数cm以内)に落ち着く
    double maxd = 0;
    for (int i = 0; i < 13; i++) maxd = std::max(maxd, (double)std::hypot(s.q[7 * i] - n.q[7 * i], s.q[7 * i + 1] - n.q[7 * i + 1]));
    CHECK(maxd < 0.03, "sleepありとなしで箱の位置が3cm以上ずれた");
    CHECK(s.q[7 * 12] > -0.25, "飛ばした箱が動いていない");
    TEST_END();
    (void)nq;
    TEST_EXIT();
}
