// 接触128/env・ソルバ72行の上限超過(issue #53)。引数: overflow.xml overflow_rev.xml no_overflow.xml [default|legacy|warn]
#include "test_utils.h"
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <vector>

struct Result { std::vector<float> q, v, ovf_c, ovf_s; int rc = -1; };

static Result run_gpu(const char* path, int B, int steps, int max_contacts = 0) {
    Result r;
    auto* model = mjmlx_load_model(path);
    if (!model) { fprintf(stderr, "load failed: %s\n", path); exit(1); }
    const mjModel* m = (const mjModel*)mjmlx_get_mj_model(model);
    const int nq = m->nq, nv = m->nv;
    MjmlxBatchedConfig cg = {};
    cg.num_envs = B; cg.use_gpu = 1; cg.integrator = MJMLX_INTEGRATOR_EULER;
    cg.max_contacts = max_contacts;
    auto* gpu = mjmlx_batched_create(model, &cg);
    std::vector<int> mask(B, 1);
    mjmlx_batched_reset(gpu, mask.data());
    std::vector<float> q0(B * nq, 0.f), v0(B * nv, 0.f);
    for (int e = 0; e < B; e++) q0[e * nq + 3] = 1.f;  // 単位クォータニオン
    mjmlx_batched_set_state(gpu, q0.data(), v0.data());
    for (int t = 0; t < steps; t++) mjmlx_batched_step(gpu, nullptr);
    r.q.resize(B * nq); r.v.resize(B * nv);
    int a, b;
    mjmlx_batched_get_state(gpu, r.q.data(), r.v.data(), &a, &b);
    r.ovf_c.assign(B, -1.f); r.ovf_s.assign(B, -1.f);
    r.rc = mjmlx_batched_get_contact_overflow(gpu, r.ovf_c.data(), r.ovf_s.data());
    mjmlx_batched_free(gpu);
    mjmlx_free_model(model);
    return r;
}

static std::vector<double> run_cpu(const char* path, int steps, int* ncon_out) {
    char err[256];
    mjModel* m = mj_loadXML(path, nullptr, err, sizeof(err));
    if (!m) { fprintf(stderr, "mj load failed: %s\n", err); exit(1); }
    mjData* d = mj_makeData(m);
    d->qpos[3] = 1.0;
    for (int t = 0; t < steps; t++) mj_step(m, d);
    std::vector<double> out(d->qpos, d->qpos + m->nq);
    if (ncon_out) *ncon_out = d->ncon;
    mj_deleteData(d); mj_deleteModel(m);
    return out;
}

static std::string slurp(const char* p) { std::ifstream f(p); std::stringstream ss; ss << f.rdbuf(); return ss.str(); }

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s overflow.xml overflow_rev.xml no_overflow.xml [default|legacy|warn]\n", argv[0]); return 2; }
    const std::string mode = argc > 4 ? argv[4] : "default";
    if (mode == "legacy") setenv("MJMLX_OVERFLOW_PRIORITY", "0", 1);
    const int B = 2, steps = 3;  // 全接触が生きている序盤。平衡に近づくと浅い接触は浮いて接触数が減る

    if (mode == "warn") {
        setenv("MJMLX_WARN_OVERFLOW", "1", 1);
        const char* errf = "/tmp/mjmlx_overflow_warn_stderr.txt";
        fflush(stderr);
        if (!freopen(errf, "w", stderr)) return 2;  // この後のstderrをファイルへ
        run_gpu(argv[1], B, 5);
        fflush(stderr);
        std::string s = slurp(errf);
        int n = 0;
        const std::string key = "[mjmlx WARNING] contact overflow";
        for (size_t p = s.find(key); p != std::string::npos; p = s.find(key, p + 1)) n++;
        TEST_BEGIN("overflow_warn_once");
        CHECK(n == 1, "超過警告が5step中ちょうど1回出ていない");
        if (n != 1) printf("    count=%d\n", n);
        TEST_END();
        TEST_EXIT();
    }

    int cpu_ncon = 0;
    auto cpu = run_cpu(argv[1], steps, &cpu_ncon);
    auto g = run_gpu(argv[1], B, steps);
    auto g2 = run_gpu(argv[1], B, steps);
    auto grev = run_gpu(argv[2], B, steps);
    const int nq = 7;
    printf("CPU ncon=%d z=%.5f | GPU z=%.5f quat=(%.4f %.4f %.4f %.4f) pos=(%.4f %.4f) | overflow coll=%.0f solver=%.0f\n",
           cpu_ncon, cpu[2], g.q[2], g.q[3], g.q[4], g.q[5], g.q[6], g.q[0], g.q[1], g.ovf_c[0], g.ovf_s[0]);
    printf("                  reversed: z=%.5f quat=(%.4f %.4f %.4f %.4f)\n", grev.q[2], grev.q[3], grev.q[4], grev.q[5], grev.q[6]);

    TEST_BEGIN("overflow_scene_exceeds_limits");
    CHECK(cpu_ncon > 128, "CPU(MuJoCo C)の接触数が128を超えていない(シーン不備)");
    TEST_END();

    TEST_BEGIN("overflow_counters_reported");
    CHECK(g.rc == 0, "mjmlx_batched_get_contact_overflowが失敗");
    for (int e = 0; e < B; e++) {
        CHECK_CLOSE(g.ovf_c[e], cpu_ncon - 128, 0.5, "衝突バッファで落とした数が(検出数-128)と一致しない");
        CHECK_GT(g.ovf_s[e], 0.5, "ソルバ行で落とした接触数が0(溢れているはず)");
    }
    TEST_END();

    TEST_BEGIN("overflow_no_nan");
    CHECK_NO_NAN(g.q.data(), (int)g.q.size(), "qpos");
    CHECK_NO_NAN(g.v.data(), (int)g.v.size(), "qvel");
    TEST_END();

    TEST_BEGIN("overflow_deterministic");
    CHECK(g.q == g2.q && g.v == g2.v, "同じ入力・同じモデルで結果がビット一致しない");
    CHECK(g.q[nq + 2] == g.q[2], "env間で結果が異なる(全env同条件)");
    TEST_END();

    TEST_BEGIN("max_contacts_config_removes_collision_overflow");
    auto big = run_gpu(argv[1], B, steps, cpu_ncon + 16);
    CHECK(big.rc == 0 && big.ovf_c[0] == 0.f && big.ovf_c[1] == 0.f, "max_contactsを増やしても衝突バッファが溢れる");
    CHECK_NO_NAN(big.q.data(), (int)big.q.size(), "qpos");
    TEST_END();

    if (mode == "legacy") {
        // 従来方式でも落とす数の報告とNaN無しは満たす。結果(深い接触の取りこぼし)は比較しない。
        printf("  (legacy) z=%.5f reversed z=%.5f\n", g.q[2], grev.q[2]);
        TEST_EXIT();
    }

    // 深い接触(+x端の8個)が残るので、geomの並び順(浅い順/逆順)に依存せず、CPU(全接触を解く)とも近い。
    TEST_BEGIN("overflow_order_independent");
    double dz = std::fabs(g.q[2] - grev.q[2]), dr = 0;
    for (int i = 3; i < 7; i++) dr = std::max(dr, (double)std::fabs(g.q[i] - grev.q[i]));
    CHECK_LT(dz, 1e-4, "geomの並び順を逆にするとz高さが変わる(貫入順で選んでいない)");
    CHECK_LT(dr, 1e-3, "geomの並び順を逆にすると姿勢が変わる");
    TEST_END();

    TEST_BEGIN("overflow_deep_contacts_kept_vs_cpu");
    CHECK_LT(std::fabs(g.q[2] - cpu[2]), 2e-3, "高さがCPUと合わない(深い接触が落ちている)");
    double dq = 0;
    for (int i = 4; i < 7; i++) dq = std::max(dq, std::fabs((double)g.q[i] - cpu[i]));
    CHECK_LT(dq, 2e-2, "姿勢(傾き)がCPUと合わない(深い接触が落ちている)");
    TEST_END();

    // 超過しない小さな山: 報告は0で、CPUと合う。
    auto cpu_s = run_cpu(argv[3], steps, nullptr);
    auto gs = run_gpu(argv[3], B, steps);
    TEST_BEGIN("no_overflow_counters_zero");
    CHECK(gs.rc == 0 && gs.ovf_c[0] == 0.f && gs.ovf_s[0] == 0.f && gs.ovf_c[1] == 0.f && gs.ovf_s[1] == 0.f, "超過しないのにカウンタが0でない");
    TEST_END();
    TEST_BEGIN("no_overflow_matches_cpu");
    CHECK_NO_NAN(gs.q.data(), (int)gs.q.size(), "qpos");
    CHECK_LT(std::fabs(gs.q[2] - cpu_s[2]), 1e-3, "高さがCPUと合わない");
    for (int i = 3; i < 7; i++) CHECK_LT(std::fabs(gs.q[i] - cpu_s[i]), 5e-3, "姿勢がCPUと合わない");
    printf("  no_overflow: GPU z=%.6f CPU z=%.6f\n", gs.q[2], cpu_s[2]);
    TEST_END();

    TEST_EXIT();
}
