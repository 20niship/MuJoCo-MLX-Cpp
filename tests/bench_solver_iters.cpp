// 手動実行の計測ツール(ctest対象外)。GPUは既定で反復を3で頭打ちにするため、solver_iterationsを明示してMuJoCo C(XMLのiterations)との差と速度を測る。
#include "test_utils.h"
#include <algorithm>
#include <chrono>
#include <random>
#include <vector>

static std::vector<int> parse_ints(const char* s) {
    std::vector<int> v;
    for (const char* p = s; *p;) { v.push_back(atoi(p)); while (*p && *p != ',') p++; if (*p == ',') p++; }
    return v;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "Usage: %s model.xml [--B n] [--steps n] [--iters a,b,..] [--reps n] [--cmp n]\n", argv[0]); return 1; }
    int B = 64, steps = 100, reps = 5, ncmp = 4;
    std::vector<int> iters = {1, 2, 3, 4, 6, 8, 12};
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--B") && i + 1 < argc) B = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = parse_ints(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cmp") && i + 1 < argc) ncmp = atoi(argv[++i]);
    }
    ncmp = std::min(ncmp, B);
    auto* model = mjmlx_load_model(argv[1]);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    const mjModel* m = (const mjModel*)mjmlx_get_mj_model(model);
    const int nq = m->nq, nv = m->nv;

    // 初期状態: qpos0 に小さなノイズ(全envで別)。
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<float> q0((size_t)B * nq), v0((size_t)B * nv, 0.f);
    for (int e = 0; e < B; e++) for (int j = 0; j < nq; j++) q0[(size_t)e * nq + j] = (float)m->qpos0[j] + 0.01f * u(rng);

    // MuJoCo C参照(XMLのiterations)。先頭ncmp envだけ。
    mjData* d = mj_makeData(m);
    std::vector<double> ref((size_t)ncmp * nq);
    for (int e = 0; e < ncmp; e++) {
        mj_resetData(m, d);
        for (int j = 0; j < nq; j++) d->qpos[j] = q0[(size_t)e * nq + j];
        for (int t = 0; t < steps; t++) mj_step(m, d);
        for (int j = 0; j < nq; j++) ref[(size_t)e * nq + j] = d->qpos[j];
    }
    mj_deleteData(d);
    printf("model=%s nq=%d nv=%d B=%d steps=%d reps=%d  (reference: MuJoCo C, iterations=%d)\n", argv[1], nq, nv, B, steps, reps, (int)m->opt.iterations);
    printf("%6s %12s %14s %14s %14s\n", "iters", "max|dq|", "t_min[ms/step]", "t_med[ms/step]", "step/s(min)");

    std::vector<float> q((size_t)B * nq), v((size_t)B * nv);
    for (int n : iters) {
        MjmlxBatchedConfig cfg = {};
        cfg.num_envs = B; cfg.use_gpu = 1; cfg.integrator = MJMLX_INTEGRATOR_EULER; cfg.solver_iterations = n;
        auto* sim = mjmlx_batched_create(model, &cfg);
        if (!sim) { printf("%6d create failed\n", n); continue; }
        std::vector<double> times;
        double dq = 0;
        for (int r = -1; r < reps; r++) {  // r=-1はウォームアップ(カーネルコンパイル)
            mjmlx_batched_set_state(sim, q0.data(), v0.data());
            int a, b;
            auto t0 = std::chrono::steady_clock::now();
            for (int t = 0; t < steps; t++) mjmlx_batched_step(sim, nullptr);
            mjmlx_batched_get_state(sim, q.data(), v.data(), &a, &b);  // 同期
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / steps;
            if (r >= 0) times.push_back(ms);
            if (r == 0) for (int e = 0; e < ncmp; e++) for (int j = 0; j < nq; j++) {
                double x = q[(size_t)e * nq + j];
                dq = std::max(dq, std::isfinite(x) ? std::fabs(x - ref[(size_t)e * nq + j]) : 1e30);
            }
        }
        std::sort(times.begin(), times.end());
        printf("%6d %12.3e %14.3f %14.3f %14.0f\n", n, dq, times.front(), times[times.size() / 2], 1000.0 / times.front());
        fflush(stdout);
        mjmlx_batched_free(sim);
    }
    mjmlx_free_model(model);
    return 0;
}
