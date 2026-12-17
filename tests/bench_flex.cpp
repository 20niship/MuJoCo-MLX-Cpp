// flexモデルのGPUバッチstep時間を測る。使い方: bench_flex <model.xml> <B> [steps]
#include "test_utils.h"
#include <chrono>

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "Usage: bench_flex <model.xml> <B> [steps]\n"); return 1; }
    const int B = atoi(argv[2]), steps = argc > 3 ? atoi(argv[3]) : 100;
    auto* model = mjmlx_load_model(argv[1]);
    if (!model) { fprintf(stderr, "load失敗\n"); return 1; }
    const mjModel* m = (const mjModel*)mjmlx_get_mj_model(model);
    MjmlxBatchedConfig cg = {};
    cg.num_envs = B; cg.use_gpu = 1; cg.integrator = MJMLX_INTEGRATOR_EULER;
    auto* gpu = mjmlx_batched_create(model, &cg);
    std::vector<int> mask(B, 1);
    mjmlx_batched_reset(gpu, mask.data());
    std::vector<float> q(B * m->nq), v(B * m->nv);
    int a, b;
    auto run = [&](int n) {
        for (int t = 0; t < n; t++) mjmlx_batched_step(gpu, nullptr);
        mjmlx_batched_get_state(gpu, q.data(), v.data(), &a, &b);  // 同期
    };
    run(10);
    auto t0 = std::chrono::steady_clock::now();
    run(steps);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    printf("%s nv=%d B=%d: %.3f ms/step\n", argv[1], m->nv, B, ms / steps);
    fflush(stdout);
    _exit(0);  // 終了時のVulkan破棄SEGFAULTを避ける
}
