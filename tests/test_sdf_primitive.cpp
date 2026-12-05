// SDF vs 非SDF形状(plane/box/cylinder/sphere/capsule/ellipsoid)の衝突のGPU(MKX)の検証。
// torus SDFを各形状の上に落とし、静止高さを解析値と比べる(MuJoCo Cも同じ値に静止する。planeはMuJoCo Cがmjc_PlaneConvexでメッシュ頂点を使うため約4mm沈むので解析値で比べる)。
// SDFの距離関数はプラグイン(libsdf_plugin)が必要。Usage: test_sdf_primitive <libsdf_plugin.so> <sdf_primitive.xml> [tol_m]
#include "test_utils.h"
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <libsdf_plugin.so> <sdf_primitive.xml> [tol_m]\n", argv[0]); return 1; }
    const double tol = argc > 3 ? atof(argv[3]) : 0.003;
    mj_loadPluginLibrary(argv[1]);
    auto* model = mjmlx_load_model(argv[2]);
    if (!model) { fprintf(stderr, "FAIL: load\n"); return 1; }
    auto info = mjmlx_model_info(model);
    const int nq = info.nq, nv = info.nv;

    // 管中心(半径0.15)と管半径0.05から求めた静止高さ。sphere: sqrt(0.55^2-0.15^2)、ellipsoid(0.6,0.6,0.3): 楕円と管中心の距離=0.05を数値で解いた値
    const char* names[6] = {"plane", "box", "cylinder", "sphere", "capsule", "ellipsoid"};
    const double expected[6] = {0.05, 0.35, 0.35, 0.529150, 0.35, 0.340871};

    const int B = 2, T = 600;
    MjmlxBatchedConfig cg = {};
    cg.num_envs = B; cg.use_gpu = 1; cg.integrator = MJMLX_INTEGRATOR_EULER;
    auto* gpu = mjmlx_batched_create(model, &cg);
    std::vector<int> mask(B, 1);
    mjmlx_batched_reset(gpu, mask.data());
    for (int t = 0; t < T; t++) mjmlx_batched_step(gpu, nullptr);
    std::vector<float> q(B * nq), v(B * nv);
    int a, b;
    mjmlx_batched_get_state(gpu, q.data(), v.data(), &a, &b);

    TEST_BEGIN("sdf_primitive_finite");
    for (int i = 0; i < B * nq; i++) CHECK(std::isfinite(q[i]), "NaN/Inf in GPU state");
    TEST_END();
    for (int k = 0; k < 6; k++) {
        const float* qk = &q[7 * k];
        printf("%-9s z=%.4f (expected %.4f)  xy=(%.4f, %.4f)\n", names[k], qk[2], expected[k], qk[0] - 2.0 * k, qk[1]);
        const std::string tname = std::string("sdf_primitive_height_") + names[k];
        TEST_BEGIN(tname.c_str());
        CHECK_LT(std::fabs(qk[2] - expected[k]), tol, "静止高さの解析値との差");
        CHECK_LT(std::fabs(qk[0] - 2.0 * k) + std::fabs(qk[1]), 0.05, "水平方向に流れている");
        TEST_END();
    }
    mjmlx_batched_free(gpu);
    TEST_EXIT();
}
