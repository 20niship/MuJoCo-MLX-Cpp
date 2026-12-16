// 平面に置いた凸meshが静止したときの貫入量(最も低い頂点の床からの深さ)がCPU MuJoCoと同程度であること。
// 最深の頂点1点だけを接触にしていたころは、1点で傾いて跳ね続けて1cm以上めり込んだ(MuJoCoのmjc_PlaneConvexは最大4点)。
// 自由関節1個(従来経路に自動で入る)と8個(高速経路に自動で入る)、legacy=1の3通りを試す。
#include "test_utils.h"
#include <algorithm>
#include <cmath>
#include <sstream>

static std::string scene(int n) {  // くさび形(6頂点)の凸meshをn個、傾けて床の少し上から落とす
    std::ostringstream x;
    x << "<mujoco><option timestep='0.005'/><asset><mesh name='wedge' vertex='-.04 -.025 0  .04 -.025 0  .04 .025 0  -.04 .025 0  -.04 0 .04  .04 0 .04'/></asset>"
         "<worldbody><geom type='plane' size='3 3 .1'/>";
    for (int i = 0; i < n; i++)
        x << "<body pos='" << 0.2 * (i % 4) << " " << 0.2 * (i / 4) << " " << 0.08 + 0.01 * (i % 3) << "' euler='" << 20 * i << " " << 35 * i << " " << 10 * i
          << "'><freejoint/><geom type='mesh' mesh='wedge' mass='.3'/></body>";
    x << "</worldbody></mujoco>";
    return x.str();
}

// 各mesh geomの最も低い頂点の貫入量[m]の最大値
static double max_pen(mjModel* m, const std::vector<double>& q) {
    mjData* d = mj_makeData(m);
    std::copy(q.begin(), q.end(), d->qpos);
    mj_kinematics(m, d);
    double pen = -1e9;
    for (int g = 0; g < m->ngeom; g++) {
        if (m->geom_type[g] != mjGEOM_MESH) continue;
        const int id = m->geom_dataid[g], a = m->mesh_vertadr[id];
        const mjtNum *p = d->geom_xpos + 3 * g, *R = d->geom_xmat + 9 * g;
        for (int v = 0; v < m->mesh_vertnum[id]; v++) {
            const float* l = m->mesh_vert + 3 * (a + v);
            pen = std::max(pen, -(p[2] + R[6] * l[0] + R[7] * l[1] + R[8] * l[2]));
        }
    }
    mj_deleteData(d);
    return pen;
}

static void run(const char* name, int n, bool legacy) {
    const std::string xml = scene(n);
    char err[256] = "";
    mjModel* cm = mj_load_xml_string(xml.c_str(), err, sizeof(err));
    mjData* cd = mj_makeData(cm);
    for (int i = 0; i < 600; i++) mj_step(cm, cd);
    const double cpu = max_pen(cm, std::vector<double>(cd->qpos, cd->qpos + cm->nq));

    auto* model = mjmlx_load_model_from_string(xml.c_str());
    MjmlxBatchedConfig cfg = {};
    cfg.legacy = legacy ? 1 : 0; cfg.num_envs = 1; cfg.use_gpu = 1; cfg.integrator = MJMLX_INTEGRATOR_EULER;
    auto* sim = mjmlx_batched_create(model, &cfg);
    int mask = 1;
    mjmlx_batched_reset(sim, &mask);
    for (int t = 0; t < 600; t++) mjmlx_batched_step(sim, nullptr);
    std::vector<float> q(cm->nq), v(cm->nv);
    int a, b;
    mjmlx_batched_get_state(sim, q.data(), v.data(), &a, &b);
    const double gpu = max_pen(cm, std::vector<double>(q.begin(), q.end()));
    mjmlx_batched_free(sim);
    mjmlx_free_model(model);
    mj_deleteData(cd); mj_deleteModel(cm);
    printf("  %s: 最大貫入 CPU=%.2f mm, GPU=%.2f mm\n", name, cpu * 1e3, gpu * 1e3);
    TEST_BEGIN(name);
    CHECK(std::isfinite(gpu), "GPUの結果がNaN/Inf");
    CHECK(gpu < cpu + 0.003, "GPUの最大貫入がCPUより3mm以上深い");
    TEST_END();
}

int main() {
    run("mesh_plane_rest_1", 1, false);
    run("mesh_plane_rest_8", 8, false);
    run("mesh_plane_rest_8_legacy", 8, true);
    TEST_EXIT();
}
