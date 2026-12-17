// batched 衝突カーネルの接触(数・位置・法線(1->2)・dist)を MuJoCo C と比較する。issue #53。
#include "test_utils.h"
#include "contact_compare.h"
#include <chrono>
#include <map>
#include <string>

namespace {

struct Scn { const char* name; std::string xml; };

std::string world(const std::string& body) {
    return "<mujoco><option gravity='0 0 0'/><worldbody><geom name='floor' type='plane' size='5 5 0.1'/>" + body + "</worldbody></mujoco>";
}
std::string two(const std::string& g1, const std::string& g2) {
    // 4.0はmulticcdが既定onでCPUだけ円柱等が多点接触になる。GPUは1接触なので切って基準を3.5.0挙動に揃える
    return "<mujoco><option gravity='0 0 0'><flag multiccd='disable'/></option><worldbody>" + g1 + g2 + "</worldbody></mujoco>";
}
std::string fb(const char* pos, const char* euler, const char* geom) {
    return std::string("<body pos='") + pos + "' euler='" + euler + "'><freejoint/>" + geom + "</body>";
}

std::vector<Scn> scenarios() {
    const char* SPH = "<geom type='sphere' size='0.1'/>";
    const char* CAP = "<geom type='capsule' size='0.05 0.15'/>";
    const char* BOX = "<geom type='box' size='0.1 0.08 0.06'/>";
    const char* CYL = "<geom type='cylinder' size='0.08 0.1'/>";
    const char* CYL_W = "<geom type='cylinder' size='0.08 0.1'/>";
    const char* ELL = "<geom type='ellipsoid' size='0.1 0.07 0.05'/>";
    return {
        {"sphere_sphere_oblique", two(fb("0 0 1", "0 0 0", SPH), fb("0.12 0.05 1.08", "0 0 0", SPH))},
        {"sphere_sphere_margin", two(fb("0 0 1", "0 0 0", "<geom type='sphere' size='0.1' margin='0.05'/>"), fb("0.22 0 1", "0 0 0", SPH))},
        {"capsule_capsule_cross", two(fb("0 0 1", "0 90 0", CAP), fb("0.03 0 1.08", "90 0 0", CAP))},
        {"capsule_capsule_parallel", two(fb("0 0 1", "0 90 0", CAP), fb("0.05 0.08 1", "0 90 0", CAP))},
        {"capsule_capsule_nested", two(fb("0 0 1", "0 90 0", CAP), fb("0.02 0.08 1", "0 90 0", "<geom type='capsule' size='0.05 0.05'/>"))},
        {"capsule_capsule_nested_rev", two(fb("0 0 1", "0 90 0", "<geom type='capsule' size='0.05 0.05'/>"), fb("0.02 0.08 1", "0 90 0", CAP))},
        {"capsule_capsule_antiparallel", two(fb("0 0 1", "0 90 0", CAP), fb("0.05 0.08 1", "0 -90 0", CAP))},
        {"capsule_capsule_endtoend", two(fb("0 0 1", "0 90 0", CAP), fb("0.3 0.01 1", "0 90 0", CAP))},
        {"sphere_capsule", two(fb("0 0 1", "0 0 0", SPH), fb("0.1 0.02 1.05", "0 90 0", CAP))},
        {"plane_sphere", world(fb("0.2 0 0.09", "0 0 0", SPH))},
        {"plane_capsule_flat", world(fb("0 0 0.049", "0 90 0", CAP))},
        {"plane_capsule_tilt", world(fb("0 0 0.12", "0 60 20", CAP))},
        {"plane_box_flat", world(fb("0 0 0.059", "0 0 0", BOX))},
        {"plane_box_tilt", world(fb("0 0 0.09", "20 15 30", BOX))},
        {"plane_box_edge", world(fb("0 0 0.09", "0 40 0", BOX))},
        {"plane_cylinder_flat", world(fb("0 0 0.099", "0 0 0", CYL))},
        {"plane_cylinder_side", world(fb("0 0 0.079", "0 90 0", CYL))},
        {"plane_cylinder_flat_yaw", world(fb("0 0 0.099", "0 0 40", CYL))},
        {"plane_cylinder_tilt0p1", world(fb("0 0 0.0996", "0 0.1 0", CYL))},
        {"plane_cylinder_tilt1", world(fb("0 0 0.0984", "0 1 0", CYL))},
        {"plane_cylinder_tilt5", world(fb("0 0 0.1036", "0 5 0", CYL))},
        {"plane_cylinder_tilt30_yaw", world(fb("0 0 0.12", "20 30 40", CYL))},
        {"plane_cylinder_tilt", world(fb("0 0 0.12", "0 30 0", CYL))},
        {"plane_ellipsoid", world(fb("0 0 0.045", "0 0 0", ELL))},
        {"box_box_flat", two(fb("0 0 0", "0 0 0", BOX), fb("0.03 0.02 0.115", "0 0 25", BOX))},
        {"box_box_tilt", two(fb("0 0 0", "0 0 0", BOX), fb("0.03 0.02 0.12", "20 10 25", BOX))},
        {"box_box_edge_face", two(fb("0 0 0", "0 0 0", BOX), fb("0.02 0.01 0.12", "0 45 0", BOX))},
        {"box_box_edge_edge", two(fb("0 0 0", "0 0 0", BOX), fb("0.01 0.02 0.15", "45 0 0", "<geom type='box' size='0.1 0.08 0.06'/>"))},
        {"box_box_cross_edges", two(fb("0 0 0", "0 0 0", BOX), fb("0.0 0.0 0.14", "45 35 10", BOX))},
        {"box_box_side", two(fb("0 0 0", "0 0 0", BOX), fb("0.19 0.03 0.0", "5 0 12", BOX))},
        {"box_box_margin", two(fb("0 0 0", "0 0 0", "<geom type='box' size='0.1 0.08 0.06' margin='0.02'/>"), fb("0.02 0.01 0.135", "0 0 30", BOX))},
        {"box_box_offcenter", two(fb("0 0 0", "0 0 0", BOX), fb("0.17 0.05 0.11", "2 -3 15", BOX))},
        {"box_capsule", two(fb("0 0 0", "0 0 0", BOX), fb("0.02 0 0.1", "0 90 0", CAP))},
        {"box_capsule_tilt", two(fb("0 0 0", "0 0 0", BOX), fb("0.02 0.01 0.1", "0 70 20", CAP))},
        {"box_capsule_edge", two(fb("0 0 0", "0 0 0", BOX), fb("0.1 0 0.1", "0 60 0", CAP))},
        {"box_capsule_cross_edge", two(fb("0 0 0", "0 0 0", BOX), fb("0.0 0.02 0.095", "90 0 40", CAP))},
        {"box_capsule_upright", two(fb("0 0 0", "0 0 0", BOX), fb("0.02 0 0.19", "0 0 0", CAP))},
        {"box_capsule_inside", two(fb("0 0 0", "0 0 0", BOX), fb("0.02 0 0.03", "0 70 0", CAP))},
        {"box_cylinder", two(fb("0 0 0", "0 0 0", BOX), fb("0.02 0 0.15", "0 0 0", CYL))},
        // world固定のcylinderの上/縁/側面に乗る球・楕円体・cylinder(issue #53)。法線(1->2)・distがCと一致すること
        {"sphere_cylinder_top", two(CYL_W, fb("0.03 0 0.19", "0 0 0", SPH))},
        {"sphere_cylinder_edge", two(CYL_W, fb("0.14 0 0.17", "0 0 0", SPH))},
        {"sphere_cylinder_edge_yaw", two(CYL_W, fb("0.1 0.1 0.17", "0 0 0", SPH))},
        {"sphere_cylinder_side", two(CYL_W, fb("0.17 0 0.02", "0 0 0", SPH))},
        {"sphere_cylinder_inside", two(CYL_W, fb("0.05 0.02 0.04", "0 0 0", SPH))},
        {"sphere_cylinder_tilted", two("<geom type='cylinder' size='0.08 0.1' euler='20 30 0'/>", fb("0.03 0 0.17", "0 0 0", SPH))},
        {"ellipsoid_cylinder_top", two(CYL_W, fb("0.03 0 0.14", "0 0 0", ELL))},
        {"ellipsoid_cylinder_edge", two(CYL_W, fb("0.13 0 0.12", "0 30 0", ELL))},
        {"cylinder_cylinder_world_top", two(CYL_W, fb("0.03 0 0.19", "0 0 0", CYL))},
        {"cylinder_cylinder_edge", two(CYL_W, fb("0.12 0 0.17", "0 20 0", CYL))},
        {"cylinder_cylinder_side", two(CYL_W, fb("0.15 0 0.0", "0 0 0", CYL))},
        {"sphere_bigcylinder_top", two("<geom type='cylinder' size='0.15 0.05'/>", fb("0.03 0.02 0.1", "0 0 0", "<geom type='sphere' size='0.0501'/>"))},
        {"mesh_mesh", "<mujoco><option gravity='0 0 0'/><asset><mesh name='c' vertex='-.1 -.1 -.1  .1 -.1 -.1  -.1 .1 -.1  .1 .1 -.1  -.1 -.1 .1  .1 -.1 .1  -.1 .1 .1  .1 .1 .1'/></asset><worldbody>"
            "<body><freejoint/><geom type='mesh' mesh='c'/></body><body pos='0.03 0.02 0.19' euler='0 0 20'><freejoint/><geom type='mesh' mesh='c'/></body></worldbody></mujoco>"},
        {"cylinder_cylinder", two(fb("0 0 0", "0 0 0", CYL), fb("0.03 0 0.19", "0 0 0", CYL))},
        {"sphere_box", two(fb("0 0 0", "0 0 0", BOX), fb("0.03 0 0.15", "0 0 0", SPH))},
        {"ellipsoid_box", two(fb("0 0 0", "0 0 0", BOX), fb("0.03 0 0.1", "0 0 0", ELL))},
    };
}

// 既知の不一致(判定しない)。解消したPRで外す。
const char* known_diff(const std::string& n) {
    static const std::map<std::string, const char*> k = {
        {"capsule_capsule_parallel", "MuJoCo Cは部分重なりで端点を斜めに結ぶ癖があり、GPUは重なり区間の両端で最大2点"},
        {"capsule_capsule_antiparallel", "同上"},
        {"mesh_mesh", "比較ハーネスがメッシュ頂点バッファを渡さない。Cは1点(multiccd off)であることの記録のみ"},
        {"capsule_capsule_endtoend", "MuJoCo Cは同一接触を2個出す"},
    };
    auto it = k.find(n);
    return it == k.end() ? nullptr : it->second;
}

} // namespace

int main(int argc, char** argv) {
    printf("=== test_contact_compare ===\n");
    bool report_only = argc > 1; // 引数ありなら比較表だけ出して判定しない
    for (auto& s : scenarios()) {
        printf("[%s]\n", s.name);
        char err[1000] = "";
        mjSpec* spec = mj_parseXMLString(s.xml.c_str(), nullptr, err, sizeof err);
        mjModel* m = spec ? mj_compile(spec, nullptr) : nullptr;
        if (!m) { printf("load fail: %s\n", err); _tests_run++; _tests_failed++; continue; }
        mjData* d = mj_makeData(m);
        mj_forward(m, d);
        auto C = cc::c_contacts(m, d);
        auto G = cc::gpu_contacts(m, d);
        auto cmp = cc::compare(C, G);
        if (getenv("CC_VERBOSE")) {
            for (auto& c : C) printf("    C  %d-%d pos=(%.4f %.4f %.4f) n=(%.3f %.3f %.3f) dist=%.5f\n", c.g1, c.g2, c.pos[0], c.pos[1], c.pos[2], c.n[0], c.n[1], c.n[2], c.dist);
            for (auto& c : G) printf("    GPU %d-%d pos=(%.4f %.4f %.4f) n=(%.3f %.3f %.3f) dist=%.5f\n", c.g1, c.g2, c.pos[0], c.pos[1], c.pos[2], c.n[0], c.n[1], c.n[2], c.dist);
        }
        TEST_BEGIN(s.name);
        for (auto& r : cmp)
            printf("  pair %d-%d: nC=%d nG=%d normal_err=%.2fdeg dist_err=%.2e pos_err=%.2e\n", r.g1, r.g2,
                   r.nc, r.ng, r.max_ndeg, r.max_ddist, r.max_dpos);
        if (const char* kd = known_diff(s.name)) printf("  (known diff: %s)\n", kd);
        else if (!report_only) {
            CHECK(!cmp.empty(), "contact exists");
            for (auto& r : cmp) {
                CHECK(r.nc == r.ng, "contact count equals MuJoCo C");
                CHECK(r.max_ndeg < 1.0, "contact normal (1->2) matches MuJoCo C");
                CHECK(r.max_ddist < 1e-3, "contact dist matches MuJoCo C");
                if (strncmp(s.name, "box_box", 7) == 0 || strncmp(s.name, "box_capsule", 11) == 0) CHECK(r.max_dpos < 1e-3, "box-box contact position matches MuJoCo C");
            }
        }
        TEST_END();
        mj_deleteData(d); mj_deleteModel(m); mj_deleteSpec(spec);
    }

    // ランダム姿勢: 接触数・位置・法線・distがCと全サンプルで一致するか(MuJoCo mjc_BoxBox/mjc_CapsuleBox の移植の網羅確認)。
    const struct { const char* name; const char* geom; } fuzz[] = {
        {"box_box_fuzz", "<geom type='box' size='0.09 0.07 0.05'/>"},
        {"box_capsule_fuzz", "<geom type='capsule' size='0.04 0.1'/>"},
    };
    for (auto& fz : fuzz) {
        printf("[%s]\n", fz.name);
        std::string xml = two("<geom type='box' size='0.1 0.08 0.06' euler='10 20 30'/>", std::string("<body><freejoint/>") + fz.geom + "</body>");
        mjSpec* spec = mj_parseXMLString(xml.c_str(), nullptr, nullptr, 0);
        mjModel* m = mj_compile(spec, nullptr);
        mjData* d = mj_makeData(m);
        srand(12345);
        auto U = [](double a, double b) { return a + (b - a) * (rand() / (double)RAND_MAX); };
        int nsamp = 0, ncontact = 0, nbad = 0; double wn = 0, wd = 0, wp = 0;
        for (int it = 0; it < 400; it++) {
            double q[4] = {U(-1, 1), U(-1, 1), U(-1, 1), U(-1, 1)};
            double nq = std::sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
            if (nq < 1e-3) continue;
            double R = it % 2 ? 0.17 : 0.3;
            d->qpos[0] = U(-R, R); d->qpos[1] = U(-R, R); d->qpos[2] = U(-R, R);
            for (int i = 0; i < 4; i++) d->qpos[3 + i] = q[i] / nq;
            mj_forward(m, d);
            auto C = cc::c_contacts(m, d); auto G = cc::gpu_contacts(m, d);
            if (C.empty() && G.empty()) continue;
            nsamp++; ncontact += (int)C.size();
            for (auto& r : cc::compare(C, G)) {
                wn = std::max(wn, r.max_ndeg); wd = std::max(wd, r.max_ddist); wp = std::max(wp, r.max_dpos);
                if (r.nc != r.ng) { nbad++; if (getenv("CC_VERBOSE")) printf("  it=%d nC=%d nG=%d\n", it, r.nc, r.ng); }
            }
        }
        printf("  samples=%d C_contacts=%d count_mismatch=%d max_normal=%.3fdeg max_dist=%.2e max_pos=%.2e\n", nsamp, ncontact, nbad, wn, wd, wp);
        TEST_BEGIN(fz.name);
        CHECK(nsamp > 100, "enough overlapping samples");
        CHECK(nbad <= nsamp / 100, "contact count matches MuJoCo C (<=1% mismatch from float32 boundary cases)");
        CHECK(wn < 1.0, "normal matches MuJoCo C");
        CHECK(wd < 1e-3, "dist matches MuJoCo C");
        CHECK(wp < 2e-3, "position matches MuJoCo C");
        TEST_END();
        mj_deleteData(d); mj_deleteModel(m); mj_deleteSpec(spec);
    }

    // 静止接触: 1接触だと角に力が集中して回るため、多点化の効果をqposのMuJoCo C差で見る(重力あり、400step)。
    struct Rest { const char* name; const char* bodies; int nbody; };
    const Rest rests[] = {
        {"rest_box", "<body pos='0 0 0.12' euler='8 5 0'><freejoint/><geom type='box' size='0.1 0.08 0.06' mass='1'/></body>", 1},
        {"rest_capsule", "<body pos='0 0 0.09' euler='0 90 0'><freejoint/><geom type='capsule' size='0.05 0.15' mass='1'/></body>", 1},
        {"rest_cylinder", "<body pos='0 0 0.12' euler='6 0 0'><freejoint/><geom type='cylinder' size='0.08 0.1' mass='1'/></body>", 1},
        // 箱の山: 3段、少しずらして重ねる。1接触だと角に力が集中して崩れる。
        {"rest_box_stack", "<body pos='0 0 0.06'><freejoint/><geom type='box' size='0.15 0.15 0.06' mass='1'/></body>"
                           "<body pos='0.03 0.02 0.181' euler='0 0 20'><freejoint/><geom type='box' size='0.1 0.1 0.06' mass='1'/></body>"
                           "<body pos='-0.01 0.01 0.302' euler='0 0 -15'><freejoint/><geom type='box' size='0.08 0.08 0.06' mass='1'/></body>", 3},
        {"rest_capsule_on_box", "<body pos='0 0 0.06'><freejoint/><geom type='box' size='0.2 0.2 0.06' mass='2'/></body>"
                                "<body pos='0.02 0 0.171' euler='0 90 0'><freejoint/><geom type='capsule' size='0.05 0.15' mass='1'/></body>", 2},
    };
    for (auto& r : rests) {
        std::string xml = "<mujoco><option timestep='0.005'/><worldbody><geom type='plane' size='5 5 0.1'/>" + std::string(r.bodies) + "</worldbody></mujoco>";
        printf("[%s]\n", r.name);
        MjScope mj(xml.c_str());
        auto path = write_temp_xml(xml.c_str());
        auto* model = mjmlx_load_model(path.c_str());
        unlink(path.c_str());
        MjmlxBatchedConfig cfg = {}; cfg.num_envs = 1; cfg.use_gpu = 1; cfg.integrator = MJMLX_INTEGRATOR_EULER;
        auto* sim = mjmlx_batched_create(model, &cfg);
        for (int i = 0; i < 400; i++) { mj_step(mj.m, mj.d); mjmlx_batched_step(sim, nullptr); }
        if (getenv("CC_BENCH")) { // CC_BENCH=<env数>: 同じ静止接触シーンをバッチで回した時間(ms/step)
            MjmlxBatchedConfig bc = cfg; bc.num_envs = atoi(getenv("CC_BENCH"));
            auto* bs = mjmlx_batched_create(model, &bc);
            for (int i = 0; i < 20; i++) mjmlx_batched_step(bs, nullptr);
            int bn; mjmlx_batched_get_qpos(bs, &bn);
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 200; i++) mjmlx_batched_step(bs, nullptr);
            mjmlx_batched_get_qpos(bs, &bn);
            printf("  bench: %.3f ms/step (%d envs)\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 200, bc.num_envs);
            mjmlx_batched_free(bs);
        }
        int n; const float* q = mjmlx_batched_get_qpos(sim, &n);
        double dq = 0, qd = 1;
        for (int b = 0; b < r.nbody; b++) {
            for (int i = 0; i < 3; i++) dq = std::max(dq, std::abs((double)q[7*b + i] - mj.d->qpos[7*b + i]));
            double dot = 0; for (int i = 0; i < 4; i++) dot += (double)q[7*b + 3 + i] * mj.d->qpos[7*b + 3 + i];
            qd = std::min(qd, std::abs(dot));
        }
        printf("  pos_diff=%.2e quat_dot=%.6f\n", dq, std::abs(qd));
        TEST_BEGIN(r.name);
        CHECK(dq < 5e-3, "resting position matches MuJoCo C");
        CHECK(std::abs(qd) > 0.9995, "resting orientation matches MuJoCo C");
        TEST_END();
        mjmlx_batched_free(sim); mjmlx_free_model(model);
    }
    TEST_EXIT();
}
