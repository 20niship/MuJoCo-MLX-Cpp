// batched 衝突カーネルの接触(数・位置・法線(1->2)・dist)を MuJoCo C と比較する。issue #53。
#include "test_utils.h"
#include "contact_compare.h"
#include <map>
#include <string>

namespace {

struct Scn { const char* name; std::string xml; };

std::string world(const std::string& body) {
    return "<mujoco><option gravity='0 0 0'/><worldbody><geom name='floor' type='plane' size='5 5 0.1'/>" + body + "</worldbody></mujoco>";
}
std::string two(const std::string& g1, const std::string& g2) {
    return "<mujoco><option gravity='0 0 0'/><worldbody>" + g1 + g2 + "</worldbody></mujoco>";
}
std::string fb(const char* pos, const char* euler, const char* geom) {
    return std::string("<body pos='") + pos + "' euler='" + euler + "'><freejoint/>" + geom + "</body>";
}

std::vector<Scn> scenarios() {
    const char* SPH = "<geom type='sphere' size='0.1'/>";
    const char* CAP = "<geom type='capsule' size='0.05 0.15'/>";
    const char* BOX = "<geom type='box' size='0.1 0.08 0.06'/>";
    const char* CYL = "<geom type='cylinder' size='0.08 0.1'/>";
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
        {"plane_cylinder_tilt", world(fb("0 0 0.12", "0 30 0", CYL))},
        {"plane_ellipsoid", world(fb("0 0 0.045", "0 0 0", ELL))},
        {"box_box_flat", two(fb("0 0 0", "0 0 0", BOX), fb("0.03 0.02 0.115", "0 0 25", BOX))},
        {"box_box_tilt", two(fb("0 0 0", "0 0 0", BOX), fb("0.03 0.02 0.12", "20 10 25", BOX))},
        {"box_capsule", two(fb("0 0 0", "0 0 0", BOX), fb("0.02 0 0.1", "0 90 0", CAP))},
        {"box_cylinder", two(fb("0 0 0", "0 0 0", BOX), fb("0.02 0 0.15", "0 0 0", CYL))},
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
        {"capsule_capsule_endtoend", "MuJoCo Cは同一接触を2個出す"},
        {"plane_capsule_flat", "plane-X 多点化(別PR)"}, {"plane_box_flat", "plane-X 多点化(別PR)"}, {"plane_box_edge", "plane-X 多点化(別PR)"},
        {"plane_cylinder_flat", "plane-X 多点化(別PR)"}, {"plane_cylinder_side", "plane-X 多点化(別PR)"},
        {"box_box_flat", "凸-凸 多点化(別PR)"}, {"box_box_tilt", "凸-凸 多点化(別PR)"}, {"box_capsule", "凸-凸 多点化(別PR)"},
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
            }
        }
        TEST_END();
        mj_deleteData(d); mj_deleteModel(m); mj_deleteSpec(spec);
    }
    TEST_EXIT();
}
