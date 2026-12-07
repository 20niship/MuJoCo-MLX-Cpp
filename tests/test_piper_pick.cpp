// piper の手先(boxパッド / SDFパッド)で box・sphere・cylinder・capsule・mesh(SDF) を掴んで持ち上げる。
// 物体の位置は kCand の候補から env ごとに選ぶ。軌道は事前に解いたIK(piper_pick_traj.h)を線形補間する。
// MuJoCo C(CPU)で全パターンの把持を確認する。Usage: test_piper_pick [obj名 / all]
// PICK_DUMP=dir を付けると、各パターンのqpos軌道(float32 [n,nq], 約30fps)を dir/<box|sdf>_<obj>_<cand>.bin に書く(動画化用)
#include "test_utils.h"
#include "piper_pick_traj.h"

struct Result { double rise, dxy, dz; bool finite; };

static Result judge(const double* obj, double tcp[3], int o) {
    Result r;
    r.finite = std::isfinite(obj[0]) && std::isfinite(obj[1]) && std::isfinite(obj[2]);
    r.rise = obj[2] - pp::kObjRestZ[o];
    r.dxy = std::hypot(obj[0] - tcp[0], obj[1] - tcp[1]);
    r.dz = obj[2] - tcp[2];
    return r;
}
static bool held(const Result& r) { return r.finite && r.rise > 0.06 && r.dxy < 0.03 && std::fabs(r.dz) < 0.04; }

static void init_qpos(int cand, int o, double* q, int nq) {
    for (int i = 0; i < nq; i++) q[i] = 0;
    for (int i = 0; i < 6; i++) q[i] = pp::kHome[i];
    q[6] = pp::kOpen; q[7] = -pp::kOpen;
    q[8] = pp::kCand[cand][0]; q[9] = pp::kCand[cand][1]; q[10] = pp::kObjRestZ[o];
    q[11] = 1;  // quat w
}

// MuJoCo C で1パターン実行
static Result run_cpu(bool sdf, int o, int cand, double* tcp_out, bool grip = true) {
    char er[512];
    mjSpec* s = mj_parseXMLString(pp::model_xml(sdf, o).c_str(), nullptr, er, sizeof er);
    if (!s) { printf("parse: %s\n", er); exit(1); }
    mjModel* m = mj_compile(s, nullptr);
    if (!m) { printf("compile: %s\n", mjs_getError(s)); exit(1); }
    mjData* d = mj_makeData(m);
    init_qpos(cand, o, d->qpos, m->nq);
    mj_forward(m, d);
    const int tcp = mj_name2id(m, mjOBJ_SITE, "tcp");
    const int nstep = (int)(pp::kTotal / m->opt.timestep);
    const char* dump = grip ? getenv("PICK_DUMP") : nullptr;
    std::vector<float> trace;
    for (int i = 0; i < nstep; i++) {
        pp::ctrl_at(cand, d->time, d->ctrl);
        if (!grip) d->ctrl[6] = pp::kOpen;
        mj_step(m, d);
        if (dump && i % 17 == 0) for (int k = 0; k < m->nq; k++) trace.push_back((float)d->qpos[k]);
    }
    if (dump) {
        FILE* f = fopen((std::string(dump) + "/" + (sdf ? "sdf_" : "box_") + pp::kObjName[o] + "_" + std::to_string(cand) + ".bin").c_str(), "wb");
        fwrite(trace.data(), 4, trace.size(), f);
        fclose(f);
    }
    double tcpp[3] = {d->site_xpos[3 * tcp], d->site_xpos[3 * tcp + 1], d->site_xpos[3 * tcp + 2]};
    Result r = judge(d->qpos + 8, tcpp, o);
    if (tcp_out) for (int i = 0; i < 3; i++) tcp_out[i] = tcpp[i];
    mj_deleteData(d); mj_deleteModel(m); mj_deleteSpec(s);
    return r;
}


int main(int argc, char** argv) {
    const std::string only = argc > 1 ? argv[1] : "all";
    for (int sdf = 0; sdf < 2; sdf++)
        for (int o = 0; o < pp::NOBJ; o++) {
            if (only != "all" && only != pp::kObjName[o]) continue;
            const std::string tag = std::string(sdf ? "sdf_" : "box_") + pp::kObjName[o];
            int ok = 0;
            for (int c = 0; c < pp::NCAND; c++) {
                const Result r = run_cpu(sdf, o, c, nullptr);
                printf("  cpu %-14s cand %d: rise %.3f dxy %.3f dz %+.3f %s\n", tag.c_str(), c, r.rise, r.dxy, r.dz, held(r) ? "HELD" : "miss");
                ok += held(r);
            }
            const std::string tn = "piper_pick_cpu_" + tag;
            TEST_BEGIN(tn.c_str());
            CHECK(ok == pp::NCAND, "全候補で掴んで持ち上げられていない");
            TEST_END();
        }
    {
        // 判定が甘くないことの確認: 指を閉じなければ持ち上がらない
        const Result r = run_cpu(false, pp::OBJ_BOX, 0, nullptr, false);
        TEST_BEGIN("piper_pick_negative_control");
        CHECK(!held(r), "指を閉じていないのに持ち上がったと判定された");
        TEST_END();
    }
    TEST_EXIT();
}
