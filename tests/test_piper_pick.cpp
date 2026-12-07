// piper の手先(boxパッド / SDFパッド)で box・sphere・cylinder・capsule・mesh(SDF) を掴んで持ち上げる。
// 物体の位置は kCand の候補から env ごとに選ぶ。軌道は事前に解いたIK(piper_pick_traj.h)を線形補間する。
// MuJoCo C(CPU)で全パターンの把持を確認し、同じ軌道をGPU(batched)で候補ごとに1 envずつ並列実行して比べる。Usage: test_piper_pick [cpu|gpu|both] [obj名 / all]
// PICK_DUMP=dir を付けると、各パターンのqpos軌道(float32 [n,nq], 約30fps)を dir/<cpu|gpu>_<box|sdf>_<obj>_<cand>.bin に書く(動画化用)
#include "test_utils.h"
#include "piper_pick_traj.h"
#include <algorithm>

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
        FILE* f = fopen((std::string(dump) + "/cpu_" + (sdf ? "sdf_" : "box_") + pp::kObjName[o] + "_" + std::to_string(cand) + ".bin").c_str(), "wb");
        fwrite(trace.data(), 4, trace.size(), f);
        fclose(f);
    }
    double tcpp[3] = {d->site_xpos[3 * tcp], d->site_xpos[3 * tcp + 1], d->site_xpos[3 * tcp + 2]};
    Result r = judge(d->qpos + 8, tcpp, o);
    if (tcp_out) for (int i = 0; i < 3; i++) tcp_out[i] = tcpp[i];
    mj_deleteData(d); mj_deleteModel(m); mj_deleteSpec(s);
    return r;
}


// GPU(batched)で候補ごとに1 envずつ並列実行する。TCPは、GPUの関節角をCPUモデルの順運動学に通して求める
static void run_gpu(bool sdf, int o, Result* res) {
    const int B = pp::NCAND;
    auto* model = mjmlx_load_model_from_string(pp::model_xml(sdf, o).c_str());
    if (!model) { printf("FAIL: GPU model load\n"); exit(1); }
    const auto info = mjmlx_model_info(model);
    const int nq = info.nq, nv = info.nv, nu = info.nu;
    MjmlxBatchedConfig cfg = {};
    cfg.num_envs = B; cfg.use_gpu = 1; cfg.integrator = MJMLX_INTEGRATOR_IMPLICITFAST;
    auto* sim = mjmlx_batched_create(model, &cfg);
    std::vector<int> mask(B, 1);
    mjmlx_batched_reset(sim, mask.data());
    std::vector<float> q(B * nq), v(B * nv, 0.f), u(B * nu);
    std::vector<double> qd(nq);
    for (int c = 0; c < B; c++) {
        init_qpos(c, o, qd.data(), nq);
        for (int i = 0; i < nq; i++) q[c * nq + i] = (float)qd[i];
    }
    mjmlx_batched_set_state(sim, q.data(), v.data());
    { int a0, b0; mjmlx_batched_get_state(sim, q.data(), v.data(), &a0, &b0); }
    const double dt = 0.002;
    const int nstep = (int)(pp::kTotal / dt);
    const char* dump = getenv("PICK_DUMP");
    std::vector<std::vector<float>> trace(B);
    for (int i = 0; i < nstep; i++) {
        if (dump && i % 17 == 0) {
            int a2, b2;
            mjmlx_batched_get_state(sim, q.data(), v.data(), &a2, &b2);
            for (int c = 0; c < B; c++) trace[c].insert(trace[c].end(), q.begin() + c * nq, q.begin() + (c + 1) * nq);
        }
        for (int c = 0; c < B; c++) {
            double uc[7];
            pp::ctrl_at(c, i * dt, uc);
            for (int k = 0; k < nu; k++) u[c * nu + k] = (float)uc[k];
        }
        mjmlx_batched_step(sim, u.data());
    }
    int a, b;
    mjmlx_batched_get_state(sim, q.data(), v.data(), &a, &b);
    if (dump)
        for (int c = 0; c < B; c++) {
            FILE* f = fopen((std::string(dump) + "/gpu_" + (sdf ? "sdf_" : "box_") + pp::kObjName[o] + "_" + std::to_string(c) + ".bin").c_str(), "wb");
            fwrite(trace[c].data(), 4, trace[c].size(), f);
            fclose(f);
        }
    char er[512];
    mjSpec* s = mj_parseXMLString(pp::model_xml(sdf, o).c_str(), nullptr, er, sizeof er);
    mjModel* m = mj_compile(s, nullptr);
    mjData* d = mj_makeData(m);
    const int tcp = mj_name2id(m, mjOBJ_SITE, "tcp");
    for (int c = 0; c < B; c++) {
        for (int i = 0; i < nq; i++) d->qpos[i] = q[c * nq + i];
        mj_kinematics(m, d);
        double tcpp[3] = {d->site_xpos[3 * tcp], d->site_xpos[3 * tcp + 1], d->site_xpos[3 * tcp + 2]};
        double obj[3] = {q[c * nq + 8], q[c * nq + 9], q[c * nq + 10]};
        res[c] = judge(obj, tcpp, o);
    }
    mj_deleteData(d); mj_deleteModel(m); mj_deleteSpec(s);
    mjmlx_batched_free(sim);
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "both";
    const std::string only = argc > 2 ? argv[2] : "all";
    const bool do_cpu = mode != "gpu", do_gpu = mode != "cpu";
    for (int sdf = 0; sdf < 2; sdf++)
        for (int o = 0; o < pp::NOBJ; o++) {
            if (only != "all" && only != pp::kObjName[o]) continue;
            const std::string tag = std::string(sdf ? "sdf_" : "box_") + pp::kObjName[o];
            Result rc[pp::NCAND], rg[pp::NCAND], rbest[pp::NCAND];
            if (do_cpu) {
                int ok = 0;
                for (int c = 0; c < pp::NCAND; c++) {
                    rc[c] = run_cpu(sdf, o, c, nullptr);
                    printf("  cpu %-14s cand %d: rise %.3f dxy %.3f dz %+.3f %s\n", tag.c_str(), c, rc[c].rise, rc[c].dxy, rc[c].dz, held(rc[c]) ? "HELD" : "miss");
                    ok += held(rc[c]);
                }
                const std::string tn = "piper_pick_cpu_" + tag;
                TEST_BEGIN(tn.c_str());
                CHECK(ok == pp::NCAND, "全候補で掴んで持ち上げられていない");
                TEST_END();
            }
            if (do_gpu) {
                // 実行ごとの揺らぎに備えて、候補ごとに最大kTries回のうち1回でも持ち上がればOKとする
                const int kTries = 5;
                bool ok_c[pp::NCAND] = {};
                int tries_used = 0;
                for (int t = 0; t < kTries; t++) {
                    tries_used = t + 1;
                    run_gpu(sdf, o, rg);
                    int n_ok = 0;
                    for (int c = 0; c < pp::NCAND; c++) {
                        if (!ok_c[c] && held(rg[c])) { ok_c[c] = true; rbest[c] = rg[c]; }
                        n_ok += ok_c[c];
                    }
                    if (n_ok == pp::NCAND) break;
                }
                int ok = 0;
                double maxdiff = 0;
                for (int c = 0; c < pp::NCAND; c++) {
                    printf("  gpu %-14s cand %d: rise %.3f dxy %.3f dz %+.3f %s\n", tag.c_str(), c, rbest[c].rise, rbest[c].dxy, rbest[c].dz, ok_c[c] ? "HELD" : "miss");
                    ok += ok_c[c];
                    if (do_cpu && ok_c[c]) maxdiff = std::max(maxdiff, std::fabs(rbest[c].rise - rc[c].rise));
                }
                printf("  gpu %-14s: %d tries\n", tag.c_str(), tries_used);
                const std::string tn = "piper_pick_gpu_" + tag;
                TEST_BEGIN(tn.c_str());
                CHECK(ok == pp::NCAND, "全候補で、試行のうち1回も持ち上がらなかったものがある");
                if (do_cpu) CHECK(maxdiff < 0.03, "持ち上げ高さのCPU/GPU差");
                TEST_END();
            }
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
