// ctrlrange/forcerangeクランプのMuJoCo C一致と、batched経路が無視する機能の警告出力を見る。
#include "test_utils.h"
#include <cmath>
#include <vector>

namespace {
constexpr int B = 2, STEPS = 200;

// 範囲外のctrl(ctrlrange/forcerangeを大きく超える)を時変で与える。
double ctrl_at(int s, int a) { return 8.0 * std::sin(0.03 * s + a); }

// 戻り値: GPUとCPUのqpos/qvel差の最大値。*vs_unclamped: CLAMPCTRLを無効にしたCPUとの差(クランプが実際に効く場面かの確認用)
double run(const char* path, double* vs_unclamped) {
    auto* model = mjmlx_load_model(path);
    char err[256] = "";
    mjModel* m = mj_loadXML(path, nullptr, err, sizeof err);
    if (!model || !m) { fprintf(stderr, "load failed %s: %s\n", path, err); exit(1); }
    auto info = mjmlx_model_info(model);
    const int nq = info.nq, nv = info.nv, nu = info.nu;
    MjmlxBatchedConfig cfg = {};
    cfg.num_envs = B; cfg.use_gpu = 1; cfg.integrator = MJMLX_INTEGRATOR_EULER;
    auto* sim = mjmlx_batched_create(model, &cfg);
    if (!sim) { fprintf(stderr, "create failed\n"); exit(1); }
    mjData* d = mj_makeData(m);
    mjModel* mu = mj_copyModel(nullptr, m);
    mu->opt.disableflags |= mjDSBL_CLAMPCTRL;
    mjData* du = mj_makeData(mu);
    std::vector<float> ctrl(B * nu);
    for (int s = 0; s < STEPS; s++) {
        for (int e = 0; e < B; e++) for (int a = 0; a < nu; a++) ctrl[e * nu + a] = (float)ctrl_at(s, a);
        mjmlx_batched_step(sim, ctrl.data());
        for (int a = 0; a < nu; a++) { d->ctrl[a] = ctrl_at(s, a); du->ctrl[a] = ctrl_at(s, a); }
        mj_step(m, d); mj_step(mu, du);
    }
    int n;
    const float* q = mjmlx_batched_get_qpos(sim, &n);
    const float* v = mjmlx_batched_get_qvel(sim, &n);
    double diff = 0;
    for (int e = 0; e < B; e++) {
        for (int i = 0; i < nq; i++) diff = std::fmax(diff, std::fabs(q[e * nq + i] - d->qpos[i]));
        for (int i = 0; i < nv; i++) diff = std::fmax(diff, 0.1 * std::fabs(v[e * nv + i] - d->qvel[i]));
    }
    *vs_unclamped = 0;
    for (int i = 0; i < nq; i++) *vs_unclamped = std::fmax(*vs_unclamped, std::fabs(du->qpos[i] - d->qpos[i]));
    mj_deleteData(d); mj_deleteData(du); mj_deleteModel(mu); mj_deleteModel(m);
    mjmlx_batched_free(sim); mjmlx_free_model(model);
    return diff;
}

// stderrを一時ファイルに向けてXMLをロードし、出た文字列を返す。
std::string load_stderr(const char* xml) {
    char tmp[] = "/tmp/mjmlx_stderr_XXXXXX";
    int fd = mkstemp(tmp);
    fflush(stderr);
    int saved = dup(2);
    dup2(fd, 2);
    auto* mdl = mjmlx_load_model_from_string(xml);
    fflush(stderr);
    dup2(saved, 2); close(saved);
    std::string out;
    lseek(fd, 0, SEEK_SET);
    char buf[512]; ssize_t k;
    while ((k = read(fd, buf, sizeof buf)) > 0) out.append(buf, (size_t)k);
    close(fd); unlink(tmp);
    if (mdl) mjmlx_free_model(mdl);
    return out;
}

const char* WARN_XML = R"(
<mujoco>
  <option integrator="RK4" cone="elliptic"/>
  <asset><hfield name="h" nrow="3" ncol="3" size="1 1 0.5 0.1"/></asset>
  <worldbody>
    <geom type="hfield" hfield="h"/>
    <geom type="sphere" size="0.1" condim="4"/>
    <body pos="0 0 1"><freejoint/><geom type="ellipsoid" size="0.1 0.1 0.05"/></body>
    <body pos="0 0 2"><joint name="j" type="hinge"/><geom type="sphere" size="0.05"/></body>
  </worldbody>
  <actuator><general joint="j" dyntype="filter" dynprm="0.1" gainprm="1"/></actuator>
</mujoco>)";

const char* CLEAN_XML = R"(<mujoco><worldbody><body pos="0 0 1"><joint type="hinge"/><geom type="sphere" size="0.05"/></body></worldbody></mujoco>)";
} // namespace

int main(int argc, char** argv) {
    printf("=== test_actuator_limits ===\n");
    if (argc < 3) { fprintf(stderr, "usage: %s limits.xml noclamp.xml\n", argv[0]); return 2; }
    double un;
    double d1 = run(argv[1], &un);
    TEST_BEGIN("ctrlrange/forcerange clamp matches MuJoCo C");
    printf("    diff %.3e (unclamped CPU differs by %.3f)\n", d1, un);
    CHECK_LT((float)d1, 2e-3f, "GPU vs CPU");
    CHECK_GT((float)un, 0.1f, "clamp is actually active in this scenario");
    TEST_END();

    double d2 = run(argv[2], &un);
    TEST_BEGIN("CLAMPCTRL disabled: ctrlrange ignored, forcerange still applied");
    printf("    diff %.3e\n", d2);
    CHECK_LT((float)d2, 2e-3f, "GPU vs CPU");
    TEST_END();

    TEST_BEGIN("validate_model warns about ignored features");
    std::string w = load_stderr(WARN_XML);
    for (const char* key : {"integrator=RK4", "cone=elliptic", "hfield"})
        CHECK(w.find(key) != std::string::npos, key);
    TEST_END();

    TEST_BEGIN("no spurious warnings for a plain model");
    std::string c = load_stderr(CLEAN_XML);
    CHECK(c.find("[mjmlx WARNING]") == std::string::npos, c.c_str());
    TEST_END();
    TEST_EXIT();
}
