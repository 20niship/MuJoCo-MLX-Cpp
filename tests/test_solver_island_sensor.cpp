// 自由関節14個以上のシーンで、既定(islandソルバ)とMJMLX_LEGACY=1(従来経路)のsensordataを比べる。
// touch(接触を使うセンサ)がisland経路でも接触を取れること(静止した箱のtouch = 質量 x 重力)、force/torque/accelerometer/gyro/framepos/jointposが従来経路と近いことを見る。
#include "test_utils.h"
#include <algorithm>
#include <cmath>
#include <sstream>

static std::string scene() {
    std::ostringstream x;
    x << "<mujoco><option timestep='0.002' cone='elliptic' impratio='10'/><worldbody><geom type='plane' size='3 3 .1'/>";
    for (int i = 0; i < 14; i++)  // 互いに離した箱(各自が床だけに接する)
        x << "<body pos='" << 0.1 * (i % 4) << " " << 0.1 * (i / 4) << " 0.0205'><freejoint/><geom type='box' size='.02 .02 .02' mass='.05'/><site name='s" << i << "' type='box' size='.03 .03 .03'/></body>";
    x << "<body name='arm' pos='-0.3 0 0.1'><joint name='a' type='hinge' axis='0 1 0' range='-1 1' limited='true'/><geom type='capsule' fromto='0 0 0 0.12 0 0' size='.01' mass='.1'/><site name='sa' pos='0.06 0 0' size='.005'/><site name='sr' pos='0.06 0 -0.02' euler='180 0 0' size='.005'/></body>"
         "</worldbody><actuator><position joint='a' kp='3' kv='0.05'/></actuator><sensor>"
         "<touch name='t0' site='s0'/><touch name='t5' site='s5'/><framepos name='p0' objtype='site' objname='s0'/><framepos name='p13' objtype='site' objname='s13'/>"
         "<accelerometer name='acc' site='sa'/><gyro name='gyro' site='sa'/><jointpos name='jp' joint='a'/><force name='f' site='sa'/><torque name='tq' site='sa'/><rangefinder name='rf' site='sr'/>"
         "</sensor></mujoco>";
    return x.str();
}

static std::vector<float> run(bool legacy, int* nsd) {
    setenv("MJMLX_LEGACY", legacy ? "1" : "0", 1);
    auto* model = mjmlx_load_model_from_string(scene().c_str());
    if (!model) { printf("FAIL: load\n"); exit(1); }
    const auto info = mjmlx_model_info(model);
    MjmlxBatchedConfig cfg = {};
    cfg.num_envs = 2; cfg.use_gpu = 1; cfg.integrator = MJMLX_INTEGRATOR_EULER;
    auto* sim = mjmlx_batched_create(model, &cfg);
    std::vector<float> ctrl(2 * info.nu, 0.f);
    for (int t = 0; t < 300; t++) { ctrl[0] = ctrl[1] = (t < 150 ? 0.5f : -0.3f); mjmlx_batched_step(sim, ctrl.data()); }
    int n = 0;
    const float* sd = mjmlx_batched_get_sensordata(sim, &n);
    std::vector<float> out(sd, sd + n);
    *nsd = mjmlx_batched_nsensordata(sim);
    mjmlx_batched_free(sim);
    mjmlx_free_model(model);
    return out;
}

int main() {
    int n1 = 0, n2 = 0;
    const auto isl = run(false, &n1), leg = run(true, &n2);
    TEST_BEGIN("solver_island_sensor");
    CHECK(n1 == n2 && n1 > 0, "nsensordataが一致しない");
    // sensor順: t0,t5,p0(3),p13(3),acc(3),gyro(3),jp,f(3),tq(3) = 2+6+6+1+6 = 21
    const double mg = 0.05 * 9.81;
    double maxd = 0, maxd_ft = 0;
    for (int e = 0; e < 2; e++) {
        const float* a = &isl[e * n1];
        const float* b = &leg[e * n1];
        printf("  env%d touch isl=%.4f %.4f legacy=%.4f %.4f (mg=%.4f)\n", e, a[0], a[1], b[0], b[1], mg);
        CHECK(std::fabs(a[0] - mg) < 0.05 * mg && std::fabs(a[1] - mg) < 0.05 * mg, "islandのtouchが質量x重力でない(接触を取れていない)");
        for (int i = 0; i < n1; i++) {
            const double d = std::fabs(a[i] - b[i]);
            if (i >= 17) maxd_ft = std::max(maxd_ft, d); else maxd = std::max(maxd, d);
            CHECK(std::isfinite(a[i]), "非有限のsensordata");
        }
    }
    printf("  max|差| touch/pos/acc/gyro/jp=%g force/torque/rangefinder=%g\n", maxd, maxd_ft);
    CHECK(maxd < 0.05, "island vs 従来のsensordata差が大きい");
    CHECK(maxd_ft < 0.05, "island vs 従来のforce/torque差が大きい");
    TEST_END();
    TEST_EXIT();
}
