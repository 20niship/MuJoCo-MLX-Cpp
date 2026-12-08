// 数値のCPU一致は test_gpu_vs_cpu 側。ここは未対応機能の警告と sensor disable のみ。

#include "test_utils.h"

#include <unistd.h>

static std::string capture_stderr_load(const char* xml) {
    char tmppath[] = "/tmp/test_mjcf_flags_XXXXXX";
    int fd = mkstemp(tmppath);
    fflush(stderr);
    int saved = dup(STDERR_FILENO);
    dup2(fd, STDERR_FILENO);
    close(fd);
    MjmlxModel* mh = mjmlx_load_model_from_string(xml);
    if (mh) mjmlx_free_model(mh);
    fflush(stderr);
    dup2(saved, STDERR_FILENO);
    close(saved);
    std::string out;
    if (FILE* f = fopen(tmppath, "r")) {
        char buf[4096];
        while (fgets(buf, sizeof(buf), f)) out += buf;
        fclose(f);
    }
    unlink(tmppath);
    return out;
}

static const char* BODY_ADHESION = R"(
<mujoco>
  <worldbody>
    <geom type="plane" size="2 2 0.1"/>
    <body name="b" pos="0 0 0.2">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <adhesion body="b" ctrlrange="0 1" gain="5"/>
  </actuator>
</mujoco>)";

static const char* TENDON_FRC = R"(
<mujoco>
  <worldbody>
    <body pos="0 0 1">
      <joint name="j" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02" mass="0.5"/>
    </body>
  </worldbody>
  <tendon>
    <fixed name="t" actuatorfrclimited="true" actuatorfrcrange="-1 1"><joint joint="j" coef="1"/></fixed>
  </tendon>
  <actuator>
    <motor tendon="t"/>
  </actuator>
</mujoco>)";

static const char* SITE_IMPLICIT = R"(
<mujoco>
  <option integrator="implicitfast"/>
  <worldbody>
    <body pos="0 0 1">
      <joint name="j" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02" mass="0.5"/>
      <site name="s" pos="0.3 0 0"/>
    </body>
  </worldbody>
  <actuator>
    <general site="s" gear="0 0 1 0 0 0" gaintype="affine" biastype="affine" gainprm="1 0 0" biasprm="0 0 -1"/>
  </actuator>
</mujoco>)";

static const char* SITE_CLEAN = R"(
<mujoco>
  <worldbody>
    <body pos="0 0 1">
      <joint name="j" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02" mass="0.5"/>
      <site name="s" pos="0.3 0 0"/>
    </body>
  </worldbody>
  <actuator>
    <general site="s" gear="0 0 1 0 0 0"/>
  </actuator>
</mujoco>)";

static std::string sensor_model(bool disable) {
    return std::string("<mujoco><option timestep=\"0.002\">") + (disable ? "<flag sensor=\"disable\"/>" : "") + R"(</option>
  <worldbody>
    <body pos="0 0 1">
      <joint name="j" type="hinge" axis="0 1 0" ref="0.5"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02" mass="0.5" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <sensor><jointpos joint="j"/><jointvel joint="j"/></sensor>
</mujoco>)";
}

static double sensor_absmax(bool disable) {
    std::string xml = sensor_model(disable);
    MjmlxModel* mh = mjmlx_load_model_from_string(xml.c_str());
    if (!mh) return -1;
    MjmlxBatchedConfig cfg = {};
    cfg.num_envs = 2; cfg.use_gpu = 1; cfg.integrator = MJMLX_INTEGRATOR_EULER;
    auto* sim = mjmlx_batched_create(mh, &cfg);
    int mask[2] = {1, 1};
    mjmlx_batched_reset(sim, mask);
    for (int i = 0; i < 20; i++) mjmlx_batched_step(sim, nullptr);
    int n = 0;
    const float* sd = mjmlx_batched_get_sensordata(sim, &n);
    double m = n > 0 ? 0 : -1;
    for (int i = 0; i < n; i++) m = std::max(m, (double)std::fabs(sd[i]));
    mjmlx_batched_free(sim);
    mjmlx_free_model(mh);
    return m;
}

int main() {
    TEST_BEGIN("warn_body_adhesion");
    std::string w = capture_stderr_load(BODY_ADHESION);
    CHECK(w.find("BODY (adhesion)") != std::string::npos, "BODY transmission warning missing");
    TEST_END();

    TEST_BEGIN("warn_tendon_actuatorfrcrange");
    std::string w = capture_stderr_load(TENDON_FRC);
    CHECK(w.find("tendon actuatorfrcrange") != std::string::npos, "tendon actuatorfrcrange warning missing");
    TEST_END();

    TEST_BEGIN("warn_site_implicit_velocity_terms");
    std::string w = capture_stderr_load(SITE_IMPLICIT);
    CHECK(w.find("SITE/SLIDERCRANK") != std::string::npos, "SITE implicit warning missing");
    TEST_END();

    TEST_BEGIN("no_warn_site_supported");
    std::string w = capture_stderr_load(SITE_CLEAN);
    CHECK(w.find("SITE") == std::string::npos && w.find("BODY") == std::string::npos, "unexpected warning for SITE actuator");
    TEST_END();

    TEST_BEGIN("sensor_disable_flag");
    double on = sensor_absmax(false), off = sensor_absmax(true);
    printf("  sensordata absmax: enabled=%g disabled=%g\n", on, off);
    CHECK(on > 0.1, "sensordata should be nonzero without the flag");
    CHECK(off == 0.0, "sensordata should stay zero with <flag sensor=disable/>");
    TEST_END();

    TEST_EXIT();
}
