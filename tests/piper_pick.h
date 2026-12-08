// 運動学・慣性・アクチュエータは menagerie の agilex_piper/piper.xml の値。メッシュはコミットしない方針なので、衝突形状は指のパッドだけにしている
#pragma once
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace pp {

enum Obj { OBJ_BOX, OBJ_SPHERE, OBJ_CYLINDER, OBJ_CAPSULE, OBJ_MESHSDF, NOBJ };
static const char* kObjName[NOBJ] = {"box", "sphere", "cylinder", "capsule", "meshsdf"};
// 物体の静止時の重心高さ(床の上)。どれも幅(指の開閉方向)は 0.04 m
static const double kObjRestZ[NOBJ] = {0.02, 0.02, 0.03, 0.04, 0.03};

// 物体の置き場所の候補(x, y)[m]。env ごとにこの中から1つ選ぶ。アーム根元が原点
static const int NCAND = 6;
static const double kCand[NCAND][2] = {{0.26, 0.00}, {0.30, 0.08}, {0.30, -0.08}, {0.22, 0.12}, {0.22, -0.12}, {0.31, 0.00}};

// 掴む高さ(指の中心 TCP の z)、手前の接近高さ、持ち上げ高さ
static const double kZGrasp = 0.035, kZApproach = 0.12, kZLift = 0.13;

inline std::string pad_box(int side) {
    // side=0: link7(指のy<0側), side=1: link8(y>0側)
    const double s = side ? 1 : -1;
    char b[512];
    snprintf(b, sizeof b,
             "<geom type=\"box\" size=\".012 .015 .0025\" pos=\"0 %g -0.0025\" contype=\"2\" conaffinity=\"0\"/>\n"
             "<geom type=\"box\" size=\".015 .015 .0025\" pos=\"0 %g -0.0025\" contype=\"2\" conaffinity=\"0\"/>\n",
             s * 0.015, s * 0.045);
    return b;
}
inline std::string pad_sdf(int side) {
    const double s = side ? 1 : -1;
    char b[512];
    snprintf(b, sizeof b,
             "<geom type=\"sdf\" mesh=\"padA\" pos=\"0 %g -0.0025\" contype=\"2\" conaffinity=\"0\"/>\n"
             "<geom type=\"sdf\" mesh=\"padB\" pos=\"0 %g -0.0025\" contype=\"2\" conaffinity=\"0\"/>\n",
             s * 0.015, s * 0.045);
    return b;
}

inline std::string box_mesh(const char* name, double hx, double hy, double hz) {
    char b[512];
    snprintf(b, sizeof b,
             "<mesh name=\"%s\" vertex=\"%g %g %g  %g %g %g  %g %g %g  %g %g %g  %g %g %g  %g %g %g  %g %g %g  %g %g %g\"/>\n", name,
             -hx, -hy, -hz, hx, -hy, -hz, hx, hy, -hz, -hx, hy, -hz, -hx, -hy, hz, hx, -hy, hz, hx, hy, hz, -hx, hy, hz);
    return b;
}

// 対辺距離0.04の正八角柱(高さ0.06)。平面が揃っているので平行グリッパで掴める
inline std::string octagon_mesh(const char* name) {
    std::string v;
    const double R = 0.02 / std::cos(M_PI / 8);
    for (int z = 0; z < 2; z++)
        for (int k = 0; k < 8; k++) {
            const double a = M_PI / 8 + k * M_PI / 4;
            char b[96];
            snprintf(b, sizeof b, "%.7g %.7g %g  ", R * std::cos(a), R * std::sin(a), z ? 0.03 : -0.03);
            v += b;
        }
    return std::string("<mesh name=\"") + name + "\" vertex=\"" + v + "\"/>\n";
}

inline std::string object_geom(int obj) {
    switch (obj) {
        case OBJ_BOX: return "<geom type=\"box\" size=\".02 .02 .02\" rgba=\"0.8 0.3 0.2 1\"";
        case OBJ_SPHERE: return "<geom type=\"sphere\" size=\".02\" rgba=\"0.2 0.6 0.8 1\"";
        case OBJ_CYLINDER: return "<geom type=\"cylinder\" size=\".02 .03\" rgba=\"0.3 0.8 0.3 1\"";
        case OBJ_CAPSULE: return "<geom type=\"capsule\" size=\".02 .02\" rgba=\"0.8 0.8 0.2 1\"";
        default: return "<geom type=\"sdf\" mesh=\"obj\" rgba=\"0.7 0.3 0.8 1\"";
    }
}

// sdf_gripper: 1 = 指のパッドをSDFにする。obj: 物体の種類(1モデルに物体は1つ。nv<=32 を保つため)
inline std::string model_xml(bool sdf_gripper, int obj) {
    std::string assets;
    if (sdf_gripper) {
        assets += box_mesh("padA", 0.012, 0.015, 0.0025);
        assets += box_mesh("padB", 0.015, 0.015, 0.0025);
    }
    if (obj == OBJ_MESHSDF) assets += octagon_mesh("obj");
    std::string xml = R"(<mujoco model="piper_pick">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" sdf_iterations="5" sdf_initpoints="30"/>
  <default>
    <default class="piper">
      <joint frictionloss="0.3" armature="0.005"/>
      <position inheritrange="1" forcerange="-100 100"/>
      <default class="finger">
        <joint frictionloss="0" type="slide"/>
        <position forcerange="-10 10"/>
      </default>
    </default>
  </default>
  <asset>
)" + assets + R"(  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 .05" contype="1" conaffinity="1"/>
    <body name="base_link" childclass="piper" gravcomp="1">
      <inertial pos="-0.00979275 1.82906e-06 0.04101" quat="0.692988 -0.137524 -0.137826 0.69416" mass="0.162549" diaginertia="0.000269445 0.000227478 0.000221437"/>
      <body name="link1" pos="0 0 0.123" quat="0.707105 0 0 -0.707108" gravcomp="1">
        <inertial pos="0.00131676 0.000310289 -0.00922875" quat="0.557105 0.432155 0.377373 0.600388" mass="0.097868" diaginertia="9.25942e-05 8.3083e-05 7.69469e-05"/>
        <joint name="joint1" axis="0 0 1" range="-2.618 2.618"/>
        <body name="link2" quat="0.499998 0.5 -0.500002 -0.5" gravcomp="1">
          <inertial pos="0.148794 -0.00242027 0.00175155" quat="-0.0249063 0.70684 0.00803509 0.706889" mass="0.290889" diaginertia="0.00177549 0.00173142 0.00014552"/>
          <joint name="joint2" axis="0 0 1" range="0 3.14"/>
          <body name="link3" pos="0.28358 0.028726 0" quat="0.998726 0 0 0.0504536" gravcomp="1">
            <inertial pos="-0.0996835 0.0349477 0.000508026" quat="0.0777021 0.702287 -0.0990541 0.700674" mass="0.290848" diaginertia="0.000241946 0.000222224 0.000100384"/>
            <joint name="joint3" axis="0 0 1" range="-2.697 0"/>
            <body name="link4" pos="-0.24221 0.068514 0" quat="0.544767 -0.544769 -0.450809 0.450808" gravcomp="1">
              <inertial pos="0.000276465 -0.00102804 -0.00472831" quat="0.492305 0.505285 0.503294 0.499017" mass="0.127087" diaginertia="4.87057e-05 4.10595e-05 3.82001e-05"/>
              <joint name="joint4" axis="0 0 1" range="-1.832 1.832"/>
              <body name="link5" quat="0.707105 0.707108 0 0" gravcomp="1">
                <inertial pos="8.82262e-05 0.0566829 -0.0019612" quat="0.507447 0.490986 0.506887 0.494466" mass="0.144711" diaginertia="0.001 0.001 0.001"/>
                <joint name="joint5" axis="0 0 1" range="-1.22 1.22"/>
                <body name="link6" pos="0 0.091 0.0014165" quat="0 0 -0.707105 -0.707108" gravcomp="1">
                  <inertial pos="0.0010312 0.0121761 0.0315481" quat="0.0230402 0.707091 0.0373344 0.70576" mass="1.2" diaginertia="0.001 0.001 0.001"/>
                  <joint name="joint6" axis="0 0 1" range="-3.14 3.14"/>
                  <body name="link7" pos="0 0 0.13503" quat="1.89468e-08 1.89469e-08 0.707108 0.707105" gravcomp="1">
                    <inertial pos="-0.000277778 -0.0467673 -0.00921029" quat="0.46134 0.536174 -0.553273 0.439968" mass="0.0264823" diaginertia="0.001 0.001 0.001"/>
                    <joint name="joint7" axis="0 0 -1" class="finger" range="0 0.035"/>
                    <site name="tcp" pos="0 -0.03 0" size="0.003"/>
)" + (sdf_gripper ? pad_sdf(0) : pad_box(0)) + R"(                  </body>
                  <body name="link8" pos="0 0 0.13503" quat="1.89468e-08 -1.89469e-08 -0.707108 0.707105" gravcomp="1">
                    <inertial pos="0.000277817 0.0467674 -0.0092103" quat="0.553273 0.439968 -0.46134 0.536174" mass="0.0264822" diaginertia="0.001 0.001 0.001"/>
                    <joint name="joint8" axis="0 0 1" class="finger" range="-0.035 0"/>
)" + (sdf_gripper ? pad_sdf(1) : pad_box(1)) + R"(                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
    <body name="obj" pos="0.26 0 )" + std::to_string(kObjRestZ[obj]) + R"(">
      <freejoint name="objfree"/>
      )" + object_geom(obj) + R"( mass="0.05" contype="1" conaffinity="3"/>
    </body>
    <!-- lavapipe(CIのソフトウェアVulkan、subgroup=8)は、nvが8を超えて8の倍数でないモデルで確率的に発散する。nv=14をダミーの2自由度で16にして避ける(issue #53) -->
    <body name="pad_dofs" pos="5 5 5">
      <inertial pos="0 0 0" mass="0.1" diaginertia="0.001 0.001 0.001"/>
      <joint type="slide" axis="1 0 0"/>
      <joint type="slide" axis="0 1 0"/>
    </body>
  </worldbody>
  <contact>
    <exclude body1="base_link" body2="link1"/>
  </contact>
  <equality>
    <joint joint1="joint8" joint2="joint7" polycoef="0 -1 0 0 0"/>
  </equality>
  <actuator>
    <position name="joint1" joint="joint1" class="piper" kp="80" kv="5"/>
    <position name="joint2" joint="joint2" class="piper" kp="80" kv="5"/>
    <position name="joint3" joint="joint3" class="piper" kp="80" kv="5"/>
    <position name="joint4" joint="joint4" class="piper" kp="40" kv="5"/>
    <position name="joint5" joint="joint5" class="piper" kp="10" kv="1.5"/>
    <position name="joint6" joint="joint6" class="piper" kp="10" kv="1.5"/>
    <position name="gripper" joint="joint7" class="finger" kp="40" kv="5"/>
  </actuator>
</mujoco>
)";
    return xml;
}

}  // namespace pp
