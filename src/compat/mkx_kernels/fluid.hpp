#pragma once
// MuJoCo mj_fluid相当。density/viscosityが共に0(on=false)なら何も生成せず、従来と同じGLSLになる。

#include <array>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace mjmlx::mkx_kernels {

struct FluidHost {
  struct Geom {
    int body = 0, type = 0;
    std::array<float, 3> size{}, pos{};
    std::array<float, 4> quat{1, 0, 0, 0};
    std::array<float, 12> fluid{};  // geom_fluid: [interaction, blunt, slender, ang, kutta, magnus, vmass(3), vinertia(3)]
  };
  bool on = false;
  float density = 0, viscosity = 0;
  std::array<float, 3> wind{};
  std::vector<std::array<float, 3>> body_ipos;
  std::vector<Geom> geoms;
};

namespace detail_fluid {

inline std::string f(double x) {
  std::ostringstream s;
  s << std::setprecision(9) << x;
  std::string t = s.str();
  if(t.find('.') == std::string::npos && t.find('e') == std::string::npos && t.find("inf") == std::string::npos && t.find("nan") == std::string::npos) t += ".0";
  return t + "f";
}

inline std::string v3(double a, double b, double c) { return "vec3(" + f(a) + "," + f(b) + "," + f(c) + ")"; }

// mj_addedMassForces(accel無し)とmj_viscousForcesの逐語移植。
inline const char* header() {
  return R"GLSL(
const float FL_MINVAL = 1e-15;
float fl_p2(float x) { return x*x; }
float fl_p4(float x) { return (x*x)*(x*x); }
float fl_emax(vec3 s, int dir) {
  float d0 = s[dir], d1 = s[(dir+1)%3], d2 = s[(dir+2)%3];
  return 8.0/15.0*3.14159265358979323846*d0*fl_p4(max(d1,d2));
}
void fl_added_mass(vec3 av, vec3 lv, float rho, vec3 vm, vec3 vi, inout vec3 ft, inout vec3 ff) {
  vec3 lm = rho*vm*lv;
  vec3 am = rho*vi*av;
  ft += cross(lm, lv) + cross(am, av);
  ff += cross(lm, av);
}
void fl_viscous(vec3 av, vec3 lv, float rho, float visc, vec3 s, float magnus, float kutta, float blunt, float slender, float angc, inout vec3 ft, inout vec3 ff) {
  const float PI = 3.14159265358979323846;
  float volume = 4.0/3.0*PI*s.x*s.y*s.z;
  float dmax = max(max(s.x,s.y),s.z), dmin = min(min(s.x,s.y),s.z);
  float dmid = s.x+s.y+s.z-dmax-dmin;
  float Amax = PI*dmax*dmid;
  vec3 mf = cross(av, lv) * (magnus*rho*volume);
  float pden = fl_p4(s.y*s.z)*fl_p2(lv.x) + fl_p4(s.z*s.x)*fl_p2(lv.y) + fl_p4(s.x*s.y)*fl_p2(lv.z);
  float pnum = fl_p2(s.y*s.z*lv.x) + fl_p2(s.z*s.x*lv.y) + fl_p2(s.x*s.y*lv.z);
  float Aproj = PI*sqrt(pden/max(FL_MINVAL, pnum));
  vec3 nrm = vec3(fl_p2(s.y*s.z)*lv.x, fl_p2(s.z*s.x)*lv.y, fl_p2(s.x*s.y)*lv.z);
  float cosa = pnum / max(FL_MINVAL, length(lv)*pden);
  vec3 kc = cross(nrm, lv) * (kutta*rho*cosa*Aproj);
  vec3 kf = cross(kc, lv);
  float eqD = 2.0/3.0*(s.x+s.y+s.z);
  float lfc = 3.0*PI*eqD;
  float ltc = PI*eqD*eqD*eqD;
  float Imax = 8.0/15.0*PI*dmid*fl_p4(dmax);
  vec3 II = vec3(fl_emax(s,0), fl_emax(s,1), fl_emax(s,2));
  vec3 mv = av * (angc*II + slender*(vec3(Imax) - II));
  float dl = visc*lfc + rho*length(lv)*(Aproj*blunt + slender*(Amax-Aproj));
  float da = visc*ltc + rho*length(mv);
  ft -= da*av;
  ff += mf + kf - dl*lv;
}
)GLSL";
}

}  // namespace detail_fluid

inline std::string fluid_glsl_header(const FluidHost* fl) { return (fl && fl->on) ? detail_fluid::header() : ""; }

inline void emit_fluid(std::ostringstream& ss, const FluidHost& fl, int nb, const std::vector<int>& body_parent, const std::vector<int>& body_root, const std::vector<std::vector<int>>& body_dofs,
                       const std::vector<float>& body_mass, const std::vector<float>& body_inertia) {
  using namespace detail_fluid;
  const double PI = 3.14159265358979323846;
  ss << "// 流体力\n";
  // 点P(世界)・向きR(行優先9)での局所6D速度(MuJoCo mj_objectVelocity flg_local=1)から流体のwrenchを作り、bodyの祖先dofへ射影する。
  auto project = [&](int b, const std::string& pos_expr, const std::string& rot_expr, const std::string& body_code) {
    ss << "{\n"
       << "  vec3 fl_P = " << pos_expr << ";\n"
       << "  float fl_R[9];\n"
       << "  " << rot_expr << "\n"
       << "  vec3 fl_c = vec3(subtree_com_out[uint(" << body_root[static_cast<size_t>(b)] * 3 << ")*NBATCH+bid], subtree_com_out[uint(" << body_root[static_cast<size_t>(b)] * 3 + 1 << ")*NBATCH+bid], subtree_com_out[uint(" << body_root[static_cast<size_t>(b)] * 3 + 2 << ")*NBATCH+bid]);\n"
       << "  vec3 fl_w = vec3(cvel_out[uint(" << b * 6 << ")*NBATCH+bid], cvel_out[uint(" << b * 6 + 1 << ")*NBATCH+bid], cvel_out[uint(" << b * 6 + 2 << ")*NBATCH+bid]);\n"
       << "  vec3 fl_v = vec3(cvel_out[uint(" << b * 6 + 3 << ")*NBATCH+bid], cvel_out[uint(" << b * 6 + 4 << ")*NBATCH+bid], cvel_out[uint(" << b * 6 + 5 << ")*NBATCH+bid]) - cross(fl_P - fl_c, fl_w);\n"
       << "  mat3 fl_M = mat3(fl_R[0],fl_R[3],fl_R[6], fl_R[1],fl_R[4],fl_R[7], fl_R[2],fl_R[5],fl_R[8]);  /* 列優先に詰め直した R */\n"
       << "  vec3 fl_av = transpose(fl_M) * fl_w;\n"
       << "  vec3 fl_lv = transpose(fl_M) * (fl_v - " << v3(fl.wind[0], fl.wind[1], fl.wind[2]) << ");\n"
       << "  vec3 fl_ft = vec3(0.0), fl_ff = vec3(0.0);\n"
       << body_code
       << "  vec3 fl_bt = fl_M * fl_ft, fl_bf = fl_M * fl_ff;\n"
       << "  vec3 fl_tq = fl_bt + cross(fl_P - fl_c, fl_bf);\n"
       << "  float fl_wr[6] = float[](fl_tq.x, fl_tq.y, fl_tq.z, fl_bf.x, fl_bf.y, fl_bf.z);\n";
    for(int a = b; a > 0; a = body_parent[static_cast<size_t>(a)])
      for(int di : body_dofs[static_cast<size_t>(a)])
        ss << "  { float dt=0.0f; for (int k=0;k<6;k++) dt += scratch[SCR_IDX(S_CDOF+" << di << "*6+k)]*fl_wr[k]; qfrc_gc[" << di << "] += dt; }\n";
    ss << "}\n";
  };

  const std::string rho = f(fl.density), mu = f(fl.viscosity);
  for(int b = 1; b < nb; b++) {
    if(body_mass[static_cast<size_t>(b)] < 1e-15f) continue;
    bool ellipsoid = false;
    for(const auto& g : fl.geoms) if(g.body == b && g.fluid[0] > 0) ellipsoid = true;

    if(!ellipsoid) {
      // inertia-boxモデル: 本体の慣性主軸フレーム(ximat)、COM(xipos)
      const float* I = &body_inertia[static_cast<size_t>(b) * 3];
      const double m = body_mass[static_cast<size_t>(b)];
      double box[3] = {std::sqrt(std::max(1e-15, (double)(I[1] + I[2] - I[0])) / m * 6.0), std::sqrt(std::max(1e-15, (double)(I[0] + I[2] - I[1])) / m * 6.0), std::sqrt(std::max(1e-15, (double)(I[0] + I[1] - I[2])) / m * 6.0)};
      std::ostringstream code;
      if(fl.viscosity > 0) {
        double diam = (box[0] + box[1] + box[2]) / 3.0;
        code << "  fl_ft += fl_av * " << f(-PI * diam * diam * diam * fl.viscosity) << ";\n"
             << "  fl_ff += fl_lv * " << f(-3.0 * PI * diam * fl.viscosity) << ";\n";
      }
      if(fl.density > 0) {
        double d = fl.density;
        code << "  fl_ff -= " << v3(0.5 * d * box[1] * box[2], 0.5 * d * box[0] * box[2], 0.5 * d * box[0] * box[1]) << " * abs(fl_lv) * fl_lv;\n"
             << "  fl_ft -= " << v3(d * box[0] * (std::pow(box[1], 4) + std::pow(box[2], 4)) / 64.0, d * box[1] * (std::pow(box[0], 4) + std::pow(box[2], 4)) / 64.0, d * box[2] * (std::pow(box[0], 4) + std::pow(box[1], 4)) / 64.0) << " * abs(fl_av) * fl_av;\n";
      }
      project(b, "vec3(XIP(" + std::to_string(b) + ",0), XIP(" + std::to_string(b) + ",1), XIP(" + std::to_string(b) + ",2))",
              "for (int k=0;k<9;k++) fl_R[k] = ximat[uint(" + std::to_string(b * 9) + "+k)*NBATCH+bid];", code.str());
    } else {
      const auto& ip = fl.body_ipos[static_cast<size_t>(b)];
      for(const auto& g : fl.geoms) {
        if(g.body != b || g.fluid[0] == 0) continue;
        // geom姿勢: xmat_body * R(geom_quat)、位置: xpos + xmat*geom_pos = xipos + xmat*(geom_pos - body_ipos)
        double w = g.quat[0], x = g.quat[1], y = g.quat[2], z = g.quat[3], n = std::sqrt(w * w + x * x + y * y + z * z);
        w /= n; x /= n; y /= n; z /= n;
        double Rg[9] = {1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)};
        std::ostringstream rot, pos;
        rot << "{ float Rb[9]; for (int k=0;k<9;k++) Rb[k] = xmat[uint(" << b * 9 << "+k)*NBATCH+bid];\n"
            << "    const float Rg[9] = float[](";
        for(int k = 0; k < 9; k++) rot << f(Rg[k]) << (k < 8 ? "," : "");
        rot << ");\n    for (int i=0;i<3;i++) for (int j=0;j<3;j++) fl_R[i*3+j] = Rb[i*3]*Rg[j] + Rb[i*3+1]*Rg[3+j] + Rb[i*3+2]*Rg[6+j]; }";
        double dx = g.pos[0] - ip[0], dy = g.pos[1] - ip[1], dz = g.pos[2] - ip[2];
        std::string d3 = v3(dx, dy, dz);
        pos << "vec3(xipos[uint(" << b * 3 << ")*NBATCH+bid], xipos[uint(" << b * 3 + 1 << ")*NBATCH+bid], xipos[uint(" << b * 3 + 2 << ")*NBATCH+bid]) + mat3(xmat[uint(" << b * 9 << ")*NBATCH+bid], xmat[uint(" << b * 9 + 3 << ")*NBATCH+bid], xmat[uint(" << b * 9 + 6 << ")*NBATCH+bid], "
            << "xmat[uint(" << b * 9 + 1 << ")*NBATCH+bid], xmat[uint(" << b * 9 + 4 << ")*NBATCH+bid], xmat[uint(" << b * 9 + 7 << ")*NBATCH+bid], "
            << "xmat[uint(" << b * 9 + 2 << ")*NBATCH+bid], xmat[uint(" << b * 9 + 5 << ")*NBATCH+bid], xmat[uint(" << b * 9 + 8 << ")*NBATCH+bid]) * " << d3;
        // mju_geomSemiAxes
        std::array<float, 3> s = g.size;
        if(g.type == 2) s = {g.size[0], g.size[0], g.size[0]};                      // sphere
        else if(g.type == 3) s = {g.size[0], g.size[0], g.size[1] + g.size[0]};    // capsule
        else if(g.type == 5) s = {g.size[0], g.size[0], g.size[1]};                // cylinder
        const auto& c = g.fluid;
        std::ostringstream code;
        code << "  fl_added_mass(fl_av, fl_lv, " << rho << ", " << v3(c[6], c[7], c[8]) << ", " << v3(c[9], c[10], c[11]) << ", fl_ft, fl_ff);\n"
             << "  fl_viscous(fl_av, fl_lv, " << rho << ", " << mu << ", " << v3(s[0], s[1], s[2]) << ", " << f(c[5]) << ", " << f(c[4]) << ", " << f(c[1]) << ", " << f(c[2]) << ", " << f(c[3]) << ", fl_ft, fl_ff);\n"
             << "  fl_ft *= " << f(c[0]) << "; fl_ff *= " << f(c[0]) << ";\n";
        project(b, pos.str(), rot.str(), code.str());
      }
    }
  }
}

}  // namespace mjmlx::mkx_kernels
