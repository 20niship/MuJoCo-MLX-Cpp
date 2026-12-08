#pragma once
// SITE/SLIDERCRANK transmissionはmomentが状態依存(site位置・姿勢のヤコビアン)なので、定数のact_momentでなくカーネル内でactuatorごとに計算する。

#include <mujoco/mujoco.h>
#include <sstream>
#include <string>
#include <vector>

namespace mjmlx::mkx_kernels {

struct SiteAct {
  int ai = 0;
  bool slider = false;               // false: SITE、true: SLIDERCRANK
  bool has_ref = false;              // SITE: refsiteあり
  int body0 = 0, body1 = 0;          // site(crank)のbody / refsite(slider)のbody
  int root0 = 0, root1 = 0;          // 各bodyのrootid(cdofの基準点 subtree_com)
  float pos0[3] = {0, 0, 0}, mat0[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};  // site(crank)のbody内の位置・姿勢
  float pos1[3] = {0, 0, 0}, mat1[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};  // refsite(slider)の同
  float gear[6] = {0, 0, 0, 0, 0, 0};
  float crank = 0;                   // cranklength
  std::vector<int> dofs0, dofs1;     // 各siteが載るbodyの運動に効くdof(dof木の根まで)
};

namespace detail_site {

inline std::string F(float x) {
  std::ostringstream ss;
  ss << x;
  std::string s = ss.str();
  if(s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find("n") == std::string::npos) s += ".0";
  return s + "f";
}

// 回転行列 R(3x3, 行優先) -> 回転ベクトル(axis*angle, angle in [0,pi])。MuJoCoの mju_mat2Quat -> mju_quat2Vel 相当。
inline const char* rotvec_glsl() {
  return "void mj_rotvec(float R[9], out float v[3]) {\n"
         "  float tr = R[0]+R[4]+R[8]; float w, x, y, z;\n"
         "  if (tr > 0.0) { float s = sqrt(tr+1.0)*2.0; w = 0.25*s; x = (R[7]-R[5])/s; y = (R[2]-R[6])/s; z = (R[3]-R[1])/s; }\n"
         "  else if (R[0] > R[4] && R[0] > R[8]) { float s = sqrt(1.0+R[0]-R[4]-R[8])*2.0; w = (R[7]-R[5])/s; x = 0.25*s; y = (R[1]+R[3])/s; z = (R[2]+R[6])/s; }\n"
         "  else if (R[4] > R[8]) { float s = sqrt(1.0+R[4]-R[0]-R[8])*2.0; w = (R[2]-R[6])/s; x = (R[1]+R[3])/s; y = 0.25*s; z = (R[5]+R[7])/s; }\n"
         "  else { float s = sqrt(1.0+R[8]-R[0]-R[4])*2.0; w = (R[3]-R[1])/s; x = (R[2]+R[6])/s; y = (R[5]+R[7])/s; z = 0.25*s; }\n"
         "  if (w < 0.0) { w = -w; x = -x; y = -y; z = -z; }\n"
         "  float len = sqrt(x*x+y*y+z*z);\n"
         "  float sc = (len < 1e-10) ? 2.0 : 2.0*atan(len, w)/len;\n"
         "  v[0] = x*sc; v[1] = y*sc; v[2] = z*sc;\n"
         "}\n";
}

inline bool any_nonzero(const float* g, int n) {
  for(int i = 0; i < n; i++) if(g[i] != 0.0f) return true;
  return false;
}

}  // namespace detail_site

inline bool site_needs_rotvec(const std::vector<SiteAct>& sites) {
  for(const auto& s : sites) if(!s.slider && s.has_ref && detail_site::any_nonzero(s.gear + 3, 3)) return true;
  return false;
}

inline void emit_site_actuators(std::ostringstream& ss, const std::vector<SiteAct>& sites, int nv, bool has_muscle) {
  using detail_site::F;
  using detail_site::any_nonzero;
  ss << "float qs[NV]; for (int di=0;di<NV;di++) qs[di]=0.0f;\n";
  for(const SiteAct& s : sites) {
    const std::string a = std::to_string(s.ai);
    ss << "{\n";
    auto frame = [&](const char* n, int body, const float* pos, const float* mat) {
      ss << "  float Rb_" << n << "[9]; for (int k=0;k<9;k++) Rb_" << n << "[k] = xmat[uint(" << body * 9 << "+k)*NBATCH+bid];\n"
         << "  float p_" << n << "[3]; float R_" << n << "[9];\n"
         << "  {\n    const float sp[3] = float[](" << F(pos[0]) << "," << F(pos[1]) << "," << F(pos[2]) << ");\n"
         << "    const float sm[9] = float[](";
      for(int i = 0; i < 9; i++) ss << F(mat[i]) << (i < 8 ? "," : "");
      ss << ");\n"
         << "    for (int i=0;i<3;i++) p_" << n << "[i] = xpos[uint(" << body * 3 << "+i)*NBATCH+bid] + Rb_" << n << "[i*3]*sp[0] + Rb_" << n << "[i*3+1]*sp[1] + Rb_" << n << "[i*3+2]*sp[2];\n"
         << "    for (int r=0;r<3;r++) for (int c=0;c<3;c++) R_" << n << "[r*3+c] = Rb_" << n << "[r*3]*sm[c] + Rb_" << n << "[r*3+1]*sm[3+c] + Rb_" << n << "[r*3+2]*sm[6+c];\n"
         << "  }\n";
    };
    auto rc = [&](const char* n, int root) {
      ss << "  float rc_" << n << "[3]; for (int k=0;k<3;k++) rc_" << n << "[k] = subtree_com_out[uint(" << root * 3 << "+k)*NBATCH+bid];\n";
    };
    // dof d の cdof(角速度a、線速度l)から、点 P(rc基準) のヤコビアン列 jp[3] を作る。
    auto col = [&](int d, const char* p, const char* r) {
      ss << "    float a[3] = float[](scratch[SCR_IDX(S_CDOF+" << d * 6 << ")], scratch[SCR_IDX(S_CDOF+" << d * 6 + 1 << ")], scratch[SCR_IDX(S_CDOF+" << d * 6 + 2 << ")]);\n"
         << "    float dd[3] = float[](" << p << "[0]-" << r << "[0], " << p << "[1]-" << r << "[1], " << p << "[2]-" << r << "[2]);\n"
         << "    float jp[3] = float[](scratch[SCR_IDX(S_CDOF+" << d * 6 + 3 << ")] + a[1]*dd[2]-a[2]*dd[1], scratch[SCR_IDX(S_CDOF+" << d * 6 + 4 << ")] + a[2]*dd[0]-a[0]*dd[2], scratch[SCR_IDX(S_CDOF+" << d * 6 + 5 << ")] + a[0]*dd[1]-a[1]*dd[0]);\n";
    };
    auto in = [](const std::vector<int>& v, int d) { for(int x : v) if(x == d) return true; return false; };

    std::vector<int> dofs;  // momentを持つdof(昇順)
    std::vector<bool> only0;  // SITE+refsite: chain0のみ(+)かchain1のみ(-)か
    if(s.slider) {
      for(int d : s.dofs0) dofs.push_back(d);
      for(int d : s.dofs1) if(!in(s.dofs0, d)) dofs.push_back(d);
    } else if(s.has_ref) {
      for(int d : s.dofs0) if(!in(s.dofs1, d)) dofs.push_back(d);  // 共通の祖先dofは差が0(MuJoCoは列をクリア)
      for(int d : s.dofs1) if(!in(s.dofs0, d)) dofs.push_back(d);
    } else {
      dofs = s.dofs0;
    }
    ss << "  float mo[" << std::max<size_t>(dofs.size(), 1) << "]; float len = 0.0f;\n";
    frame("0", s.body0, s.pos0, s.mat0);
    rc("0", s.root0);
    if(s.slider || s.has_ref) { frame("1", s.body1, s.pos1, s.mat1); rc("1", s.root1); }

    if(s.slider) {
      // length = a'v - sqrt(det), det = (a'v)^2 + r^2 - v'v。axis=sliderのz軸、vec=crank-slider
      ss << "  float axis[3] = float[](R_1[2], R_1[5], R_1[8]);\n"
         << "  float vec[3] = float[](p_0[0]-p_1[0], p_0[1]-p_1[1], p_0[2]-p_1[2]);\n"
         << "  float av = vec[0]*axis[0]+vec[1]*axis[1]+vec[2]*axis[2];\n"
         << "  float det = av*av + " << F(s.crank * s.crank) << " - (vec[0]*vec[0]+vec[1]*vec[1]+vec[2]*vec[2]);\n"
         << "  float dlda[3], dldv[3];\n"
         << "  if (det <= 0.0) { len = av; for (int k=0;k<3;k++) { dlda[k] = vec[k]; dldv[k] = axis[k]; } }\n"
         << "  else { float sdet = sqrt(det); len = av - sdet; for (int k=0;k<3;k++) { dldv[k] = axis[k]*(1.0-av/sdet) + vec[k]/sdet; dlda[k] = vec[k]*(1.0-av/sdet); } }\n";
      for(size_t j = 0; j < dofs.size(); j++) {
        const int d = dofs[j];
        ss << "  {\n    float v3[3] = float[](0.0f,0.0f,0.0f); float ja[3] = float[](0.0f,0.0f,0.0f);\n";
        if(in(s.dofs0, d)) { ss << "  {\n"; col(d, "p_0", "rc_0"); ss << "    for (int k=0;k<3;k++) v3[k] += jp[k];\n  }\n"; }
        if(in(s.dofs1, d)) {
          ss << "  {\n"; col(d, "p_1", "rc_1");
          ss << "    for (int k=0;k<3;k++) v3[k] -= jp[k];\n"
             << "    ja[0] = a[1]*axis[2]-a[2]*axis[1]; ja[1] = a[2]*axis[0]-a[0]*axis[2]; ja[2] = a[0]*axis[1]-a[1]*axis[0];\n  }\n";
        }
        ss << "    mo[" << j << "] = " << F(s.gear[0]) << " * (dlda[0]*ja[0]+dlda[1]*ja[1]+dlda[2]*ja[2] + dldv[0]*v3[0]+dldv[1]*v3[1]+dldv[2]*v3[2]);\n  }\n";
      }
      ss << "  len *= " << F(s.gear[0]) << ";\n";
    } else {
      const bool has_t = any_nonzero(s.gear, 3), has_r = any_nonzero(s.gear + 3, 3);
      // wrench(world): refsiteなし=siteの姿勢、あり=refsiteの姿勢でgearを回す
      const char* W = s.has_ref ? "R_1" : "R_0";
      ss << "  float wt[3], wr[3];\n"
         << "  for (int r=0;r<3;r++) { wt[r] = " << W << "[r*3]*" << F(s.gear[0]) << " + " << W << "[r*3+1]*" << F(s.gear[1]) << " + " << W << "[r*3+2]*" << F(s.gear[2]) << ";\n"
         << "                          wr[r] = " << W << "[r*3]*" << F(s.gear[3]) << " + " << W << "[r*3+1]*" << F(s.gear[4]) << " + " << W << "[r*3+2]*" << F(s.gear[5]) << "; }\n";
      if(s.has_ref) {
        if(has_t) ss << "  { float dv[3] = float[](p_0[0]-p_1[0], p_0[1]-p_1[1], p_0[2]-p_1[2]);\n"
                     << "    for (int c=0;c<3;c++) len += (R_1[c]*dv[0] + R_1[3+c]*dv[1] + R_1[6+c]*dv[2]) * " << "float[](" << F(s.gear[0]) << "," << F(s.gear[1]) << "," << F(s.gear[2]) << ")[c]; }\n";
        // MuJoCo 3.x(3.5.0まで確認)のmj_transmissionは回転のlengthに quat = site_quat * xquat(bodyの前にsiteのローカル回転を掛ける順)を使う。
        // 描画上のsite姿勢(body*site)とは異なる実装上の癖だが、CPUと一致させるためそのまま再現する。
        // MuJoCo 4.0以降はこれが修正されて body * site になった(4.0.1で確認)ので、ビルドしたヘッダのバージョンで切り替える。
        if(has_r) {
          ss << "  { const float s0[9] = float[](";
          for(int i = 0; i < 9; i++) ss << F(s.mat0[i]) << (i < 8 ? "," : "");
          ss << "); const float s1[9] = float[](";
          for(int i = 0; i < 9; i++) ss << F(s.mat1[i]) << (i < 8 ? "," : "");
          ss << ");\n"
             << "    float Q0[9], Q1[9], Rr[9];\n"
             << (mjVERSION_HEADER >= 4000000
                   ? "    for (int r=0;r<3;r++) for (int c=0;c<3;c++) { Q0[r*3+c] = Rb_0[r*3]*s0[c] + Rb_0[r*3+1]*s0[3+c] + Rb_0[r*3+2]*s0[6+c]; Q1[r*3+c] = Rb_1[r*3]*s1[c] + Rb_1[r*3+1]*s1[3+c] + Rb_1[r*3+2]*s1[6+c]; }\n"
                   : "    for (int r=0;r<3;r++) for (int c=0;c<3;c++) { Q0[r*3+c] = s0[r*3]*Rb_0[c] + s0[r*3+1]*Rb_0[3+c] + s0[r*3+2]*Rb_0[6+c]; Q1[r*3+c] = s1[r*3]*Rb_1[c] + s1[r*3+1]*Rb_1[3+c] + s1[r*3+2]*Rb_1[6+c]; }\n")
             << "    for (int r=0;r<3;r++) for (int c=0;c<3;c++) Rr[r*3+c] = Q1[r]*Q0[c] + Q1[3+r]*Q0[3+c] + Q1[6+r]*Q0[6+c];\n"
             << "    float rv[3]; mj_rotvec(Rr, rv);\n"
             << "    len += rv[0]*" << F(s.gear[3]) << " + rv[1]*" << F(s.gear[4]) << " + rv[2]*" << F(s.gear[5]) << "; }\n";
        }
      }
      for(size_t j = 0; j < dofs.size(); j++) {
        const int d = dofs[j];
        const bool sg0 = in(s.dofs0, d);
        ss << "  {\n";
        col(d, sg0 ? "p_0" : "p_1", sg0 ? "rc_0" : "rc_1");
        ss << "    mo[" << j << "] = " << (sg0 ? "" : "-(") << (has_t ? "wt[0]*jp[0]+wt[1]*jp[1]+wt[2]*jp[2]" : "0.0f") << (has_r ? " + wr[0]*a[0]+wr[1]*a[1]+wr[2]*a[2]" : "") << (sg0 ? "" : ")") << ";\n  }\n";
      }
    }
    ss << "  float vel = 0.0f;\n";
    for(size_t j = 0; j < dofs.size(); j++) ss << "  vel += mo[" << j << "] * qvel[v_off+" << dofs[j] << "];\n";
    ss << "  float gain = act_g0[" << a << "] + act_g1[" << a << "]*len + act_g2[" << a << "]*vel" << (has_muscle ? " + mus_g[" + a + "]" : "") << ";\n"
       << "  float bias = act_b0[" << a << "] + act_b1[" << a << "]*len + act_b2[" << a << "]*vel" << (has_muscle ? " + mus_b[" + a + "]" : "") << ";\n"
       << "  float u = ctrl[u_off+" << a << "];\n"
       << "#ifdef MJ_CTRL_LIMITED\n"
       << "  u = clamp(u, act_clo[" << a << "], act_chi[" << a << "]);\n"
       << "#endif\n"
       << "  float force = (gain * u + bias) * GSC(" << a << ");\n"
       << "#ifdef MJ_FORCE_LIMITED\n"
       << "  force = clamp(force, act_flo[" << a << "], act_fhi[" << a << "]);\n"
       << "#endif\n";
    for(size_t j = 0; j < dofs.size(); j++) ss << "  qs[" << dofs[j] << "] += mo[" << j << "] * force;\n";
    ss << "}\n";
  }
  (void)nv;
}

}  // namespace mjmlx::mkx_kernels
