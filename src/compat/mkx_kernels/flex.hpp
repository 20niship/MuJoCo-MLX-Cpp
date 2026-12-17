#pragma once
// MuJoCo 4.0.1 mj_flexPassiveStretch / mj_flexPassiveBend の移植(world直下の頂点body+slide3本のfull-DOF 2D/3D flexのみ)。flexが無いモデルでは何も生成しない。
// ponytail: 1スレッド=1envで要素を直列に回す。要素が数千を超えるなら要素並列(atomic加算)にする。

#include <algorithm>
#include <array>
#include <cstdio>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <mujoco/mujoco.h>

#include <mkx/ops/fast_kernel.hpp>

namespace mjmlx::mkx_kernels {

constexpr int FXV = 6;  // 頂点表の1頂点あたりfloat数

struct FlexHost {
  bool on = false;
  float dt = 0;
  int nq = 0, nv = 0;
  std::vector<float> data;  // 定数バッファ(float): 頂点表 -> 要素表 -> 曲げ表 をflexごとに続けて並べる
  struct One {
    int dim = 2, nvert = 0, nelem = 0, nbend = 0;
    int vbase = 0, ebase = 0, bbase = 0;  // dataへのオフセット
    int estride = 0;
    float kd = 0, damp = 0, radius = 0;  // 伸びのRayleigh減衰 = damping/dt、曲げの減衰 = damping
    bool stretch = false;
    int cbase = 0, ncelem = 0;  // 接触用: 有効な要素の頂点番号表(dim+1個/要素)
  };
  struct CPair {  // flexと衝突するgeom(拘束の係数はpair_propsに18float/ペアで持つ)
    int g = 0, f = 0, type = 0;
    float margin = 0, gap = 0, size[3] = {0, 0, 0};
    float rbound = 0;
    bool world = false;  // geomがworld直下: 固定頂点を持つ要素とは(同じbodyなので)衝突しない
  };
  struct EPair { int f1 = 0, f2 = 0; float margin = 0, gap = 0; };  // 要素x要素(自己衝突はf1==f2)
  std::vector<CPair> cpairs;
  std::vector<EPair> epairs;
  int con_nvf = 4;  // 接触1つが持つ頂点スロット数(geom x flexは4、要素x要素があると8)
  int conx() const { return 2 * con_nvf + 4; }
  bool has_con() const { return !cpairs.empty() || !epairs.empty(); }
  std::vector<float> pair_props;  // solverのpair_props形式(batched.cppのbuild_solver_pair_propsと同じ18float)
  int fe_rows = 0;                // edge equalityの行数
  std::vector<float> fe_tab;      // 1行20float: [qa1,da1,p1xyz, qa2,da2,p2xyz, L0, solref2, solimp5, invweight, 予備]
  std::vector<One> flex;
};


// mj_contactParamのgeom-flex版(同priorityのとき平均/最大)
inline void flex_contact_param(const mjModel* m, int g, int f, int* condim, float solref[2], float solimp[5], float fri5[5]) {
  const int p1 = m->geom_priority[g], p2 = m->flex_priority[f];
  const mjtNum *sr1 = m->geom_solref + 2 * g, *sr2 = m->flex_solref + 2 * f, *si1 = m->geom_solimp + 5 * g, *si2 = m->flex_solimp + 5 * f;
  const mjtNum *f1 = m->geom_friction + 3 * g, *f2 = m->flex_friction + 3 * f;
  double fri[3];
  if(p1 != p2) {
    const bool a = p1 > p2;
    *condim = a ? m->geom_condim[g] : m->flex_condim[f];
    for(int i = 0; i < 2; i++) solref[i] = (float)(a ? sr1[i] : sr2[i]);
    for(int i = 0; i < 5; i++) solimp[i] = (float)(a ? si1[i] : si2[i]);
    for(int i = 0; i < 3; i++) fri[i] = a ? f1[i] : f2[i];
  } else {
    *condim = std::max(m->geom_condim[g], m->flex_condim[f]);
    const double x1 = m->geom_solmix[g], x2 = m->flex_solmix[f];
    double mix = (x1 >= mjMINVAL && x2 >= mjMINVAL) ? x1 / (x1 + x2) : (x1 < mjMINVAL && x2 < mjMINVAL) ? 0.5 : (x1 < mjMINVAL) ? 0.0 : 1.0;
    for(int i = 0; i < 2; i++) solref[i] = (float)((sr1[0] > 0 && sr2[0] > 0) ? mix * sr1[i] + (1 - mix) * sr2[i] : std::min(sr1[i], sr2[i]));
    for(int i = 0; i < 5; i++) solimp[i] = (float)(mix * si1[i] + (1 - mix) * si2[i]);
    for(int i = 0; i < 3; i++) fri[i] = std::max(f1[i], f2[i]);
  }
  const float mu = 1e-5f;  // mjMINMU
  fri5[0] = fri5[1] = std::max((float)fri[0], mu);
  fri5[2] = std::max((float)fri[1], mu);
  fri5[3] = fri5[4] = std::max((float)fri[2], mu);
}

// mj_contactParamのflex-flex版(自己衝突はf1==f2)
inline void flex_contact_param2(const mjModel* m, int f1, int f2, int* condim, float solref[2], float solimp[5], float fri5[5]) {
  const int p1 = m->flex_priority[f1], p2 = m->flex_priority[f2];
  const mjtNum *sr1 = m->flex_solref + 2 * f1, *sr2 = m->flex_solref + 2 * f2, *si1 = m->flex_solimp + 5 * f1, *si2 = m->flex_solimp + 5 * f2;
  const mjtNum *f1r = m->flex_friction + 3 * f1, *f2r = m->flex_friction + 3 * f2;
  double fri[3];
  if(p1 != p2) {
    const bool a = p1 > p2;
    *condim = a ? m->flex_condim[f1] : m->flex_condim[f2];
    for(int i = 0; i < 2; i++) solref[i] = (float)(a ? sr1[i] : sr2[i]);
    for(int i = 0; i < 5; i++) solimp[i] = (float)(a ? si1[i] : si2[i]);
    for(int i = 0; i < 3; i++) fri[i] = a ? f1r[i] : f2r[i];
  } else {
    *condim = std::max(m->flex_condim[f1], m->flex_condim[f2]);
    const double x1 = m->flex_solmix[f1], x2 = m->flex_solmix[f2];
    double mix = (x1 >= mjMINVAL && x2 >= mjMINVAL) ? x1 / (x1 + x2) : (x1 < mjMINVAL && x2 < mjMINVAL) ? 0.5 : (x1 < mjMINVAL) ? 0.0 : 1.0;
    for(int i = 0; i < 2; i++) solref[i] = (float)((sr1[0] > 0 && sr2[0] > 0) ? mix * sr1[i] + (1 - mix) * sr2[i] : std::min(sr1[i], sr2[i]));
    for(int i = 0; i < 5; i++) solimp[i] = (float)(mix * si1[i] + (1 - mix) * si2[i]);
    for(int i = 0; i < 3; i++) fri[i] = std::max(f1r[i], f2r[i]);
  }
  const float mu = 1e-5f;  // mjMINMU
  fri5[0] = fri5[1] = std::max((float)fri[0], mu);
  fri5[2] = std::max((float)fri[1], mu);
  fri5[3] = fri5[4] = std::max((float)fri[2], mu);
}

inline void build_flex_contacts(const mjModel* m, FlexHost& h) {
  // 要素x要素(自己衝突/flex同士)。bitmaskはMuJoCoと同じ: 自己=contype&conaffinity、別flex=どちらかの組合せ
  // ponytail: 全要素対のブルートフォース(MuJoCoのselfcollide none以外は全てbroadphaseの違いだけで結果は同じ)。要素が数百を超えるならAABBのbroadphase(SAP/BVH)にする
  std::vector<char> inE(m->nflex, 0);
  for(int f1 = 0; f1 < m->nflex; f1++) {
    if(m->flex_rigid[f1]) continue;
    for(int f2 = f1; f2 < m->nflex; f2++) {
      if(m->flex_rigid[f2]) continue;
      const int c1 = m->flex_contype[f1], a1 = m->flex_conaffinity[f1], c2 = m->flex_contype[f2], a2 = m->flex_conaffinity[f2];
      if(f1 == f2 ? (!(c1 & a1) || m->flex_selfcollide[f1] == mjFLEXSELF_NONE) : !((c1 & a2) || (c2 & a1))) continue;
      FlexHost::EPair e;
      e.f1 = f1; e.f2 = f2;
      e.margin = f1 == f2 ? 0.f : (float)(m->flex_margin[f1] + m->flex_margin[f2]);  // 自己衝突はmarginもgapも無視(mjc_ElemElem)
      e.gap = f1 == f2 ? 0.f : (float)(m->flex_gap[f1] + m->flex_gap[f2]);
      h.epairs.push_back(e);
      inE[f1] = inE[f2] = 1;
    }
  }
  if(!h.epairs.empty()) h.con_nvf = 8;
  for(int f = 0; f < m->nflex; f++) {
    FlexHost::One& o = h.flex[f];
    const int ct = m->flex_contype[f], ca = m->flex_conaffinity[f];
    bool any = false;
    for(int g = 0; g < m->ngeom; g++) {
      if(!((m->geom_contype[g] & ca) || (ct & m->geom_conaffinity[g]))) continue;
      const int ty = m->geom_type[g];
      const bool ok = ty == mjGEOM_PLANE || ty == mjGEOM_SPHERE || ty == mjGEOM_CAPSULE || (ty == mjGEOM_BOX && o.dim == 2) ||
                      (o.dim == 3 && (ty == mjGEOM_BOX || ty == mjGEOM_ELLIPSOID || ty == mjGEOM_CYLINDER));
      if(!ok) throw std::runtime_error("flex: GPU supports flex contact only with plane/sphere/capsule/box(dim=2,3)/ellipsoid,cylinder(dim=3) geoms");
      FlexHost::CPair c;
      c.g = g; c.f = f; c.type = ty;
      c.rbound = (float)m->geom_rbound[g];
      c.world = m->geom_bodyid[g] == 0;
      c.margin = (float)(m->geom_margin[g] + m->flex_margin[f]);
      c.gap = (float)(m->geom_gap[g] + m->flex_gap[f]);
      for(int k = 0; k < 3; k++) c.size[k] = (float)m->geom_size[3 * g + k];
      h.cpairs.push_back(c);
      int condim; float sr[2], si[5], fr[5];
      flex_contact_param(m, g, f, &condim, sr, si, fr);
      const int b = m->geom_bodyid[g];
      float pp[18] = {(float)b, 0.f, (float)condim, c.margin - c.gap, fr[0], fr[1], fr[2], fr[3], fr[4], sr[0], sr[1], si[0], si[1], si[2], si[3], si[4], (float)m->body_invweight0[2 * b], (float)m->body_invweight0[2 * b + 1]};
      h.pair_props.insert(h.pair_props.end(), pp, pp + 18);
      any = true;
    }
    if(!any && !inE[f]) continue;
    o.cbase = static_cast<int>(h.data.size());
    const int* elem = m->flex_elem + m->flex_elemdataadr[f];
    for(int e = 0; e < m->flex_elemnum[f]; e++) {
      if(o.dim == 3 && m->flex_elemlayer[m->flex_elemadr[f] + e] >= m->flex_activelayers[f]) continue;
      for(int v = 0; v <= o.dim; v++) h.data.push_back((float)elem[(o.dim + 1) * e + v]);
      o.ncelem++;
    }
  }
  for(const auto& e : h.epairs) {  // pair番号はgeom x flexの後ろ。両側の頂点はfconのスロットで持つので、body側はworld(寄与なし)にする
    int condim; float sr[2], si[5], fr[5];
    flex_contact_param2(m, e.f1, e.f2, &condim, sr, si, fr);
    float pp[18] = {0.f, 0.f, (float)condim, e.margin - e.gap, fr[0], fr[1], fr[2], fr[3], fr[4], sr[0], sr[1], si[0], si[1], si[2], si[3], si[4], 0.f, 0.f};
    h.pair_props.insert(h.pair_props.end(), pp, pp + 18);
  }
}

// <edge equality="true"/>: 非剛体の辺ごとに等式1行(長さ-基準長)。ヤコビアンは(xa-xb)/|xa-xb|を両端のdofへ。
inline void build_flex_edge_eq(const mjModel* m, FlexHost& h) {
  if(m->opt.disableflags & mjDSBL_EQUALITY) return;
  for(int i = 0; i < m->neq; i++) {
    if(m->eq_type[i] != mjEQ_FLEX || !m->eq_active0[i]) continue;
    const int f = m->eq_obj1id[i];
    const auto& o = h.flex[f];
    for(int e = m->flex_edgeadr[f]; e < m->flex_edgeadr[f] + m->flex_edgenum[f]; e++) {
      if(m->flexedge_rigid[e]) continue;
      for(int k = 0; k < 2; k++) {
        const int v = m->flex_edge[2 * e + k];
        const float* vt = &h.data[o.vbase + FXV * v];
        h.fe_tab.insert(h.fe_tab.end(), {vt[0], vt[1], vt[2], vt[3], vt[4]});
      }
      h.fe_tab.push_back((float)m->flexedge_length0[e]);
      for(int k = 0; k < 2; k++) h.fe_tab.push_back((float)m->eq_solref[2 * i + k]);
      for(int k = 0; k < 5; k++) h.fe_tab.push_back((float)m->eq_solimp[5 * i + k]);
      h.fe_tab.push_back((float)m->flexedge_invweight0[e]);
      h.fe_tab.push_back(0.f);
      h.fe_rows++;
    }
  }
}

inline FlexHost build_flex_host(const mjModel* m) {
  FlexHost h;
  if(m->nflex == 0) return h;
  h.on = true;
  h.dt = static_cast<float>(m->opt.timestep);
  h.nq = m->nq;
  h.nv = m->nv;
  // 固定頂点の世界座標はflex_vert0(flexローカル)ではなくmj_kinematics後のflexvert_xposが正しい
  mjData* d0 = mj_makeData(m);
  mj_kinematics(m, d0);
  mj_flex(m, d0);
  if(m->opt.integrator == mjINT_IMPLICIT || m->opt.integrator == mjINT_IMPLICITFAST || m->opt.integrator == mjINT_RK4)
    throw std::runtime_error("flex: GPU backend supports integrator=Euler only for now");
  for(int f = 0; f < m->nflex; f++) {
    FlexHost::One o;
    o.dim = m->flex_dim[f];
    if(o.dim != 2 && o.dim != 3) throw std::runtime_error("flex: only dim=2/3 flex is supported on GPU (1D rods unsupported)");
    if(m->flex_interp[f] != 0) throw std::runtime_error("flex: interpolated (trilinear/quadratic) flex unsupported on GPU yet");
    if(m->flex_plasticadr[f] >= 0) throw std::runtime_error("flex: plasticity unsupported on GPU yet");
    const int vadr = m->flex_vertadr[f];
    o.nvert = m->flex_vertnum[f];
    o.radius = (float)m->flex_radius[f];
    o.vbase = static_cast<int>(h.data.size());
    // 頂点表(FXV=6): [qpos先頭(-1=固定), dof先頭, 基準位置xyz, body_invweight0(並進)]
    for(int i = 0; i < o.nvert; i++) {
      const int b = m->flex_vertbodyid[vadr + i];
      if(b == 0) {
        const mjtNum* p = d0->flexvert_xpos + 3 * (vadr + i);
        h.data.insert(h.data.end(), {-1.f, -1.f, (float)p[0], (float)p[1], (float)p[2], 0.f});
        continue;
      }
      bool ok = m->body_parentid[b] == 0 && m->body_jntnum[b] == 3 && std::abs(m->body_quat[4 * b] - 1) < 1e-9;
      const int j0 = m->body_jntadr[b];
      for(int k = 0; ok && k < 3; k++) {
        const int j = j0 + k;
        ok = m->jnt_type[j] == mjJNT_SLIDE && std::abs(m->jnt_axis[3 * j + k] - 1) < 1e-9 && m->jnt_qposadr[j] == m->jnt_qposadr[j0] + k && m->jnt_dofadr[j] == m->jnt_dofadr[j0] + k;
      }
      if(!ok) throw std::runtime_error("flex: vertex bodies must be world children with x/y/z slide joints (flex attached to moving bodies unsupported on GPU yet)");
      h.data.insert(h.data.end(), {(float)m->jnt_qposadr[j0], (float)m->jnt_dofadr[j0], (float)m->body_pos[3 * b], (float)m->body_pos[3 * b + 1], (float)m->body_pos[3 * b + 2], (float)m->body_invweight0[2 * b]});
    }
    // 伸び: 要素ごと [頂点(dim+1), 参照辺長(nedge), 計量K(21)]
    const int nedge = o.dim == 2 ? 3 : 6;
    o.nelem = m->flex_elemnum[f];
    const int sadr = m->flex_stiffnessadr[f];
    o.stretch = sadr >= 0 && m->flex_stiffness[sadr] != 0;
    if(o.stretch && o.dim == 3 && m->flex_stiffness[sadr + 21] != 0) throw std::runtime_error("flex: Stable Neo-Hookean (elastic3d) unsupported on GPU");
    o.estride = (o.dim + 1) + nedge + 21;
    o.ebase = static_cast<int>(h.data.size());
    if(o.stretch) {
      const int* elem = m->flex_elem + m->flex_elemdataadr[f];
      const int* eedge = m->flex_elemedge + m->flex_elemedgeadr[f];
      const mjtNum* L0 = m->flexedge_length0 + m->flex_edgeadr[f];
      const mjtNum* K = m->flex_stiffness + sadr;
      for(int t = 0; t < o.nelem; t++) {
        for(int v = 0; v <= o.dim; v++) h.data.push_back((float)elem[(o.dim + 1) * t + v]);
        for(int e = 0; e < nedge; e++) h.data.push_back((float)L0[eedge[nedge * t + e]]);
        for(int k = 0; k < 21; k++) h.data.push_back((float)K[(o.dim == 3 ? 24 : 21) * t + k]);
      }
    }
    const float damping = (float)m->flex_damping[f];
    o.kd = m->opt.timestep > 0 ? damping / (float)m->opt.timestep : 0.f;
    o.damp = damping;
    // 曲げ(dim 2): 辺ごと [頂点4, b(17)]。境界辺(flap=-1)は除く
    o.bbase = static_cast<int>(h.data.size());
    if(o.dim == 2 && m->flex_bendingadr[f] >= 0) {
      const mjtNum* b = m->flex_bending + m->flex_bendingadr[f];
      for(int e = 0; e < m->flex_edgenum[f]; e++) {
        const int* ed = m->flex_edge + 2 * (e + m->flex_edgeadr[f]);
        const int* fl = m->flex_edgeflap + 2 * (e + m->flex_edgeadr[f]);
        if(fl[1] == -1) continue;
        h.data.insert(h.data.end(), {(float)ed[0], (float)ed[1], (float)fl[0], (float)fl[1]});
        for(int k = 0; k < 17; k++) h.data.push_back((float)b[17 * e + k]);
        o.nbend++;
      }
    }
    h.flex.push_back(o);
  }
  build_flex_contacts(m, h);
  build_flex_edge_eq(m, h);
  mj_deleteData(d0);
  return h;
}

namespace detail_flex {
inline std::string f(double x) {
  std::ostringstream s;
  s << std::setprecision(9) << x;
  std::string t = s.str();
  if(t.find('.') == std::string::npos && t.find('e') == std::string::npos) t += ".0";
  return t + "f";
}
}  // namespace detail_flex

// 入力: qpos(AoS B*nq), qvel(AoS B*nv), qfrc_in(SoA nv*B), fxc(定数)。出力: qfrc_out(SoA) = qfrc_in + flexの受動力
inline mkx::fast::Kernel<> make_flex_kernel(const FlexHost& h) {
  using detail_flex::f;
  std::ostringstream hdr, ss;
  hdr << "#define NQ " << h.nq << "u\n#define NV " << h.nv << "u\n";
  hdr << R"GLSL(
vec3 fx_pos(uint b, int o) {
  int qa = int(fxc[o]);
  vec3 p = vec3(fxc[o+2], fxc[o+3], fxc[o+4]);
  if (qa >= 0) p += vec3(qpos[b*NQ+uint(qa)], qpos[b*NQ+uint(qa)+1u], qpos[b*NQ+uint(qa)+2u]);
  return p;
}
vec3 fx_vel(uint b, int o) {
  int da = int(fxc[o+1]);
  if (da < 0) return vec3(0.0);
  return vec3(qvel[b*NV+uint(da)], qvel[b*NV+uint(da)+1u], qvel[b*NV+uint(da)+2u]);
}
)GLSL";
  ss << "uint b = gl_GlobalInvocationID.x;\n"
     << "uint NB = gl_NumWorkGroups.x * gl_WorkGroupSize.x;\n"
     << "for (uint i = 0u; i < NV; i++) qfrc_out[i*NB+b] = qfrc_in[i*NB+b];\n"
     // 頂点の世界力を自由度へ足す(固定頂点は捨てる)
     << "#define FXADD(o, F) { int da_ = int(fxc[o+1]); if (da_ >= 0) { vec3 F_ = (F); qfrc_out[uint(da_)*NB+b] += F_.x; qfrc_out[uint(da_+1)*NB+b] += F_.y; qfrc_out[uint(da_+2)*NB+b] += F_.z; } }\n";
  for(size_t fi = 0; fi < h.flex.size(); fi++) {
    const auto& o = h.flex[fi];
    const int ne = o.dim == 2 ? 3 : 6, nv1 = o.dim + 1;
    ss << "{\n";
    if(o.stretch && o.nelem > 0) {
      ss << "  const ivec2 EP[" << ne << "] = ivec2[](";
      if(o.dim == 2) ss << "ivec2(1,2),ivec2(2,0),ivec2(0,1)";
      else ss << "ivec2(0,1),ivec2(1,2),ivec2(2,0),ivec2(2,3),ivec2(0,3),ivec2(1,3)";
      ss << ");\n"
         << "  for (int t = 0; t < " << o.nelem << "; t++) {\n"
         << "    int eo = " << o.ebase << " + t*" << o.estride << ";\n"
         << "    int vo[" << nv1 << "]; vec3 x[" << nv1 << "], vv[" << nv1 << "];\n"
         << "    for (int i = 0; i < " << nv1 << "; i++) { vo[i] = " << o.vbase << " + " << FXV << "*int(fxc[eo+i]); x[i] = fx_pos(b, vo[i]); vv[i] = fx_vel(b, vo[i]); }\n"
         << "    float M[" << ne * ne << "]; int id = " << nv1 + ne << ";\n"
         << "    for (int a = 0; a < " << ne << "; a++) for (int c = a; c < " << ne << "; c++) { float k = fxc[eo+id]; id++; M[a*" << ne << "+c] = k; M[c*" << ne << "+a] = k; }\n"
         << "    vec3 ev[" << ne << "]; float L[" << ne << "], el[" << ne << "], dv[" << ne << "];\n"
         << "    for (int e = 0; e < " << ne << "; e++) {\n"
         << "      ev[e] = x[EP[e].x] - x[EP[e].y]; float l2 = dot(ev[e], ev[e]); L[e] = sqrt(l2);\n"
         << "      float l0 = fxc[eo+" << nv1 << "+e]; el[e] = l2 - l0*l0;\n"
         << "      dv[e] = dot(ev[e], vv[EP[e].x] - vv[EP[e].y]) / max(L[e], 1e-15);\n"
         << "    }\n"
         << "    for (int e = 0; e < " << ne << "; e++) {\n"
         << "      float ten = 0.0;\n"
         << "      for (int a = 0; a < " << ne << "; a++) ten += M[e*" << ne << "+a] * el[a];\n";
      if(o.kd != 0) {
        ss << "      float td = 0.0;\n"
           << "      for (int a = 0; a < " << ne << "; a++) { float dL = dv[a]*" << f(h.dt) << "; td += M[e*" << ne << "+a] * (dL*(2.0*L[a]-dL)*" << f(o.kd) << "); }\n"
           << "      ten = -ten - td;\n";
      } else {
        ss << "      ten = -ten;\n";
      }
      ss << "      FXADD(vo[EP[e].x], ten * ev[e]);\n"
         << "      FXADD(vo[EP[e].y], -ten * ev[e]);\n"
         << "    }\n"
         << "  }\n";
    }
    if(o.nbend > 0) {
      ss << "  for (int e = 0; e < " << o.nbend << "; e++) {\n"
         << "    int bo = " << o.bbase << " + e*21;\n"
         << "    int vo[4]; vec3 x[4], vv[4];\n"
         << "    for (int i = 0; i < 4; i++) { vo[i] = " << o.vbase << " + " << FXV << "*int(fxc[bo+i]); x[i] = fx_pos(b, vo[i]); vv[i] = fx_vel(b, vo[i]); }\n"
         << "    vec3 e0 = x[1]-x[0], e1 = x[2]-x[0], e2 = x[3]-x[0];\n"
         << "    vec3 fr[4]; fr[1] = cross(e1, e2); fr[2] = cross(e2, e0); fr[3] = cross(e0, e1); fr[0] = -(fr[1]+fr[2]+fr[3]);\n"
         << "    float b16 = fxc[bo+4+16];\n"
         << "    for (int i = 0; i < 4; i++) {\n"
         << "      vec3 sp = b16 * fr[i], dp = vec3(0.0);\n"
         << "      for (int j = 0; j < 4; j++) { float c = fxc[bo+4+4*i+j]; sp += c * x[j]; dp += c * vv[j]; }\n"
         << "      FXADD(vo[i], -sp" << (o.damp != 0 ? " - " + f(o.damp) + " * dp" : "") << ");\n"
         << "    }\n"
         << "  }\n";
    }
    ss << "}\n";
  }
  return mkx::fast::compute_kernel("mjmlx_flex", {"qpos", "qvel", "qfrc_in", "fxc"}, {"qfrc_out"}, ss.str(), hdr.str());
}


// 汎用凸のGJK/EPA(mjc_ConvexElemの移植)。形状0/1: 種別0=頂点集合(三角形/四面体), 1=box, 2=楕円体, 3=円柱, 4=球/カプセル(z軸, size=(r,半長))
// 規約: 法線は形状0->1向き、距離は符号付きの隙間(貫入は負)。接触点は両最近点の中点(要素の半径rtot分は形状1側に足す)
inline std::string gen_gjk_glsl(int nvf) {
  std::string s = R"GLSL(
int gs_t[2]; vec3 gs_p[2]; mat3 gs_R[2]; vec3 gs_s[2]; int gs_n[2]; vec3 gs_v[8];
int fc_dim2; ivec4 fc_vo2; vec3 fc_X2[4];
float fc_r0 = 0.0;  // 形状0側の要素半径(geom x 要素では0。接触点は各半径で膨らませた表面の中点)
vec3 gs_sup(int s, vec3 d) {
  int t = gs_t[s];
  if (t == 0) {
    int o = 4 * s; vec3 r = gs_v[o]; float best = dot(r, d);
    for (int i = 1; i < gs_n[s]; i++) { float q = dot(gs_v[o+i], d); if (q > best) { best = q; r = gs_v[o+i]; } }
    return r;
  }
  vec3 ld = transpose(gs_R[s]) * d, sz = gs_s[s], l;
  if (t == 1) l = vec3(ld.x >= 0.0 ? sz.x : -sz.x, ld.y >= 0.0 ? sz.y : -sz.y, ld.z >= 0.0 ? sz.z : -sz.z);
  else if (t == 2) { vec3 q = ld * sz; float n2 = dot(q, q); l = n2 < 1e-30 ? vec3(sz.x, 0.0, 0.0) : q * sz * inversesqrt(n2); }
  else if (t == 3) { float n2 = dot(ld.xy, ld.xy); float sc = n2 >= 1e-30 ? sz.x * inversesqrt(n2) : 0.0; l = vec3(sc * ld.xy, ld.z >= 0.0 ? sz.y : -sz.y); }
  else {
    float dl = length(d);
    return gs_p[s] + gs_R[s] * vec3(0.0, 0.0, ld.z >= 0.0 ? sz.y : -sz.y) + (dl > 1e-30 ? d * (sz.x / dl) : vec3(0.0));
  }
  return gs_p[s] + gs_R[s] * l;
}
vec3 gs_c(int s) {
  if (gs_t[s] != 0) return gs_p[s];
  vec3 c = vec3(0.0);
  for (int i = 0; i < gs_n[s]; i++) c += gs_v[4*s+i];
  return c / float(gs_n[s]);
}
vec3 gk_w[4], gk_a[4], gk_b[4]; int gk_n;
vec3 gk_pa, gk_pb, gk_nrm; float gk_s, gk_cut;
void gk_drop(int i) { for (int k = i; k < gk_n - 1; k++) { gk_w[k] = gk_w[k+1]; gk_a[k] = gk_a[k+1]; gk_b[k] = gk_b[k+1]; } gk_n--; }
// 単体の原点への最近点の重みlam(ゼロ重みの頂点は捨てる)。原点が四面体の内部ならtrue
bool gk_reduce(out vec4 lam) {
  lam = vec4(1.0, 0.0, 0.0, 0.0);
  if (gk_n == 1) return false;
  if (gk_n == 2) {
    vec3 e = gk_w[1] - gk_w[0]; float ee = dot(e, e);
    float t = ee > 1e-30 ? clamp(-dot(gk_w[0], e) / ee, 0.0, 1.0) : 0.0;
    lam = vec4(1.0 - t, t, 0.0, 0.0);
  } else if (gk_n == 3) {
    lam = vec4(fc_triw(vec3(0.0), gk_w[0], gk_w[1], gk_w[2]), 0.0);
  } else {
    float best = 1e30; bool outside = false;
    for (int i = 0; i < 4; i++) {
      int j = (i + 1) & 3, k = (i + 2) & 3, l = (i + 3) & 3;
      vec3 n = cross(gk_w[k] - gk_w[j], gk_w[l] - gk_w[j]);
      if (dot(n, gk_w[i] - gk_w[j]) > 0.0) n = -n;
      if (dot(n, n) >= 1e-24 && dot(n, -gk_w[j]) <= 0.0) continue;
      outside = true;
      vec3 t = fc_triw(vec3(0.0), gk_w[j], gk_w[k], gk_w[l]);
      vec3 q = t.x * gk_w[j] + t.y * gk_w[k] + t.z * gk_w[l];
      float dd = dot(q, q);
      if (dd < best) { best = dd; lam = vec4(0.0); lam[j] = t.x; lam[k] = t.y; lam[l] = t.z; }
    }
    if (!outside) return true;
  }
  for (int i = 3; i >= 0; i--) if (i < gk_n && lam[i] == 0.0) { gk_drop(i); for (int q = i; q < 3; q++) lam[q] = lam[q+1]; lam[3] = 0.0; }
  return false;
}
// true=貫入(または接触): 単体をgk_expand/ep_runへ渡す。false=離れている: gk_pa/gk_pb/gk_s(>=0)/gk_nrm(gk_cut以上離れていればgk_s=1e30)
bool gk_run(vec3 d0) {
  { vec3 a = gs_sup(0, d0), b = gs_sup(1, -d0); gk_a[0] = a; gk_b[0] = b; gk_w[0] = a - b; gk_n = 1; }
  vec4 lam = vec4(1.0, 0.0, 0.0, 0.0);
  vec3 v = gk_w[0];
  for (int it = 0; it < 40; it++) {
    float vv = dot(v, v);
    if (vv < 1e-12) return true;
    vec3 a = gs_sup(0, -v), b = gs_sup(1, v), w = a - b;
    float m = dot(w, v);
    if (m > 0.0 && m * m > gk_cut * gk_cut * vv) { gk_s = 1e30; return false; }
    if (vv - m <= 1e-6 * sqrt(vv)) break;
    bool dup = false;
    for (int k = 0; k < gk_n; k++) { vec3 df = w - gk_w[k]; if (dot(df, df) < 1e-14) dup = true; }
    if (dup) break;
    gk_a[gk_n] = a; gk_b[gk_n] = b; gk_w[gk_n] = w; gk_n++;
    if (gk_reduce(lam)) return true;
    v = lam.x * gk_w[0] + lam.y * gk_w[1] + lam.z * gk_w[2] + lam.w * gk_w[3];
  }
  gk_pa = lam.x * gk_a[0] + lam.y * gk_a[1] + lam.z * gk_a[2] + lam.w * gk_a[3];
  gk_pb = lam.x * gk_b[0] + lam.y * gk_b[1] + lam.z * gk_b[2] + lam.w * gk_b[3];
  gk_s = sqrt(dot(v, v));
  gk_nrm = (gk_pb - gk_pa) / max(gk_s, 1e-12);
  return false;
}
// 4点未満の単体を非退化な四面体に広げる(原点が単体の上にある接触状態用)
bool gk_expand() {
  for (int guard = 0; guard < 3 && gk_n < 4; guard++) {
    bool ok = false;
    for (int c = 0; c < 6 && !ok; c++) {
      vec3 d, e = gk_w[1] - gk_w[0], nn = cross(gk_w[1] - gk_w[0], gk_w[2] - gk_w[0]);
      if (gk_n == 1) d = vec3(c == 0 ? 1.0 : (c == 1 ? -1.0 : 0.0), c == 2 ? 1.0 : (c == 3 ? -1.0 : 0.0), c == 4 ? 1.0 : (c == 5 ? -1.0 : 0.0));
      else if (gk_n == 2) { d = cross(e, vec3(c < 2 ? 1.0 : 0.0, (c >= 2 && c < 4) ? 1.0 : 0.0, c >= 4 ? 1.0 : 0.0)); if ((c & 1) == 1) d = -d; if (dot(d, d) < 1e-12 * dot(e, e)) continue; }
      else { if (c > 1) break; d = c == 0 ? nn : -nn; if (dot(d, d) < 1e-24) return false; }
      vec3 a = gs_sup(0, d), b = gs_sup(1, -d), w = a - b, r = w - gk_w[0];
      bool good;
      if (gk_n == 1) good = dot(r, r) > 1e-10;
      else if (gk_n == 2) { vec3 cr = cross(r, e); good = dot(cr, cr) > 1e-10 * dot(e, e); }
      else good = abs(dot(r, nn)) > 1e-5 * length(nn);
      if (good) { gk_a[gk_n] = a; gk_b[gk_n] = b; gk_w[gk_n] = w; gk_n++; ok = true; }
    }
    if (!ok) return false;
  }
  return gk_n == 4;
}
vec3 ep_v[40], ep_a[40], ep_b[40]; int ep_nv;
ivec3 ep_f[96]; vec3 ep_n[96]; float ep_d[96]; bool ep_ok[96]; int ep_nf; vec3 ep_cen;
void ep_face(int i, int j, int k) {
  vec3 n = cross(ep_v[j] - ep_v[i], ep_v[k] - ep_v[i]);
  float l = length(n);
  if (l < 1e-12 || ep_nf >= 96) return;
  n /= l;
  if (dot(n, ep_v[i] - ep_cen) < 0.0) { n = -n; int t = j; j = k; k = t; }
  ep_f[ep_nf] = ivec3(i, j, k); ep_n[ep_nf] = n; ep_d[ep_nf] = max(dot(n, ep_v[i]), 0.0); ep_ok[ep_nf] = true; ep_nf++;
}
int ep_best() {
  int best = -1; float bd = 1e30;
  for (int f = 0; f < ep_nf; f++) if (ep_ok[f] && ep_d[f] < bd) { bd = ep_d[f]; best = f; }
  return best;
}
// gk_nの4点(原点を含む四面体)から貫入ベクトルを求める: gk_s=-深さ, gk_nrm=形状0->1向き, gk_pa/gk_pb=最近点
void ep_run() {
  ep_nv = 4; ep_nf = 0; ep_cen = vec3(0.0);
  for (int i = 0; i < 4; i++) { ep_v[i] = gk_w[i]; ep_a[i] = gk_a[i]; ep_b[i] = gk_b[i]; ep_cen += 0.25 * gk_w[i]; }
  ep_face(1, 2, 3); ep_face(0, 3, 2); ep_face(0, 1, 3); ep_face(0, 2, 1);
  for (int it = 0; it < 36; it++) {
    int bf = ep_best();
    if (bf < 0) break;
    vec3 n = ep_n[bf];
    vec3 a = gs_sup(0, n), b = gs_sup(1, -n), w = a - b;
    if (dot(w, n) - ep_d[bf] < 1e-6 || ep_nv >= 40) break;
    int nw = ep_nv;
    ep_v[nw] = w; ep_a[nw] = a; ep_b[nw] = b; ep_nv++;
    ivec2 hz[48]; int nh = 0;
    for (int f = 0; f < ep_nf; f++) {
      if (!ep_ok[f] || dot(ep_n[f], w) - ep_d[f] <= 1e-9) continue;
      ep_ok[f] = false;
      for (int e = 0; e < 3; e++) {
        ivec2 ed = ivec2(ep_f[f][e], ep_f[f][(e + 1) % 3]);
        bool found = false;
        for (int q = 0; q < nh; q++) if (hz[q].x == ed.y && hz[q].y == ed.x) { hz[q] = hz[nh-1]; nh--; found = true; break; }
        if (!found && nh < 48) { hz[nh] = ed; nh++; }
      }
    }
    for (int q = 0; q < nh; q++) ep_face(hz[q].x, hz[q].y, nw);
  }
  int bf = ep_best();
  if (bf < 0) { gk_s = 0.0; gk_nrm = normalize(gs_c(1) - gs_c(0) + vec3(1e-9, 0.0, 0.0)); gk_pa = gk_pb = 0.5 * (gs_c(0) + gs_c(1)); return; }
  // 平らな接触面ではMinkowski差の面が共面の三角形に分かれ距離が同点になる: 原点の射影を含む三角形を選ぶ(含まないと最近点がずれる)
  for (int f = 0; f < ep_nf; f++) {
    if (!ep_ok[f] || ep_d[f] > ep_d[bf] + 1e-6) continue;
    vec3 q = ep_n[f] * ep_d[f], l = fc_triw(q, ep_v[ep_f[f].x], ep_v[ep_f[f].y], ep_v[ep_f[f].z]);
    vec3 c = l.x * ep_v[ep_f[f].x] + l.y * ep_v[ep_f[f].y] + l.z * ep_v[ep_f[f].z] - q;
    if (dot(c, c) < 1e-12) { bf = f; break; }
  }
  ivec3 t = ep_f[bf];
  vec3 lw = fc_triw(ep_n[bf] * ep_d[bf], ep_v[t.x], ep_v[t.y], ep_v[t.z]);
  gk_pa = lw.x * ep_a[t.x] + lw.y * ep_a[t.y] + lw.z * ep_a[t.z];
  gk_pb = lw.x * ep_b[t.x] + lw.y * ep_b[t.y] + lw.z * ep_b[t.z];
  gk_nrm = ep_n[bf]; gk_s = -ep_d[bf];
}
// 形状0/1の接触判定。rtot=要素の半径(形状1側に足す)。接触ありならtrueでp/n/dを返す(mjc_ConvexElem相当)
bool fc_convex(float rtot, float margin, out vec3 p, out vec3 n, out float d) {
  gk_cut = rtot + margin;
  vec3 dir = gs_c(0) - gs_c(1);
  if (dot(dir, dir) < 1e-20) dir = vec3(1.0, 0.0, 0.0);
  p = vec3(0.0); n = vec3(0.0, 0.0, 1.0); d = 0.0;
  if (gk_run(dir)) {
    if (gk_n < 4 && !gk_expand()) return false;
    ep_run();
  } else if (gk_s >= gk_cut) return false;
  if (gk_s - rtot >= margin) return false;
  p = 0.5 * (gk_pa + gk_pb) + gk_nrm * (fc_r0 - 0.5 * rtot); n = gk_nrm; d = gk_s - rtot;
  return true;
}
// geom(世界座標) x 四面体fc_X(半径rt)。rb=geomの境界球半径、world=geomがworld直下(固定頂点を持つ要素とは衝突しない)
void fc_geom_tet(int ty, vec3 gp, mat3 R, vec3 sz, float rb, float rt, float M, bool world) {
  vec3 cc = 0.25 * (fc_X[0] + fc_X[1] + fc_X[2] + fc_X[3]);
  float rr = max(max(length(fc_X[0] - cc), length(fc_X[1] - cc)), max(length(fc_X[2] - cc), length(fc_X[3] - cc)));
  if (length(gp - cc) > rb + rr + rt + M) return;
  if (world) for (int k = 0; k < 4; k++) if (fxc[fc_vo[k]] < 0.0) return;
  gs_t[0] = ty; gs_p[0] = gp; gs_R[0] = R; gs_s[0] = sz;
  gs_t[1] = 0; gs_n[1] = 4; for (int k = 0; k < 4; k++) gs_v[4+k] = fc_X[k];
  vec3 p, n; float d;
  if (fc_convex(rt, M, p, n, d)) fc_push_elem(p, n, d);
}
vec4 fc_weightsB(vec3 p) {
  vec3 sv[4] = fc_X; int sd = fc_dim;
  fc_X = fc_X2; fc_dim = fc_dim2;
  vec4 w = fc_weights(p);
  fc_X = sv; fc_dim = sd;
  return w;
}
)GLSL";
  if(nvf == 8) s += R"GLSL(
// 接触の両側(side1は負の重み)のflex頂点をfconに書く: [dof先頭x4(side1), dof先頭x4(side2), 重みx4, 重みx4, invweight, 予備x3]
void fc_push8(vec3 p, vec3 n, float d, ivec4 vo1, vec4 w1, ivec4 vo2, vec4 w2) {
  if (fc_ncon >= MAXCON) { fc_drop++; return; }
  int i = fc_co + fc_ncon * 8, x = fc_xo + fc_ncon * CX;
  contact_data_out[i] = p.x; contact_data_out[i+1] = p.y; contact_data_out[i+2] = p.z;
  contact_data_out[i+3] = n.x; contact_data_out[i+4] = n.y; contact_data_out[i+5] = n.z;
  contact_data_out[i+6] = d; contact_data_out[i+7] = float(fc_pair);
  float iw = 0.0;
  for (int k = 0; k < 4; k++) {
    bool ok1 = vo1[k] >= 0 && w1[k] != 0.0, ok2 = vo2[k] >= 0 && w2[k] != 0.0;
    fcon_out[x+k] = ok1 ? fxc[vo1[k]+1] : -1.0;
    fcon_out[x+4+k] = ok2 ? fxc[vo2[k]+1] : -1.0;
    fcon_out[x+8+k] = ok1 ? -w1[k] : 0.0;
    fcon_out[x+12+k] = ok2 ? w2[k] : 0.0;
    if (ok1) iw += w1[k] * fxc[vo1[k]+5];
    if (ok2) iw += w2[k] * fxc[vo2[k]+5];
  }
  fcon_out[x+16] = iw; fcon_out[x+17] = 0.0; fcon_out[x+18] = 0.0; fcon_out[x+19] = 0.0;
  fc_ncon++;
}
void fc_push(vec3 p, vec3 n, float d, ivec4 vo, vec4 w) { fc_push8(p, n, d, ivec4(-1), vec4(0.0), vo, w); }
)GLSL";
  return s;
}

// flex x geom 接触(engine_collision_flex.cの移植)。rigidの接触バッファ(contact_data_in/count_in)の後ろへ、flexの接触を足して出力する。
// 出力: contact_data_out(AoS, 8float/接触, 末尾pair番号=nrigid+flexペア番号), contact_count_out, contact_overflow_out(入力+落とした数), fcon_out(接触ごとconx() float: 頂点のdof先頭xN, 重みxN, invweight, 予備x3。N=con_nvf)
// 入力: geom_xpos(SoA ng*3 x B), geom_xmat(SoA ng*9 x B), qpos(AoS), fxc, 接触バッファ入力
inline mkx::fast::Kernel<> make_flex_collision_kernel(const FlexHost& h, int ng, int max_con, int nrigid) {
  using detail_flex::f;
  std::ostringstream hdr, ss;
  hdr << "#define NQ " << h.nq << "u\n#define NV " << h.nv << "u\n#define MAXCON " << max_con << "\n#define NG " << ng << "\n#define CX " << h.conx() << "\n";
  std::string coll_src = R"GLSL(
vec3 fx_pos(uint b, int o) {
  int qa = int(fxc[o]);
  vec3 p = vec3(fxc[o+2], fxc[o+3], fxc[o+4]);
  if (qa >= 0) p += vec3(qpos[b*NQ+uint(qa)], qpos[b*NQ+uint(qa)+1u], qpos[b*NQ+uint(qa)+2u]);
  return p;
}
// 現在の接触の書き込み先と、接触を含む要素の頂点(重み計算用)
int fc_ncon, fc_drop, fc_co, fc_xo, fc_pair, fc_dim;
ivec4 fc_vo;
vec3 fc_X[4];
void fc_push(vec3 p, vec3 n, float d, ivec4 vo, vec4 w) {
  if (fc_ncon >= MAXCON) { fc_drop++; return; }
  int i = fc_co + fc_ncon * 8, x = fc_xo + fc_ncon * CX;
  contact_data_out[i] = p.x; contact_data_out[i+1] = p.y; contact_data_out[i+2] = p.z;
  contact_data_out[i+3] = n.x; contact_data_out[i+4] = n.y; contact_data_out[i+5] = n.z;
  contact_data_out[i+6] = d; contact_data_out[i+7] = float(fc_pair);
  float iw = 0.0;
  for (int k = 0; k < 4; k++) {
    bool ok = vo[k] >= 0 && w[k] != 0.0;
    fcon_out[x+k] = ok ? fxc[vo[k]+1] : -1.0;
    fcon_out[x+4+k] = ok ? w[k] : 0.0;
    if (ok) iw += w[k] * fxc[vo[k]+5];
  }
  fcon_out[x+8] = iw; fcon_out[x+9] = 0.0; fcon_out[x+10] = 0.0; fcon_out[x+11] = 0.0;
  fc_ncon++;
}
// 点pの三角形a,b,cでの最近点の重心座標(mjc_triWeights)
vec3 fc_triw(vec3 p, vec3 a, vec3 b, vec3 c) {
  vec3 ab = b - a, ac = c - a, ap = p - a, bp = p - b, cp = p - c;
  float d1 = dot(ab, ap), d2 = dot(ac, ap), d3 = dot(ab, bp), d4 = dot(ac, bp), d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d1 <= 0.0 && d2 <= 0.0) return vec3(1, 0, 0);
  if (d3 >= 0.0 && d4 <= d3) return vec3(0, 1, 0);
  if (d6 >= 0.0 && d5 <= d6) return vec3(0, 0, 1);
  float va = d3 * d6 - d5 * d4, vb = d5 * d2 - d1 * d6, vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) { float t = d1 / (d1 - d3); return vec3(1.0 - t, t, 0); }
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) { float t = d2 / (d2 - d6); return vec3(1.0 - t, 0, t); }
  if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) { float t = (d4 - d3) / ((d4 - d3) + (d5 - d6)); return vec3(0, 1.0 - t, t); }
  float dn = 1.0 / (va + vb + vc), t = vb * dn, u = vc * dn;
  return vec3(1.0 - t - u, t, u);
}
// 点pに最も近い要素上の点の重心座標(simplexWeights)。fc_X/fc_dimの要素
vec4 fc_weights(vec3 p) {
  if (fc_dim == 2) return vec4(fc_triw(p, fc_X[0], fc_X[1], fc_X[2]), 0.0);
  vec3 e1 = fc_X[1] - fc_X[0], e2 = fc_X[2] - fc_X[0], e3 = fc_X[3] - fc_X[0], ep = p - fc_X[0];
  vec3 c = cross(e2, e3);
  float det = dot(e1, c);
  vec4 w = vec4(0.25);
  if (abs(det) > 1e-15) {
    w.y = dot(ep, c) / det;
    c = cross(ep, e3); w.z = dot(e1, c) / det;
    c = cross(e2, ep); w.w = dot(e1, c) / det;
    w.x = 1.0 - w.y - w.z - w.w;
    if (w.x >= 0.0 && w.y >= 0.0 && w.z >= 0.0 && w.w >= 0.0) return w;
  }
  const ivec3 face[4] = ivec3[](ivec3(1, 2, 3), ivec3(0, 2, 3), ivec3(0, 1, 3), ivec3(0, 1, 2));
  float mind = 1e30;
  w = vec4(0.25);
  for (int i = 0; i < 4; i++) {
    ivec3 fi = face[i];
    vec3 wf = fc_triw(p, fc_X[fi.x], fc_X[fi.y], fc_X[fi.z]);
    vec3 cp = wf.x * fc_X[fi.x] + wf.y * fc_X[fi.y] + wf.z * fc_X[fi.z];
    float dd = distance(cp, p);
    if (dd < mind) { mind = dd; w[i] = 0.0; w[fi.x] = wf.x; w[fi.y] = wf.y; w[fi.z] = wf.z; }
  }
  return w;
}
void fc_push_elem(vec3 p, vec3 n, float d) { fc_push(p, n, d, fc_vo, fc_weights(p)); }
vec3 fc_normalize(vec3 v, out float len) { len = length(v); return len > 1e-15 ? v / len : vec3(1, 0, 0); }
// 球(中心s,半径rs) : 三角形(半径rt)
bool fc_sph_tri(vec3 s, float rs, vec3 t1, vec3 t2, vec3 t3, float rt, float margin) {
  float rbound = margin + rs + rt;
  vec3 w = fc_triw(s, t1, t2, t3);
  vec3 X = w.x * t1 + w.y * t2 + w.z * t3;
  float dst; vec3 nrm = fc_normalize(X - s, dst);
  if (dst > rbound) return false;
  float dist = dst - rs - rt;
  fc_push_elem(s + nrm * (rs + dist * 0.5), nrm, dist);
  return true;
}
void fc_box_tri(vec3 pos, mat3 R, vec3 size, vec3 t1, vec3 t2, vec3 t3, float rt, float margin) {
  vec3 vert[3] = vec3[](t1, t2, t3);
  for (int i = 0; i < 3; i++) {
    vec3 local = transpose(R) * (vert[i] - pos);
    int ax = 0; float mv = abs(local[0]) - size[0];
    for (int j = 1; j < 3; j++) { float v = abs(local[j]) - size[j]; if (v > mv) { mv = v; ax = j; } }
    if (mv - rt > margin) continue;
    bool inside = true;
    for (int j = 0; j < 3; j++) if (abs(local[j]) > size[j] + margin + rt) inside = false;
    if (!inside) continue;
    vec3 nl = vec3(0.0); nl[ax] = local[ax] > 0.0 ? 1.0 : -1.0;
    vec3 nrm = R * nl;
    float dist = mv - rt;
    fc_push_elem(vert[i] - nrm * (rt + dist * 0.5), nrm, dist);
  }
  for (int i = 0; i < 8; i++) {
    vec3 c = vec3((i & 1) != 0 ? size.x : -size.x, (i & 2) != 0 ? size.y : -size.y, (i & 4) != 0 ? size.z : -size.z);
    fc_sph_tri(R * c + pos, 0.0, t1, t2, t3, rt, margin);
  }
}

// ---- カプセル(球) : 四面体 (capsuleTetrahedronの移植) ----
vec2 fc_clampseg(float s, float t, float s0, float s1) {
  if (t < 0.0) return vec2(clamp(s0, 0.0, 1.0), 0.0);
  if (t > 1.0) return vec2(clamp(s1, 0.0, 1.0), 1.0);
  return vec2(s, t);
}
// 線分ABとCDの最近点の重み w={s1,t1,s2,t2}(mjc_segWeights)
int fc_segw(out vec4 w, vec3 a, vec3 b, vec3 c, vec3 d) {
  vec3 ab = b - a, cd = d - c, ca = a - c;
  float dot1 = dot(ab, ab), dot2 = dot(cd, cd), dot3 = dot(cd, ca), dot4 = dot(ab, ca), dot5 = dot(ab, cd);
  w = vec4(0.0);
  if (dot1 <= 1e-15 && dot2 <= 1e-15) return 1;
  if (dot1 <= 1e-15) { w.y = clamp(dot3 / dot2, 0.0, 1.0); return 1; }
  if (dot2 <= 1e-15) { w.x = clamp(-dot4 / dot1, 0.0, 1.0); return 1; }
  float s0 = -dot4 / dot1, s1 = (dot5 - dot4) / dot1;
  vec3 cr = cross(ab, cd);
  float det = dot(cr, cr);
  if (det > 1e-8 * dot1 * dot2) {
    float s = clamp(dot(cr, cross(cd, ca)) / det, 0.0, 1.0);
    w.xy = fc_clampseg(s, (dot5 * s + dot3) / dot2, s0, s1);
    return 1;
  }
  w.xy = fc_clampseg(0.0, dot3 / dot2, s0, s1);
  w.zw = fc_clampseg(1.0, (dot5 + dot3) / dot2, s0, s1);
  return 2;
}
const ivec2 fc_tetedge[6] = ivec2[](ivec2(0,1), ivec2(0,2), ivec2(0,3), ivec2(1,2), ivec2(1,3), ivec2(2,3));
vec3 tt_v[4], tt_n[4];
float tt_off[4], ts_a[4], ts_b[4];
// 四面体(tt_v)の外向き面法線tt_nとオフセット。ほぼ潰れていればfalse
bool fc_tetfaces() {
  vec3 e1 = tt_v[1] - tt_v[0], e2 = tt_v[2] - tt_v[0], e3 = tt_v[3] - tt_v[0];
  if (abs(dot(cross(e1, e2), e3)) <= 1e-6 * length(e1) * length(e2) * length(e3)) return false;
  for (int i = 0; i < 4; i++) {
    vec3 a = tt_v[(i+1)%4];
    float nl; vec3 n = fc_normalize(cross(tt_v[(i+2)%4] - a, tt_v[(i+3)%4] - a), nl);
    if (dot(n, tt_v[i] - a) > 0.0) n = -n;
    tt_n[i] = n; tt_off[i] = dot(n, a);
  }
  return true;
}
// 線分ABと三角形の最近点(p,q)。featureは三角形内部=1、辺内部=2+i、それ以外0。返り値は距離の2乗
float fc_segtri(out vec3 p, out vec3 q, out int feature, vec3 a, vec3 b, vec3 t0, vec3 t1, vec3 t2) {
  float best = 1e10;
  vec3 ab = b - a;
  vec3 tv[3] = vec3[](t0, t1, t2);
  feature = 0; p = a; q = a;
  bool pt = (ab.x == 0.0 && ab.y == 0.0 && ab.z == 0.0);
  for (int i = 0; i < 2 - (pt ? 1 : 0); i++) {
    vec3 en = i == 0 ? a : b;
    vec3 w = fc_triw(en, t0, t1, t2);
    vec3 y = w.x * t0 + w.y * t1 + w.z * t2;
    float d2 = dot(y - en, y - en);
    if (d2 < best) { best = d2; p = en; q = y; feature = (w.x > 0.0 && w.y > 0.0 && w.z > 0.0) ? 1 : 0; }
  }
  if (pt) return best;
  for (int i = 0; i < 3; i++) {
    vec3 c = tv[i], e = tv[(i+1)%3];
    vec4 w; int n = fc_segw(w, a, b, c, e);
    for (int j = 0; j < n; j++) {
      vec3 x = a + ab * w[2*j];
      vec3 y = c + w[2*j+1] * (e - c);
      float d2 = dot(y - x, y - x);
      if (d2 < best) {
        best = d2; p = x; q = y;
        bool interior = n == 1 && w[0] > 0.0 && w[0] < 1.0 && w[1] > 0.0 && w[1] < 1.0;
        feature = interior ? 2 + i : 0;
      }
    }
  }
  return best;
}
// 線分ABが四面体から出る最小移動量(分離軸: 面法線と線分x辺)。ts_a/ts_bは面への符号付き距離
float fc_tetsep(out vec3 nrm, out int edge, vec3 a, vec3 b) {
  float depth = 1e10;
  vec3 ab = b - a;
  edge = -1; nrm = vec3(0.0);
  for (int i = 0; i < 4; i++) {
    float di = -min(ts_a[i], ts_b[i]);
    if (di < depth) { depth = di; nrm = -tt_n[i]; }
  }
  for (int k = 0; k < 6; k++) {
    vec3 e = tt_v[fc_tetedge[k].y] - tt_v[fc_tetedge[k].x];
    vec3 axis = cross(ab, e);
    float n2 = dot(axis, axis);
    if (n2 <= 1e-15 * dot(ab, ab) * dot(e, e)) continue;
    axis /= sqrt(n2);
    float pa = dot(axis, a), pb = dot(axis, b);
    float smin = min(pa, pb), smax = max(pa, pb), tmin = 1e10, tmax = -1e10;
    for (int i = 0; i < 4; i++) { float pr = dot(axis, tt_v[i]); tmin = min(tmin, pr); tmax = max(tmax, pr); }
    if (tmax - smin < depth) { depth = tmax - smin; nrm = -axis; edge = k; }
    if (smax - tmin < depth) { depth = smax - tmin; nrm = axis; edge = k; }
  }
  return depth;
}
// カプセル(線分pa-pb, 半径r; 球はpa=pb) : 四面体fc_X(半径rt)。-1=四面体が潰れている(接触なし扱い)、0=なし、1=接触を出した
int fc_cap_tet(vec3 pa, vec3 pb, float r, float rt, float margin) {
  vec3 v0 = fc_X[0];
  for (int i = 0; i < 4; i++) tt_v[i] = fc_X[i] - v0;
  vec3 a = pa - v0, b = pb - v0;
  if (!fc_tetfaces()) return -1;
  float t0 = 0.0, t1 = 1.0;
  for (int i = 0; i < 4; i++) {
    ts_a[i] = dot(tt_n[i], a) - tt_off[i]; ts_b[i] = dot(tt_n[i], b) - tt_off[i];
    if (ts_a[i] > 0.0 && ts_b[i] > 0.0) { t0 = 1.0; t1 = 0.0; }
    else if (ts_a[i] > 0.0) t0 = max(t0, ts_a[i] / (ts_a[i] - ts_b[i]));
    else if (ts_b[i] > 0.0) t1 = min(t1, ts_a[i] / (ts_a[i] - ts_b[i]));
  }
  float dist, nl; vec3 nrm = vec3(0.0), p = a, ab = b - a;
  if (t0 > t1) {
    float dist2 = 1e10; vec3 q = vec3(0.0); int face = 0, feature = 0;
    for (int i = 0; i < 4; i++) {
      if (ts_a[i] <= 0.0 && ts_b[i] <= 0.0) continue;
      vec3 pi, qi; int fi;
      float di2 = fc_segtri(pi, qi, fi, a, b, tt_v[(i+1)%4], tt_v[(i+2)%4], tt_v[(i+3)%4]);
      if (di2 < dist2) { dist2 = di2; face = i; feature = fi; p = pi; q = qi; }
    }
    dist = sqrt(dist2);
    if (feature == 1) nrm = -tt_n[face];
    else if (feature > 1) {
      int j = feature - 2;
      vec3 c = tt_v[(face+1+j)%4], e = tt_v[(face+1+(j+1)%3)%4];
      nrm = fc_normalize(cross(ab, e - c), nl);
      vec3 cen = 0.25 * (tt_v[0] + tt_v[1] + tt_v[2] + tt_v[3]) - q;
      if (dot(nrm, cen) < 0.0) nrm = -nrm;
    } else {
      float scale2 = max(max(dot(tt_v[1], tt_v[1]), dot(tt_v[2], tt_v[2])), max(dot(tt_v[3], tt_v[3]), max(dot(a, a), dot(b, b))));
      if (dist2 > 1e-12 * scale2) nrm = (q - p) / dist;
      else { int ed; fc_tetsep(nrm, ed, a, b); }
    }
  } else {
    int edge;
    dist = -fc_tetsep(nrm, edge, a, b);
    if (edge >= 0) {
      vec4 w; int n = fc_segw(w, a, b, tt_v[fc_tetedge[edge].x], tt_v[fc_tetedge[edge].y]);
      p = a + ab * (n == 2 ? 0.5 * (w[0] + w[2]) : w[0]);
    } else {
      float da = dot(nrm, a), db = dot(nrm, b);
      if (da > db) p = a; else if (db > da) p = b; else p = a + ab * (0.5 * (t0 + t1));
    }
  }
  float cd = dist - r - rt;
  if (cd >= margin) return 0;
  fc_push_elem(p + nrm * (r + 0.5 * cd) + v0, nrm, cd);
  return 1;
}
void fc_cap_tri(vec3 pos, vec3 axis, float radius, float len, vec3 t1, vec3 t2, vec3 t3, float rt, float margin) {
  vec3 p1 = pos - axis * len, p2 = pos + axis * len;
  fc_sph_tri(p1, radius, t1, t2, t3, rt, margin);
  fc_sph_tri(p2, radius, t1, t2, t3, rt, margin);
  vec3 vert[3] = vec3[](t1, t2, t3);
  for (int i = 0; i < 3; i++) {
    vec3 ab = p2 - p1;
    float t = dot(vert[i] - p1, ab) / (4.0 * len * len);
    if (t <= 1e-15 || t >= 1.0 - 1e-15) continue;
    vec3 closest = p1 + ab * t;
    float dist; vec3 vec = fc_normalize(vert[i] - closest, dist);
    if (dist > radius + rt + margin) continue;
    float d = dist - radius - rt;
    fc_push_elem((closest + vert[i] + vec * (radius - rt)) * 0.5, vec, d);
  }
}
)GLSL";
  bool need_gjk = !h.epairs.empty();
  for(const auto& c : h.cpairs) need_gjk |= h.flex[c.f].dim == 3 && c.type != mjGEOM_PLANE;
  if(h.con_nvf == 8) {
    coll_src.replace(coll_src.find("void fc_push("), 13, "void fc_push_old(");
    hdr << "void fc_push(vec3 p, vec3 n, float d, ivec4 vo, vec4 w);\n";
  }
  hdr << coll_src;
  if(need_gjk) hdr << gen_gjk_glsl(h.con_nvf);
  ss << "uint b = gl_GlobalInvocationID.x;\n"
     << "uint NB = gl_NumWorkGroups.x * gl_WorkGroupSize.x;\n"
     << "int ncon0 = int(contact_count_in[b]);\n"
     << "fc_co = int(b) * MAXCON * 8; fc_xo = int(b) * MAXCON * CX;\n"
     << "for (int i = 0; i < ncon0 * 8; i++) contact_data_out[fc_co + i] = contact_data_in[fc_co + i];\n"
     << "fc_ncon = ncon0; fc_drop = 0;\n";
  for(size_t pi = 0; pi < h.cpairs.size(); pi++) {
    const auto& c = h.cpairs[pi];
    const auto& o = h.flex[c.f];
    const std::string g = std::to_string(c.g);
    ss << "{\n"
       << "  fc_pair = " << (nrigid + (int)pi) << "; fc_dim = " << o.dim << ";\n"
       << "  vec3 gp = vec3(geom_xpos[" << 3 * c.g << "u*NB+b], geom_xpos[" << 3 * c.g + 1 << "u*NB+b], geom_xpos[" << 3 * c.g + 2 << "u*NB+b]);\n"
       << "  float xm[9]; for (uint k = 0u; k < 9u; k++) xm[k] = geom_xmat[(" << 9 * c.g << "u+k)*NB+b];\n"
       << "  mat3 R = mat3(xm[0], xm[3], xm[6], xm[1], xm[4], xm[7], xm[2], xm[5], xm[8]);\n"
       << "  float M = " << f(c.margin + c.gap) << ";\n";
    ss << "  float rt_ = RT" << c.f << ";\n";
    if(c.type == mjGEOM_PLANE) {
      ss << "  vec3 nrm = R[2];\n"
         << "  for (int i = 0; i < " << o.nvert << "; i++) {\n"
         << "    int vo = " << o.vbase << " + " << FXV << "*i;\n"
         << "    vec3 v = fx_pos(b, vo);\n"
         << "    float dist = dot(v - gp, nrm);\n"
         << "    if (dist > M + rt_) continue;\n"
         << "    float d = dist - rt_;\n"
         << "    fc_push(v + nrm * (-d * 0.5 - rt_), nrm, d, ivec4(vo, -1, -1, -1), vec4(1.0, 0.0, 0.0, 0.0));\n"
         << "  }\n";
    } else {
      const int nv1 = o.dim + 1;
      ss << "  for (int t = 0; t < " << o.ncelem << "; t++) {\n"
         << "    int eo = " << o.cbase << " + t*" << nv1 << ";\n"
         << "    fc_vo = ivec4(-1);\n"
         << "    for (int i = 0; i < " << nv1 << "; i++) { fc_vo[i] = " << o.vbase << " + " << FXV << "*int(fxc[eo+i]); fc_X[i] = fx_pos(b, fc_vo[i]); }\n";
      if(o.dim == 2) {
        const std::string sz = "vec3(" + f(c.size[0]) + "," + f(c.size[1]) + "," + f(c.size[2]) + ")";
        if(c.type == mjGEOM_SPHERE) ss << "    fc_sph_tri(gp, " << f(c.size[0]) << ", fc_X[0], fc_X[1], fc_X[2], rt_, M);\n";
        else if(c.type == mjGEOM_BOX) ss << "    fc_box_tri(gp, R, " << sz << ", fc_X[0], fc_X[1], fc_X[2], rt_, M);\n";
        else ss << "    fc_cap_tri(gp, R[2], " << f(c.size[0]) << ", " << f(c.size[1]) << ", fc_X[0], fc_X[1], fc_X[2], rt_, M);\n";
      } else {
        const std::string len = c.type == mjGEOM_CAPSULE ? f(c.size[1]) : "0.0";
        const std::string sz = "vec3(" + f(c.size[0]) + "," + f(c.size[1]) + "," + f(c.size[2]) + ")";
        if(c.type == mjGEOM_SPHERE || c.type == mjGEOM_CAPSULE)  // 潰れた四面体(-1)はCPUと同じく汎用凸衝突に回す
          ss << "    if (fc_cap_tet(gp - R[2] * " << len << ", gp + R[2] * " << len << ", " << f(c.size[0]) << ", rt_, M) < 0) fc_geom_tet(4, gp, R, vec3(" << f(c.size[0]) << ", " << len << ", 0.0), " << f(c.rbound) << ", rt_, M, false);\n";
        else {
          const int gt = c.type == mjGEOM_BOX ? 1 : c.type == mjGEOM_ELLIPSOID ? 2 : 3;
          ss << "    fc_geom_tet(" << gt << ", gp, R, " << sz << ", " << f(c.rbound) << ", rt_, M, " << (c.world ? "true" : "false") << ");\n";
        }
      }
      ss << "  }\n";
    }
    ss << "}\n";
  }
  for(size_t k = 0; k < h.epairs.size(); k++) {
    const auto& e = h.epairs[k];
    const auto& o1 = h.flex[e.f1];
    const auto& o2 = h.flex[e.f2];
    const bool self = e.f1 == e.f2;
    const int nv1 = o1.dim + 1, nv2 = o2.dim + 1;
    // ponytail: 要素のAABB表を1スレッドのprivateに持つので要素数に上限を置く。これを超えるflexはAABBのbroadphase(SAP/BVH)を入れてから
    if(o1.ncelem > 512 || o2.ncelem > 512) throw std::runtime_error("flex: GPU self/flex-flex collision supports up to 512 active elements per flex");
    ss << "{\n"
       << "  fc_pair = " << (nrigid + (int)h.cpairs.size() + (int)k) << "; fc_dim = " << o1.dim << "; fc_dim2 = " << o2.dim << ";\n"
       << "  float Mx = " << f(e.margin + e.gap) << ", rtot = RT" << e.f1 << " + RT" << e.f2 << ";\n"
       << "  fc_r0 = RT" << e.f1 << ";\n";
    auto emit_bb = [&](const std::string& name, const FlexHost::One& o, int fi) {
      const int nv = o.dim + 1;
      ss << "  float " << name << "[" << 6 * std::max(o.ncelem, 1) << "];\n"
         << "  for (int t = 0; t < " << o.ncelem << "; t++) {\n"
         << "    vec3 lo = vec3(1e30), hi = vec3(-1e30);\n"
         << "    for (int i = 0; i < " << nv << "; i++) { vec3 v = fx_pos(b, " << o.vbase << " + " << FXV << "*int(fxc[" << o.cbase << " + t*" << nv << " + i])); lo = min(lo, v); hi = max(hi, v); }\n"
         << "    lo -= RT" << fi << "; hi += RT" << fi << ";\n"
         << "    " << name << "[6*t] = lo.x; " << name << "[6*t+1] = lo.y; " << name << "[6*t+2] = lo.z; " << name << "[6*t+3] = hi.x; " << name << "[6*t+4] = hi.y; " << name << "[6*t+5] = hi.z;\n"
         << "  }\n";
    };
    emit_bb("eb1", o1, e.f1);
    if(!self) emit_bb("eb2", o2, e.f2);
    const std::string eb2 = self ? "eb1" : "eb2";
    ss << "  for (int t1 = 0; t1 < " << o1.ncelem << "; t1++) {\n"
       << "    int o1 = " << o1.cbase << " + t1*" << nv1 << ";\n"
       << "    bool fx1 = false; fc_vo = ivec4(-1);\n"
       << "    for (int i = 0; i < " << nv1 << "; i++) { fc_vo[i] = " << o1.vbase << " + " << FXV << "*int(fxc[o1+i]); fx1 = fx1 || fxc[fc_vo[i]] < 0.0; fc_X[i] = fx_pos(b, fc_vo[i]); }\n"
       << "    for (int t2 = " << (self ? "t1 + 1" : "0") << "; t2 < " << o2.ncelem << "; t2++) {\n"
       << "      if (eb1[6*t1] > " << eb2 << "[6*t2+3] + Mx || eb1[6*t1+1] > " << eb2 << "[6*t2+4] + Mx || eb1[6*t1+2] > " << eb2 << "[6*t2+5] + Mx) continue;\n"
       << "      if (" << eb2 << "[6*t2] > eb1[6*t1+3] + Mx || " << eb2 << "[6*t2+1] > eb1[6*t1+4] + Mx || " << eb2 << "[6*t2+2] > eb1[6*t1+5] + Mx) continue;\n"
       << "      int o2 = " << o2.cbase << " + t2*" << nv2 << ";\n"
       << "      bool skip = false, fx2 = false; fc_vo2 = ivec4(-1);\n"
       << "      for (int j = 0; j < " << nv2 << "; j++) {\n"
       << "        fc_vo2[j] = " << o2.vbase << " + " << FXV << "*int(fxc[o2+j]); fx2 = fx2 || fxc[fc_vo2[j]] < 0.0; fc_X2[j] = fx_pos(b, fc_vo2[j]);\n";
    if(self) ss << "        for (int i = 0; i < " << nv1 << "; i++) if (fxc[o1+i] == fxc[o2+j]) skip = true;\n";  // 頂点を共有する要素は同じbody
    ss << "      }\n"
       << "      if (skip || (fx1 && fx2)) continue;\n"  // 固定頂点はどちらもworld bodyなので同じbody扱い
       << "      gs_t[0] = 0; gs_n[0] = " << nv1 << "; gs_t[1] = 0; gs_n[1] = " << nv2 << ";\n"
       << "      for (int i = 0; i < 4; i++) { gs_v[i] = fc_X[i]; gs_v[4+i] = fc_X2[i]; }\n"
       << "      vec3 p, n; float d;\n"
       << "      if (fc_convex(rtot, Mx, p, n, d)) fc_push8(p, n, d, fc_vo, fc_weights(p), fc_vo2, fc_weightsB(p));\n"
       << "    }\n"
       << "  }\n"
       << "}\n";
  }
  ss << "contact_count_out[b] = float(fc_ncon);\n"
     << "contact_overflow_out[b] = contact_overflow_in[b] + float(fc_drop);\n";
  // flex_radiusの定数
  std::string defs;
  for(size_t i = 0; i < h.flex.size(); i++) defs += "#define RT" + std::to_string(i) + " " + f(h.flex[i].radius) + "\n";
  return mkx::fast::compute_kernel("mjmlx_flex_collision", {"geom_xpos", "geom_xmat", "qpos", "fxc", "contact_data_in", "contact_count_in", "contact_overflow_in"},
                                   {"contact_data_out", "contact_count_out", "contact_overflow_out", "fcon_out"}, ss.str(), defs + hdr.str());
}

// solverの等式行ブロック(rowbaseから連続nrows行)。fe_tab入力とJ/efc_D/efc_aref/efc_floss/efc_kbi/qpos_in/qvel_inを使う。
inline std::string gen_flex_edge_block(int rowbase, int nrows) {
  std::ostringstream o;
  o << "const int NFE = " << nrows << ";\n"
    << "for (int fe = int(tid); fe < NFE; fe += NV) {\n"
    << "    int tp = fe * 20, row = " << rowbase << " + fe;\n"
    << "    int qa = int(fe_tab[tp]), da = int(fe_tab[tp+1]), qb = int(fe_tab[tp+5]), db = int(fe_tab[tp+6]);\n"
    << "    vec3 xa = vec3(fe_tab[tp+2], fe_tab[tp+3], fe_tab[tp+4]), xb = vec3(fe_tab[tp+7], fe_tab[tp+8], fe_tab[tp+9]);\n"
    << "    if (qa >= 0) xa += vec3(qpos_in[qp_off+qa], qpos_in[qp_off+qa+1], qpos_in[qp_off+qa+2]);\n"
    << "    if (qb >= 0) xb += vec3(qpos_in[qp_off+qb], qpos_in[qp_off+qb+1], qpos_in[qp_off+qb+2]);\n"
    << "    vec3 dx = xa - xb; float L = length(dx);\n"
    << "    vec3 u = L > 1e-15f ? dx / L : vec3(0.0f);\n"
    << "    vec3 va = da >= 0 ? vec3(qvel_in[qv_off+da], qvel_in[qv_off+da+1], qvel_in[qv_off+da+2]) : vec3(0.0f);\n"
    << "    vec3 vb = db >= 0 ? vec3(qvel_in[qv_off+db], qvel_in[qv_off+db+1], qvel_in[qv_off+db+2]) : vec3(0.0f);\n"
    << "    float pos = L - fe_tab[tp+10], vel = dot(u, va - vb);\n"
    << "    float k_e, b_e, imp_e;\n"
    << "    efc_kbi(fe_tab[tp+11], fe_tab[tp+12], fe_tab[tp+13], fe_tab[tp+14], fe_tab[tp+15], fe_tab[tp+16], fe_tab[tp+17], pos, k_e, b_e, imp_e);\n"
    << "    float r_e = max(fe_tab[tp+18] * (1.0f - imp_e) / imp_e, MJMINVAL_CV);\n"
    << "    for (int di = 0; di < NV; di++) J(row, di) = 0.0f;\n"
    << "    if (da >= 0) { J(row, da) = u.x; J(row, da+1) = u.y; J(row, da+2) = u.z; }\n"
    << "    if (db >= 0) { J(row, db) = -u.x; J(row, db+1) = -u.y; J(row, db+2) = -u.z; }\n"
    << "    efc_D(row) = 1.0f / r_e;\n"
    << "    efc_aref(row) = -b_e * vel - k_e * imp_e * pos;\n"
    << "    efc_floss(row) = -1.0f;\n"
    << "}\n"
    << "barrier();\n";
  return o.str();
}

}  // namespace mjmlx::mkx_kernels
