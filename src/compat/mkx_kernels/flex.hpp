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
constexpr int IVS = 8;  // 補間flexの頂点表の1頂点あたりfloat数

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
    // 補間flex(trilinear/quadratic)。vbaseは頂点表(IVSfloat/頂点: セル,局所座標xyz,基準座標xyz,予備)、nbaseはノード表(FXV/ノード)、cellbaseはセル表
    int interp = 0, cx = 0, cy = 0, cz = 0, nnode = 0, nbase = 0, ncell = 0, cellbase = 0, cstride = 0;
    int npc() const { return (interp + 1) * (interp + 1) * (interp + 1); }
  };
  struct CPair {  // flexと衝突するgeom(拘束の係数はpair_propsに18float/ペアで持つ)
    int g = 0, f = 0, type = 0;
    float margin = 0, gap = 0, size[3] = {0, 0, 0};
  };
  std::vector<CPair> cpairs;
  std::vector<float> pair_props;  // solverのpair_props形式(batched.cppのbuild_solver_pair_propsと同じ18float)
  int fe_rows = 0;                // edge equalityの行数
  std::vector<float> fe_tab;      // 1行20float: [qa1,da1,p1xyz, qa2,da2,p2xyz, L0, solref2, solimp5, invweight, 予備]
  int slots = 4;  // 接触ごとに持つ(dof先頭,重み)の数。頂点4つで足りるが補間flexはセルのノード数(8/27)
  int con_x() const { return 2 * slots + 4; }  // 接触ごとの頂点情報: dof先頭xslots, 重みxslots, invweight(並進), 予備x3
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

inline void build_flex_contacts(const mjModel* m, FlexHost& h) {
  for(int f = 0; f < m->nflex; f++) {
    FlexHost::One& o = h.flex[f];
    const int ct = m->flex_contype[f], ca = m->flex_conaffinity[f];
    if((ct & ca) && !m->flex_rigid[f] && m->flex_selfcollide[f] != mjFLEXSELF_NONE)
      fprintf(stderr, "[mjmlx WARNING] flex %d: self-collision is not supported on GPU yet (ignored)\n", f);
    bool any = false;
    for(int g = 0; g < m->ngeom; g++) {
      if(!((m->geom_contype[g] & ca) || (ct & m->geom_conaffinity[g]))) continue;
      const int ty = m->geom_type[g];
      const bool ok = ty == mjGEOM_PLANE || ty == mjGEOM_SPHERE || ty == mjGEOM_CAPSULE || (ty == mjGEOM_BOX && o.dim == 2);
      if(!ok) throw std::runtime_error("flex: GPU supports flex contact only with plane/sphere/capsule(/box for dim=2) geoms");
      FlexHost::CPair c;
      c.g = g; c.f = f; c.type = ty;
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
    if(!any) continue;
    o.cbase = static_cast<int>(h.data.size());
    const int* elem = m->flex_elem + m->flex_elemdataadr[f];
    for(int e = 0; e < m->flex_elemnum[f]; e++) {
      if(o.dim == 3 && m->flex_elemlayer[m->flex_elemadr[f] + e] >= m->flex_activelayers[f]) continue;
      for(int v = 0; v <= o.dim; v++) h.data.push_back((float)elem[(o.dim + 1) * e + v]);
      o.ncelem++;
    }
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

// 補間flex(flexcomp dof=trilinear/quadratic, 体積モード)。頂点はセルのノード位置のLagrange補間、弾性はセルごとの密な剛性行列K(回転補正つき)。
// ノードbodyはworld直下のslide3本(ノード位置=body_pos+offset+qpos)か、world固定(ピン)のみ。形状補間のcell/局所座標はmju_cellLookupと同じ。
inline void build_flex_interp(const mjModel* m, FlexHost& h, FlexHost::One& o, int f, const mjData* d0) {
  const int order = m->flex_interp[f];
  if(order < 0) throw std::runtime_error("flex: shell-mode interpolated flex (dof=trilinear on dim=2 / interp<0) unsupported on GPU yet");
  if(order > 2) throw std::runtime_error("flex: interpolation order > 2 unsupported");
  if(m->flex_edgeequality[f] != 0) throw std::runtime_error("flex: edge/strain equality on interpolated flex unsupported on GPU yet");
  o.interp = order;
  o.cx = m->flex_cellnum[3 * f]; o.cy = m->flex_cellnum[3 * f + 1]; o.cz = m->flex_cellnum[3 * f + 2];
  const int NY = o.cy * order + 1, NZ = o.cz * order + 1, nnode = (o.cx * order + 1) * NY * NZ;
  if(nnode != m->flex_nodenum[f]) throw std::runtime_error("flex: interp node count mismatch");
  o.nnode = nnode;
  o.nvert = m->flex_vertnum[f];
  o.radius = (float)m->flex_radius[f];
  const int nadr = m->flex_nodeadr[f];
  // ノード表(FXV)
  o.nbase = static_cast<int>(h.data.size());
  for(int i = 0; i < nnode; i++) {
    const int b = m->flex_nodebodyid[nadr + i];
    const double* off = m->flex_node + 3 * (nadr + i);
    const double* ofs = m->flex_centered[f] ? nullptr : off;  // 中心化flexはbody原点がノード位置
    if(b == 0) {  // 固定ノード(ピン): 世界位置 = flex_node(中心化なら原点)
      const double* o3 = m->flex_centered[f] ? d0->xpos : off;
      h.data.insert(h.data.end(), {-1.f, -1.f, (float)o3[0], (float)o3[1], (float)o3[2], 0.f});
      continue;
    }
    bool ok = m->body_parentid[b] == 0 && m->body_jntnum[b] == 3 && std::abs(m->body_quat[4 * b] - 1) < 1e-9;
    const int j0 = m->body_jntadr[b];
    for(int k = 0; ok && k < 3; k++) {
      const int j = j0 + k;
      ok = m->jnt_type[j] == mjJNT_SLIDE && std::abs(m->jnt_axis[3 * j + k] - 1) < 1e-9 && m->jnt_qposadr[j] == m->jnt_qposadr[j0] + k && m->jnt_dofadr[j] == m->jnt_dofadr[j0] + k;
    }
    if(!ok) throw std::runtime_error("flex: interpolated flex node bodies must be world children with x/y/z slide joints (or world-fixed pins) on GPU");
    h.data.insert(h.data.end(), {(float)m->jnt_qposadr[j0], (float)m->jnt_dofadr[j0], (float)(m->body_pos[3 * b] + (ofs ? ofs[0] : 0)), (float)(m->body_pos[3 * b + 1] + (ofs ? ofs[1] : 0)), (float)(m->body_pos[3 * b + 2] + (ofs ? ofs[2] : 0)), (float)m->body_invweight0[2 * b]});
  }
  // 頂点表(IVS): [セル, 局所座標xyz, 基準座標xyz, 予備] (mju_cellLookup)
  o.vbase = static_cast<int>(h.data.size());
  const int cn[3] = {o.cx, o.cy, o.cz};
  for(int v = 0; v < o.nvert; v++) {
    const int g = m->flex_vertadr[f] + v;
    const double* c = m->flex_vert0 + 3 * g;
    int ci[3];
    for(int a = 0; a < 3; a++) ci[a] = std::max(0, std::min(cn[a] - 1, (int)std::floor(c[a] * cn[a])));
    const int cell = m->flex_vertcell[g];
    double loc[3];
    int cur = cell;
    if(cell >= 0 && cell != ci[0] * o.cy * o.cz + ci[1] * o.cz + ci[2]) {
      ci[2] = cell % o.cz; ci[1] = (cell / o.cz) % o.cy; ci[0] = cell / (o.cy * o.cz);
      for(int a = 0; a < 3; a++) loc[a] = std::min(std::max(c[a] * cn[a] - ci[a], -0.02), 1.02);
    } else {
      cur = ci[0] * o.cy * o.cz + ci[1] * o.cz + ci[2];
      for(int a = 0; a < 3; a++) loc[a] = std::min(std::max(c[a] * cn[a] - ci[a], 0.0), 1.0);
    }
    h.data.insert(h.data.end(), {(float)cur, (float)loc[0], (float)loc[1], (float)loc[2], (float)c[0], (float)c[1], (float)c[2], 0.f});
  }
  // セル表: [ノード番号(npe), 基準位置(3npe), dref(3), M0(9), K((3npe)^2)]。M0は基準位置での変形勾配(ほぼ単位行列)で、float32で変位が0なら回転も厳密に0にするために別に持つ。剛性0のセル(空)は飛ばす
  const int npe = o.npc(), n3 = 3 * npe;
  o.cstride = npe + n3 + 3 + 9 + n3 * n3;  // + 基準状態の変形勾配M0(9)
  o.cellbase = static_cast<int>(h.data.size());
  const int sadr = m->flex_stiffnessadr[f];
  if(sadr >= 0) {
    const mjtNum* K = m->flex_stiffness + sadr;
    const double* x0g = m->flex_node0 + 3 * nadr;
    for(int ci = 0; ci < o.cx; ci++) for(int cj = 0; cj < o.cy; cj++) for(int ck = 0; ck < o.cz; ck++) {
      const int fe = ci * o.cy * o.cz + cj * o.cz + ck;
      const mjtNum* ke = K + (size_t)fe * n3 * n3;
      if(ke[0] == 0) continue;
      std::vector<int> gi;
      for(int li = 0; li <= order; li++) for(int lj = 0; lj <= order; lj++) for(int lk = 0; lk <= order; lk++) gi.push_back(((ci * order + li) * NY + (cj * order + lj)) * NZ + ck * order + lk);
      for(int n = 0; n < npe; n++) h.data.push_back((float)gi[n]);
      for(int n = 0; n < npe; n++) for(int k = 0; k < 3; k++) h.data.push_back((float)x0g[3 * gi[n] + k]);
      double dref[3], M0[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
      for(int k = 0; k < 3; k++) { dref[k] = x0g[3 * gi[npe - 1] + k] - x0g[3 * gi[0] + k]; h.data.push_back((float)dref[k]); }
      auto phi = [&](double t, int i) { return order == 1 ? (i == 0 ? 1 - t : t) : (i == 0 ? 2 * t * t - 3 * t + 1 : i == 1 ? 4 * (t - t * t) : 2 * t * t - t); };
      auto dphi = [&](double t, int i) { return order == 1 ? (i == 0 ? -1.0 : 1.0) : (i == 0 ? 4 * t - 3 : i == 1 ? 4 * (1 - 2 * t) : 4 * t - 1); };
      for(int li = 0, id = 0; li <= order; li++) for(int lj = 0; lj <= order; lj++) for(int lk = 0; lk <= order; lk++, id++) {
        const double gr[3] = {dphi(.5, li) * phi(.5, lj) * phi(.5, lk), phi(.5, li) * dphi(.5, lj) * phi(.5, lk), phi(.5, li) * phi(.5, lj) * dphi(.5, lk)};
        for(int r = 0; r < 3; r++) for(int q = 0; q < 3; q++) M0[3 * r + q] += x0g[3 * gi[id] + r] * gr[q];
      }
      for(int r = 0; r < 3; r++) for(int q = 0; q < 3; q++) h.data.push_back((float)(dref[q] > 1e-15 ? M0[3 * r + q] / dref[q] : M0[3 * r + q]));
      for(size_t i = 0; i < (size_t)n3 * n3; i++) h.data.push_back((float)ke[i]);
      o.ncell++;
    }
  }
  o.damp = (float)m->flex_damping[f];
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
  if(m->opt.integrator != mjINT_EULER)
    throw std::runtime_error("flex: GPU backend supports integrator=Euler only for now");
  for(int f = 0; f < m->nflex; f++) {
    FlexHost::One o;
    o.dim = m->flex_dim[f];
    if(o.dim != 2 && o.dim != 3) throw std::runtime_error("flex: only dim=2/3 flex is supported on GPU (1D rods unsupported)");
    if(m->flex_plasticadr[f] >= 0) throw std::runtime_error("flex: plasticity unsupported on GPU yet");
    if(m->flex_interp[f] != 0) {
      build_flex_interp(m, h, o, f, d0);
      h.flex.push_back(o);
      continue;
    }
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
  for(const auto& o : h.flex) if(o.interp) h.slots = std::max(h.slots, o.npc());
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

// 補間flex共通のGLSL: 1次元形状関数と、Mueller et al.の回転抽出(mju_mat2Rotの反復部。停留点の180度反転処理は省略)
inline const char* const kInterpGlsl = R"GLSL(
float fi_phi(float s, int i, int ord) {
  if (ord == 1) return i == 0 ? 1.0 - s : s;
  return i == 0 ? 2.0*s*s - 3.0*s + 1.0 : (i == 1 ? 4.0*(s - s*s) : 2.0*s*s - s);
}
float fi_dphi(float s, int i, int ord) {
  if (ord == 1) return i == 0 ? -1.0 : 1.0;
  return i == 0 ? 4.0*s - 3.0 : (i == 1 ? 4.0*(1.0 - 2.0*s) : 4.0*s - 1.0);
}
mat3 fi_q2m(vec4 q) {
  float w = q.x, x = q.y, y = q.z, z = q.w;
  return mat3(1.0-2.0*(y*y+z*z), 2.0*(x*y+w*z), 2.0*(x*z-w*y),
              2.0*(x*y-w*z), 1.0-2.0*(x*x+z*z), 2.0*(y*z+w*x),
              2.0*(x*z+w*y), 2.0*(y*z-w*x), 1.0-2.0*(x*x+y*y));
}
mat3 fi_rot(float M[9]) {
  vec4 q = vec4(1.0, 0.0, 0.0, 0.0);
  vec3 cm0 = vec3(M[0], M[3], M[6]), cm1 = vec3(M[1], M[4], M[7]), cm2 = vec3(M[2], M[5], M[8]);
  for (int it = 0; it < 30; it++) {
    mat3 R = fi_q2m(q);
    vec3 om = cross(R[0], cm0) + cross(R[1], cm1) + cross(R[2], cm2);
    float tr = dot(R[0], cm0) + dot(R[1], cm1) + dot(R[2], cm2);
    om /= abs(tr) + 1e-15;
    float w = length(om);
    if (w < 1e-6) break;
    vec3 ax = om / w;
    float sh = sin(0.5*w), ch = cos(0.5*w);
    vec4 qr = vec4(ch, ax * sh);
    q = vec4(qr.x*q.x - qr.y*q.y - qr.z*q.z - qr.w*q.w,
             qr.x*q.y + qr.y*q.x + qr.z*q.w - qr.w*q.z,
             qr.x*q.z - qr.y*q.w + qr.z*q.x + qr.w*q.y,
             qr.x*q.w + qr.y*q.z - qr.z*q.y + qr.w*q.x);
    q = normalize(q);
  }
  return fi_q2m(q);
}
)GLSL";

// 補間flexの弾性力: セルごとに変形勾配から回転Rを求め(mju_mat2Rot)、f = R K (R^T x - x0 + damping R^T v) をノードのdofへ足す
inline void gen_interp_force(std::ostringstream& ss, const FlexHost::One& o) {
  using detail_flex::f;
  const int npe = o.npc(), n3 = 3 * npe, ord = o.interp;
  ss << "{\n"
     << "  for (int c = 0; c < " << o.ncell << "; c++) {\n"
     << "    int co = " << o.cellbase << " + c*" << o.cstride << ";\n"
     << "    int no[" << npe << "]; vec3 x[" << npe << "], vv[" << npe << "];\n"
     << "    for (int i = 0; i < " << npe << "; i++) { no[i] = " << o.nbase << " + " << FXV << "*int(fxc[co+i]); x[i] = fx_pos(b, no[i]); vv[i] = fx_vel(b, no[i]); }\n"
     << "    float M[9] = float[](0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0);\n"
     << "    vec3 u[" << npe << "], x0[" << npe << "];\n"
     << "    int id = 0;\n"
     << "    for (int i = 0; i <= " << ord << "; i++) for (int j = 0; j <= " << ord << "; j++) for (int k = 0; k <= " << ord << "; k++) {\n"
     << "      x0[id] = vec3(fxc[co+" << npe << "+3*id], fxc[co+" << npe << "+3*id+1], fxc[co+" << npe << "+3*id+2]);\n"
     << "      u[id] = x[id] - x0[id];\n"
     << "      vec3 g = vec3(fi_dphi(0.5,i," << ord << ")*fi_phi(0.5,j," << ord << ")*fi_phi(0.5,k," << ord << "), fi_phi(0.5,i," << ord << ")*fi_dphi(0.5,j," << ord << ")*fi_phi(0.5,k," << ord << "), fi_phi(0.5,i," << ord << ")*fi_phi(0.5,j," << ord << ")*fi_dphi(0.5,k," << ord << "));\n"
     << "      for (int r = 0; r < 3; r++) for (int q = 0; q < 3; q++) M[3*r+q] += u[id][r] * g[q];\n"
     << "      id++;\n"
     << "    }\n"
     // 変形勾配 = M0 + 変位の勾配(変位から作ると静止状態で回転が厳密に単位になる)
     << "    for (int q = 0; q < 3; q++) { float dr = fxc[co+" << npe + n3 << "+q]; for (int r = 0; r < 3; r++) M[3*r+q] = (dr > 1e-15 ? M[3*r+q] / dr : M[3*r+q]) + fxc[co+" << npe + n3 + 3 << "+3*r+q]; }\n"
     << "    mat3 R = fi_rot(M); mat3 RT = transpose(R);\n"
     << "    float g[" << n3 << "];\n"
     << "    for (int i = 0; i < " << npe << "; i++) {\n"
     << "      vec3 d = RT * u[i] + (RT * x0[i] - x0[i]) + " << f(o.damp) << " * (RT * vv[i]);\n"
     << "      g[3*i] = d.x; g[3*i+1] = d.y; g[3*i+2] = d.z;\n"
     << "    }\n"
     << "    int ko = co + " << npe + n3 + 12 << ";\n"
     << "    for (int i = 0; i < " << npe << "; i++) {\n"
     << "      vec3 fe = vec3(0.0);\n"
     << "      for (int a = 0; a < 3; a++) { float acc = 0.0; int row = ko + (3*i+a)*" << n3 << "; for (int k = 0; k < " << n3 << "; k++) acc += fxc[row+k] * g[k]; fe[a] = acc; }\n"
     << "      FXADD(no[i], R * fe);\n"
     << "    }\n"
     << "  }\n"
     << "}\n";
}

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
  bool any_interp = false;
  for(const auto& o : h.flex) any_interp |= o.interp != 0;
  if(any_interp) hdr << kInterpGlsl;
  ss << "uint b = gl_GlobalInvocationID.x;\n"
     << "uint NB = gl_NumWorkGroups.x * gl_WorkGroupSize.x;\n"
     << "for (uint i = 0u; i < NV; i++) qfrc_out[i*NB+b] = qfrc_in[i*NB+b];\n"
     // 頂点の世界力を自由度へ足す(固定頂点は捨てる)
     << "#define FXADD(o, F) { int da_ = int(fxc[o+1]); if (da_ >= 0) { vec3 F_ = (F); qfrc_out[uint(da_)*NB+b] += F_.x; qfrc_out[uint(da_+1)*NB+b] += F_.y; qfrc_out[uint(da_+2)*NB+b] += F_.z; } }\n";
  for(size_t fi = 0; fi < h.flex.size(); fi++) {
    const auto& o = h.flex[fi];
    if(o.interp) { if(o.ncell > 0) gen_interp_force(ss, o); continue; }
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

// flex x geom 接触(engine_collision_flex.cの移植)。rigidの接触バッファ(contact_data_in/count_in)の後ろへ、flexの接触を足して出力する。
// 出力: contact_data_out(AoS, 8float/接触, 末尾pair番号=nrigid+flexペア番号), contact_count_out, contact_overflow_out(入力+落とした数), fcon_out(接触ごとcon_x float: 頂点のdof先頭xslots, 重みxslots, invweight, 予備)
// 入力: geom_xpos(SoA ng*3 x B), geom_xmat(SoA ng*9 x B), qpos(AoS), fxc, 接触バッファ入力
inline mkx::fast::Kernel<> make_flex_collision_kernel(const FlexHost& h, int ng, int max_con, int nrigid) {
  using detail_flex::f;
  std::ostringstream hdr, ss;
  hdr << "#define NQ " << h.nq << "u\n#define NV " << h.nv << "u\n#define MAXCON " << max_con << "\n#define NG " << ng << "\n#define CX " << h.con_x() << "\n";
  std::string cglsl = R"GLSL(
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
  bool any_interp = false;
  for(const auto& o : h.flex) any_interp |= o.interp != 0;
  if(any_interp) {
    auto rep = [&](const std::string& from, const std::string& to) {
      const size_t q = cglsl.find(from);
      if(q == std::string::npos) throw std::logic_error("flex collision: GLSL replacement anchor not found");
      cglsl.replace(q, from.size(), to);
    };
    // 補間flexが無いモデルでは(slots=4)従来のGLSLをそのまま使う。ここは補間flexがある時だけ走る
    rep("    fcon_out[x+4+k] = ok ? w[k] : 0.0;\n", "    fcon_out[x+NS+k] = ok ? w[k] : 0.0;\n");
    rep("  fcon_out[x+8] = iw; fcon_out[x+9] = 0.0; fcon_out[x+10] = 0.0; fcon_out[x+11] = 0.0;\n",
        "  for (int k = 4; k < NS; k++) { fcon_out[x+k] = -1.0; fcon_out[x+NS+k] = 0.0; }\n  fcon_out[x+2*NS] = iw; fcon_out[x+2*NS+1] = 0.0; fcon_out[x+2*NS+2] = 0.0; fcon_out[x+2*NS+3] = 0.0;\n");
    std::ostringstream ig;
    hdr << "#define NS " << h.slots << "\n";
    ig << kInterpGlsl << "int fc_ifx = -1;\n";
    for(size_t fi = 0; fi < h.flex.size(); fi++) {
      const auto& o = h.flex[fi];
      if(!o.interp) continue;
      const int ord = o.interp, npc = o.npc(), NY = o.cy * ord + 1, NZ = o.cz * ord + 1;
      const auto f_str = [](int v) { return std::to_string(v) + ".0"; };
      const std::string n = std::to_string(fi);
      ig << "vec3 NX" << n << "[" << o.nnode << "];\n"
         // ノード番号とLagrange重みの列挙(セルci,cj,ckと局所座標l)
         << "void fi_basis" << n << "(int ci, int cj, int ck, vec3 l, out int nd[" << npc << "], out float wt[" << npc << "]) {\n"
         << "  float p0[" << ord + 1 << "], p1[" << ord + 1 << "], p2[" << ord + 1 << "];\n"
         << "  for (int i = 0; i <= " << ord << "; i++) { p0[i] = fi_phi(l.x, i, " << ord << "); p1[i] = fi_phi(l.y, i, " << ord << "); p2[i] = fi_phi(l.z, i, " << ord << "); }\n"
         << "  int id = 0;\n"
         << "  for (int i = 0; i <= " << ord << "; i++) for (int j = 0; j <= " << ord << "; j++) for (int k = 0; k <= " << ord << "; k++) {\n"
         << "    nd[id] = ((ci*" << ord << "+i)*" << NY << " + (cj*" << ord << "+j))*" << NZ << " + ck*" << ord << "+k; wt[id] = p0[i]*p1[j]*p2[k]; id++;\n"
         << "  }\n}\n"
         << "vec3 fi_vpos" << n << "(int vo) {\n"
         << "  int cell = int(fxc[vo]);\n"
         << "  int ck = cell % " << o.cz << ", cj = (cell / " << o.cz << ") % " << o.cy << ", ci = cell / " << o.cy * o.cz << ";\n"
         << "  int nd[" << npc << "]; float wt[" << npc << "];\n"
         << "  fi_basis" << n << "(ci, cj, ck, vec3(fxc[vo+1], fxc[vo+2], fxc[vo+3]), nd, wt);\n"
         << "  vec3 p = vec3(0.0);\n"
         << "  for (int i = 0; i < " << npc << "; i++) p += wt[i] * NX" << n << "[nd[i]];\n"
         << "  return p;\n}\n"
         // 接触点の基準座標(頂点の基準座標の重み付き和)から自然なセルのノード重みを出して接触を書く(mj_flexInterpWeights)
         << "void fi_push" << n << "(vec3 p, vec3 nrm, float d, vec3 coord) {\n"
         << "  if (fc_ncon >= MAXCON) { fc_drop++; return; }\n"
         << "  int i = fc_co + fc_ncon * 8, x = fc_xo + fc_ncon * CX;\n"
         << "  contact_data_out[i] = p.x; contact_data_out[i+1] = p.y; contact_data_out[i+2] = p.z;\n"
         << "  contact_data_out[i+3] = nrm.x; contact_data_out[i+4] = nrm.y; contact_data_out[i+5] = nrm.z;\n"
         << "  contact_data_out[i+6] = d; contact_data_out[i+7] = float(fc_pair);\n"
         << "  int ci = clamp(int(floor(coord.x*" << f_str(o.cx) << ")), 0, " << o.cx - 1 << "), cj = clamp(int(floor(coord.y*" << f_str(o.cy) << ")), 0, " << o.cy - 1 << "), ck = clamp(int(floor(coord.z*" << f_str(o.cz) << ")), 0, " << o.cz - 1 << ");\n"
         << "  vec3 l = clamp(coord * vec3(" << f_str(o.cx) << "," << f_str(o.cy) << "," << f_str(o.cz) << ") - vec3(float(ci), float(cj), float(ck)), 0.0, 1.0);\n"
         << "  int nd[" << npc << "]; float wt[" << npc << "];\n"
         << "  fi_basis" << n << "(ci, cj, ck, l, nd, wt);\n"
         << "  float iw = 0.0;\n"
         << "  for (int k = 0; k < NS; k++) {\n"
         << "    bool ok = k < " << npc << " && wt[min(k, " << npc - 1 << ")] != 0.0;\n"
         << "    int no = " << o.nbase << " + " << FXV << "*nd[min(k, " << npc - 1 << ")];\n"
         << "    ok = ok && fxc[no+1] >= 0.0;\n"
         << "    fcon_out[x+k] = ok ? fxc[no+1] : -1.0;\n"
         << "    fcon_out[x+NS+k] = ok ? wt[min(k, " << npc - 1 << ")] : 0.0;\n"
         << "    if (ok) iw += wt[min(k, " << npc - 1 << ")] * fxc[no+5];\n"
         << "  }\n"
         << "  fcon_out[x+2*NS] = iw; fcon_out[x+2*NS+1] = 0.0; fcon_out[x+2*NS+2] = 0.0; fcon_out[x+2*NS+3] = 0.0;\n"
         << "  fc_ncon++;\n}\n";
    }
    ig << "void fc_push_elem_i(vec3 p, vec3 n, float d) {\n"
       << "  vec4 w = fc_weights(p);\n"
       << "  vec3 coord = vec3(0.0);\n"
       << "  for (int i = 0; i < 4; i++) if (fc_vo[i] >= 0) coord += w[i] * vec3(fxc[fc_vo[i]+4], fxc[fc_vo[i]+5], fxc[fc_vo[i]+6]);\n";
    for(size_t fi = 0; fi < h.flex.size(); fi++)
      if(h.flex[fi].interp) ig << "  if (fc_ifx == " << fi << ") fi_push" << fi << "(p, n, d, coord);\n";
    ig << "}\n";
    // fc_weights/fc_push_elemの後ろ(fc_push_elemを差し替え)
    rep("void fc_push_elem(vec3 p, vec3 n, float d) { fc_push(p, n, d, fc_vo, fc_weights(p)); }\n",
        ig.str() + "void fc_push_elem(vec3 p, vec3 n, float d) { if (fc_ifx >= 0) fc_push_elem_i(p, n, d); else fc_push(p, n, d, fc_vo, fc_weights(p)); }\n");
  }
  hdr << cglsl;

  ss << "uint b = gl_GlobalInvocationID.x;\n"
     << "uint NB = gl_NumWorkGroups.x * gl_WorkGroupSize.x;\n"
     << "int ncon0 = int(contact_count_in[b]);\n"
     << "fc_co = int(b) * MAXCON * 8; fc_xo = int(b) * MAXCON * CX;\n"
     << "for (int i = 0; i < ncon0 * 8; i++) contact_data_out[fc_co + i] = contact_data_in[fc_co + i];\n"
     << "fc_ncon = ncon0; fc_drop = 0;\n";
  for(size_t fi = 0; fi < h.flex.size(); fi++)  // 補間flexのノード世界位置(頂点位置の補間元)
    if(h.flex[fi].interp) ss << "for (int n_ = 0; n_ < " << h.flex[fi].nnode << "; n_++) NX" << fi << "[n_] = fx_pos(b, " << h.flex[fi].nbase << " + " << FXV << "*n_);\n";
  for(size_t pi = 0; pi < h.cpairs.size(); pi++) {
    const auto& c = h.cpairs[pi];
    const auto& o = h.flex[c.f];
    const std::string g = std::to_string(c.g);
    const std::string vp = o.interp ? "fi_vpos" + std::to_string(c.f) : "fx_pos";  // 頂点の世界位置(補間flexはノードから補間)
    const int vst = o.interp ? IVS : FXV;
    ss << "{\n"
       << "  fc_pair = " << (nrigid + (int)pi) << "; fc_dim = " << o.dim << ";\n";
    if(any_interp) ss << "  fc_ifx = " << (o.interp ? c.f : -1) << ";\n";
    ss << ""
       << "  vec3 gp = vec3(geom_xpos[" << 3 * c.g << "u*NB+b], geom_xpos[" << 3 * c.g + 1 << "u*NB+b], geom_xpos[" << 3 * c.g + 2 << "u*NB+b]);\n"
       << "  float xm[9]; for (uint k = 0u; k < 9u; k++) xm[k] = geom_xmat[(" << 9 * c.g << "u+k)*NB+b];\n"
       << "  mat3 R = mat3(xm[0], xm[3], xm[6], xm[1], xm[4], xm[7], xm[2], xm[5], xm[8]);\n"
       << "  float M = " << f(c.margin + c.gap) << ";\n";
    ss << "  float rt_ = RT" << c.f << ";\n";
    if(c.type == mjGEOM_PLANE) {
      ss << "  vec3 nrm = R[2];\n"
         << "  for (int i = 0; i < " << o.nvert << "; i++) {\n"
         << "    int vo = " << o.vbase << " + " << vst << "*i;\n"
         << "    vec3 v = " << vp << "(" << (o.interp ? "" : "b, ") << "vo);\n"
         << "    float dist = dot(v - gp, nrm);\n"
         << "    if (dist > M + rt_) continue;\n"
         << "    float d = dist - rt_;\n";
      if(o.interp) ss << "    fi_push" << c.f << "(v + nrm * (-d * 0.5 - rt_), nrm, d, vec3(fxc[vo+4], fxc[vo+5], fxc[vo+6]));\n";
      else ss << "    fc_push(v + nrm * (-d * 0.5 - rt_), nrm, d, ivec4(vo, -1, -1, -1), vec4(1.0, 0.0, 0.0, 0.0));\n";
      ss << "  }\n";
    } else {
      const int nv1 = o.dim + 1;
      ss << "  for (int t = 0; t < " << o.ncelem << "; t++) {\n"
         << "    int eo = " << o.cbase << " + t*" << nv1 << ";\n"
         << "    fc_vo = ivec4(-1);\n"
         << "    for (int i = 0; i < " << nv1 << "; i++) { fc_vo[i] = " << o.vbase << " + " << vst << "*int(fxc[eo+i]); fc_X[i] = " << vp << "(" << (o.interp ? "" : "b, ") << "fc_vo[i]); }\n";
      if(o.dim == 2) {
        const std::string sz = "vec3(" + f(c.size[0]) + "," + f(c.size[1]) + "," + f(c.size[2]) + ")";
        if(c.type == mjGEOM_SPHERE) ss << "    fc_sph_tri(gp, " << f(c.size[0]) << ", fc_X[0], fc_X[1], fc_X[2], rt_, M);\n";
        else if(c.type == mjGEOM_BOX) ss << "    fc_box_tri(gp, R, " << sz << ", fc_X[0], fc_X[1], fc_X[2], rt_, M);\n";
        else ss << "    fc_cap_tri(gp, R[2], " << f(c.size[0]) << ", " << f(c.size[1]) << ", fc_X[0], fc_X[1], fc_X[2], rt_, M);\n";
      } else {
        const std::string len = c.type == mjGEOM_CAPSULE ? f(c.size[1]) : "0.0";
        ss << "    fc_cap_tet(gp - R[2] * " << len << ", gp + R[2] * " << len << ", " << f(c.size[0]) << ", rt_, M);\n";
      }
      ss << "  }\n";
    }
    ss << "}\n";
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
