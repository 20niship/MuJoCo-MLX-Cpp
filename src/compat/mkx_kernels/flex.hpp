#pragma once
// MuJoCo 4.0.1 mj_flexPassiveStretch / mj_flexPassiveBend の移植(world直下の頂点body+slide3本のfull-DOF 2D/3D flexのみ)。flexが無いモデルでは何も生成しない。
// ponytail: 1スレッド=1envで要素を直列に回す。要素が数千を超えるなら要素並列(atomic加算)にする。

#include <array>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <mujoco/mujoco.h>

#include <mkx/ops/fast_kernel.hpp>

namespace mjmlx::mkx_kernels {

struct FlexHost {
  bool on = false;
  float dt = 0;
  int nq = 0, nv = 0;
  std::vector<float> data;  // 定数バッファ(float): 頂点表 -> 要素表 -> 曲げ表 をflexごとに続けて並べる
  struct One {
    int dim = 2, nvert = 0, nelem = 0, nbend = 0;
    int vbase = 0, ebase = 0, bbase = 0;  // dataへのオフセット
    int estride = 0;
    float kd = 0, damp = 0;  // 伸びのRayleigh減衰 = damping/dt、曲げの減衰 = damping
    bool stretch = false;
  };
  std::vector<One> flex;
};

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
    o.vbase = static_cast<int>(h.data.size());
    // 頂点表: [qpos先頭(-1=固定), dof先頭, 基準位置xyz]
    for(int i = 0; i < o.nvert; i++) {
      const int b = m->flex_vertbodyid[vadr + i];
      if(b == 0) {
        const mjtNum* p = d0->flexvert_xpos + 3 * (vadr + i);
        h.data.insert(h.data.end(), {-1.f, -1.f, (float)p[0], (float)p[1], (float)p[2]});
        continue;
      }
      bool ok = m->body_parentid[b] == 0 && m->body_jntnum[b] == 3 && std::abs(m->body_quat[4 * b] - 1) < 1e-9;
      const int j0 = m->body_jntadr[b];
      for(int k = 0; ok && k < 3; k++) {
        const int j = j0 + k;
        ok = m->jnt_type[j] == mjJNT_SLIDE && std::abs(m->jnt_axis[3 * j + k] - 1) < 1e-9 && m->jnt_qposadr[j] == m->jnt_qposadr[j0] + k && m->jnt_dofadr[j] == m->jnt_dofadr[j0] + k;
      }
      if(!ok) throw std::runtime_error("flex: vertex bodies must be world children with x/y/z slide joints (flex attached to moving bodies unsupported on GPU yet)");
      h.data.insert(h.data.end(), {(float)m->jnt_qposadr[j0], (float)m->jnt_dofadr[j0], (float)m->body_pos[3 * b], (float)m->body_pos[3 * b + 1], (float)m->body_pos[3 * b + 2]});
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
         << "    for (int i = 0; i < " << nv1 << "; i++) { vo[i] = " << o.vbase << " + 5*int(fxc[eo+i]); x[i] = fx_pos(b, vo[i]); vv[i] = fx_vel(b, vo[i]); }\n"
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
         << "    for (int i = 0; i < 4; i++) { vo[i] = " << o.vbase << " + 5*int(fxc[bo+i]); x[i] = fx_pos(b, vo[i]); vv[i] = fx_vel(b, vo[i]); }\n"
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

}  // namespace mjmlx::mkx_kernels
