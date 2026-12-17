#pragma once
// Vendored from 20niship/mlx-cross-platform tests/mujoco/euler.hpp at commit 3202339e12231f3a68f9ee67e0b6085a33c52286.

#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <mkx/ops/fast_kernel.hpp>

#include "rand_flags.hpp"

// MuJoCo-MLX-Cpp make_euler_source(nv<=80版)の逐語GLSL移植: 質量行列をコレスキー分解してqacc=solve(qM,qfrc)、半陰的Euler積分でqvel/qposを更新。joint種別ごとの更新式はホスト側ループでGLSLソースへ展開(モデルごとにソース自体が変わる)。GLSLは配列初期化子がfloat[](...)構文限定な点に注意。

namespace mjmlx::mkx_kernels {

// GLSLの浮動小数点リテラルは小数点が必須("0f"は不正、"0.0f"が必要)なため整形する。
inline std::string euler_fmt_float(float x) {
  std::ostringstream ss;
  ss << x;
  std::string s = ss.str();
  if(s.find('.') == std::string::npos && s.find('e') == std::string::npos) s += ".0";
  return s;
}

// qacc[]からqvel/qposを積分するコード(qacc, qvel_in, qpos_in, voff, qoffが定義済みの前提)。コレスキー版とqacc直接版で共有する。
inline void emit_euler_integrate(std::ostringstream& ss, int n, int nq, float dt, const std::vector<int>& simple_qa, const std::vector<int>& simple_da, const std::vector<std::pair<int, int>>& free_joints, const std::vector<std::pair<int, int>>& ball_joints, bool rk4 = false) {
  // rk4: qaccは重み付き平均加速度、vdir_in[voff+i]は重み付き平均速度。qposはqvelではなくvdirで進める(mj_integratePos)。Eulerでは新しいqvelで進める(従来通り)。
  const std::string pv = rk4 ? "pvel" : "new_qvel";
  std::string dt_str = euler_fmt_float(dt);
  ss
     << "float new_qvel[" << n << "];\n"
     << "for (uint i = 0u; i < n; i++) {\n"
     << "  float v = qvel_in[voff+i] + qacc[i] * " << dt_str << "f;\n"
     << "  new_qvel[i] = clamp(v, -1e4f, 1e4f);\n"
     << "}\n"

     ;
  if(rk4) ss << "float pvel[" << n << "];\nfor (uint i = 0u; i < n; i++) pvel[i] = vdir_in[i];\n";
  ss << "float new_qpos[" << nq << "];\n";

  std::set<int> touched;
  for(int qa : simple_qa) touched.insert(qa);
  for(auto& [qa, da] : free_joints) {
    (void)da;
    for(int i = 0; i < 7; i++) touched.insert(qa + i);
  }
  for(auto& [qa, da] : ball_joints) {
    (void)da;
    for(int i = 0; i < 4; i++) touched.insert(qa + i);
  }
  for(int i = 0; i < nq; i++) {
    if(touched.find(i) == touched.end()) ss << "new_qpos[" << i << "] = qpos_in[qoff + " << i << "];\n";
  }

  for(size_t i = 0; i < simple_qa.size(); i++) {
    ss << "new_qpos[" << simple_qa[i] << "] = qpos_in[qoff + " << simple_qa[i] << "] + " << dt << "f * " << pv << "[" << simple_da[i] << "];\n";
  }

  for(auto& [qa, da] : free_joints) {
    ss << "new_qpos[" << qa << "] = qpos_in[qoff+" << qa << "] + " << dt_str << "f * " << pv << "[" << da << "];\n"
       << "new_qpos[" << qa + 1 << "] = qpos_in[qoff+" << qa + 1 << "] + " << dt_str << "f * " << pv << "[" << da + 1 << "];\n"
       << "new_qpos[" << qa + 2 << "] = qpos_in[qoff+" << qa + 2 << "] + " << dt_str << "f * " << pv << "[" << da + 2 << "];\n"
       << "{\n"
       << "  float w[3] = float[](" << pv << "[" << da + 3 << "], " << pv << "[" << da + 4 << "], " << pv << "[" << da + 5 << "]);\n"
       << "  float wnorm = sqrt(w[0]*w[0]+w[1]*w[1]+w[2]*w[2]);\n"
       << "  float angle = " << dt_str << "f * wnorm;\n"
       << "  float ha = angle * 0.5f;\n"
       << "  float sinha = (wnorm > 1e-12f) ? sin(ha)/wnorm : 0.5f*" << dt_str << "f;\n"
       << "  float cosha = cos(ha);\n"
       << "  float dq0=cosha, dq1=sinha*w[0], dq2=sinha*w[1], dq3=sinha*w[2];\n"
       << "  float q0=qpos_in[qoff+" << qa + 3 << "], q1=qpos_in[qoff+" << qa + 4 << "];\n"
       << "  float q2=qpos_in[qoff+" << qa + 5 << "], q3=qpos_in[qoff+" << qa + 6 << "];\n"
       << "  float nq0=q0*dq0-q1*dq1-q2*dq2-q3*dq3;\n"
       << "  float nq1=q0*dq1+q1*dq0+q2*dq3-q3*dq2;\n"
       << "  float nq2=q0*dq2-q1*dq3+q2*dq0+q3*dq1;\n"
       << "  float nq3=q0*dq3+q1*dq2-q2*dq1+q3*dq0;\n"
       << "  float qn=sqrt(nq0*nq0+nq1*nq1+nq2*nq2+nq3*nq3);\n"
       << "  float inv_qn=(qn>1e-12f)?1.0f/qn:1.0f;\n"
       << "  new_qpos[" << qa + 3 << "]=nq0*inv_qn;\n"
       << "  new_qpos[" << qa + 4 << "]=nq1*inv_qn;\n"
       << "  new_qpos[" << qa + 5 << "]=nq2*inv_qn;\n"
       << "  new_qpos[" << qa + 6 << "]=nq3*inv_qn;\n"
       << "}\n";
  }

  for(auto& [qa, da] : ball_joints) {
    ss << "{\n"
       << "  float w[3] = float[](" << pv << "[" << da << "], " << pv << "[" << da + 1 << "], " << pv << "[" << da + 2 << "]);\n"
       << "  float wnorm = sqrt(w[0]*w[0]+w[1]*w[1]+w[2]*w[2]);\n"
       << "  float angle = " << dt_str << "f * wnorm;\n"
       << "  float ha = angle * 0.5f;\n"
       << "  float sinha = (wnorm > 1e-12f) ? sin(ha)/wnorm : 0.5f*" << dt_str << "f;\n"
       << "  float cosha = cos(ha);\n"
       << "  float dq0=cosha, dq1=sinha*w[0], dq2=sinha*w[1], dq3=sinha*w[2];\n"
       << "  float q0=qpos_in[qoff+" << qa << "], q1=qpos_in[qoff+" << qa + 1 << "];\n"
       << "  float q2=qpos_in[qoff+" << qa + 2 << "], q3=qpos_in[qoff+" << qa + 3 << "];\n"
       << "  float nq0=q0*dq0-q1*dq1-q2*dq2-q3*dq3;\n"
       << "  float nq1=q0*dq1+q1*dq0+q2*dq3-q3*dq2;\n"
       << "  float nq2=q0*dq2-q1*dq3+q2*dq0+q3*dq1;\n"
       << "  float nq3=q0*dq3+q1*dq2-q2*dq1+q3*dq0;\n"
       << "  float qn=sqrt(nq0*nq0+nq1*nq1+nq2*nq2+nq3*nq3);\n"
       << "  float inv_qn=(qn>1e-12f)?1.0f/qn:1.0f;\n"
       << "  new_qpos[" << qa << "]=nq0*inv_qn;\n"
       << "  new_qpos[" << qa + 1 << "]=nq1*inv_qn;\n"
       << "  new_qpos[" << qa + 2 << "]=nq2*inv_qn;\n"
       << "  new_qpos[" << qa + 3 << "]=nq3*inv_qn;\n"
       << "}\n";
  }

  if(rk4) {
    // RKMK(MuJoCo 4.0): 後続段が位置速度として読む値は、ball/free関節の角速度をdexp^{-1}_{-h*vdir}で写したもの(qvel_outは素の段速度のまま)
    ss << "for (uint i = 0u; i < n; i++) vcorr_out[voff+i] = new_qvel[i];\n";
    std::vector<int> angdofs;
    for(auto& [qa, da] : free_joints) { (void)qa; angdofs.push_back(da + 3); }
    for(auto& [qa, da] : ball_joints) { (void)qa; angdofs.push_back(da); }
    for(int da : angdofs) {
      ss << "{\n"
         << "  vec3 r = " << dt_str << "f * vec3(pvel[" << da << "], pvel[" << da + 1 << "], pvel[" << da + 2 << "]);\n"
         << "  vec3 vel = vec3(new_qvel[" << da << "], new_qvel[" << da + 1 << "], new_qvel[" << da + 2 << "]);\n"
         << "  float xx = dot(r, r);\n"
         << "  if (xx > 9.8696044f) { float x = sqrt(xx); r *= (x - 6.2831853f * floor(x / 6.2831853f + 0.5f)) / x; xx = dot(r, r); }\n"
         << "  float bc;\n"
         << "  if (xx < 3.0625f) {\n"
         << "    const float k[9] = float[](0.0833333358f, 0.00138884981f, 3.32480922e-05f, 4.57548566e-07f, 4.23758962e-07f, -2.48791736e-07f, 8.78585737e-08f, -1.64186869e-08f, 1.26339661e-09f);\n"
         << "    bc = k[8];\n"
         << "    for (int q = 7; q >= 0; q--) bc = k[q] + xx * bc;\n"
         << "  } else { float x = sqrt(xx); bc = (1.0f - 0.5f * x / tan(0.5f * x)) / xx; }\n"
         << "  vec3 rxv = cross(r, vel);\n"
         << "  vec3 res = vel + 0.5f * rxv + bc * cross(r, rxv);\n"
         << "  vcorr_out[voff+" << da << "] = res.x; vcorr_out[voff+" << da + 1 << "] = res.y; vcorr_out[voff+" << da + 2 << "] = res.z;\n"
         << "}\n";
    }
  }
  ss << "for (uint i = 0u; i < " << nq << "u; i++) qpos_out[qoff+i] = new_qpos[i];\n"
     << "for (uint i = 0u; i < n; i++) qvel_out[voff+i] = new_qvel[i];\n"
     << "for (uint i = 0u; i < n; i++) qacc_out[voff+i] = qacc[i];\n";

}

// implicit/implicitfastで D=d(qfrc_smooth)/d(qvel) が対角(関節dampingとJOINT transmissionのactuator)だけで表せない分。対角分は従来どおりdof_damping値に畳み込む。
// A = M - h*D に足すのは tendon t について h*c*J_t J_t^T (c = c0 + sum k*ctrl[ai]。c0にはtendon damperとactuatorのbias_velを含む)、および対角への h*sum k*ctrl[ai](gain2のJOINT actuator)。
// tendonのヤコビアンJ_tはforwardカーネルが出すten_out(SoA、[length, velocity, J(nv)] x nten)から読む。内容はモデルで固定なので生成時にGLSLへ展開する(実行時の分岐なし)。
struct ImplicitDense {
  struct Ten {
    int t = 0;
    float c0 = 0.0f;
    std::vector<std::pair<int, float>> ck;  // (actuator, k)
    std::vector<int> dofs;                  // J_tの非零になりうるdof(固定tendon)。空なら全dof(空間tendon)
  };
  struct Diag {
    int dof = 0;
    std::vector<std::pair<int, float>> ck;
  };
  std::vector<Ten> tens;
  std::vector<Diag> diags;
  int nu = 0, nten = 0;
  std::vector<float> ctrl_lo, ctrl_hi;  // (nu) ctrllimitedなら範囲、そうでなければ+-inf相当(clampを出さない)
  std::vector<char> ctrl_limited;       // (nu)
  bool empty() const { return tens.empty() && diags.empty(); }
  bool uses_ctrl() const {
    for(auto& t : tens) if(!t.ck.empty()) return true;
    for(auto& d : diags) if(!d.ck.empty()) return true;
    return false;
  }
  bool uses_ten() const { return !tens.empty(); }
};

// Aの下三角(i>=j)へ加算するGLSL。acc(i,j)は添字式(文字列)からAの要素のGLSL式を返す。qvelの陰的項はコレスキーが下三角しか読まないので下三角だけ更新する。
template <class Acc>
inline void emit_implicit_dense(std::ostringstream& ss, const ImplicitDense& dd, int n, float dt, Acc acc) {
  const std::string h = euler_fmt_float(dt) + "f";
  auto ctrl = [&](int ai) {
    std::string u = "ctrl_in[batch_idx*" + std::to_string(dd.nu) + "u+" + std::to_string(ai) + "u]";
    if(dd.ctrl_limited[static_cast<size_t>(ai)]) u = "clamp(" + u + ", " + euler_fmt_float(dd.ctrl_lo[static_cast<size_t>(ai)]) + "f, " + euler_fmt_float(dd.ctrl_hi[static_cast<size_t>(ai)]) + "f)";
    return u;
  };
  auto coef = [&](float c0, const std::vector<std::pair<int, float>>& ck) {
    std::string c = euler_fmt_float(c0) + "f";
    for(auto& [ai, k] : ck) c += " + " + euler_fmt_float(k) + "f*" + ctrl(ai);
    return c;
  };
  for(auto& d : dd.diags) ss << acc(std::to_string(d.dof), std::to_string(d.dof)) << " += " << h << " * (" << coef(0.0f, d.ck) << ");\n";
  const int row = n + 2;  // tendon_row_floats(nv)
  for(auto& t : dd.tens) {
    ss << "{\n"
       << "  float hc = " << h << " * (" << coef(t.c0, t.ck) << ");\n";
    const std::string base = std::to_string(t.t * row + 2);
    if(!t.dofs.empty()) {
      for(int i : t.dofs) ss << "  float jt" << i << " = hc * ten_in[uint(" << base << "+" << i << ")*NBATCH+batch_idx];\n";
      for(int i : t.dofs)
        for(int j : t.dofs)
          if(j <= i) ss << "  " << acc(std::to_string(i), std::to_string(j)) << " += jt" << i << " * ten_in[uint(" << base << "+" << j << ")*NBATCH+batch_idx];\n";
    } else {
      ss << "  float jt[" << n << "];\n"
         << "  for (uint d = 0u; d < n; d++) jt[d] = ten_in[(uint(" << base << ") + d)*NBATCH+batch_idx];\n"
         << "  for (uint i = 0u; i < n; i++) for (uint j = 0u; j <= i; j++) " << acc("i", "j") << " += hc * jt[i] * jt[j];\n";
    }
    ss << "}\n";
  }
}

inline mkx::fast::Kernel<> make_euler_kernel(int nv, int nq, float dt, const std::vector<int>& simple_qa, const std::vector<int>& simple_da, const std::vector<std::pair<int, int>>& free_joints, const std::vector<std::pair<int, int>>& ball_joints, const std::vector<float>& dof_damping_vals, const std::vector<float>* damp_joint = nullptr, const ImplicitDense* dd = nullptr) {
  int n              = nv;
  std::string dt_str = euler_fmt_float(dt);
  std::ostringstream ss;

  ss << "uint batch_idx = gl_GlobalInvocationID.x;\n"
     << "uint NBATCH = gl_NumWorkGroups.x * gl_WorkGroupSize.x;\n"
     << "const uint n = " << n << "u;\n"
     << "uint moff = batch_idx * n * n;\n"
     << "uint voff = batch_idx * n;\n"
     << "uint qoff = batch_idx * " << nq << "u;\n"

     << "float a[" << n << " * " << n << "];\n"
     << "for (uint i = 0u; i < n * n; i++) a[i] = qM[uint(i)*NBATCH+batch_idx];\n";

  if(!damp_joint) for(int i = 0; i < nv; i++) {
    if(dof_damping_vals[static_cast<size_t>(i)] != 0.0f) {
      ss << "a[" << i * n + i << "] += " << dt_str << "f * " << euler_fmt_float(dof_damping_vals[static_cast<size_t>(i)]) << "f;\n";
    }
  }
  // damping倍率をenv別にする場合(damp_joint!=null)は、dof_damping_valsのうち関節damping分(damp_joint)だけにdamp_scale[i*NBATCH+env]を掛ける(actuator速度項などの残りは倍率なし)。
  if(damp_joint) {
    for(int i = 0; i < nv; i++) {
      float rest = dof_damping_vals[static_cast<size_t>(i)] - (*damp_joint)[static_cast<size_t>(i)];
      if((*damp_joint)[static_cast<size_t>(i)] != 0.0f)
        ss << "a[" << i * n + i << "] += " << dt_str << "f * " << euler_fmt_float((*damp_joint)[static_cast<size_t>(i)]) << "f * damp_scale[uint(" << i << ")*NBATCH+batch_idx];\n";
      if(rest != 0.0f) ss << "a[" << i * n + i << "] += " << dt_str << "f * " << euler_fmt_float(rest) << "f;\n";
    }
  }
  if(dd && !dd->empty()) emit_implicit_dense(ss, *dd, n, dt, [&](const std::string& i, const std::string& j) { return "a[(" + i + ")*" + std::to_string(n) + "u+(" + j + ")]"; });
  for(int i = 0; i < n; i++) ss << "a[" << i * n + i << "] += 1e-6f;\n";

  ss << "float rhs[" << n << "];\n"
     << "for (uint i = 0u; i < n; i++) rhs[i] = qfrc_smooth[uint(i)*NBATCH+batch_idx] + qfrc_constraint[voff+i];\n"

     << "float l[" << n << " * " << n << "];\n"
     << "for (uint i = 0u; i < n * n; i++) l[i] = 0.0f;\n"
     << "for (uint j = 0u; j < n; j++) {\n"
     << "  float s = 0.0f;\n"
     << "  for (uint k = 0u; k < j; k++) s += l[j*n+k]*l[j*n+k];\n"
     << "  float diagv = a[j*n+j] - s;\n"
     << "  l[j*n+j] = sqrt(max(diagv, 1e-6f));\n"
     << "  for (uint i = j+1u; i < n; i++) {\n"
     << "    float s2 = 0.0f;\n"
     << "    for (uint k = 0u; k < j; k++) s2 += l[i*n+k]*l[j*n+k];\n"
     << "    l[i*n+j] = (a[i*n+j] - s2) / l[j*n+j];\n"
     << "  }\n"
     << "}\n"

     << "float y[" << n << "];\n"
     << "for (uint i = 0u; i < n; i++) {\n"
     << "  float s = 0.0f;\n"
     << "  for (uint k = 0u; k < i; k++) s += l[i*n+k]*y[k];\n"
     << "  y[i] = (rhs[i] - s) / l[i*n+i];\n"
     << "}\n"

     << "float qacc[" << n << "];\n"
     << "for (int i = " << (n - 1) << "; i >= 0; i--) {\n"
     << "  float s = 0.0f;\n"
     << "  for (uint k = uint(i)+1u; k < n; k++) s += l[k*n+uint(i)]*qacc[k];\n"
     << "  qacc[i] = (y[i] - s) / l[i*n+i];\n"
     << "}\n";

  emit_euler_integrate(ss, n, nq, dt, simple_qa, simple_da, free_joints, ball_joints);
  std::vector<std::string> in_names = {"qM", "qfrc_smooth", "qfrc_constraint", "qvel_in", "qpos_in"};
  if(damp_joint) in_names.push_back("damp_scale");
  if(dd && dd->uses_ten()) in_names.push_back("ten_in");
  if(dd && dd->uses_ctrl()) in_names.push_back("ctrl_in");
  return mkx::fast::compute_kernel("mjmlx_euler", in_names, {"qpos_out", "qvel_out", "qacc_out"}, ss.str(), "");
}

// solverが求めたqacc(SoA、成分*B+env)をそのまま積分する。質量行列のコレスキー分解をやり直さないので、nv=18で約390us -> 数十usになる。
// solverのqaccはNewtonの収束許容(MJMLX_NTOL)まで精度が出ており、陰的なdamping/actuator速度項が無い(コレスキー版が M だけを使う)場合に限り同じ式になる。
inline mkx::fast::Kernel<> make_euler_from_qacc_kernel(int nv, int nq, float dt, const std::vector<int>& simple_qa, const std::vector<int>& simple_da, const std::vector<std::pair<int, int>>& free_joints, const std::vector<std::pair<int, int>>& ball_joints) {
  std::ostringstream ss;
  ss << "uint batch_idx = gl_GlobalInvocationID.x;\n"
     << "uint NBATCH = gl_NumWorkGroups.x * gl_WorkGroupSize.x;\n"
     << "const uint n = " << nv << "u;\n"
     << "uint voff = batch_idx * n;\n"
     << "uint qoff = batch_idx * " << nq << "u;\n"
     << "float qacc[" << nv << "];\n"
     << "for (uint i = 0u; i < n; i++) qacc[i] = qacc_in[i*NBATCH+batch_idx];\n";
  emit_euler_integrate(ss, nv, nq, dt, simple_qa, simple_da, free_joints, ball_joints);
  return mkx::fast::compute_kernel("mjmlx_euler_acc", {"qacc_in", "qvel_in", "qpos_in"}, {"qpos_out", "qvel_out", "qacc_out"}, ss.str(), "");
}

// RK4用: qpos=integratePos(qpos0, vdir, h)、qvel=qvel0+h*adir。vdir=sum cv[j]*v_j(v_0=qvel0)、adir=sum ca[j]*a_j(各段の係数A/Bはコンパイル時定数)。
// 入力はqpos_in,qvel_in(=qvel0),a0..a3,v1..v3(AoS、env*nv+i)。係数0の入力は読まない(呼び出し側はダミーを渡す)。重み付き和をこの1カーネルに畳んで、段間の小さなelementwise dispatchを無くす。
inline mkx::fast::Kernel<> make_rk4_advance_kernel(int nv, int nq, float dt, const float cv[4], const float ca[4], const std::vector<int>& simple_qa, const std::vector<int>& simple_da, const std::vector<std::pair<int, int>>& free_joints, const std::vector<std::pair<int, int>>& ball_joints) {
  std::ostringstream ss;
  ss << "uint batch_idx = gl_GlobalInvocationID.x;\n"
     << "const uint n = " << nv << "u;\n"
     << "uint voff = batch_idx * n;\n"
     << "uint qoff = batch_idx * " << nq << "u;\n"
     << "float qacc[" << nv << "];\nfloat vdir_in[" << nv << "];\n"
     << "for (uint i = 0u; i < n; i++) {\n  float a = 0.0f, v = 0.0f;\n";
  const char* an[4] = {"a0_in", "a1_in", "a2_in", "a3_in"};
  const char* vn[4] = {"qvel_in", "v1_in", "v2_in", "v3_in"};
  for(int j = 0; j < 4; j++) {
    if(ca[j] != 0.0f) ss << "  a += " << euler_fmt_float(ca[j]) << "f * " << an[j] << "[voff+i];\n";
    if(cv[j] != 0.0f) ss << "  v += " << euler_fmt_float(cv[j]) << "f * " << vn[j] << "[voff+i];\n";
  }
  ss << "  qacc[i] = a;\n  vdir_in[i] = v;\n}\n";
  emit_euler_integrate(ss, nv, nq, dt, simple_qa, simple_da, free_joints, ball_joints, true);
  return mkx::fast::compute_kernel("mjmlx_rk4_advance", {"qpos_in", "qvel_in", "a0_in", "a1_in", "a2_in", "a3_in", "v1_in", "v2_in", "v3_in"}, {"qpos_out", "qvel_out", "qacc_out", "vcorr_out"}, ss.str(), "");
}

} // namespace mjmlx::mkx_kernels
