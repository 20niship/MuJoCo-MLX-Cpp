#pragma once
// dyntype/tau/actrangeは不変値なのでactuatorごとにC++側でコード生成して展開する(GLSLに実行時分岐を置かない)。na==0ではカーネル自体を作らない。actearly(forceに次のactを渡す)とMUSCLE dyntypeは対応、actnum>1/USERは未対応。

#include <algorithm>
#include <cmath>
#include <sstream>
#include <string>
#include <vector>

#include <mkx/ops/fast_kernel.hpp>

namespace mjmlx::mkx_kernels {

struct ActuatorDyn {
  int dyntype = 0;   // mjtDyn: 0=NONE 1=INTEGRATOR 2=FILTER 3=FILTEREXACT 4=MUSCLE
  int adr = -1;      // act配列内の位置
  float tau = 1.0f;  // dynprm[0] (MUSCLEではtau_act)
  float tau_deact = 0.04f, smoothing = 0.0f;  // MUSCLE: dynprm[1], dynprm[2]
  bool actearly = false;  // true: forceにmj_nextActivation(clamp後)を渡す
  bool ctrllimited = false, actlimited = false;
  float ctrlrange[2] = {0, 0}, actrange[2] = {0, 0};
};

inline std::string act_fmt(double x) {
  std::ostringstream ss;
  ss.precision(9);
  ss << x;
  std::string s = ss.str();
  if(s.find('.') == std::string::npos && s.find('e') == std::string::npos) s += ".0";
  return s + "f";
}

inline mkx::fast::Kernel<> make_activation_kernel(int nu, int na, float dt, const std::vector<ActuatorDyn>& acts) {
  std::ostringstream hdr, ss;
  hdr << "#define ACT_NU " << nu << "\n#define ACT_NA " << na << "\n";
  ss << "uint b = gl_GlobalInvocationID.x;\n";
  for(int i = 0; i < nu; i++) {
    const ActuatorDyn& a = acts[static_cast<size_t>(i)];
    const bool dyn = a.adr >= 0 && a.dyntype >= 1 && a.dyntype <= 4;
    const std::string ci = "b*uint(ACT_NU)+" + std::to_string(i) + "u";
    if(!dyn) {
      ss << "ctrl_eff[" << ci << "] = ctrl[" << ci << "];\n";
      continue;
    }
    const std::string ai = "b*uint(ACT_NA)+" + std::to_string(a.adr) + "u";
    const double tau = std::max<double>(a.tau, 1e-15);  // mjMINVAL
    ss << "{\n  float c = ctrl[" << ci << "];\n";
    if(a.ctrllimited) ss << "  c = clamp(c, " << act_fmt(a.ctrlrange[0]) << ", " << act_fmt(a.ctrlrange[1]) << ");\n";
    ss << "  float a = act[" << ai << "];\n";
    if(a.dyntype == 1) ss << "  float an = a + c * " << act_fmt(dt) << ";\n";                                       // INTEGRATOR: act_dot=ctrl
    else if(a.dyntype == 2) ss << "  float an = a + (c - a) * " << act_fmt(dt / tau) << ";\n";                      // FILTER: act_dot=(ctrl-act)/tau
    else if(a.dyntype == 4) {  // MUSCLE: mju_muscleDynamics(clip(ctrl,0,1), act, prm)をEulerで進める
      ss << "  float ac = clamp(a, 0.0, 1.0);\n  float dc = clamp(c, 0.0, 1.0) - a;\n"
         << "  float ta = " << act_fmt(a.tau) << " * (0.5 + 1.5*ac), td = " << act_fmt(a.tau_deact) << " / (0.5 + 1.5*ac);\n";
      if(a.smoothing < 1e-15f) ss << "  float tm = dc > 0.0 ? ta : td;\n";
      else ss << "  float sx = clamp(dc / " << act_fmt(a.smoothing) << " + 0.5, 0.0, 1.0);\n  float tm = td + (ta - td) * (sx*sx*sx*(3.0*sx*(2.0*sx - 5.0) + 10.0));\n";
      ss << "  float an = a + dc / max(1e-15, tm) * " << act_fmt(dt) << ";\n";
    }
    else ss << "  float an = a + (c - a) * " << act_fmt(1.0 - std::exp(-static_cast<double>(dt) / tau)) << ";\n";     // FILTEREXACT: act_dot*tau*(1-exp(-dt/tau))
    if(a.actlimited) ss << "  an = clamp(an, " << act_fmt(a.actrange[0]) << ", " << act_fmt(a.actrange[1]) << ");\n";
    ss << "  ctrl_eff[" << ci << "] = " << (a.actearly ? "an" : "a") << ";\n  act_next[" << ai << "] = an;\n}\n";
  }
  return mkx::fast::compute_kernel("mjmlx_activation", {"ctrl", "act"}, {"ctrl_eff", "act_next"}, ss.str(), hdr.str());
}

} // namespace mjmlx::mkx_kernels
