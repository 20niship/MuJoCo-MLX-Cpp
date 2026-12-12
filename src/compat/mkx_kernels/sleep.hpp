#pragma once
// sleep: 積分(Euler)の結果から、眠っていて起こされなかった物体を元の位置に戻して速度0にし、眠る物体のカウンタと印を更新する。
// 1スレッド=1env。物体ごとに qpos 7個・qvel 6個を見るだけなので、小さなmxの演算を並べるより1回のdispatchで済ませる方が速い。

#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <mkx/ops/fast_kernel.hpp>

namespace mjmlx::mkx_kernels {

// slots: 眠れる物体ごとの(qposの先頭, dofの先頭)。状態(SoA): [カウンタ S本][眠っているか S本] x B。wakeは衝突カーネルが出す起こす印(SoA: 物体*B+env)。
inline mkx::fast::Kernel<> make_sleep_kernel(int nq, int nv, const std::vector<std::pair<int, int>>& slots, float tol, int steps) {
  const int S = (int)slots.size();
  std::ostringstream ss;
  ss.precision(9);
  // 1ワークグループ=1env。64スレッドで qpos/qvel を丸ごとコピーしてから、物体ごとの処理を1スレッドずつ受け持つ。
  ss << "uint b = gl_WorkGroupID.x;\n"
     << "uint NB = gl_NumWorkGroups.x;\n"
     << "uint tid = gl_LocalInvocationID.x;\n"
     << "const int S = " << S << ";\n"
     << "const int QA[S] = int[](";
  for(int k = 0; k < S; k++) ss << slots[k].first << (k + 1 < S ? "," : "");
  ss << ");\nconst int DA[S] = int[](";
  for(int k = 0; k < S; k++) ss << slots[k].second << (k + 1 < S ? "," : "");
  ss << ");\n"
     // 出力は前stepの出力(=今のqpos_old)と同じ永続バッファを使い回す(確保のたびに遅くなるため)ので、上書きする前に眠る物体の元のqposを読んでおく
     << "const int NL = (S + 63) / 64;\n"
     << "float OLDL[NL*7];\n"
     << "for (int j = 0; j < NL; j++) { int s = int(tid) + 64*j; for (int i = 0; i < 7; i++) OLDL[j*7+i] = s < S ? qpos_old[b*" << nq << "u+uint(QA[s]+i)] : 0.0; }\n"
     << "barrier();\n"
     << "for (uint i = tid; i < " << nq << "u; i += 64u) qpos_out[b*" << nq << "u+i] = qpos_new[b*" << nq << "u+i];\n"
     << "for (uint i = tid; i < " << nv << "u; i += 64u) qvel_out[b*" << nv << "u+i] = qvel_new[b*" << nv << "u+i];\n"
     << "barrier();\n"
     << "for (int j = 0; j < NL; j++) { int s = int(tid) + 64*j; if (s >= S) break;\n"
     << "  float cnt = sleep_in[uint(s)*NB+b], asl = sleep_in[uint(S+s)*NB+b], wk = sleep_wake[uint(s)*NB+b];\n"
     << "  int qa = QA[s], da = DA[s];\n"
     << "  bool frozen = asl > 0.5 && wk < 0.5;\n"  // 眠っていて、今stepで起こされなかった
     << "  if (frozen) {\n"
     << "    for (int i = 0; i < 7; i++) qpos_out[b*" << nq << "u+uint(qa+i)] = OLDL[j*7+i];\n"
     << "    for (int i = 0; i < 6; i++) qvel_out[b*" << nv << "u+uint(da+i)] = 0.0;\n"
     << "  }\n"
     << "  float sp2 = 0.0;\n"
     << "  for (int i = 0; i < 6; i++) { float v = qvel_out[b*" << nv << "u+uint(da+i)]; sp2 += (i < 3 ? 1.0 : 0.0004) * v * v; }\n"  // 角速度は半径0.02 mで線速度に直す
     << "  float cn = wk > 0.5 ? 0.0 : (sp2 < " << tol * tol << " ? cnt + 1.0 : 0.0);\n"
     << "  bool nasl = cn >= " << steps << ".0;\n"
     << "  if (nasl) for (int i = 0; i < 6; i++) qvel_out[b*" << nv << "u+uint(da+i)] = 0.0;\n"
     << "  sleep_out[uint(s)*NB+b] = cn;\n"
     << "  sleep_out[uint(S+s)*NB+b] = nasl ? 1.0 : 0.0;\n"
     << "}\n";
  return mkx::fast::compute_kernel("mjmlx_sleep", {"qpos_old", "qpos_new", "qvel_new", "sleep_in", "sleep_wake"}, {"qpos_out", "qvel_out", "sleep_out"}, ss.str(), "");
}

}  // namespace mjmlx::mkx_kernels
