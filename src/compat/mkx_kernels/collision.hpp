#pragma once
// Vendored from 20niship/mlx-cross-platform tests/mujoco/collision.hpp at commit 3202339e12231f3a68f9ee67e0b6085a33c52286.

#include <cstdlib>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <mkx/ops/fast_kernel.hpp>

#include "rand_flags.hpp"
#include "collision_boxbox.hpp"

// MuJoCo-MLX-Cpp make_collision_source逐語GLSL移植。元コードもplane-mesh/mesh-meshの2組み合わせしか実装しておらず他のgeom型ペアはhas_contact=falseのまま、本体は形状非依存の固定テンプレートなので次元(NG/NUM_PAIRS)だけホスト側展開にした。

namespace mjmlx::mkx_kernels {

// pairsは対応するペア(sphere/capsule/box)のみ。それ以外のhfieldペアは汎用ペアループからも外れて接触しない。
struct HfPair { int g1, g2, t2, pair_id, hid; float margin; };
struct HfieldHost {
  std::vector<int> nrow, ncol, adr;  // hfieldごと
  std::vector<float> size;           // hfieldごと(x半幅, y半幅, 最大高さ, 底の深さ)
  std::vector<HfPair> pairs;
};

inline std::string hfield_float_lit(float v) {
  std::ostringstream f; f.precision(9); f << v; std::string t = f.str();
  if (t.find('.') == std::string::npos && t.find('e') == std::string::npos) t += ".0";
  return t + "f";
}

// MuJoCo mjc_ConvexHFieldと同様に三角柱ごとのGJKで最大50接触。geom型はHFTリテラルでコンパイル時に確定させる(gjk_srcはメイン本体のGJK断片)。
inline std::string make_hfield_function(int t2, int max_con, const std::string& gjk_src) {
  std::ostringstream o;
  o << "#define HFT " << t2 << "\n"
    << "int mjmlx_hf_T" << t2 << "(uint bid, uint NBATCH, int g1, int g2, float pair_margin, float pid, int ncon, inout int ndet, int hid) {\n"
    << "  const int MAX_CON = " << max_con << ";\n"
    << "  uint con_off = bid * uint(MAX_CON) * 8u;\n"
    << R"GLSL(
  vec3 hp = vec3(geom_xpos[uint(g1*3)*NBATCH+bid], geom_xpos[uint(g1*3+1)*NBATCH+bid], geom_xpos[uint(g1*3+2)*NBATCH+bid]);
  vec3 wp2 = vec3(geom_xpos[uint(g2*3)*NBATCH+bid], geom_xpos[uint(g2*3+1)*NBATCH+bid], geom_xpos[uint(g2*3+2)*NBATCH+bid]);
  float HR[9], W2[9];
  for (int k = 0; k < 9; k++) { HR[k] = geom_xmat[uint(g1*9+k)*NBATCH+bid]; W2[k] = geom_xmat[uint(g2*9+k)*NBATCH+bid]; }
  // geom2をhfield局所へ: pos = HR^T (wp2-hp), R = HR^T W2
  vec3 dw = wp2 - hp;
  vec3 pos2 = vec3(HR[0]*dw.x+HR[3]*dw.y+HR[6]*dw.z, HR[1]*dw.x+HR[4]*dw.y+HR[7]*dw.z, HR[2]*dw.x+HR[5]*dw.y+HR[8]*dw.z);
  float R2[9];
  for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) R2[i*3+j] = HR[0*3+i]*W2[0*3+j] + HR[1*3+i]*W2[1*3+j] + HR[2*3+i]*W2[2*3+j];
  vec3 size2 = vec3(geom_size_buf[g2*3], geom_size_buf[g2*3+1], geom_size_buf[g2*3+2]);
  int nrow = HF_NROW[hid], ncol = HF_NCOL[hid], hadr = HF_ADR[hid];
  float sx = HF_SIZE[hid*4], sy = HF_SIZE[hid*4+1], sz = HF_SIZE[hid*4+2], sb = HF_SIZE[hid*4+3];
  // geom2のAABB(hfield局所)
  vec3 lo, hi;
  lo.x = mjmlx_support(HFT, pos2, R2, size2, 0, 0, vec3(-1,0,0)).x; hi.x = mjmlx_support(HFT, pos2, R2, size2, 0, 0, vec3(1,0,0)).x;
  lo.y = mjmlx_support(HFT, pos2, R2, size2, 0, 0, vec3(0,-1,0)).y; hi.y = mjmlx_support(HFT, pos2, R2, size2, 0, 0, vec3(0,1,0)).y;
  lo.z = mjmlx_support(HFT, pos2, R2, size2, 0, 0, vec3(0,0,-1)).z; hi.z = mjmlx_support(HFT, pos2, R2, size2, 0, 0, vec3(0,0,1)).z;
  if (lo.z > sz + pair_margin || hi.z < -sb - pair_margin) return ncon;
  float dx = 2.0 * sx / float(ncol - 1), dy = 2.0 * sy / float(nrow - 1);
  int c0 = max(0, int(floor((lo.x - pair_margin + sx) / dx))), c1 = min(ncol - 2, int(floor((hi.x + pair_margin + sx) / dx)));
  int r0 = max(0, int(floor((lo.y - pair_margin + sy) / dy))), r1 = min(nrow - 2, int(floor((hi.y + pair_margin + sy) / dy)));
  int nloc = 0;
  for (int r = r0; r <= r1; r++) for (int c = c0; c <= c1; c++) for (int tri = 0; tri < 2; tri++) {
    if (nloc >= 50 || ncon >= MAX_CON) return ncon;
    // 三角形: tri0=(c,r),(c+1,r),(c+1,r+1) / tri1=(c,r),(c,r+1),(c+1,r+1)  (MuJoCoと同じ対角)
    int rc[3] = int[](r, r + tri, r + 1);
    int cc[3] = int[](c, c + 1 - tri, c + 1);
    vec3 PV[6];
    float tzmax = -1e30;
    for (int k = 0; k < 3; k++) {
      float h = hf_data[hadr + rc[k] * ncol + cc[k]] * sz;
      float px = -sx + float(cc[k]) * dx, py = -sy + float(rc[k]) * dy;
      PV[k] = vec3(px, py, h); PV[k+3] = vec3(px, py, -sb);
      tzmax = max(tzmax, h);
    }
    if (lo.z > tzmax + pair_margin) continue;
    vec3 pos1 = (PV[0] + PV[1] + PV[2]) / 3.0;
    float c_pos[3], c_norm[3], c_dist;
    bool has_contact = false;
    #define SUPPORT1(DIR) mjmlx_hf_prism_support(PV, DIR)
    #define SUPPORT2(DIR) mjmlx_support(HFT, pos2, R2, size2, 0, 0, DIR)
)GLSL" << gjk_src << R"GLSL(
    #undef SUPPORT1
    #undef SUPPORT2
    if (has_contact) {
      vec3 cl = vec3(c_pos[0], c_pos[1], c_pos[2]), nl = vec3(c_norm[0], c_norm[1], c_norm[2]);
      vec3 cw = vec3(HR[0]*cl.x+HR[1]*cl.y+HR[2]*cl.z, HR[3]*cl.x+HR[4]*cl.y+HR[5]*cl.z, HR[6]*cl.x+HR[7]*cl.y+HR[8]*cl.z) + hp;
      vec3 nw = vec3(HR[0]*nl.x+HR[1]*nl.y+HR[2]*nl.z, HR[3]*nl.x+HR[4]*nl.y+HR[5]*nl.z, HR[6]*nl.x+HR[7]*nl.y+HR[8]*nl.z);
      mjmlx_push_contact(ncon, ndet, int(con_off), MAX_CON, cw, nw, c_dist, int(pid));
      nloc++;
    }
  }
  return ncon;
}
#undef HFT
)GLSL";
  return o.str();
}

inline mkx::fast::Kernel<> make_collision_kernel(int ng, int npairs, int max_contacts_per_env = 128,
                                                int sdf_initpoints = 0, int sdf_iterations = 0, const float* pair_data_host = nullptr,
                                                const HfieldHost* hf = nullptr, int rand = 0,
                                                const std::vector<int>* geom_slot = nullptr, int nslot = 0, bool skip_fast = false,
                                                std::vector<float>* awake_tab = nullptr, int par_lanes = 0, int par_cap = 32) {
  // par_lanes>0(MJMLX_BROADPHASE=1): 1env=par_lanes個のスレッドで、ペア表をレーンごとに飛び飛び(p%レーン数)で処理する。各レーンは自分の領域(contact_stage)に接触を書き、barrier後にレーン順に詰めてcontact_dataへ出す(接触の並びはレーン順になる)。hfield/sleepなしのみ。
  const bool use_awake_ = awake_tab && geom_slot && pair_data_host && !hf && nslot > 0 && nslot < 255 && npairs > 0;
  const bool par = par_lanes > 0 && !hf && !use_awake_ && pair_data_host && npairs > 0;  // sleepありでも可(眠り判定ZGと起こす印WKは共有メモリ)
  // awake_tab(MJMLX_COLL_AWAKE=1): 眠れる物体ごとのペア表を作って渡す(出力)。カーネルは「常に処理するペア」と「起きている物体に関わるペア」だけ回し、眠った物体どうしのペアは引かない。
  //   表(float): [0]=常に処理するペア数NFIXED(先頭のNFIXED個)、[1+2s+0..1]=物体sの「起きているときだけ見るペア列」の(開始,終わり)、[ENT0+i]=ペア番号*256+(相手の物体番号+1)(相手は重複排除用、無ければ0)。ENT0=1+2*nslot。
  //   A=相手が常に起きている(arm等)ペア(物体が眠っていても起こす判定のため必ず見るので、常に処理するペアに入れる)、B=それ以外(物体が起きているときだけ見る)。物体どうしのペアは両方の列に載せ、起きている小さい方の番号で1回だけ処理する。
  const bool use_awake = awake_tab && geom_slot && pair_data_host && !hf && nslot > 0 && nslot < 255 && npairs > 0;
  // geom_slot: sleep用。geomごとに 眠れる物体の番号(>=0) / -1 = 常に起きている(ロボットなど) / -2 = 静止物(床・壁)。nullptrならsleepなしで従来と同じGLSL。
  const int contact_stride = 8;

  // 接触バッファ(MAX_CON個)が満杯のとき、貫入が最も浅い(dist最大)既存接触より新規が深ければ入れ替える(既定on)。MJMLX_OVERFLOW_PRIORITY=0で従来(後から来た接触を捨てる)。
  // 満杯にならない場合はどちらも同じ。入れ替えは満杯のときだけ走るので通常ケースの追加コストは検出数ndetのカウントのみ。
  static const bool overflow_priority = !getenv("MJMLX_OVERFLOW_PRIORITY") || atoi(getenv("MJMLX_OVERFLOW_PRIORITY")) != 0;
  std::string push_fn = R"GLSL(
void mjmlx_push_contact(inout int ncon, inout int ndet, int con_off, int max_con, vec3 p, vec3 n, float d, int pair) {
    ndet++;
    int slot = ncon;
    if (ncon >= max_con) {
)GLSL";
  push_fn += overflow_priority ? R"GLSL(
        slot = -1; float wd = d;
        for (int k = 0; k < max_con; k++) { float dk = contact_data[con_off + k*8 + 6]; if (dk > wd) { wd = dk; slot = k; } }
        if (slot < 0) return;
)GLSL" : "        return;\n";
  push_fn += R"GLSL(
    } else ncon++;
    int idx = con_off + slot * 8;
    contact_data[idx+0]=p.x; contact_data[idx+1]=p.y; contact_data[idx+2]=p.z;
    contact_data[idx+3]=n.x; contact_data[idx+4]=n.y; contact_data[idx+5]=n.z;
    contact_data[idx+6]=d;
    contact_data[idx+7]=float(pair);
}
)GLSL";

  std::string header = R"GLSL(
vec3 msl_cross(vec3 a, vec3 b) { return cross(a, b); }
float msl_dot(vec3 a, vec3 b) { return dot(a, b); }
float msl_len(vec3 a) { return length(a); }
vec3 msl_norm(vec3 a) {
    float l = msl_len(a);
    return l > 1e-12 ? a / l : vec3(0.0, 0.0, 1.0);
}

// 箱ローカル座標の点lcから箱への符号付き距離(外: 正、内: -最小貫入量)。球-箱/カプセル-箱の解析接触で使う。
float mjmlx_box_sdist(vec3 lc, vec3 bh) {
    vec3 q = vec3(clamp(lc.x,-bh.x,bh.x), clamp(lc.y,-bh.y,bh.y), clamp(lc.z,-bh.z,bh.z));
    float dd = msl_len(lc - q);
    if (dd > 1e-9) return dd;
    vec3 pen = vec3(bh.x-abs(lc.x), bh.y-abs(lc.y), bh.z-abs(lc.z));
    return -min(pen.x, min(pen.y, pen.z));
}

// Generic GJK/EPA support point so plane-X and X-Y contact detection work for any geom-type pair, not just mesh. MuJoCo local-frame convention: sphere size=(radius,_,_), capsule/cylinder size=(radius,halflength,_) axis along local +z, box size=(halfx,halfy,halfz), ellipsoid size=semi-axes.
vec3 mjmlx_support(int gtype, vec3 pos, float R[9], vec3 size,
                    int mesh_adr, int mesh_nverts, vec3 dir_world) {
    vec3 ld = vec3(R[0]*dir_world.x+R[3]*dir_world.y+R[6]*dir_world.z,
                   R[1]*dir_world.x+R[4]*dir_world.y+R[7]*dir_world.z,
                   R[2]*dir_world.x+R[5]*dir_world.y+R[8]*dir_world.z);
    vec3 lp;
    if (gtype == 2) { // sphere
        lp = msl_norm(ld) * size.x;
    } else if (gtype == 4) { // ellipsoid: support(d) = (a^2 dx, b^2 dy, c^2 dz) / |(a dx, b dy, c dz)|
        vec3 scaled = vec3(size.x*ld.x, size.y*ld.y, size.z*ld.z);
        float denom = msl_len(scaled);
        lp = (denom > 1e-12) ? vec3(size.x*scaled.x, size.y*scaled.y, size.z*scaled.z) / denom : vec3(0.0, 0.0, size.z);
    } else if (gtype == 3) { // capsule
        vec3 n = msl_norm(ld);
        float capz = (ld.z >= 0.0) ? size.y : -size.y;
        lp = vec3(n.x*size.x, n.y*size.x, capz + n.z*size.x);
    } else if (gtype == 5) { // cylinder: disk (xy) x interval (z)
        vec2 xy = vec2(ld.x, ld.y);
        float xyl = length(xy);
        vec2 xyn = (xyl > 1e-12) ? xy / xyl : vec2(1.0, 0.0);
        lp = vec3(xyn.x*size.x, xyn.y*size.x, (ld.z >= 0.0) ? size.y : -size.y);
    } else if (gtype == 6) { // box
        lp = vec3(ld.x >= 0.0 ? size.x : -size.x,
                  ld.y >= 0.0 ? size.y : -size.y,
                  ld.z >= 0.0 ? size.z : -size.z);
    } else if (gtype == 7) { // mesh: linear scan over vertices
        float bd = -1e30; int bi = 0;
        for (int vi = 0; vi < mesh_nverts; vi++) {
            vec3 v = vec3(mesh_verts[(mesh_adr+vi)*3], mesh_verts[(mesh_adr+vi)*3+1], mesh_verts[(mesh_adr+vi)*3+2]);
            float dd = msl_dot(v, ld);
            if (dd > bd) { bd = dd; bi = vi; }
        }
        lp = vec3(mesh_verts[(mesh_adr+bi)*3], mesh_verts[(mesh_adr+bi)*3+1], mesh_verts[(mesh_adr+bi)*3+2]);
    } else {
        lp = vec3(0.0, 0.0, 0.0);
    }
    return vec3(R[0]*lp.x+R[1]*lp.y+R[2]*lp.z+pos.x,
                R[3]*lp.x+R[4]*lp.y+R[5]*lp.z+pos.y,
                R[6]*lp.x+R[7]*lp.y+R[8]*lp.z+pos.z);
}

// EPA用: 三角形(a,b,c)の外向き単位法線nと原点からの距離dを求める。原点が多面体内部にある前提で、d<0なら向きを反転する(flip=true: b,cの順を入れ替える)。退化面はfalse。
bool mjmlx_epa_face(vec3 a, vec3 b, vec3 c, out vec3 n, out float d, out bool flip) {
    vec3 nn = msl_cross(b - a, c - a);
    float nl = msl_len(nn);
    n = vec3(0.0, 0.0, 1.0); d = 0.0; flip = false;
    if (nl < 1e-12) return false;
    n = nn / nl; d = msl_dot(n, a);
    if (d < 0.0) { n = -n; d = -d; flip = true; }
    return true;
}
)GLSL" + std::string(R"GLSL(
#ifdef MJMLX_HAS_SDF
// ── SDF-SDF / SDF-非SDF (MuJoCo mjc_SDF 移植) ──
// sdf_info(geomごと20float)=[格子先頭, aabb中心(3), aabb半幅(3), 格子半幅(3), rbound, 軸ごとのセル数(3), 種別, 属性(5)]。格子はgeomローカルの一様ボクセルで、格子外はクランプ点までの距離を足して外挿する。
// 種別: 0=格子, 1=gear(解析式。属性=gearの5値), 2=SDFと衝突するプリミティブ(解析式。属性=[geom型, size(3)])
float mjmlx_sdf_cell(int base, ivec3 n, ivec3 i) {
    return sdf_grid[base + (i.z * n.y + i.y) * n.x + i.x];
}
float mjmlx_sdf_dist_grid(int g, vec3 x);

// MuJoCo gearプラグイン(plugin/sdf/gear.cc)のdistance()の移植。属性=[alpha, diameter, teeth, thickness, innerdiameter]
float mjmlx_gear_mod(float x, float y) { return x - y * floor(x / y); }
float mjmlx_gear_smooth_union(float a, float b, float k) {
    float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return b * (1.0 - h) + a * h - k * h * (1.0 - h);
}
float mjmlx_gear_dist(int o, vec3 p) {
    float alpha = sdf_info[o+15], D = sdf_info[o+16], N = sdf_info[o+17], thick = sdf_info[o+18], inner = sdf_info[o+19];
    const float PI = 3.14159265358979;
    float psi = 3.096e-5 * N * N - 6.557e-3 * N + 0.551;
    float R = D / 2.0;
    float rho = length(p.xy);
    float Pd = N / D;
    float P = PI / Pd;
    float a = 1.0 / Pd;
    float Ro = (D + 2.0 * a) / 2.0;
    float h = 2.2 / Pd;
    float innerR = Ro - h - 0.14 * D;
    if (inner >= 0.0) innerR = inner / 2.0;
    float d2;
    if (innerR - rho > 0.0) d2 = innerR - rho;
    else if (Ro - rho < -0.2) d2 = rho - Ro;
    else {
        float Rb = D * cos(psi) / 2.0;
        float fi = atan(p.y, p.x) + alpha;
        float alphaStride = P / R;
        float invAlpha = acos(Rb / R);
        float invPhi = tan(invAlpha) - invAlpha;
        float shift = alphaStride / 2.0 - 2.0 * invPhi;
        float fia = mjmlx_gear_mod(fi + shift / 2.0, alphaStride) - shift / 2.0;
        float fib = mjmlx_gear_mod(-fi - shift + shift / 2.0, alphaStride) - shift / 2.0;
        float dista = -1.0e6, distb = -1.0e6;
        if (Rb < rho) {
            float acr = acos(Rb / rho);
            float ta = sqrt(rho * rho - Rb * Rb);
            dista = ta - Rb * (fia + acr);
            distb = ta - Rb * (fib + acr);
        }
        float gearOuter = rho - Ro;
        float gearLowBase = rho - (Ro - h);
        float crownBase = rho - innerR;
        float cogs = max(dista, distb);
        float baseWalls = max(fia - (alphaStride - shift), fib - (alphaStride - shift));
        cogs = max(baseWalls, cogs);
        // smoothIntersection(gearOuter, cogs, k) = max(max(a,b), -smoothUnion(max(a,-b), max(b,-a), k))
        float k = 0.0035 * D;
        cogs = max(max(gearOuter, cogs), -mjmlx_gear_smooth_union(max(gearOuter, -cogs), max(cogs, -gearOuter), k));
        cogs = mjmlx_gear_smooth_union(gearLowBase, cogs, Rb - Ro + h);
        d2 = max(cogs, -crownBase);
    }
    vec2 w = vec2(d2, abs(p.z) - thick / 2.0);
    return min(max(w.x, w.y), 0.0) + length(max(w, vec2(0.0)));
}
#ifdef MJMLX_SDF_PRIM
// SDFの相手になるプリミティブのgeomローカル距離(MuJoCo engine_collision_sdf.cのgeomDistance相当)。sizeはロード時の値(DR_GEOM_SIZEは反映しない)
float mjmlx_prim_dist(int o, vec3 x) {
    int t = int(sdf_info[o+15]);
    vec3 s = vec3(sdf_info[o+16], sdf_info[o+17], sdf_info[o+18]);
    if (t == 0) return x.z;                                                   // plane
    if (t == 2) return length(x) - s.x;                                       // sphere
    if (t == 3) return length(x - vec3(0.0, 0.0, clamp(x.z, -s.y, s.y))) - s.x;  // capsule
    if (t == 4) { float k0 = length(x / s), k1 = length(x / (s * s)); return k1 > 1e-12 ? k0 * (k0 - 1.0) / k1 : -min(s.x, min(s.y, s.z)); }  // ellipsoid(近似)
    if (t == 5) { vec2 w = vec2(length(x.xy) - s.x, abs(x.z) - s.y); return min(max(w.x, w.y), 0.0) + length(max(w, vec2(0.0))); }  // cylinder
    vec3 q = abs(x) - s;                                                      // box
    return length(max(q, vec3(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}
vec3 mjmlx_prim_grad(int g, vec3 x) {
    int o = g * 20;
    const float h = 2e-4;
    return vec3(mjmlx_prim_dist(o, x + vec3(h,0,0)) - mjmlx_prim_dist(o, x - vec3(h,0,0)),
                mjmlx_prim_dist(o, x + vec3(0,h,0)) - mjmlx_prim_dist(o, x - vec3(0,h,0)),
                mjmlx_prim_dist(o, x + vec3(0,0,h)) - mjmlx_prim_dist(o, x - vec3(0,0,h))) / (2.0 * h);
}
#endif
float mjmlx_sdf_dist(int g, vec3 x) {
    int o = g * 20;
    if (sdf_info[o+14] > 0.5) return mjmlx_gear_dist(o, x);
    return mjmlx_sdf_dist_grid(g, x);
}
float mjmlx_sdf_dist_grid(int g, vec3 x) {
    int o = g * 20;
    int base = int(sdf_info[o]);
    ivec3 n = ivec3(sdf_info[o+11], sdf_info[o+12], sdf_info[o+13]);
    vec3 ctr = vec3(sdf_info[o+1], sdf_info[o+2], sdf_info[o+3]);
    vec3 gh = vec3(sdf_info[o+7], sdf_info[o+8], sdf_info[o+9]);
    vec3 xc = clamp(x, ctr - gh, ctr + gh);
    vec3 u = (xc - (ctr - gh)) / (2.0 * gh) * vec3(n - 1);
    ivec3 i0 = min(ivec3(floor(u)), (n - 2));
    vec3 f = u - vec3(i0);
    float c00 = mix(mjmlx_sdf_cell(base, n, i0), mjmlx_sdf_cell(base, n, i0 + ivec3(1,0,0)), f.x);
    float c10 = mix(mjmlx_sdf_cell(base, n, i0 + ivec3(0,1,0)), mjmlx_sdf_cell(base, n, i0 + ivec3(1,1,0)), f.x);
    float c01 = mix(mjmlx_sdf_cell(base, n, i0 + ivec3(0,0,1)), mjmlx_sdf_cell(base, n, i0 + ivec3(1,0,1)), f.x);
    float c11 = mix(mjmlx_sdf_cell(base, n, i0 + ivec3(0,1,1)), mjmlx_sdf_cell(base, n, i0 + ivec3(1,1,1)), f.x);
    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z) + length(x - xc);
}
// 中心差分の勾配(刻みは1セル)
vec3 mjmlx_sdf_grad(int g, vec3 x) {
    int o = g * 20;
    bool exact = sdf_info[o+14] > 0.5;
    vec3 h = vec3(sdf_info[o+7], sdf_info[o+8], sdf_info[o+9]) * 2.0 / (vec3(ivec3(sdf_info[o+11], sdf_info[o+12], sdf_info[o+13])) - 1.0);
    if (exact) h = vec3(2e-4);
    return vec3(mjmlx_sdf_dist(g, x + vec3(h.x,0,0)) - mjmlx_sdf_dist(g, x - vec3(h.x,0,0)),
                mjmlx_sdf_dist(g, x + vec3(0,h.y,0)) - mjmlx_sdf_dist(g, x - vec3(0,h.y,0)),
                mjmlx_sdf_dist(g, x + vec3(0,0,h.z)) - mjmlx_sdf_dist(g, x - vec3(0,0,h.z))) / (2.0 * h);
}
float mjmlx_halton(int i, int b) {
    float f = 1.0, r = 0.0;
    int n = i;
    while (n > 0) { f /= float(b); r += f * float(n % b); n /= b; }
    return r;
}
// 評価点xはg2ローカル。g1ローカル座標は R21*x + p21。type 0=衝突(A+B+|max(A,B)|), 1=交差(max), 2=中間面(A-B)
float mjmlx_sdf_obj(int ga, int gb, mat3 R21, vec3 p21, vec3 x, int type) {
    float A = mjmlx_sdf_dist(ga, x);
    float B = mjmlx_sdf_dist(gb, R21 * x + p21);
    if (type == 0) return A + B + abs(max(A, B));
    if (type == 1) return max(A, B);
    return A - B;
}
vec3 mjmlx_sdf_obj_grad(int ga, int gb, mat3 R21, vec3 p21, vec3 x, int type) {
    vec3 y = R21 * x + p21;
    float A = mjmlx_sdf_dist(ga, x);
    float B = mjmlx_sdf_dist(gb, y);
    vec3 g1 = mjmlx_sdf_grad(ga, x);
    vec3 g2 = transpose(R21) * mjmlx_sdf_grad(gb, y);
    if (type == 0) return g1 + g2 + (A > B ? g1 : g2) * (max(A, B) > 0.0 ? 1.0 : -1.0);
    if (type == 1) return A > B ? g1 : g2;
    return msl_norm(msl_norm(g1) - msl_norm(g2));
}
// 勾配降下+バックトラッキング直線探索(stepGradient)。距離を返す
float mjmlx_sdf_descend(int ga, int gb, mat3 R21, vec3 p21, inout vec3 x, int type, int niter) {
    float dist = 1e10;
    for (int step = 0; step < niter; step++) {
        vec3 grad = mjmlx_sdf_obj_grad(ga, gb, R21, p21, x, type);
        if (any(isnan(grad)) || any(greaterThan(abs(grad), vec3(1e10)))) return 1e10;
        vec3 x0 = x;
        float dist0 = mjmlx_sdf_obj(ga, gb, R21, p21, x0, type);
        float alpha = 2.0;
        float wolfe = -0.1 * alpha * dot(grad, grad);
        do {
            alpha *= 0.5;
            wolfe *= 0.5;
            x = x0 - alpha * grad;
            dist = mjmlx_sdf_obj(ga, gb, R21, p21, x, type);
        } while (alpha > 1e-4 && dist - dist0 > wolfe);
        if (dist0 < dist) return dist;
    }
    return dist;
}
)GLSL");
  {
    // SDF-プリミティブ用の目的関数・降下(相手gbの距離を解析式で評価する版)。SDF-SDFの関数に分岐を足すとSDF-SDFのモデルが約5%遅くなったので別関数にする。
    const std::string tail = "    return dist;\n}\n";
    const size_t a = header.find("float mjmlx_sdf_obj("), b = header.rfind(tail) + tail.size();
    std::string f = header.substr(a, b - a);
    auto sub = [&](const std::string& x, const std::string& y) { for (size_t q = 0; (q = f.find(x, q)) != std::string::npos; q += y.size()) f.replace(q, x.size(), y); };
    sub("mjmlx_sdf_obj", "mjmlx_sdfp_obj");
    sub("mjmlx_sdf_descend", "mjmlx_sdfp_descend");
    sub("mjmlx_sdf_dist(gb, ", "mjmlx_prim_dist(gb * 20, ");
    sub("mjmlx_sdf_grad(gb, ", "mjmlx_prim_grad(gb, ");
    header += "#ifdef MJMLX_SDF_PRIM\n" + f + "#endif\n#endif\n";
  }

  // hfieldを含むペアは専用経路(hf_src)で処理するので汎用ペアループから外す(keepは元のペア番号)
  std::vector<int> keep;
  for(int p = 0; p < npairs; p++)
    if(!hf || !pair_data_host || (int(pair_data_host[p * 6 + 2]) != 1 && int(pair_data_host[p * 6 + 3]) != 1)) keep.push_back(p);
  const int nloop = (int)keep.size();
  if(use_awake) {
    std::vector<std::vector<std::pair<int, int>>> A(nslot), Bv(nslot);  // (ペア番号, 相手の物体番号)
    std::vector<std::pair<int, int>> fixed;
    for(int p : keep) {
      const int g1 = int(pair_data_host[p * 6 + 0]), g2 = int(pair_data_host[p * 6 + 1]);
      const int s1 = (*geom_slot)[g1], s2 = (*geom_slot)[g2];
      if(s1 < 0 && s2 < 0) { if(!(s1 == -2 && s2 == -2)) fixed.push_back({p, -1}); continue; }  // どちらも眠れない(floorとarm等)。静止物どうしは元々落ちる
      if(s1 >= 0 && s2 >= 0) {
        if(s1 == s2) Bv[s1].push_back({p, -1});
        else { Bv[s1].push_back({p, s2}); Bv[s2].push_back({p, s1}); }
        continue;
      }
      const int s = s1 >= 0 ? s1 : s2, o = s1 >= 0 ? s2 : s1;
      (o == -1 ? A : Bv)[s].push_back({p, -1});
    }
    std::vector<float>& t = *awake_tab;
    t.assign(1 + 2 * nslot, 0.0f);
    std::vector<float> ent;
    auto push = [&](const std::vector<std::pair<int, int>>& v) { for(auto& e : v) ent.push_back((float)(e.first * 256 + e.second + 1)); };
    push(fixed);
    for(int sl = 0; sl < nslot; sl++) push(A[sl]);  // 常に処理するペア = どちらも眠れないペア + 眠れる物体と常に起きている物体(arm等)のペア(眠っている物体を起こす判定のため)
    t[0] = (float)ent.size();
    for(int sl = 0; sl < nslot; sl++) {
      t[1 + 2 * sl + 0] = (float)ent.size();
      push(Bv[sl]);
      t[1 + 2 * sl + 1] = (float)ent.size();
    }
    t.insert(t.end(), ent.begin(), ent.end());
  }

  std::ostringstream ss;
  if(par) { header = "shared int PL_CNT[" + std::to_string(par_lanes) + "];\nshared int PL_DET[" + std::to_string(par_lanes) + "];\nshared vec3 GP[" + std::to_string(ng) + "];\nshared int QN;\nshared int QP[512];\n" + (geom_slot ? "shared float WK[" + std::to_string(std::max(nslot, 1)) + "];\nshared int ZG[" + std::to_string(ng) + "];\n" : std::string()) + header; ss << "int lane = int(gl_LocalInvocationID.x);\n"; }
  ss << (par ? "uint bid = gl_WorkGroupID.x;\nuint NBATCH = gl_NumWorkGroups.x;\n" : "uint bid = gl_GlobalInvocationID.x;\nuint NBATCH = gl_NumWorkGroups.x * gl_WorkGroupSize.x;\n")
     << "const int NG = " << ng << ";\n"
     << "const int NUM_PAIRS = " << nloop << ";\n"
     << "const int MAX_CON = " << (par ? par_cap : max_contacts_per_env) << ";\n"
     << "const int FMAX = " << max_contacts_per_env << ";\n"
     << "const int STRIDE = " << contact_stride << ";\n"
     << "const int SDF_INITPOINTS = " << sdf_initpoints << ";\n"
     << "const int SDF_ITERATIONS = " << sdf_iterations << ";\n\n"
     << "uint gx_off = bid * NG * 3;\n"
     << "uint gm_off = bid * NG * 9;\n"
     << (par ? "uint con_off = (bid * uint(" + std::to_string(par_lanes) + ") + uint(lane)) * uint(MAX_CON) * uint(STRIDE);\n\n" : std::string("uint con_off = bid * MAX_CON * STRIDE;\n\n"))
     // contact_dataの全消去はしない(1env 1024float × スレッド単位の散らばった書き込みが支配的だった)。solver/cfrcは contact_count 個しか読まない。
     << "int ncon = 0, ndet = 0;\n\n"
     << (geom_slot && !par ? "float WK[" + std::to_string(std::max(nslot, 1)) + "];\nfor (int s = 0; s < " + std::to_string(std::max(nslot, 1)) + "; s++) WK[s] = 0.0;\n\n" : std::string())
     // MJMLX_SLEEP_SKIP: geomごとの「眠っているか」を最初に1回だけ読む(ペアごとにグローバルから読むと全ペアで遅い)
     << (geom_slot && skip_fast && !par ? "bool ZG[NG];\nfor (int g = 0; g < NG; g++) { int s_ = SLP_G[g]; ZG[g] = s_ == -2 || (s_ >= 0 && sleep_in[uint(s_)*NBATCH+bid] > 0.5); }\n\n" : std::string())
     << "const int PAIR_STRIDE = 6;\n\n"
     // geomの位置は全ペアで繰り返し使うので、最初に1回だけ(独立なloadをまとめて発行して)ローカルへ読む
     << (par ? "if (lane == 0) QN = 0;\n" + (geom_slot ? "for (int s = lane; s < " + std::to_string(std::max(nslot, 1)) + "; s += " + std::to_string(par_lanes) + ") WK[s] = 0.0;\n" : std::string()) + "for (int g = lane; g < NG; g += " + std::to_string(par_lanes) + ") { GP[g] = vec3(geom_xpos[uint(g*3)*NBATCH+bid], geom_xpos[uint(g*3+1)*NBATCH+bid], geom_xpos[uint(g*3+2)*NBATCH+bid]);" + (geom_slot && skip_fast ? " int s_ = SLP_G[g]; ZG[g] = (s_ == -2 || (s_ >= 0 && sleep_in[uint(s_)*NBATCH+bid] > 0.5)) ? 1 : 0;" : "") + " }\nmemoryBarrierShared();\nbarrier();\n\n"  // レーンで分担して共有メモリへ(全レーンが全geomを読むと同じ読み込みがレーン数倍になる)
            : std::string("vec3 GP[NG];\nfor (int g = 0; g < NG; g++) GP[g] = vec3(geom_xpos[uint(g*3)*NBATCH+bid], geom_xpos[uint(g*3+1)*NBATCH+bid], geom_xpos[uint(g*3+2)*NBATCH+bid]);\n\n"));

  // 球-球/球-カプセル/カプセル-カプセルの解析接触は、該当ペアがあるモデルだけシェーダに含める(無ければ従来と同じGLSL)。
  bool has_spherical = pair_data_host == nullptr;
  for (int p = 0; pair_data_host && p < npairs; p++) {
    int a = int(pair_data_host[p * 6 + 2]), b = int(pair_data_host[p * 6 + 3]);
    if (((a == 2 || a == 3) && (b == 2 || b == 3)) || (a == 2 && b == 5)) has_spherical = true;
  }
  if (has_spherical) ss << "#define MJMLX_HAS_SPHERICAL\n";
  { // 円柱を含む貫入ペアの解析解(0=off、1=円柱-箱/カプセルのみ、2=円柱-円柱も。既定は小シーン2・geom64以上は3、3=軸平行の円柱-円柱の上下接触もEPAなしにする)。円柱-円柱の軸がほぼ平行で中心間が軸方向(上下に重なる面と面の接触)はCPU(libccd)のEPAの接触点まで再現しないと
    // gpu_vs_cpu_cylinder_rest_cylinder が通らないので、その場合だけ従来のEPAに回す。
    const int cyl_mode = getenv("MJMLX_CYL_ANALYTIC") ? atoi(getenv("MJMLX_CYL_ANALYTIC")) : (ng >= 64 ? 3 : 2);  // 大きなシーン(geom64以上)は3(CPUとの1接触点の一致より速度優先)
    ss << "#define MJMLX_CYLF (" << (cyl_mode > 0 ? "true" : "false") << " && (t1 == 5 || t2 == 5) && (t1 == 3 || t1 == 5 || t1 == 6) && (t2 == 3 || t2 == 5 || t2 == 6)"
       << (cyl_mode >= 2 ? "" : " && !(t1 == 5 && t2 == 5)") << (cyl_mode >= 3 ? "" : " && !(t1 == 5 && t2 == 5 && abs(R1[2]*R2[2]+R1[5]*R2[5]+R1[8]*R2[8]) > 0.999 && abs(dot(vec3(R1[2],R1[5],R1[8]), pos2-pos1)) > 0.7*length(pos2-pos1))") << ")\n"; }
  // plane vs capsule/cylinder/box の解析多点接触(MuJoCo mjc_PlaneCapsule/PlaneCylinder/PlaneBox相当)も、該当ペアがあるモデルだけ含める。
  bool has_plane_multi = pair_data_host == nullptr;
  for (int p = 0; pair_data_host && p < npairs; p++) {
    int a = int(pair_data_host[p * 6 + 2]), b = int(pair_data_host[p * 6 + 3]);
    if ((a == 0 && (b == 3 || b == 5 || b == 6)) || (b == 0 && (a == 3 || a == 5 || a == 6))) has_plane_multi = true;
  }
  if (has_plane_multi) ss << "#define MJMLX_HAS_PLANE_MULTI\n";
  // box-box の多点接触(MuJoCo mjc_BoxBox相当)。
  bool has_boxbox = pair_data_host == nullptr;
  for (int p = 0; pair_data_host && p < npairs; p++)
    if (int(pair_data_host[p * 6 + 2]) == 6 && int(pair_data_host[p * 6 + 3]) == 6) has_boxbox = true;
  // capsule-box(MuJoCo mjc_CapsuleBox相当、最大2点)。関数はbox-boxのヘルパ(bb_*)を使う。
  bool has_capsulebox = pair_data_host == nullptr;
  for (int p = 0; pair_data_host && p < npairs; p++)
    if (int(pair_data_host[p * 6 + 2]) == 3 && int(pair_data_host[p * 6 + 3]) == 6) has_capsulebox = true;
  if (has_boxbox || has_capsulebox) { header += boxbox_glsl(); }
  // SDFを含むペアがあるモデルだけSDFの関数・分岐を含める。相手がプリミティブの組があれば解析距離も含める(無ければ従来と同じGLSL)。
  bool has_sdf = pair_data_host == nullptr, has_sdf_prim = pair_data_host == nullptr;
  for (int p = 0; pair_data_host && p < npairs; p++) {
    int a = int(pair_data_host[p * 6 + 2]), b = int(pair_data_host[p * 6 + 3]);
    if (a == 8 || b == 8) { has_sdf = true; int o = a == 8 ? b : a; if (o == 0 || (o >= 2 && o <= 6)) has_sdf_prim = true; }
  }
  std::string sdf_defs = std::string(has_sdf ? "#define MJMLX_HAS_SDF\n" : "") + (has_sdf_prim ? "#define MJMLX_SDF_PRIM\n" : "");
  header = sdf_defs + header;
  if (has_boxbox) ss << "#define MJMLX_HAS_BOXBOX\n";
  if (has_capsulebox) { header += capsulebox_glsl(); ss << "#define MJMLX_HAS_CAPSULEBOX\n"; }

  ss << R"GLSLBODY(
#define MJMLX_EMIT(P, N, D) mjmlx_push_contact(ncon, ndet, int(con_off), MAX_CON, P, N, D, p);
for (int p = P0_; p < NUM_PAIRS; p += PSTEP_) {
    int pd = p * PAIR_STRIDE;
    PAIR_LOAD


#ifdef MJMLX_HAS_SDF
    // (rbound判定の前に処理)
    // SDFを含む組: MuJoCo mjc_SDFと同じく、AABB交差内のHalton点から勾配降下で接触点を探す。接触は複数点を直接書き込む。
    // 相手はSDF、格子に焼いたmesh(MuJoCoのmjc_MeshSDF)、解析式のプリミティブ(plane/sphere/capsule/ellipsoid/cylinder/box)。hfieldは未対応(接触なし)。
    if (t1 == 8 || t2 == 8) {
        if (SDF_INITPOINTS > 0 && sdf_info[g1*20] >= 0.0 && sdf_info[g2*20] >= 0.0) {
            // g2ローカルでの最適化。R21/p21 = g2座標->g1座標
            vec3 pos1 = vec3(geom_xpos[uint(g1*3)*NBATCH+bid], geom_xpos[uint(g1*3+1)*NBATCH+bid], geom_xpos[uint(g1*3+2)*NBATCH+bid]);
            vec3 pos2 = vec3(geom_xpos[uint(g2*3)*NBATCH+bid], geom_xpos[uint(g2*3+1)*NBATCH+bid], geom_xpos[uint(g2*3+2)*NBATCH+bid]);
            if (msl_len(pos1 - pos2) >= rbound_sum) continue;
            mat3 W1, W2;  // 列優先: W[col][row]
            for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) {
                W1[c][r] = geom_xmat[uint(g1*9+r*3+c)*NBATCH+bid];
                W2[c][r] = geom_xmat[uint(g2*9+r*3+c)*NBATCH+bid];
            }
            mat3 R21 = transpose(W1) * W2;
            vec3 p21 = transpose(W1) * (pos2 - pos1);
            mat3 R12 = transpose(R21);
            vec3 p12 = -(R12 * p21);

            // g1フレームでのAABB交差
            vec3 lo1 = vec3(1e10), hi1 = vec3(-1e10), lo2 = vec3(1e10), hi2 = vec3(-1e10);
            vec3 c1 = vec3(sdf_info[g1*20+1], sdf_info[g1*20+2], sdf_info[g1*20+3]);
            vec3 h1 = vec3(sdf_info[g1*20+4], sdf_info[g1*20+5], sdf_info[g1*20+6]);
            vec3 c2 = vec3(sdf_info[g2*20+1], sdf_info[g2*20+2], sdf_info[g2*20+3]);
            vec3 h2 = vec3(sdf_info[g2*20+4], sdf_info[g2*20+5], sdf_info[g2*20+6]);
            for (int k = 0; k < 8; k++) {
                vec3 v1 = c1 + h1 * vec3((k&1) != 0 ? 1.0 : -1.0, (k&2) != 0 ? 1.0 : -1.0, (k&4) != 0 ? 1.0 : -1.0);
                vec3 v2 = R21 * (c2 + h2 * vec3((k&1) != 0 ? 1.0 : -1.0, (k&2) != 0 ? 1.0 : -1.0, (k&4) != 0 ? 1.0 : -1.0)) + p21;
                lo1 = min(lo1, v1); hi1 = max(hi1, v1);
                lo2 = min(lo2, v2); hi2 = max(hi2, v2);
            }
            vec3 lo = max(lo1, lo2), hi = min(hi1, hi2);
#ifdef MJMLX_SDF_PRIM
            bool prim = sdf_info[g1*20+14] > 1.5;  // g1(型番号の小さい側)が解析式のプリミティブ
#endif
            if (all(lessThanEqual(lo, hi))) {
                vec3 known[50];
                int nk = 0;
                for (int i = 0, j = 0; i < SDF_INITPOINTS; i++, j++) {
                    vec3 xg1 = lo + (hi - lo) * vec3(mjmlx_halton(j, 2), mjmlx_halton(j, 3), mjmlx_halton(j, 5));
                    vec3 x = R12 * xg1 + p12;  // g2ローカルへ
                    float dist;
#ifdef MJMLX_SDF_PRIM
                    if (prim) {
                        mjmlx_sdfp_descend(g2, g1, R21, p21, x, 0, SDF_ITERATIONS);
                        dist = mjmlx_sdfp_descend(g2, g1, R21, p21, x, 1, 1);
                    } else
#endif
                    {
                    mjmlx_sdf_descend(g2, g1, R21, p21, x, 0, SDF_ITERATIONS);
                    // 不正確なSDFによる偽の衝突を交差距離で除く
                    dist = mjmlx_sdf_descend(g2, g1, R21, p21, x, 1, 1);
                    }
                    if (dist > 0.0) continue;
                    bool dup = false;
                    for (int q = 0; q < nk; q++) if (distance(x, known[q]) < 1e-9) dup = true;
                    if (dup || nk >= 50) continue;
                    known[nk++] = x;
                    // 接触点・法線: A=B(中間面)を零等値面とする。法線はg1->g2向き
                    vec3 nl;
#ifdef MJMLX_SDF_PRIM
                    if (prim) nl = -mjmlx_sdfp_obj_grad(g2, g1, R21, p21, x, 2); else
#endif
                    nl = -mjmlx_sdf_obj_grad(g2, g1, R21, p21, x, 2);
                    vec3 nw = W2 * msl_norm(nl);
                    vec3 cp = W2 * x + pos2 - nw * (dist * 0.5);
                    mjmlx_push_contact(ncon, ndet, int(con_off), MAX_CON, cp, nw, dist, p);
                }
            }
        }
        continue;
    }
#endif

    if (t1 != 0 && t2 != 0) {
        vec3 c1 = GP[g1];
        vec3 c2 = GP[g2];
        if (msl_len(c1 - c2) >= rbound_sum) continue;
    }

    float c_pos[3], c_norm[3], c_dist;
    bool has_contact = false;

    if (t1 == 0 || t2 == 0) {
        int plane_g = (t1 == 0) ? g1 : g2;
        int xg = (t1 == 0) ? g2 : g1;
        int xt = (t1 == 0) ? t2 : t1;
        vec3 ppos = GP[plane_g];
        float pR[9]; for (int k=0;k<9;k++) pR[k] = geom_xmat[uint(plane_g*9+k)*NBATCH+bid];
        vec3 normal = vec3(pR[2], pR[5], pR[8]);
        vec3 xpos_ = GP[xg];
        float xR[9]; for (int k=0;k<9;k++) xR[k] = geom_xmat[uint(xg*9+k)*NBATCH+bid];
        vec3 xsize = GSIZE(xg);
        int mesh_id = (xt == 7) ? int(geom_dataid_buf[xg]) : 0;
        int adr = (xt == 7) ? int(mesh_vertadr_buf[mesh_id]) : 0;
        int nverts = (xt == 7) ? int(mesh_vertnum_buf[mesh_id]) : 0;

#ifdef MJMLX_HAS_PLANE_MULTI
        if (xt == 3 || xt == 5 || xt == 6) {
            vec3 ax = vec3(xR[2], xR[5], xR[8]);
            if (xt == 3) {
                // カプセル: 両端球それぞれがmargin内なら接触(最大2点)
                for (int k = 0; k < 2; k++) {
                    vec3 e = xpos_ + ax * ((k == 0) ? xsize.y : -xsize.y);
                    float d = msl_dot(e - ppos, normal) - xsize.x;
                    if (d < pair_margin) { vec3 cp = e - normal * (xsize.x + 0.5 * d); MJMLX_EMIT(cp, normal, d); }
                }
            } else if (xt == 6) {
                // 箱: 中心より下側(法線方向成分<=0)の角でmargin内のものを最大4点
                float dc = msl_dot(xpos_ - ppos, normal);
                int nb = 0;
                for (int i = 0; i < 8 && nb < 4; i++) {
                    vec3 lv = vec3(((i & 1) != 0) ? xsize.x : -xsize.x, ((i & 2) != 0) ? xsize.y : -xsize.y, ((i & 4) != 0) ? xsize.z : -xsize.z);
                    vec3 corner = vec3(xR[0]*lv.x+xR[1]*lv.y+xR[2]*lv.z, xR[3]*lv.x+xR[4]*lv.y+xR[5]*lv.z, xR[6]*lv.x+xR[7]*lv.y+xR[8]*lv.z);
                    float ld = msl_dot(normal, corner);
                    float cd = dc + ld;
                    if (cd > pair_margin || ld > 0.0) continue;
                    vec3 cp = xpos_ + corner - normal * (0.5 * cd);
                    MJMLX_EMIT(cp, normal, cd);
                    nb++;
                }
            } else {
                // 円柱: 下側の端面の最深リム点と、その両側120度の2点(平らに置いたとき3点)、上側端面の最深リム点(横倒しで2端)。各点はmargin内のものだけ。
                float pa = msl_dot(normal, ax);
                vec3 lat = -(normal - pa * ax);
                float ll = msl_len(lat);
                lat = (ll > 1e-4) ? lat / ll : vec3(xR[0], xR[3], xR[6]);
                float sg = (pa > 0.0) ? 1.0 : -1.0;
                vec3 cl = xpos_ - ax * (sg * xsize.y), cu = xpos_ + ax * (sg * xsize.y);
                vec3 perp = msl_cross(ax, lat);
                for (int k = 0; k < 4; k++) {
                    vec3 dir = (k == 0 || k == 3) ? lat : (lat * -0.5 + perp * ((k == 1) ? 0.8660254 : -0.8660254));
                    vec3 pt = ((k == 3) ? cu : cl) + dir * xsize.x;
                    float d = msl_dot(pt - ppos, normal);
                    if (d < pair_margin) { vec3 cp = pt - normal * (0.5 * d); MJMLX_EMIT(cp, normal, d); }
                }
            }
        } else
#endif
        {
        vec3 best_w = mjmlx_support(xt, xpos_, xR, xsize, adr, nverts, -normal);
        float best_d = msl_dot(best_w - ppos, normal);
        if (best_d < pair_margin) {
            vec3 cp = best_w - normal * (best_d * 0.5f);  // MuJoCoと同じく2つの面の中点(plane面上の点にすると摩擦行のモーメントアームがずれ、接触力の配分がCPUとずれる)
            c_pos[0]=cp.x; c_pos[1]=cp.y; c_pos[2]=cp.z;
            c_norm[0]=normal.x; c_norm[1]=normal.y; c_norm[2]=normal.z;
            c_dist = best_d;
            has_contact = true;
        }
        }
    } else {
        vec3 pos1 = GP[g1];
        vec3 pos2 = GP[g2];
        float R1[9]; for (int k=0;k<9;k++) R1[k] = geom_xmat[uint(g1*9+k)*NBATCH+bid];
        float R2[9]; for (int k=0;k<9;k++) R2[k] = geom_xmat[uint(g2*9+k)*NBATCH+bid];
        vec3 size1 = GSIZE(g1);
        vec3 size2 = GSIZE(g2);
        int mid1 = (t1 == 7) ? int(geom_dataid_buf[g1]) : 0;
        int mid2 = (t2 == 7) ? int(geom_dataid_buf[g2]) : 0;
        int adr1 = (t1 == 7) ? int(mesh_vertadr_buf[mid1]) : 0;
        int adr2 = (t2 == 7) ? int(mesh_vertadr_buf[mid2]) : 0;
        int nv1 = (t1 == 7) ? int(mesh_vertnum_buf[mid1]) : 0;
        int nv2 = (t2 == 7) ? int(mesh_vertnum_buf[mid2]) : 0;

        bool sphere_box = ((t1 == 2 || t1 == 3) && t2 == 6) || (t1 == 6 && (t2 == 2 || t2 == 3));
#ifdef MJMLX_HAS_SPHERICAL
        // 球-円柱: MuJoCo mjc_SphereCylinder相当。球中心の円柱軸への射影で 側面(球-球) / 端面(平面-球) / 縁(点-球) に分ける(GJK/EPAだと縁や貫入で法線・接触点がずれる)。
        if (t1 == 2 && t2 == 5) {
            float r1 = size1.x, cr = size2.x, ch = size2.y;
            vec3 cax = vec3(R2[2], R2[5], R2[8]);
            vec3 rel = pos1 - pos2;
            float xa = dot(cax, rel);
            vec3 a_proj = cax * xa, p_proj = rel - a_proj;
            float psq = dot(p_proj, p_proj);
            bool side = abs(xa) < ch, cap = psq < cr * cr;
            if (side && cap) { if (ch - abs(xa) < cr - sqrt(psq)) side = false; else cap = false; }
            if (cap && !side) {
                vec3 no = cax * (xa > 0.0 ? 1.0 : -1.0);   // 端面の外向き法線
                float cd = dot(pos1 - (pos2 + no * ch), no);
                if (cd < pair_margin + r1) {
                    float sd = cd - r1;
                    vec3 cp = pos1 - no * (sd * 0.5 + r1);
                    MJMLX_EMIT(cp, -no, sd);
                }
            } else {
                vec3 q; float r2c;
                if (side) { q = pos2 + a_proj; r2c = cr; }
                else { q = pos2 + cax * (xa > 0.0 ? ch : -ch) + p_proj * (cr / sqrt(psq)); r2c = 0.0; }
                vec3 cd3 = q - pos1;
                float cl = length(cd3);
                vec3 nn = cl > 1e-12 ? cd3 / cl : vec3(1.0, 0.0, 0.0);
                float sd = cl - r1 - r2c;
                if (sd < pair_margin) {
                    vec3 cp = pos1 + nn * (r1 + 0.5 * sd);
                    MJMLX_EMIT(cp, nn, sd);
                }
            }
        } else
        // 球-球 / 球-カプセル / カプセル-カプセル: MuJoCo mjc_SphereSphere/SphereCapsule/CapsuleCapsule相当の解析接触。法線はgeom1->geom2、平行カプセルは重なり区間の両端で最大2点。
        if ((t1 == 2 || t1 == 3) && (t2 == 2 || t2 == 3)) {
            float r1 = size1.x, r2 = size2.x;
            vec3 ax1 = vec3(R1[2], R1[5], R1[8]), ax2 = vec3(R2[2], R2[5], R2[8]);
            vec3 q1 = pos1, q2 = pos2;
            vec3 q1b = pos1, q2b = pos2;
            bool two_pts = false;
            if (t1 == 2 && t2 == 3) {
                q2 = pos2 + ax2 * clamp(dot(ax2, pos1 - pos2), -size2.y, size2.y);
            } else if (t1 == 3 && t2 == 3) {
                float h1 = size1.y, h2 = size2.y;
                vec3 dif = pos1 - pos2;
                float bb = dot(ax1, ax2), d1 = dot(ax1, dif), d2 = dot(ax2, dif);
                float det = 1.0 - bb * bb;
                float s1, s2;
                if (det > 1e-6) {
                    s1 = clamp((bb * d2 - d1) / det, -h1, h1);
                    s2 = clamp(d2 + bb * s1, -h2, h2);
                    s1 = clamp(bb * s2 - d1, -h1, h1);
                } else {
                    // 平行: s2 = d2 + bb*s1 が[-h2,h2]に入るs1区間と[-h1,h1]の交差
                    float ea = (-h2 - d2) / bb, eb = (h2 - d2) / bb;
                    float lo = max(-h1, min(ea, eb)), hi = min(h1, max(ea, eb));
                    if (lo <= hi) {
                        s1 = lo;
                        two_pts = (hi - lo) > 1e-6;
                        q1b = pos1 + ax1 * hi; q2b = pos2 + ax2 * clamp(d2 + bb * hi, -h2, h2);
                    } else {
                        s1 = (min(ea, eb) > h1) ? h1 : -h1;
                    }
                    s2 = clamp(d2 + bb * s1, -h2, h2);
                }
                q1 = pos1 + ax1 * s1; q2 = pos2 + ax2 * s2;
            }
            for (int k = 0; k < (two_pts ? 2 : 1); k++) {
                vec3 a = (k == 0) ? q1 : q1b, b = (k == 0) ? q2 : q2b;
                vec3 cd = b - a;
                float cl = length(cd);
                vec3 nn = cl > 1e-12 ? cd / cl : vec3(0.0, 0.0, 1.0);
                float sd = cl - r1 - r2;
                if (sd < pair_margin) {
                    vec3 cp = a + nn * (r1 + 0.5 * sd);
                    MJMLX_EMIT(cp, nn, sd);
                }
            }
        } else
#endif
#ifdef MJMLX_HAS_CAPSULEBOX
        if (t1 == 3 && t2 == 6) {
            vec3 cp2[2]; vec3 cn2[2]; float cd2[2];
            int nb = mjmlx_capsulebox(pos1, R1, size1, pos2, R2, size2, pair_margin, cp2, cn2, cd2);
            for (int bk = 0; bk < nb; bk++) MJMLX_EMIT(cp2[bk], cn2[bk], cd2[bk]);
        } else
#endif
#ifdef MJMLX_HAS_BOXBOX
        if (t1 == 6 && t2 == 6) {
            vec3 bn; vec3 bp[MJMLX_BB_MAXP]; float bd[MJMLX_BB_MAXP];
            int nb = mjmlx_boxbox(pos1, R1, size1, pos2, R2, size2, pair_margin, bn, bp, bd);
            for (int bk = 0; bk < nb; bk++) MJMLX_EMIT(bp[bk], bn, bd[bk]);
        } else
#endif
        if (sphere_box) {
            // 球/カプセル-箱は解析解で求める。GJK/EPAは貫入数mmの接触で重なり判定を外し法線が不定になり、足先が平坦な箱天面に触れた瞬間に横方向の衝撃を出していた。カプセルは軸線上で箱に最も近い点を球とみなす(接触は1点)。
            bool sph_first = (t1 != 6);
            int rt = sph_first ? t1 : t2;
            vec3 sc = sph_first ? pos1 : pos2;  vec3 rsize = sph_first ? size1 : size2;  float sr = rsize.x;
            vec3 bc = sph_first ? pos2 : pos1;  vec3 bh = sph_first ? size2 : size1;
            float BR[9]; for (int k=0;k<9;k++) BR[k] = sph_first ? R2[k] : R1[k];
            if (rt == 3) {
                float RR[9]; for (int k=0;k<9;k++) RR[k] = sph_first ? R1[k] : R2[k];
                vec3 ax = vec3(RR[2], RR[5], RR[8]) * rsize.y;
                vec3 a0 = sc - ax, a1 = sc + ax;
                float lo = 0.0, hi = 1.0;
                for (int it = 0; it < 24; it++) {
                    float m1 = lo + (hi-lo)/3.0, m2 = hi - (hi-lo)/3.0;
                    vec3 r1 = mix(a0, a1, m1) - bc, r2 = mix(a0, a1, m2) - bc;
                    vec3 l1 = vec3(BR[0]*r1.x+BR[3]*r1.y+BR[6]*r1.z, BR[1]*r1.x+BR[4]*r1.y+BR[7]*r1.z, BR[2]*r1.x+BR[5]*r1.y+BR[8]*r1.z);
                    vec3 l2 = vec3(BR[0]*r2.x+BR[3]*r2.y+BR[6]*r2.z, BR[1]*r2.x+BR[4]*r2.y+BR[7]*r2.z, BR[2]*r2.x+BR[5]*r2.y+BR[8]*r2.z);
                    if (mjmlx_box_sdist(l1, bh) < mjmlx_box_sdist(l2, bh)) hi = m2; else lo = m1;
                }
                sc = mix(a0, a1, 0.5*(lo+hi));
            }
            vec3 rel = sc - bc;
            vec3 lc = vec3(BR[0]*rel.x+BR[3]*rel.y+BR[6]*rel.z, BR[1]*rel.x+BR[4]*rel.y+BR[7]*rel.z, BR[2]*rel.x+BR[5]*rel.y+BR[8]*rel.z);
            vec3 q = vec3(clamp(lc.x,-bh.x,bh.x), clamp(lc.y,-bh.y,bh.y), clamp(lc.z,-bh.z,bh.z));
            vec3 dl = lc - q;
            float dd = msl_len(dl);
            vec3 nl;  // 箱から球へ向かう単位法線(箱ローカル)
            float sd;
            if (dd > 1e-9) { nl = dl / dd; sd = dd - sr; }
            else {
                vec3 pen = vec3(bh.x-abs(lc.x), bh.y-abs(lc.y), bh.z-abs(lc.z));
                if (pen.x <= pen.y && pen.x <= pen.z) { nl = vec3(lc.x >= 0.0 ? 1.0 : -1.0, 0.0, 0.0); sd = -pen.x - sr; }
                else if (pen.y <= pen.z) { nl = vec3(0.0, lc.y >= 0.0 ? 1.0 : -1.0, 0.0); sd = -pen.y - sr; }
                else { nl = vec3(0.0, 0.0, lc.z >= 0.0 ? 1.0 : -1.0); sd = -pen.z - sr; }
            }
            if (sd < pair_margin) {
                vec3 nw = vec3(BR[0]*nl.x+BR[1]*nl.y+BR[2]*nl.z, BR[3]*nl.x+BR[4]*nl.y+BR[5]*nl.z, BR[6]*nl.x+BR[7]*nl.y+BR[8]*nl.z);
                vec3 qw = vec3(BR[0]*q.x+BR[1]*q.y+BR[2]*q.z, BR[3]*q.x+BR[4]*q.y+BR[5]*q.z, BR[6]*q.x+BR[7]*q.y+BR[8]*q.z) + bc;
                vec3 cp = qw + nw * (sd * 0.5);  // 箱側の最近点と球表面点の中点
                vec3 n12 = sph_first ? -nw : nw;  // 接触法線はgeom1->geom2向き
                c_pos[0]=cp.x; c_pos[1]=cp.y; c_pos[2]=cp.z;
                c_norm[0]=n12.x; c_norm[1]=n12.y; c_norm[2]=n12.z;
                c_dist=sd; has_contact=true;
            }
        } else {
        #define SUPPORT1(DIR) mjmlx_support(t1, pos1, R1, size1, adr1, nv1, DIR)
        #define SUPPORT2(DIR) mjmlx_support(t2, pos2, R2, size2, adr2, nv2, DIR)

        //GJK_BEGIN
        vec3 dir = pos2 - pos1;
        if (msl_len(dir) < 1e-12f) dir = vec3(1,0,0);

        vec3 sdiff[4], sa_pts[4], sb_pts[4];
        int sn = 0;
        vec3 sup_a = SUPPORT1(dir);
        vec3 sup_b = SUPPORT2(-dir);
        sdiff[0] = sup_a - sup_b; sa_pts[0] = sup_a; sb_pts[0] = sup_b;
        sn = 1; dir = -sdiff[0];
        if (msl_len(dir) < 1e-12f) dir = vec3(1,0,0);
        bool gjk_overlap = false;

        for (int iter = 0; iter < 32; iter++) {
            sup_a = SUPPORT1(dir);
            sup_b = SUPPORT2(-dir);
            vec3 new_sd = sup_a - sup_b;
            if (msl_dot(new_sd, dir) < 0.0) break;
            sdiff[sn] = new_sd; sa_pts[sn] = sup_a; sb_pts[sn] = sup_b;
            sn++;
            if (sn == 2) {
                vec3 A=sdiff[1], B=sdiff[0], AB=B-A, AO=-A;
                if (msl_dot(AB,AO)>0.0) { dir=msl_cross(msl_cross(AB,AO),AB); if(msl_len(dir)<1e-12f)dir=AO; }
                else { sdiff[0]=A;sa_pts[0]=sa_pts[1];sb_pts[0]=sb_pts[1];sn=1;dir=AO; }
            } else if (sn == 3) {
                vec3 A=sdiff[2],B=sdiff[1],C=sdiff[0],AB=B-A,AC=C-A,AO=-A;
                vec3 ABC=msl_cross(AB,AC);
                if (msl_dot(msl_cross(ABC,AC),AO)>0.0) { sdiff[0]=C;sdiff[1]=A;sa_pts[0]=sa_pts[0];sa_pts[1]=sa_pts[2];sb_pts[0]=sb_pts[0];sb_pts[1]=sb_pts[2];sn=2;dir=msl_cross(msl_cross(AC,AO),AC);if(msl_len(dir)<1e-12f)dir=AO; }
                else if (msl_dot(msl_cross(AB,ABC),AO)>0.0) { sdiff[0]=B;sdiff[1]=A;sa_pts[0]=sa_pts[1];sa_pts[1]=sa_pts[2];sb_pts[0]=sb_pts[1];sb_pts[1]=sb_pts[2];sn=2;dir=msl_cross(msl_cross(AB,AO),AB);if(msl_len(dir)<1e-12f)dir=AO; }
                else if (msl_dot(ABC,AO)>0.0) { dir=ABC; }
                else { vec3 t=sdiff[0];sdiff[0]=sdiff[1];sdiff[1]=t;t=sa_pts[0];sa_pts[0]=sa_pts[1];sa_pts[1]=t;t=sb_pts[0];sb_pts[0]=sb_pts[1];sb_pts[1]=t;dir=-ABC; }
            } else if (sn == 4) {
                vec3 A=sdiff[3],B=sdiff[2],C=sdiff[1],D=sdiff[0];
                vec3 AB=B-A,AC=C-A,AD=D-A,AO=-A;
                vec3 ABC=msl_cross(AB,AC),ACD=msl_cross(AC,AD),ADB=msl_cross(AD,AB);
                bool abc_o=msl_dot(ABC,AO)>0.0, acd_o=msl_dot(ACD,AO)>0.0, adb_o=msl_dot(ADB,AO)>0.0;
                if (!abc_o&&!acd_o&&!adb_o) { gjk_overlap=true; break; }
                if (abc_o) { sdiff[0]=C;sdiff[1]=B;sdiff[2]=A;sa_pts[0]=sa_pts[1];sa_pts[1]=sa_pts[2];sa_pts[2]=sa_pts[3];sb_pts[0]=sb_pts[1];sb_pts[1]=sb_pts[2];sb_pts[2]=sb_pts[3];sn=3;dir=ABC; }
                else if (acd_o) { sdiff[0]=D;sdiff[1]=C;sdiff[2]=A;sa_pts[2]=sa_pts[3];sb_pts[2]=sb_pts[3];sn=3;dir=ACD; }
                else { vec3 ts;sdiff[0]=B;sdiff[1]=D;sdiff[2]=A;ts=sa_pts[0];sa_pts[0]=sa_pts[2];sa_pts[2]=sa_pts[3];sa_pts[1]=ts;ts=sb_pts[0];sb_pts[0]=sb_pts[2];sb_pts[2]=sb_pts[3];sb_pts[1]=ts;sn=3;dir=ADB; }
            }
            if (msl_len(dir) < 1e-12f) dir = vec3(1,0,0);
        }

        bool defer_ = false;
        MJMLX_DEFER_HOOK
        if (!gjk_overlap) {
            vec3 p0=sdiff[0], p1=(sn>=2)?sdiff[1]:sdiff[0];
            vec3 seg=p1-p0; float seg_sq=msl_dot(seg,seg);
            float t=(seg_sq>1e-12f)?-msl_dot(p0,seg)/seg_sq:0.0f;
            t=clamp(t,0.0f,1.0f);
            float gap_d=msl_len(p0+seg*t);
            if (gap_d < pair_margin) {
                vec3 wa=sa_pts[0]+(sa_pts[min(sn-1,1)]-sa_pts[0])*t;
                vec3 wb=sb_pts[0]+(sb_pts[min(sn-1,1)]-sb_pts[0])*t;
                vec3 n=msl_norm(wb-wa);  // geom1->geom2向き(分離時のwa-wbは2->1向き)
                vec3 cp=(wa+wb)*0.5f;
                c_pos[0]=cp.x;c_pos[1]=cp.y;c_pos[2]=cp.z;
                c_norm[0]=n.x;c_norm[1]=n.y;c_norm[2]=n.z;
                c_dist=gap_d; has_contact=true;
            }
        } else if (!defer_) {
            float bw=1e30f; vec3 bn=vec3(0,0,1),bpa,bpb;
            const float D=0.577350269f;
            vec3 sd[14]=vec3[](vec3(1,0,0),vec3(-1,0,0),vec3(0,1,0),vec3(0,-1,0),vec3(0,0,1),vec3(0,0,-1),
                vec3(D,D,D),vec3(-D,D,D),vec3(D,-D,D),vec3(D,D,-D),
                vec3(-D,-D,D),vec3(-D,D,-D),vec3(D,-D,-D),vec3(-D,-D,-D));
            for (int si=0;si<14;si++) {
                vec3 d=sd[si];
                vec3 pa=SUPPORT1(d), pb=SUPPORT2(-d);
                float w=msl_dot(pa-pb,d);
                if(w<bw){bw=w;bn=d;bpa=pa;bpb=pb;}
            }
            //GJK_EXTRA
            for (int fi=0;fi<4&&sn>=3;fi++) {
                vec3 e1,e2;
                if(fi==0){e1=sdiff[1]-sdiff[0];e2=sdiff[2]-sdiff[0];}
                else if(fi==1){e1=sdiff[2]-sdiff[0];e2=sdiff[min(sn-1,3)]-sdiff[0];}
                else if(fi==2){e1=sdiff[min(sn-1,3)]-sdiff[0];e2=sdiff[1]-sdiff[0];}
                else{e1=sdiff[2]-sdiff[1];e2=sdiff[min(sn-1,3)]-sdiff[1];}
                vec3 fn=msl_cross(e1,e2);
                if(msl_len(fn)<1e-8f)continue;
                fn=msl_norm(fn);
                for(int s=-1;s<=1;s+=2){
                    vec3 d=fn*float(s);
                    vec3 pa=SUPPORT1(d), pb=SUPPORT2(-d);
                    float w=msl_dot(pa-pb,d);
                    if(w<bw){bw=w;bn=d;bpa=pa;bpb=pb;}
                }
            }
            float pen=max(bw,0.0f);
            vec3 cp=(bpa+bpb)*0.5f;
            c_pos[0]=cp.x;c_pos[1]=cp.y;c_pos[2]=cp.z;
            c_norm[0]=bn.x;c_norm[1]=bn.y;c_norm[2]=bn.z;
            c_dist=-pen; has_contact=true;
        }
        //GJK_END
        // 貫入側は本物のEPAで法線・深さ・接触点を求める(上の14方向探索は粗く、平らな面の接触点が面の端に飛んで横向きのトルクを生んでいた)。
        // GJKの最終四面体から多面体を広げ、原点に最も近い面が動かなくなったら、その面上の重心座標で両geom上の最近点を出す。退化したら上の結果のまま。
        if (gjk_overlap && !defer_ && !(MJMLX_CYLF)) {
            vec3 ev[24], eA[24], eB[24];
            int ef[144];
            vec3 efn[48]; float efd[48];
            int nf = 0, nvv = 4;
            for (int k = 0; k < 4; k++) { ev[k] = sdiff[k]; eA[k] = sa_pts[k]; eB[k] = sb_pts[k]; }
            {
                int tri[12] = int[](0,1,2, 0,3,1, 0,2,3, 1,3,2);
                for (int f = 0; f < 4; f++) {
                    vec3 fnn; float fdd; bool fl;
                    if (mjmlx_epa_face(ev[tri[f*3]], ev[tri[f*3+1]], ev[tri[f*3+2]], fnn, fdd, fl)) {
                        ef[nf*3] = tri[f*3]; ef[nf*3+1] = fl ? tri[f*3+2] : tri[f*3+1]; ef[nf*3+2] = fl ? tri[f*3+1] : tri[f*3+2];
                        efn[nf] = fnn; efd[nf] = fdd; nf++;
                    }
                }
            }
            for (int it = 0; it < 24 && nf >= 4; it++) {
                int bf = 0;
                for (int f = 1; f < nf; f++) if (efd[f] < efd[bf]) bf = f;
                vec3 en = efn[bf];
                vec3 esa = SUPPORT1(en), esb = SUPPORT2(-en);
                vec3 esp = esa - esb;
                if (msl_dot(esp, en) - efd[bf] < 1e-5 || nvv >= 24) break;
                ev[nvv] = esp; eA[nvv] = esa; eB[nvv] = esb;
                int nvi = nvv; nvv++;
                int he[64]; int nh = 0;
                for (int f = nf - 1; f >= 0; f--) {
                    if (msl_dot(efn[f], esp - ev[ef[f*3]]) > 1e-7) {
                        for (int e = 0; e < 3; e++) {
                            int u = ef[f*3+e], v = ef[f*3+(e+1)%3];
                            bool found = false;
                            for (int h = 0; h < nh; h++) if (he[h*2] == v && he[h*2+1] == u) { he[h*2] = he[(nh-1)*2]; he[h*2+1] = he[(nh-1)*2+1]; nh--; found = true; break; }
                            if (!found && nh < 32) { he[nh*2] = u; he[nh*2+1] = v; nh++; }
                        }
                        nf--;
                        for (int k = 0; k < 3; k++) ef[f*3+k] = ef[nf*3+k];
                        efn[f] = efn[nf]; efd[f] = efd[nf];
                    }
                }
                for (int h = 0; h < nh && nf < 48; h++) {
                    vec3 fnn; float fdd; bool fl;
                    int i0 = he[h*2], i1 = he[h*2+1];
                    if (mjmlx_epa_face(ev[i0], ev[i1], ev[nvi], fnn, fdd, fl)) {
                        ef[nf*3] = i0; ef[nf*3+1] = fl ? nvi : i1; ef[nf*3+2] = fl ? i1 : nvi;
                        efn[nf] = fnn; efd[nf] = fdd; nf++;
                    }
                }
                if (nf < 4) break;
            }
            if (nf >= 4) {
                int bf = 0;
                for (int f = 1; f < nf; f++) if (efd[f] < efd[bf]) bf = f;
                int i0 = ef[bf*3], i1 = ef[bf*3+1], i2 = ef[bf*3+2];
                vec3 fa = ev[i0], fb = ev[i1], fc = ev[i2];
                vec3 pp = efn[bf] * efd[bf];
                vec3 q0 = fb - fa, q1 = fc - fa, q2 = pp - fa;
                float d00 = msl_dot(q0, q0), d01 = msl_dot(q0, q1), d11 = msl_dot(q1, q1), d20 = msl_dot(q2, q0), d21 = msl_dot(q2, q1);
                float den = d00 * d11 - d01 * d01;
                if (abs(den) > 1e-14) {
                    float bv = (d11 * d20 - d01 * d21) / den, bw2 = (d00 * d21 - d01 * d20) / den;
                    float bu = 1.0 - bv - bw2;
                    bu = max(bu, 0.0); bv = max(bv, 0.0); bw2 = max(bw2, 0.0);
                    float bs = bu + bv + bw2;
                    bu /= bs; bv /= bs; bw2 /= bs;
                    vec3 wa = eA[i0] * bu + eA[i1] * bv + eA[i2] * bw2;
                    vec3 wb = eB[i0] * bu + eB[i1] * bv + eB[i2] * bw2;
                    vec3 cp = (wa + wb) * 0.5;
                    c_pos[0] = cp.x; c_pos[1] = cp.y; c_pos[2] = cp.z;
                    c_norm[0] = efn[bf].x; c_norm[1] = efn[bf].y; c_norm[2] = efn[bf].z;
                    c_dist = -efd[bf]; has_contact = true;
                }
            }
        }
        // 円柱を含む貫入ペア(MJMLX_CYL_ANALYTIC、既定on)はEPAを使わず、貫入深さ=min_d h(d)(h=差集合の支持関数)を面法線・軸・外積などの候補方向と勾配降下で求める。
        // 接触点は法線のまわりの3方向の支持点がなす三角形上でEPAと同じ重心座標を取る(平面同士の接触は面の中ほどに置く)。EPAの24反復+面リスト(privateメモリ)が衝突コストの主因だった。
        if (gjk_overlap && !defer_ && MJMLX_CYLF) {
            vec3 ax1[3], ax2[3];
            for (int k = 0; k < 3; k++) { ax1[k] = vec3(R1[k], R1[3+k], R1[6+k]); ax2[k] = vec3(R2[k], R2[3+k], R2[6+k]); }
            float hb = 1e30; vec3 nb = vec3(0.0, 0.0, 1.0);
            for (int si = 0; si < 13; si++) {
                vec3 c;
                if (si < 3) c = ax1[si]; else if (si < 6) c = ax2[si-3];
                else if (si < 9) c = (t1 == 5) ? msl_cross(ax1[2], ax2[si-6]) : msl_cross(ax2[2], ax1[si-6]);
                else if (si < 12) c = (t1 == 5 && t2 == 5) ? msl_cross(ax2[2], ax1[si-9]) : vec3(0.0);
                else c = pos2 - pos1;
                float cl = msl_len(c);
                if (cl < 1e-6) continue;
                c /= cl;
                for (int sg = 0; sg < 2; sg++) {
                    vec3 d = sg == 0 ? c : -c;
                    float h = msl_dot(SUPPORT1(d) - SUPPORT2(-d), d);
                    if (h < hb) { hb = h; nb = d; }
                }
            }
            float stp = 0.5;
            for (int it = 0; it < 8; it++) {
                vec3 p = SUPPORT1(nb) - SUPPORT2(-nb);
                vec3 g = p - nb * msl_dot(p, nb);
                float pl = max(msl_len(p), 1e-6);
                if (msl_len(g) < 1e-5 * pl) break;
                vec3 dn = msl_norm(nb - g * (stp / pl));
                float h = msl_dot(SUPPORT1(dn) - SUPPORT2(-dn), dn);
                if (h < hb) { hb = h; nb = dn; } else stp *= 0.5;
            }
            vec3 tt1 = msl_norm(msl_cross(nb, abs(nb.x) < 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0)));
            vec3 tt2 = msl_cross(nb, tt1);
            vec3 qa[4], qb[4], ca = vec3(0.0), cb = vec3(0.0);
            for (int k = 0; k < 4; k++) {
                vec3 tv = (k < 2) ? tt1 : tt2;
                vec3 dk = msl_norm(nb + ((k & 1) == 0 ? 0.25 : -0.25) * tv);
                qa[k] = SUPPORT1(dk); qb[k] = SUPPORT2(-dk);
                ca += qa[k] * 0.25; cb += qb[k] * 0.25;
            }
            float ea = 0.0, eb = 0.0;
            for (int k = 0; k < 4; k++) { ea = max(ea, msl_dot(qa[k] - ca, qa[k] - ca)); eb = max(eb, msl_dot(qb[k] - cb, qb[k] - cb)); }
            vec3 cp = (ea <= eb) ? ca - nb * (hb * 0.5) : cb + nb * (hb * 0.5);  // 小さい方の接触面の中心(面同士が重なる領域の中心の近似)
            c_pos[0] = cp.x; c_pos[1] = cp.y; c_pos[2] = cp.z;
            c_norm[0] = nb.x; c_norm[1] = nb.y; c_norm[2] = nb.z;
            c_dist = -max(hb, 0.0); has_contact = true;
        }
        #undef SUPPORT1
        #undef SUPPORT2
        }
    }

    if (has_contact) {
        vec3 ep = vec3(c_pos[0], c_pos[1], c_pos[2]), en = vec3(c_norm[0], c_norm[1], c_norm[2]);
        MJMLX_EMIT(ep, en, c_dist);
    }
}

PAR_TAIL
)GLSLBODY";

  // ペア表(geom id・型・margin・半径和)はモデル定数なのでシェーダのconst配列に焼き込み、ペアごとのグローバル読み込みをなくす。
  std::string body = ss.str();
  {
    auto rep1 = [&](const std::string& a, const std::string& b) { size_t q = body.find(a); if(q == std::string::npos) throw std::logic_error("mjmlx collision: " + a); body.replace(q, a.size(), b); };
    if(par) {
      // GJKで貫入と分かったペア(EPAが重い)は共有メモリの待ち行列に積み、全ペアの走査後に全レーンで均等に分けてEPAを回す(1レーンだけEPAで他が遊ぶワープ内の偏りをなくす)。
      { size_t q = body.find("for (int p = P0_; p < NUM_PAIRS; p += PSTEP_) {"); if(q == std::string::npos) throw std::logic_error("mjmlx collision: loop");
        body.replace(q, 47, "for (int ph_ = 0; ph_ < 2; ph_++) {\n if (ph_ == 1) { memoryBarrierShared(); barrier(); }\n int nit_ = ph_ == 0 ? NUM_PAIRS : min(QN, 512);\n for (int it_ = lane; it_ < nit_; it_ += " + std::to_string(par_lanes) + ") {\n int p = ph_ == 0 ? it_ : QP[it_];");
        size_t h = body.find("MJMLX_DEFER_HOOK"); body.replace(h, 16, "if (gjk_overlap && ph_ == 0) { { int q_ = atomicAdd(QN, 1); if (q_ < 512) { QP[q_] = p; defer_ = true; } } }"); }
      rep1("PAR_TAIL", "}\nPAR_TAIL");
      rep1("PAR_TAIL", "PL_CNT[lane] = ncon; PL_DET[lane] = ndet;\nmemoryBarrierBuffer(); memoryBarrierShared(); barrier();\n"
        "int off_ = 0, tot_ = 0, det_ = 0;\n"
        "for (int i_ = 0; i_ < " + std::to_string(par_lanes) + "; i_++) { if (i_ < lane) off_ += PL_CNT[i_]; tot_ += PL_CNT[i_]; det_ += PL_DET[i_]; }\n"
        "uint fo_ = bid * uint(FMAX) * 8u;\n"
        "for (int k_ = 0; k_ < ncon && off_ + k_ < FMAX; k_++) for (int c_ = 0; c_ < 8; c_++) contact_data[fo_ + uint(off_ + k_) * 8u + uint(c_)] = contact_stage[con_off + uint(k_) * 8u + uint(c_)];\n"
        "if (lane == 0) { int fin_ = min(tot_, FMAX); contact_count[bid] = float(fin_); contact_overflow[bid] = float(det_ - fin_); }");
    } else {
      rep1("int p = P0_; p < NUM_PAIRS; p += PSTEP_", "int p = 0; p < NUM_PAIRS; p++");
      rep1("MJMLX_DEFER_HOOK", "");
      rep1("PAR_TAIL", "contact_count[bid] = float(ncon);\ncontact_overflow[bid] = float(ndet - ncon);");
    }
  }
  if(par) for(size_t q; (q = push_fn.find("contact_data")) != std::string::npos;) push_fn.replace(q, 12, "contact_stage");
  header += push_fn;
  std::string pair_load = "int g1 = int(pair_data[pd+0]), g2 = int(pair_data[pd+1]);\n    int t1 = int(pair_data[pd+2]), t2 = int(pair_data[pd+3]);\n    float pair_margin = pair_data[pd+4];\n    float rbound_sum = pair_data[pd+5];";
  const int gen_n = std::max(nloop, 1);  // GLSLに長さ0の配列は作れない
  // ペアが多いと定数配列がスレッドごとのprivateメモリに展開されて急に遅くなり(RTX3060で1000ペア超から50物体では約80倍)、シェーダも肥大してvkCreateComputePipelinesが失敗する(6643ペア)ので、512ペアまでだけ焼き込み、それ以上はバッファ読みにする(小さいシーンでは速度差なし)。
  if(pair_data_host && (hf || (nloop <= 512 && !getenv("MJMLX_COLL_GENERIC")))) {
    std::ostringstream pc;
    pc.precision(9);
    auto arr_i = [&](const char* name, int k) { pc << "const int " << name << "[" << gen_n << "] = int[]("; for(int i = 0; i < gen_n; i++) pc << (nloop ? int(pair_data_host[keep[i] * 6 + k]) : 0) << (i + 1 < gen_n ? "," : ""); pc << ");\n"; };
    auto arr_f = [&](const char* name, int k) { pc << "const float " << name << "[" << gen_n << "] = float[]("; for(int i = 0; i < gen_n; i++) { std::ostringstream f; f.precision(9); f << (nloop ? pair_data_host[keep[i] * 6 + k] : 0.0f); std::string t = f.str(); if(t.find('.') == std::string::npos && t.find('e') == std::string::npos) t += ".0"; pc << t << "f" << (i + 1 < gen_n ? "," : ""); } pc << ");\n"; };
    arr_i("PD_G1", 0); arr_i("PD_G2", 1); arr_i("PD_T1", 2); arr_i("PD_T2", 3); arr_f("PD_M", 4); arr_f("PD_R", 5);
    if(hf) { pc << "const int PD_ID[" << gen_n << "] = int[]("; for(int i = 0; i < gen_n; i++) pc << (nloop ? keep[i] : 0) << (i + 1 < gen_n ? "," : ""); pc << ");\n"; }
    header += pc.str();
    pair_load = "int g1 = PD_G1[p], g2 = PD_G2[p];\n    int t1 = PD_T1[p], t2 = PD_T2[p];\n    float pair_margin = PD_M[p];\n    float rbound_sum = PD_R[p];";
  }
  // DR_GEOM_SIZE: sizeをenv別SoA(gsize_env[(g*3+k)*NBATCH+bid])から読み、bounding radius和をnominalとの差で補正する。無効ならgeom_size_bufのまま(追加コスト0)。
  std::string gsize_def = "#define GSIZE(G) vec3(geom_size_buf[(G)*3], geom_size_buf[(G)*3+1], geom_size_buf[(G)*3+2])\n";
  if(rand & DR_GEOM_SIZE) {
    gsize_def = "#define GSIZE(G) vec3(gsize_env[uint((G)*3)*NBATCH+bid], gsize_env[uint((G)*3+1)*NBATCH+bid], gsize_env[uint((G)*3+2)*NBATCH+bid])\n"
                "#define GSIZE_NOM(G) vec3(geom_size_buf[(G)*3], geom_size_buf[(G)*3+1], geom_size_buf[(G)*3+2])\n";
    header += "float mjmlx_rb(int t, vec3 s) { return t == 2 ? s.x : (t == 3 || t == 5 ? length(s.xy) : (t == 6 ? length(s) : (t == 4 ? max(s.x, max(s.y, s.z)) : 0.0))); }\n";
    pair_load += "\n    rbound_sum += mjmlx_rb(t1, GSIZE(g1)) - mjmlx_rb(t1, GSIZE_NOM(g1)) + mjmlx_rb(t2, GSIZE(g2)) - mjmlx_rb(t2, GSIZE_NOM(g2));";
  }
  if(geom_slot) {
    // 眠っている物体どうし(静止物を含む)のペアは計算しない。眠っている物体に起きている物体が近づいたら起こす(次のstepで眠りが解ける)。
    std::ostringstream sl;
    sl << "const int SLP_G[" << std::max(ng, 1) << "] = int[](";
    for(int g = 0; g < std::max(ng, 1); g++) sl << (g < ng ? (*geom_slot)[g] : -1) << (g + 1 < std::max(ng, 1) ? "," : "");
    sl << ");\n";
    header += sl.str();
    if(skip_fast) {
      // MJMLX_SLEEP_SKIP: ペア表の他の列を読む前に(g1,g2だけで)眠っている同士を落とし、起こす判定は半径和を読んだあとに回す。
      const size_t nl = pair_load.find('\n');
      pair_load = pair_load.substr(0, nl) + "\n    int s1_ = SLP_G[g1], s2_ = SLP_G[g2];\n    bool z1_ = ZG[g1]" + std::string(par ? " != 0" : "") + ", z2_ = ZG[g2]" + std::string(par ? " != 0" : "") + ";\n    if (z1_ && z2_) continue;" + pair_load.substr(nl) +
                  "\n    if (z1_ != z2_) { int sl_ = z1_ ? s1_ : s2_; if (sl_ >= 0 && length(GP[g1] - GP[g2]) < rbound_sum + 0.01) WK[sl_] = 1.0; }";
    } else pair_load += R"GLSL(
    {
        int s1_ = SLP_G[g1], s2_ = SLP_G[g2];
        bool z1_ = s1_ == -2 || (s1_ >= 0 && sleep_in[uint(s1_)*NBATCH+bid] > 0.5);
        bool z2_ = s2_ == -2 || (s2_ >= 0 && sleep_in[uint(s2_)*NBATCH+bid] > 0.5);
        if (z1_ && z2_) continue;
        if (z1_ != z2_) {
            int sl_ = z1_ ? s1_ : s2_;
            if (sl_ >= 0 && length(GP[g1] - GP[g2]) < rbound_sum + 0.01) WK[sl_] = 1.0;
        }
    })GLSL";
  }
  // COLL_AWAKE: 次のペアの表と読み込みを先に発行して、ペア番号が実行時の値でも読み込み遅延をペア処理に隠す(元のループはpが定数加算なので読み込みが先行する)
  const bool awake_pf = use_awake && pair_load.find("pair_data[pd+") != std::string::npos;
  if(awake_pf) for(int k = 0; k < 6; k++) { const std::string a = "pair_data[pd+" + std::to_string(k) + "]", b = "pc" + std::to_string(k) + "_"; for(size_t q = pair_load.find(a); q != std::string::npos; q = pair_load.find(a)) pair_load.replace(q, a.size(), b); }
  { size_t q = body.find("PAIR_LOAD"); if(q != std::string::npos) body.replace(q, 9, pair_load); }
  if(use_awake) {
    const std::string head = "for (int p = 0; p < NUM_PAIRS; p++) {\n    int pd = p * PAIR_STRIDE;\n";
    size_t q = body.find(head);
    const std::string tail = "\n}\n\ncontact_count[bid] = float(ncon);";
    size_t e = body.find(tail);
    if(q == std::string::npos || e == std::string::npos) throw std::logic_error("mjmlx collision: COLL_AWAKEの置換位置が見つからない");
    const int ent0 = 1 + 2 * nslot;
    const std::string E0 = std::to_string(ent0);
    std::string nh = "const int NSLOT_C = " + std::to_string(nslot) + ";\n"
      "bool ZL[NSLOT_C];\nfor (int s_ = 0; s_ < NSLOT_C; s_++) ZL[s_] = sleep_in[uint(s_)*NBATCH+bid] > 0.5;\n";
    if(awake_pf) nh += "float pf0_ = 0.0, pf1_ = 0.0, pf2_ = 0.0, pf3_ = 0.0, pf4_ = 0.0, pf5_ = 0.0;\n";
    nh += "for (int seg_ = -1; seg_ < NSLOT_C; seg_++) {\n"
          "  int lo_, hi_;\n"
          "  if (seg_ < 0) { lo_ = 0; hi_ = int(pair_lists[0]); }\n"
          "  else { if (ZL[seg_]) continue; lo_ = int(pair_lists[1+2*seg_]); hi_ = int(pair_lists[2+2*seg_]); }\n";
    const std::string pf = "{ int pn_ = (ncode_ >> 8) * PAIR_STRIDE; pf0_ = pair_data[pn_]; pf1_ = pair_data[pn_+1]; pf2_ = pair_data[pn_+2]; pf3_ = pair_data[pn_+3]; pf4_ = pair_data[pn_+4]; pf5_ = pair_data[pn_+5]; }";
    if(awake_pf) {
      nh += "  int ncode_ = 0;\n  if (lo_ < hi_) { ncode_ = int(pair_lists[" + E0 + " + lo_]); " + pf + " }\n"
            "  for (int li_ = lo_; li_ < hi_; li_++) {\n"
            "    int code_ = ncode_;\n"
            "    float pc0_ = pf0_, pc1_ = pf1_, pc2_ = pf2_, pc3_ = pf3_, pc4_ = pf4_, pc5_ = pf5_;\n"
            "    if (li_ + 1 < hi_) { ncode_ = int(pair_lists[" + E0 + " + li_ + 1]); " + pf + " }\n";
    } else {
      nh += "  for (int li_ = lo_; li_ < hi_; li_++) {\n"
            "    int code_ = int(pair_lists[" + E0 + " + li_]);\n";
    }
    nh += "    int p = code_ >> 8, t_ = (code_ & 255) - 1;\n"
          "    if (t_ >= 0 && t_ < seg_ && !ZL[t_]) continue;\n"  // 相手の方が小さい番号で起きていれば、そちらの列で処理する
          "    int pd = p * PAIR_STRIDE;\n";
    body.replace(e, tail.size(), "\n}\n}\n\ncontact_count[bid] = float(ncon);");
    body.replace(q, head.size(), nh);
  }

  body = gsize_def + body;
  // GJK断片(マーカ間)を取り出し、マーカ行は(hfieldの有無によらず)本体から除く。
  const std::string kB = "        //GJK_BEGIN\n", kE = "        //GJK_END\n", kX = "            //GJK_EXTRA\n";
  size_t gb = body.find(kB), ge = body.find(kE);
  std::string gjk = body.substr(gb + kB.size(), ge - gb - kB.size());
  for(const std::string& mk : {kB, kE, kX}) { size_t q = body.find(mk); body.erase(q, mk.size()); }
  { const std::string fb = "} else if (!defer_) {"; size_t q = body.find(fb); if(q == std::string::npos) throw std::logic_error("mjmlx collision: fb"); body.replace(q, fb.size(), "} else if (!defer_ && !(MJMLX_CYLF)) {"); }
  std::vector<std::string> inputs = {"geom_xpos", "geom_xmat", "mesh_verts", "pair_data", "mesh_vertadr_buf", "mesh_vertnum_buf", "geom_dataid_buf", "geom_size_buf", "sdf_info", "sdf_grid"};

  if(hf) {
    // 汎用ループのペア番号は元の番号に戻す
    for(size_t q; (q = body.find("float(p)")) != std::string::npos;) body.replace(q, 8, "float(PD_ID[p])");
    inputs.push_back("hf_data");
    std::ostringstream hc;
    auto ints = [&](const char* name, const std::vector<int>& v) { hc << "const int " << name << "[" << v.size() << "] = int[]("; for(size_t i = 0; i < v.size(); i++) hc << v[i] << (i + 1 < v.size() ? "," : ""); hc << ");\n"; };
    ints("HF_NROW", hf->nrow); ints("HF_NCOL", hf->ncol); ints("HF_ADR", hf->adr);
    hc << "const float HF_SIZE[" << hf->size.size() << "] = float[](";
    for(size_t i = 0; i < hf->size.size(); i++) hc << hfield_float_lit(hf->size[i]) << (i + 1 < hf->size.size() ? "," : "");
    hc << ");\n";
    hc << R"GLSL(
vec3 mjmlx_hf_prism_support(vec3 PV[6], vec3 d) {
    vec3 b = PV[0]; float bd = dot(PV[0], d);
    for (int k = 1; k < 6; k++) { float dd = dot(PV[k], d); if (dd > bd) { bd = dd; b = PV[k]; } }
    return b;
}
)GLSL";
    // 非重なり側の法線はhfield->geom向き、貫入側の接触点はgeom側の最深点と面の中点(球の真下に置く)にする。さらに貫入方向の候補に三角柱の面法線(上面・底面・側面)を足す。
    std::string g = gjk;
    auto rep = [&](const std::string& a, const std::string& b) { size_t q = g.find(a); g.replace(q, a.size(), b); };
    rep("vec3 cp=(bpa+bpb)*0.5f;", "vec3 cp=bpb+bn*(pen*0.5f);");
    rep("            //GJK_EXTRA\n", R"GLSL(
            {
                vec3 nt = msl_norm(msl_cross(PV[1]-PV[0], PV[2]-PV[0]));
                if (nt.z < 0.0) nt = -nt;
                vec3 fc[5];
                fc[0] = nt; fc[1] = vec3(0.0, 0.0, -1.0);
                for (int k = 0; k < 3; k++) { vec3 e = PV[(k+1)%3] - PV[k]; fc[2+k] = msl_norm(vec3(e.y, -e.x, 0.0)); }
                for (int fi=0; fi<5; fi++) for (int s=-1; s<=1; s+=2) {
                    vec3 d=fc[fi]*float(s);
                    vec3 pa=SUPPORT1(d), pb=SUPPORT2(-d);
                    float w=msl_dot(pa-pb,d);
                    if(w<bw){bw=w;bn=d;bpa=pa;bpb=pb;}
                }
            }
)GLSL");
    hc << "\n";
    std::set<int> types;
    for(const auto& hp : hf->pairs) types.insert(hp.t2);
    for(int t : types) hc << make_hfield_function(t, max_contacts_per_env, g);
    header += hc.str();
    // ペアごとの呼び出し(型・番号・margin・hfield idはリテラル)。メインループの後ろに足す。
    std::ostringstream call;
    for(const auto& hp : hf->pairs)
      call << "ncon = mjmlx_hf_T" << hp.t2 << "(bid, NBATCH, " << hp.g1 << ", " << hp.g2 << ", " << hfield_float_lit(hp.margin) << ", " << hfield_float_lit((float)hp.pair_id) << ", ncon, ndet, " << hp.hid << ");\n";
    size_t q = body.find("contact_count[bid] = float(ncon);");
    body.insert(q, call.str());
  }
  if(rand & DR_GEOM_SIZE) inputs.push_back("gsize_env");
  std::vector<std::string> outputs = {"contact_data", "contact_count", "contact_overflow"};
  if(par) outputs.push_back("contact_stage");
  if(geom_slot) {
    inputs.push_back("sleep_in");
    if(use_awake) inputs.push_back("pair_lists");
    outputs.push_back("sleep_wake");
    const std::string key = par ? "contact_overflow[bid] = float(det_ - fin_); }" : "contact_count[bid] = float(ncon);";
    size_t q = body.find(key);
    body.insert(q + key.size(), par ? "\nif (lane == 0) for (int s = 0; s < " + std::to_string(std::max(nslot, 1)) + "; s++) sleep_wake[uint(s)*NBATCH+bid] = WK[s];"
                                    : "\nfor (int s = 0; s < " + std::to_string(std::max(nslot, 1)) + "; s++) sleep_wake[uint(s)*NBATCH+bid] = WK[s];");
  }
  return mkx::fast::compute_kernel("mjmlx_collision", inputs, outputs, body, header);
}

} // namespace mjmlx::mkx_kernels
