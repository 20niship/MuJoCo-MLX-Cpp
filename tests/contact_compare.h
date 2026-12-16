// バッチsim内部の接触バッファは取り出せないため、Cの geom_xpos/xmat を入力に衝突カーネルを直接B=1で走らせてd->contactと比べる。
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <vector>
#include <mujoco/mujoco.h>
#include "compat/mx_compat_mkx.h"
#include "compat/mkx_kernels/collision.hpp"

namespace cc {

struct Con { double pos[3]; double n[3]; double dist; int g1, g2; };

inline std::vector<Con> c_contacts(const mjModel* m, const mjData* d) {
    (void)m;
    std::vector<Con> out;
    for (int i = 0; i < d->ncon; i++) {
        const mjContact& c = d->contact[i];
        Con k; for (int j = 0; j < 3; j++) { k.pos[j] = c.pos[j]; k.n[j] = c.frame[j]; }
        k.dist = c.dist; k.g1 = c.geom1; k.g2 = c.geom2; out.push_back(k);
    }
    return out;
}

// d は mj_forward 済みであること。型の小さい方をgeom1にそろえる(MuJoCoと同じ規約)。
inline std::vector<Con> gpu_contacts(const mjModel* m, const mjData* d) {
    const int MAXC = 128, STRIDE = 8;
    int ng = m->ngeom;
    std::vector<float> pd; std::vector<std::pair<int,int>> pr;
    for (int a = 0; a < ng; a++) for (int b = a + 1; b < ng; b++) {
        if (m->geom_bodyid[a] == m->geom_bodyid[b]) continue;
        if (!((m->geom_contype[a] & m->geom_conaffinity[b]) || (m->geom_contype[b] & m->geom_conaffinity[a]))) continue;
        int g1 = a, g2 = b;
        if (m->geom_type[g1] > m->geom_type[g2]) std::swap(g1, g2);
        pr.push_back({g1, g2});
        float mg = (float)std::max(m->geom_margin[a], m->geom_margin[b]);
        // 本番(batched.cpp)と同じ rbound_sum = 両geomのrbound + margin。planeは1e6。rboundの枝刈りの不具合を検出できるよう固定値にしない。
        auto rbo = [&](int g) { return m->geom_type[g] == mjGEOM_PLANE ? 1e6f : (float)m->geom_rbound[g]; };
        float rb = rbo(g1) + rbo(g2) + mg;
        pd.insert(pd.end(), {(float)g1, (float)g2, (float)m->geom_type[g1], (float)m->geom_type[g2], mg, rb});
    }
    std::vector<Con> out;
    if (pr.empty()) return out;
    std::vector<float> xp(ng * 3), xm(ng * 9), sz(ng * 3);
    for (int i = 0; i < ng * 3; i++) { xp[i] = (float)d->geom_xpos[i]; sz[i] = (float)m->geom_size[i]; }
    for (int i = 0; i < ng * 9; i++) xm[i] = (float)d->geom_xmat[i];
    auto kern = mjmlx::mkx_kernels::make_collision_kernel(ng, (int)pr.size(), MAXC, 0, 0, pd.data());
    auto A = [](const std::vector<float>& v) { return mx::array(v.data(), {(int)v.size()}, mx::float32); };
    mx::array z = mx::zeros({1});
    auto raw = kern(mx::fast::kernel_inputs({A(xp), A(xm), z, A(pd), z, z, z, A(sz), z, z}),
                    mx::fast::kernel_shapes({{MAXC * STRIDE}, {1}, {1}}),
                    std::array<uint32_t, 3>{1, 1, 1}, std::array<uint32_t, 3>{1, 1, 1});
    auto o = mx::fast::kernel_outputs(raw);
    mx::eval(o[0], o[1]);
    const float* cd = o[0].data<float>(); int n = (int)o[1].data<float>()[0];
    for (int i = 0; i < n; i++) {
        const float* c = cd + i * STRIDE; Con k;
        for (int j = 0; j < 3; j++) { k.pos[j] = c[j]; k.n[j] = c[3 + j]; }
        k.dist = c[6]; int p = (int)c[7]; k.g1 = pr[p].first; k.g2 = pr[p].second; out.push_back(k);
    }
    return out;
}

struct PairCmp { int g1, g2, nc, ng; double max_ndeg, max_ddist, max_dpos; };

// ペア(g1,g2)ごとに、GPU接触それぞれについて最も位置の近いC接触との差を取る(GPU側が少ない場合は ng<nc で現れる)。
inline std::vector<PairCmp> compare(const std::vector<Con>& C, const std::vector<Con>& G) {
    std::vector<std::pair<int,int>> keys;
    for (auto& c : C) keys.push_back({c.g1, c.g2});
    for (auto& c : G) keys.push_back({c.g1, c.g2});
    std::sort(keys.begin(), keys.end()); keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    std::vector<PairCmp> res;
    for (auto& k : keys) {
        PairCmp r{k.first, k.second, 0, 0, 0, 0, 0};
        std::vector<Con> c, g;
        for (auto& x : C) if (x.g1 == k.first && x.g2 == k.second) c.push_back(x);
        for (auto& x : G) if (x.g1 == k.first && x.g2 == k.second) g.push_back(x);
        r.nc = (int)c.size(); r.ng = (int)g.size();
        for (auto& x : g) {
            double best = 1e30; const Con* bc = nullptr;
            for (auto& y : c) { double dp = 0; for (int j = 0; j < 3; j++) dp += (x.pos[j]-y.pos[j])*(x.pos[j]-y.pos[j]); if (dp < best) { best = dp; bc = &y; } }
            if (!bc) continue;
            double dot = 0; for (int j = 0; j < 3; j++) dot += x.n[j] * bc->n[j];
            r.max_ndeg = std::max(r.max_ndeg, std::acos(std::max(-1.0, std::min(1.0, dot))) * 180.0 / M_PI);
            r.max_ddist = std::max(r.max_ddist, std::abs(x.dist - bc->dist));
            r.max_dpos = std::max(r.max_dpos, std::sqrt(best));
        }
        res.push_back(r);
    }
    return res;
}

} // namespace cc
