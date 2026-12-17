// Copyright 2026 Arghya Sur
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Model I/O: load MuJoCo C models and convert to GPU arrays.
// Port of Python mjmlx._src.io (put_model, make_data, put_data).

#include "internal.h"
#include "mjmlx/mjmlx.h"
#include <mujoco/mujoco.h>
#include <cstring>
#include <cmath>
#include <map>
#include <thread>
#include <stdexcept>
#include <unordered_set>
#include <vector>
#include <unistd.h>

namespace mjmlx {

// Helper: convert a C double array to mx::array (float32)
static mx::array to_mx_f(const double* data, int n) {
    std::vector<float> buf(n);
    for (int i = 0; i < n; i++) buf[i] = static_cast<float>(data[i]);
    return mx::array(buf.data(), {n});
}

// Helper: convert a C double array to mx::array with 2D shape
static mx::array to_mx_f2(const double* data, int rows, int cols) {
    int n = rows * cols;
    std::vector<float> buf(n);
    for (int i = 0; i < n; i++) buf[i] = static_cast<float>(data[i]);
    return mx::array(buf.data(), {rows, cols});
}

// Helper: convert a C float array to mx::array with 2D shape (for mesh_vert etc.)
static mx::array to_mx_f2(const float* data, int rows, int cols) {
    return mx::array(data, {rows, cols});
}

// Helper: convert a C int array to mx::array (int32)
static mx::array to_mx_i(const int* data, int n) {
    return mx::array(data, {n}, mx::int32);
}

// Helper: convert a C uint8/byte array to mx::array (int32)
static mx::array to_mx_byte(const unsigned char* data, int n) {
    std::vector<int> buf(n);
    for (int i = 0; i < n; i++) buf[i] = static_cast<int>(data[i]);
    return mx::array(buf.data(), {n}, mx::int32);
}
// MuJoCo 4.0以降はmjtByteがboolになった(3.xはunsigned char)ため、両方のヘッダでビルドできるようboolも受ける
static mx::array to_mx_byte(const bool* data, int n) {
    std::vector<int> buf(n);
    for (int i = 0; i < n; i++) buf[i] = data[i] ? 1 : 0;
    return mx::array(buf.data(), {n}, mx::int32);
}

// SDF geomのプラグイン距離関数をgeomローカルの一様格子にベイクする(GPUカーネルから直接プラグインを呼べないため)。
// 格子はaabbを10%広げた範囲。範囲外はカーネル側でクランプ点までの距離を足して外挿する。
static constexpr double SDF_GRID_CELLS = 2.0e6;  // geomあたりのセル数。軸ごとの分割数はセルがほぼ立方体になるよう配分する
static constexpr float SDF_GRID_PAD = 1.1f;


// メッシュ(三角形集合)の符号付き距離。最近点は三角形ごとの最近点探索(Ericson)、内外はx軸方向に斜めの光線の交差回数の偶奇で決める(閉じたメッシュ前提)。
struct MeshTris {
    std::vector<double> v;  // 三角形ごと9個: a(3) b(3) c(3)
    size_t n() const { return v.size() / 9; }
};

static MeshTris collect_mesh_tris(const mjModel* m, int mid) {
    MeshTris t;
    const int vadr = m->mesh_vertadr[mid], fadr = m->mesh_faceadr[mid], nf = m->mesh_facenum[mid];
    t.v.resize((size_t)nf * 9);
    for (int f = 0; f < nf; f++)
        for (int k = 0; k < 3; k++) {
            const int vi = vadr + m->mesh_face[3 * (fadr + f) + k];
            for (int a = 0; a < 3; a++) t.v[(size_t)f * 9 + 3 * k + a] = m->mesh_vert[3 * vi + a];
        }
    return t;
}

static double tri_sqdist(const double* A, const double* B, const double* C, const double* P) {
    auto sub = [](const double* a, const double* b, double* o) { for (int i = 0; i < 3; i++) o[i] = a[i] - b[i]; };
    auto dot = [](const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
    double ab[3], ac[3], ap[3];
    sub(B, A, ab); sub(C, A, ac); sub(P, A, ap);
    double q[3];
    auto done = [&](const double* c) { double d[3]; sub(P, c, d); return dot(d, d); };
    const double d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0 && d2 <= 0) return done(A);
    double bp[3]; sub(P, B, bp);
    const double d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0 && d4 <= d3) return done(B);
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) { const double t = d1 / (d1 - d3); for (int i = 0; i < 3; i++) q[i] = A[i] + t * ab[i]; return done(q); }
    double cp[3]; sub(P, C, cp);
    const double d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0 && d5 <= d6) return done(C);
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) { const double t = d2 / (d2 - d6); for (int i = 0; i < 3; i++) q[i] = A[i] + t * ac[i]; return done(q); }
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) { const double t = (d4 - d3) / ((d4 - d3) + (d5 - d6)); for (int i = 0; i < 3; i++) q[i] = B[i] + t * (C[i] - B[i]); return done(q); }
    const double denom = 1.0 / (va + vb + vc), v = vb * denom, w = vc * denom;
    for (int i = 0; i < 3; i++) q[i] = A[i] + ab[i] * v + ac[i] * w;
    return done(q);
}

static bool ray_hits_tri(const double* o, const double* dir, const double* A, const double* B, const double* C) {
    double e1[3], e2[3], pv[3], tv[3], qv[3];
    for (int i = 0; i < 3; i++) { e1[i] = B[i] - A[i]; e2[i] = C[i] - A[i]; tv[i] = o[i] - A[i]; }
    auto cross = [](const double* a, const double* b, double* r) { r[0] = a[1] * b[2] - a[2] * b[1]; r[1] = a[2] * b[0] - a[0] * b[2]; r[2] = a[0] * b[1] - a[1] * b[0]; };
    auto dot = [](const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
    cross(dir, e2, pv);
    const double det = dot(e1, pv);
    if (std::fabs(det) < 1e-14) return false;
    const double inv = 1.0 / det, u = dot(tv, pv) * inv;
    if (u < 0 || u > 1) return false;
    cross(tv, e1, qv);
    const double w = dot(dir, qv) * inv;
    if (w < 0 || u + w > 1) return false;
    return dot(e2, qv) * inv > 0;
}

static double mesh_signed_distance(const MeshTris& t, const double* x) {
    double best = 1e300;
    const double dir[3] = {0.8123, 0.4519, 0.3714};
    int hits = 0;
    for (size_t f = 0; f < t.n(); f++) {
        const double* A = &t.v[f * 9];
        best = std::min(best, tri_sqdist(A, A + 3, A + 6, x));
        hits += ray_hits_tri(x, dir, A, A + 3, A + 6);
    }
    return (hits & 1) ? -std::sqrt(best) : std::sqrt(best);
}

static constexpr double MESH_SDF_GRID_CELLS = 4.0e5;  // メッシュ由来の格子(三角形総当たりで焼くため、プラグインより粗くする)

static void bake_sdf_geoms(const mjModel* m, Model& model) {
    std::vector<int> sdf_geoms;
    for (int g = 0; g < m->ngeom; g++)
        if (m->geom_type[g] == mjGEOM_SDF) sdf_geoms.push_back(g);
    if (sdf_geoms.empty()) return;

    // SDFと衝突しうるmesh geomも格子に焼く(MuJoCoのmjc_MeshSDFに相当。meshの距離関数を格子で与える)。
    std::vector<int> mesh_geoms;
    {
        int sdf_con = 0, sdf_aff = 0;
        for (int g : sdf_geoms) { sdf_con |= m->geom_contype[g]; sdf_aff |= m->geom_conaffinity[g]; }
        for (int g = 0; g < m->ngeom; g++)
            if (m->geom_type[g] == mjGEOM_MESH && m->geom_dataid[g] >= 0 && ((m->geom_contype[g] & sdf_aff) || (m->geom_conaffinity[g] & sdf_con)))
                mesh_geoms.push_back(g);
    }

    std::vector<float> info((size_t)m->ngeom * Model::SDF_INFO_STRIDE, 0.0f);
    for (int g = 0; g < m->ngeom; g++) info[(size_t)g * Model::SDF_INFO_STRIDE] = -1.0f;
    std::vector<float> grid;
    std::map<int, int> mesh_info_of;    // meshのdataid -> 最初にその格子を焼いたgeom
    std::map<int, int> plugin_info_of;  // SDFプラグインのインスタンス -> 最初にその格子を焼いたgeom

    // SDFと衝突しうるプリミティブ(plane/sphere/capsule/ellipsoid/cylinder/box)は格子を焼かず、GPU側で解析式の距離を評価する(種別2。属性=[geom型, size(3)])。
    {
        int sdf_con = 0, sdf_aff = 0;
        for (int g : sdf_geoms) { sdf_con |= m->geom_contype[g]; sdf_aff |= m->geom_conaffinity[g]; }
        for (int g = 0; g < m->ngeom; g++) {
            const int t = m->geom_type[g];
            if (!(t == mjGEOM_PLANE || (t >= mjGEOM_SPHERE && t <= mjGEOM_BOX))) continue;
            if (!((m->geom_contype[g] & sdf_aff) || (m->geom_conaffinity[g] & sdf_con))) continue;
            float* inf = &info[(size_t)g * Model::SDF_INFO_STRIDE];
            inf[0] = 0.0f;
            inf[14] = 2.0f;
            inf[15] = (float)t;
            for (int a = 0; a < 3; a++) inf[16 + a] = (float)m->geom_size[3 * g + a];
            if (t == mjGEOM_PLANE) {
                // 平面は無限。AABBは下側(z<=0)の大きな箱にする(SDF側のAABBとの交差だけが使われる)
                const float L = 1.0e3f;
                inf[1] = inf[2] = 0.0f; inf[3] = -0.5f * L;
                inf[4] = inf[5] = L; inf[6] = 0.5f * L;
                inf[10] = 1.0e6f;
            } else {
                for (int a = 0; a < 3; a++) { inf[1 + a] = (float)m->geom_aabb[6 * g + a]; inf[4 + a] = (float)m->geom_aabb[6 * g + 3 + a]; }
                inf[10] = (float)m->geom_rbound[g];
            }
            for (int a = 0; a < 3; a++) { inf[7 + a] = inf[4 + a]; inf[11 + a] = 2.0f; }
        }
    }  // meshのdataid -> 最初にその格子を焼いたgeom(同じメッシュは格子を共有する)

    mjData* d = mj_makeData(m);
    std::vector<int> targets = sdf_geoms;
    targets.insert(targets.end(), mesh_geoms.begin(), mesh_geoms.end());
    for (int g : targets) {
        const bool is_sdf = m->geom_type[g] == mjGEOM_SDF;
        const mjpPlugin* plugin = nullptr;
        if (is_sdf && m->geom_plugin[g] >= 0) {
            plugin = mjp_getPluginAtSlot(m->plugin[m->geom_plugin[g]]);
            if (!plugin || !plugin->sdf_distance)
                throw std::runtime_error("SDF plugin of geom " + std::to_string(g) + " has no sdf_distance");
        } else if (m->geom_dataid[g] < 0) {
            throw std::runtime_error("SDF geom without plugin or mesh is not supported (geom " + std::to_string(g) + ")");
        }
        const bool from_mesh = plugin == nullptr;

        float* inf = &info[(size_t)g * Model::SDF_INFO_STRIDE];
        // 同じメッシュ/同じプラグインインスタンスのgeomは格子を共有する(先頭・寸法を写す)
        auto& shared = from_mesh ? mesh_info_of : plugin_info_of;
        const int key = from_mesh ? m->geom_dataid[g] : m->geom_plugin[g];
        if (auto it = shared.find(key); it != shared.end()) {
            std::memcpy(inf, &info[(size_t)it->second * Model::SDF_INFO_STRIDE], sizeof(float) * Model::SDF_INFO_STRIDE);
            inf[10] = (float)m->geom_rbound[g];
            continue;
        }
        shared[key] = g;
        inf[0] = (float)grid.size();
        // 格子は歯面の曲率に対し粗く(補間誤差~0.5mm)偽接触が出るため、gearはGPU側で解析式を直接評価する(属性のみ渡す)
        const bool is_gear = plugin && plugin->name && !strcmp(plugin->name, "mujoco.sdf.gear");
        if (is_gear) {
            static const char* names[5] = {"alpha", "diameter", "teeth", "thickness", "innerdiameter"};
            static const float defs[5] = {0, 2.8f, 25, .2f, -1};
            inf[14] = 1.0f;
            for (int a = 0; a < 5; a++) {
                const char* v = mj_getPluginConfig(m, m->geom_plugin[g], names[a]);
                inf[15 + a] = (v && *v) ? (float)atof(v) : defs[a];
            }
        }
        const double* ab = m->geom_aabb + 6 * g;
        double vol = 1.0;
        for (int a = 0; a < 3; a++) {
            inf[1 + a] = (float)ab[a];
            inf[4 + a] = (float)ab[3 + a];
            inf[7 + a] = (float)ab[3 + a] * SDF_GRID_PAD;
            vol *= 2.0 * inf[7 + a];
        }
        inf[10] = (float)m->geom_rbound[g];
        const double h = std::cbrt(vol / (from_mesh ? MESH_SDF_GRID_CELLS : SDF_GRID_CELLS));
        int n[3];
        for (int a = 0; a < 3; a++) {
            n[a] = std::max(2, (int)std::ceil(2.0 * inf[7 + a] / h) + 1);
            inf[11 + a] = (float)n[a];
        }

        const size_t base = grid.size();
        if (is_gear) for (int a = 0; a < 3; a++) { n[a] = 2; inf[11 + a] = 2.0f; }
        grid.resize(base + (size_t)n[0] * n[1] * n[2]);
        if (is_gear) { std::fill(grid.begin() + base, grid.end(), 0.0f); continue; }
        auto sample_at = [&](int ix, int iy, int iz, const MeshTris* tris) {
            const int idx[3] = {ix, iy, iz};
            double x[3];
            for (int a = 0; a < 3; a++)
                x[a] = inf[1 + a] + inf[7 + a] * (2.0 * idx[a] / (n[a] - 1) - 1.0);
            return (float)(tris ? mesh_signed_distance(*tris, x) : plugin->sdf_distance(x, d, m->geom_plugin[g]));
        };
        if (from_mesh) {
            const MeshTris tris = collect_mesh_tris(m, m->geom_dataid[g]);
            const unsigned nt = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
            std::vector<std::thread> th;
            for (unsigned t = 0; t < nt; t++)
                th.emplace_back([&, t] {
                    for (int iz = (int)t; iz < n[2]; iz += (int)nt)
                        for (int iy = 0; iy < n[1]; iy++)
                            for (int ix = 0; ix < n[0]; ix++) grid[base + ((size_t)iz * n[1] + iy) * n[0] + ix] = sample_at(ix, iy, iz, &tris);
                });
            for (auto& t : th) t.join();
        } else {
            for (int iz = 0; iz < n[2]; iz++)
                for (int iy = 0; iy < n[1]; iy++)
                    for (int ix = 0; ix < n[0]; ix++) grid[base + ((size_t)iz * n[1] + iy) * n[0] + ix] = sample_at(ix, iy, iz, nullptr);
        }
    }
    mj_deleteData(d);

    model.has_sdf = true;
    model.geom_sdf_info = mx::array(info.data(), {(int)info.size()}, mx::float32);
    model.sdf_grid = mx::array(grid.data(), {(int)grid.size()}, mx::float32);
}

// Convert an mjModel* to our internal Model struct.
// The mjModel* is NOT freed here -- caller manages its lifetime.
static Model convert_model(mjModel* m) {
    Model model;

    // Counts
    model.nq = m->nq;
    model.nv = m->nv;
    model.nu = m->nu;
    model.na = m->na;
    model.nbody = m->nbody;
    model.njnt = m->njnt;
    model.ngeom = m->ngeom;
    model.nsite = m->nsite;
    model.ncam = m->ncam;
    model.nmocap = m->nmocap;
    model.ntendon = m->ntendon;
    model.neq = m->neq;
    model.npair = m->npair;

    // Options
    model.opt.timestep = static_cast<float>(m->opt.timestep);
    model.opt.tolerance = static_cast<float>(m->opt.tolerance);
    model.opt.ls_tolerance = static_cast<float>(m->opt.ls_tolerance);
    model.opt.iterations = m->opt.iterations;
    model.opt.ls_iterations = m->opt.ls_iterations;
    model.opt.gravity = to_mx_f(m->opt.gravity, 3);
    model.opt.integrator = static_cast<IntegratorType>(m->opt.integrator);
    model.opt.solver = static_cast<SolverType>(m->opt.solver);
    model.opt.disableflags = m->opt.disableflags;
    model.opt.impratio = static_cast<float>(m->opt.impratio);
    model.opt.cone = (m->opt.cone == mjCONE_ELLIPTIC) ? ConeType::ELLIPTIC : ConeType::PYRAMIDAL;
    model.opt.wind = to_mx_f(m->opt.wind, 3);
    model.opt.viscosity = static_cast<float>(m->opt.viscosity);
    model.opt.density = static_cast<float>(m->opt.density);
    model.opt.sdf_initpoints = m->opt.sdf_initpoints;
    model.opt.sdf_iterations = m->opt.sdf_iterations;
    model.opt.sleep_enable = (m->opt.enableflags & mjENBL_SLEEP) != 0;
    model.opt.sleep_tolerance = static_cast<float>(m->opt.sleep_tolerance);

    // Statistics
    model.stat.meaninertia = static_cast<float>(m->stat.meaninertia);
    model.stat.meanmass = static_cast<float>(m->stat.meanmass);
    model.stat.meansize = static_cast<float>(m->stat.meansize);
    model.stat.extent = static_cast<float>(m->stat.extent);
    model.stat.center = to_mx_f(m->stat.center, 3);

    // Reference configuration
    model.qpos0 = to_mx_f(m->qpos0, (int)m->nq);
    model.qpos_spring = to_mx_f(m->qpos_spring, (int)m->nq);

    // Body properties
    model.body_parentid = to_mx_i(m->body_parentid, (int)m->nbody);
    model.body_weldid = to_mx_i(m->body_weldid, (int)m->nbody);
    model.body_jntadr = to_mx_i(m->body_jntadr, (int)m->nbody);
    model.body_jntnum = to_mx_i(m->body_jntnum, (int)m->nbody);
    model.body_dofadr = to_mx_i(m->body_dofadr, (int)m->nbody);
    model.body_dofnum = to_mx_i(m->body_dofnum, (int)m->nbody);
    model.body_geomadr = to_mx_i(m->body_geomadr, (int)m->nbody);
    model.body_geomnum = to_mx_i(m->body_geomnum, (int)m->nbody);
    model.body_pos = to_mx_f2(m->body_pos, (int)m->nbody, 3);
    model.body_quat = to_mx_f2(m->body_quat, (int)m->nbody, 4);
    model.body_mass = to_mx_f(m->body_mass, (int)m->nbody);
    model.body_subtreemass = to_mx_f(m->body_subtreemass, (int)m->nbody);
    model.body_inertia = to_mx_f2(m->body_inertia, (int)m->nbody, 3);
    model.body_ipos = to_mx_f2(m->body_ipos, (int)m->nbody, 3);
    model.body_iquat = to_mx_f2(m->body_iquat, (int)m->nbody, 4);
    model.body_invweight0 = to_mx_f2(m->body_invweight0, (int)m->nbody, 2);
    model.body_mocapid = to_mx_i(m->body_mocapid, (int)m->nbody);
    model.body_gravcomp = to_mx_f(m->body_gravcomp, (int)m->nbody);
    model.ngravcomp = m->ngravcomp;

    // Compute body root IDs (matching Python logic)
    {
        std::vector<int> rootid(m->nbody, 0);
        for (int i = 1; i < m->nbody; i++) {
            int pid = m->body_parentid[i];
            rootid[i] = (pid == 0) ? i : rootid[pid];
        }
        model.body_rootid = mx::array(rootid.data(), {(int)m->nbody}, mx::int32);
    }

    // Joint properties
    if (m->njnt > 0) {
        model.jnt_type = to_mx_i(m->jnt_type, (int)m->njnt);
        model.jnt_bodyid = to_mx_i(m->jnt_bodyid, (int)m->njnt);
        model.jnt_qposadr = to_mx_i(m->jnt_qposadr, (int)m->njnt);
        model.jnt_dofadr = to_mx_i(m->jnt_dofadr, (int)m->njnt);
        model.jnt_range = to_mx_f2(m->jnt_range, (int)m->njnt, 2);
        model.jnt_limited = to_mx_byte(m->jnt_limited, (int)m->njnt);
        model.jnt_actfrclimited = to_mx_byte(m->jnt_actfrclimited, (int)m->njnt);
        model.jnt_actfrcrange = to_mx_f2(m->jnt_actfrcrange, (int)m->njnt, 2);
        model.jnt_axis = to_mx_f2(m->jnt_axis, (int)m->njnt, 3);
        model.jnt_pos = to_mx_f2(m->jnt_pos, (int)m->njnt, 3);
        model.jnt_stiffness = to_mx_f(m->jnt_stiffness, (int)m->njnt);
        model.jnt_margin = to_mx_f(m->jnt_margin, (int)m->njnt);
        model.jnt_solref = to_mx_f2(m->jnt_solref, (int)m->njnt, 2);
        model.jnt_solimp = to_mx_f2(m->jnt_solimp, (int)m->njnt, 5);
    }

    // DOF properties
    if (m->nv > 0) {
        model.dof_bodyid = to_mx_i(m->dof_bodyid, (int)m->nv);
        model.dof_jntid = to_mx_i(m->dof_jntid, (int)m->nv);
        model.dof_parentid = to_mx_i(m->dof_parentid, (int)m->nv);
        model.dof_Madr = to_mx_i(m->dof_Madr, (int)m->nv);
        model.dof_armature = to_mx_f(m->dof_armature, (int)m->nv);
        model.dof_damping = to_mx_f(m->dof_damping, (int)m->nv);
        model.dof_invweight0 = to_mx_f(m->dof_invweight0, (int)m->nv);
        model.dof_frictionloss = to_mx_f(m->dof_frictionloss, (int)m->nv);
        model.dof_solref = to_mx_f(m->dof_solref, (int)m->nv * 2);
        model.dof_solref = mx::reshape(model.dof_solref, {(int)m->nv, 2});
        model.dof_solimp = to_mx_f(m->dof_solimp, (int)m->nv * 5);
        model.dof_solimp = mx::reshape(model.dof_solimp, {(int)m->nv, 5});
    }

    // Site properties
    if (m->nsite > 0) {
        model.site_bodyid = to_mx_i(m->site_bodyid, (int)m->nsite);
        model.site_pos = to_mx_f2(m->site_pos, (int)m->nsite, 3);
        model.site_quat = to_mx_f2(m->site_quat, (int)m->nsite, 4);
    }

    // Actuator properties
    if (m->nu > 0) {
        model.actuator_trntype = to_mx_i(m->actuator_trntype, (int)m->nu);
        model.actuator_trnid = to_mx_i((const int*)m->actuator_trnid, (int)(m->nu * 2));
        model.actuator_trnid = mx::reshape(model.actuator_trnid, {(int)m->nu, 2});
        model.actuator_gaintype = to_mx_i(m->actuator_gaintype, (int)m->nu);
        model.actuator_gainprm = to_mx_f2(m->actuator_gainprm, (int)m->nu, 10);
        model.actuator_biastype = to_mx_i(m->actuator_biastype, (int)m->nu);
        model.actuator_biasprm = to_mx_f2(m->actuator_biasprm, (int)m->nu, 10);
        model.actuator_dyntype = to_mx_i(m->actuator_dyntype, (int)m->nu);
        model.actuator_dynprm = to_mx_f2(m->actuator_dynprm, (int)m->nu, 10);
        model.actuator_gear = to_mx_f2(m->actuator_gear, (int)m->nu, 6);
        model.actuator_cranklength = to_mx_f(m->actuator_cranklength, (int)m->nu);
        model.actuator_ctrllimited = to_mx_byte(m->actuator_ctrllimited, (int)m->nu);
        model.actuator_ctrlrange = to_mx_f2(m->actuator_ctrlrange, (int)m->nu, 2);
        model.actuator_forcelimited = to_mx_byte(m->actuator_forcelimited, (int)m->nu);
        model.actuator_forcerange = to_mx_f2(m->actuator_forcerange, (int)m->nu, 2);
        model.actuator_actadr = to_mx_i(m->actuator_actadr, (int)m->nu);
        model.actuator_actnum = to_mx_i(m->actuator_actnum, (int)m->nu);
        model.actuator_lengthrange = to_mx_f2(m->actuator_lengthrange, (int)m->nu, 2);
        model.actuator_acc0 = to_mx_f(m->actuator_acc0, (int)m->nu);
        model.actuator_actearly = to_mx_byte(m->actuator_actearly, (int)m->nu);
        model.actuator_actlimited = to_mx_byte(m->actuator_actlimited, (int)m->nu);
        model.actuator_actrange = to_mx_f2(m->actuator_actrange, (int)m->nu, 2);
    }

    // Tendon properties
    model.nwrap = (int)m->nwrap;
    if (m->ntendon > 0) {
        model.tendon_adr = to_mx_i(m->tendon_adr, (int)m->ntendon);
        model.tendon_num = to_mx_i(m->tendon_num, (int)m->ntendon);
        model.tendon_limited = to_mx_byte(m->tendon_limited, (int)m->ntendon);
        model.tendon_range = to_mx_f2(m->tendon_range, (int)m->ntendon, 2);
        model.tendon_stiffness = to_mx_f(m->tendon_stiffness, (int)m->ntendon);
        model.tendon_damping = to_mx_f(m->tendon_damping, (int)m->ntendon);
        model.tendon_frictionloss = to_mx_f(m->tendon_frictionloss, (int)m->ntendon);
        model.tendon_lengthspring = to_mx_f2(m->tendon_lengthspring, (int)m->ntendon, 2);
        model.tendon_length0 = to_mx_f(m->tendon_length0, (int)m->ntendon);
        model.tendon_invweight0 = to_mx_f(m->tendon_invweight0, (int)m->ntendon);
        model.tendon_margin = to_mx_f(m->tendon_margin, (int)m->ntendon);
        model.tendon_solref_lim = to_mx_f2(m->tendon_solref_lim, (int)m->ntendon, 2);
        model.tendon_solimp_lim = to_mx_f2(m->tendon_solimp_lim, (int)m->ntendon, 5);
        model.tendon_solref_fri = to_mx_f2(m->tendon_solref_fri, (int)m->ntendon, 2);
        model.tendon_solimp_fri = to_mx_f2(m->tendon_solimp_fri, (int)m->ntendon, 5);
    }
    if (m->nwrap > 0) {
        model.wrap_type = to_mx_i(m->wrap_type, (int)m->nwrap);
        model.wrap_objid = to_mx_i(m->wrap_objid, (int)m->nwrap);
        model.wrap_prm = to_mx_f(m->wrap_prm, (int)m->nwrap);
    }

    // Geom properties (for collision)
    if (m->ngeom > 0) {
        model.geom_type = to_mx_i(m->geom_type, (int)m->ngeom);
        model.geom_bodyid = to_mx_i(m->geom_bodyid, (int)m->ngeom);
        model.geom_pos = to_mx_f2(m->geom_pos, (int)m->ngeom, 3);
        model.geom_quat = to_mx_f2(m->geom_quat, (int)m->ngeom, 4);
        model.geom_size = to_mx_f2(m->geom_size, (int)m->ngeom, 3);
        model.geom_friction = to_mx_f2(m->geom_friction, (int)m->ngeom, 3);
        model.geom_solmix = to_mx_f(m->geom_solmix, (int)m->ngeom);
        model.geom_solref = to_mx_f2(m->geom_solref, (int)m->ngeom, 2);
        model.geom_solimp = to_mx_f2(m->geom_solimp, (int)m->ngeom, 5);
        model.geom_priority = to_mx_i(m->geom_priority, (int)m->ngeom);
        model.geom_fluid = to_mx_f2(m->geom_fluid, (int)m->ngeom, 12);
        model.geom_margin = to_mx_f(m->geom_margin, (int)m->ngeom);
        model.geom_gap = to_mx_f(m->geom_gap, (int)m->ngeom);
        model.geom_contype = to_mx_i(m->geom_contype, (int)m->ngeom);
        model.geom_conaffinity = to_mx_i(m->geom_conaffinity, (int)m->ngeom);
        model.geom_condim = to_mx_i(m->geom_condim, (int)m->ngeom);

        // geom_dataid: maps geom to its mesh id (-1 for non-mesh)
        model.geom_dataid = to_mx_i(m->geom_dataid, (int)m->ngeom);
    }

    // Mesh data (for GJK/EPA convex collision)
    if (m->nmesh > 0) {
        model.nmesh = (int)m->nmesh;
        model.mesh_vertadr = to_mx_i(m->mesh_vertadr, (int)m->nmesh);
        model.mesh_vertnum = to_mx_i(m->mesh_vertnum, (int)m->nmesh);
        int total_verts = 0;
        for (int i = 0; i < m->nmesh; i++)
            total_verts += m->mesh_vertnum[i];
        if (total_verts > 0) {
            model.mesh_vert = to_mx_f2(m->mesh_vert, total_verts, 3);
        }
    }

    // Hfield data (for height field collision)
    if (m->nhfield > 0) {
        model.nhfield = (int)m->nhfield;
        model.hfield_nrow = to_mx_i(m->hfield_nrow, (int)m->nhfield);
        model.hfield_ncol = to_mx_i(m->hfield_ncol, (int)m->nhfield);
        model.hfield_size = to_mx_f2(m->hfield_size, (int)m->nhfield, 4);
        model.hfield_adr = to_mx_i(m->hfield_adr, (int)m->nhfield);
        int total_data = 0;
        for (int i = 0; i < m->nhfield; i++)
            total_data += m->hfield_nrow[i] * m->hfield_ncol[i];
        if (total_data > 0)
            model.hfield_data = to_mx_f2(m->hfield_data, total_data, 1);
    }

    // Explicit contact pairs
    if (m->npair > 0) {
        model.pair_geom1 = to_mx_i(m->pair_geom1, (int)m->npair);
        model.pair_geom2 = to_mx_i(m->pair_geom2, (int)m->npair);
        model.pair_dim = to_mx_i(m->pair_dim, (int)m->npair);
        model.pair_margin = to_mx_f(m->pair_margin, (int)m->npair);
        model.pair_gap = to_mx_f(m->pair_gap, (int)m->npair);
        model.pair_solref = to_mx_f2(m->pair_solref, (int)m->npair, 2);
        model.pair_solimp = to_mx_f2(m->pair_solimp, (int)m->npair, 5);
        model.pair_friction = to_mx_f2(m->pair_friction, (int)m->npair, 5);
    }

    // Equality constraints
    if (m->neq > 0) {
        model.eq_type = to_mx_i(m->eq_type, (int)m->neq);
        model.eq_obj1id = to_mx_i(m->eq_obj1id, (int)m->neq);
        model.eq_obj2id = to_mx_i(m->eq_obj2id, (int)m->neq);
        // MuJoCo 4.0でmjNEQDATAが11->12になった(先頭11要素の並びは同じ)。内部は11列固定なので行ごとに先頭11個だけ詰め直す
        {
            constexpr int EQ_COLS = 11;
            static_assert(mjNEQDATA >= EQ_COLS, "mjNEQDATA < 11");
            std::vector<float> buf((size_t)m->neq * EQ_COLS);
            for (int i = 0; i < (int)m->neq; i++)
                for (int k = 0; k < EQ_COLS; k++) buf[(size_t)i * EQ_COLS + k] = (float)m->eq_data[(size_t)i * mjNEQDATA + k];
            model.eq_data = mx::array(buf.data(), {(int)m->neq, EQ_COLS});
        }
        model.eq_solref = to_mx_f2(m->eq_solref, (int)m->neq, 2);
        model.eq_solimp = to_mx_f2(m->eq_solimp, (int)m->neq, 5);
        model.eq_active0.assign(m->eq_active0, m->eq_active0 + m->neq);
    }

    // Exclude body pairs
    model.nexclude = m->nexclude;
    bake_sdf_geoms(m, model);

    if (m->nexclude > 0) {
        model.exclude_signature = to_mx_i(m->exclude_signature, (int)m->nexclude);
    }

    model.flex = mkx_kernels::build_flex_host(m);
    return model;
}

// Validate model for unsupported features and emit warnings.
// This prevents silent failure modes where models load but simulate incorrectly.
static void validate_model(const mjModel* m) {
    // Check for unsupported geom types (mesh, hfield, ellipsoid, cylinder, box)
    bool has_mesh = false, has_box = false, has_hfield = false;
    bool has_ellipsoid = false, has_cylinder = false;
    for (int i = 0; i < m->ngeom; i++) {
        switch (m->geom_type[i]) {
            case mjGEOM_MESH:     has_mesh = true; break;
            case mjGEOM_BOX:      has_box = true; break;
            case mjGEOM_HFIELD:   has_hfield = true; break;
            case mjGEOM_ELLIPSOID: has_ellipsoid = true; break;
            case mjGEOM_CYLINDER: has_cylinder = true; break;
            default: break;
        }
    }
    // SDF geomはhfield以外の相手とGPUカーネルで衝突する(SDF-hfieldは接触しない)
    for (int i = 0; i < m->ngeom; i++)
        if (m->geom_type[i] == mjGEOM_SDF) {
            fprintf(stderr, "[mjmlx WARNING] Model has SDF geoms -- the batched GPU path collides SDF with SDF/mesh/plane/sphere/capsule/ellipsoid/cylinder/box; SDF-hfield gives no contacts.\n");
            break;
        }
    // MESH geom collision is now supported via GJK/EPA (Phase 3.3)
    // BOX geom collision is now supported (Phase 3.1)
    // HFIELD geom collision is now supported (Phase 3.4)
    // ELLIPSOID geom collision is now supported via GJK/EPA (Phase 3.5)
    // CYLINDER geom collision is now supported (Phase 3.2)

    // Check for unsupported actuator types
    // SITE/SLIDERCRANKはforwardカーネルでmomentを計算して対応済み。BODY(adhesion)は、その時点の接触のヤコビアン(mj_transmissionが衝突後に作る)が要るが、
    // バッチGPUパイプラインはforward -> 衝突 -> ソルバの順で、forwardカーネルの時点では接触が無いので対応しない(力ゼロになる)。
    bool has_body_trn = false, site_vel_term = false;
    for (int i = 0; i < m->nu; i++) {
        if (m->actuator_trntype[i] == mjTRN_BODY) has_body_trn = true;
        if (m->actuator_trntype[i] == mjTRN_SITE || m->actuator_trntype[i] == mjTRN_SLIDERCRANK)
            site_vel_term |= m->actuator_gainprm[mjNGAIN * i + 2] != 0 || m->actuator_biasprm[mjNBIAS * i + 2] != 0;
    }
    if (has_body_trn)
        fprintf(stderr, "[mjmlx WARNING] Model has BODY (adhesion) transmission actuators -- unsupported in the batched path (the moment needs this step's contact Jacobians, which the forward kernel runs before collision); these actuators produce zero force.\n");
    if (site_vel_term && (m->opt.integrator == mjINT_IMPLICIT || m->opt.integrator == mjINT_IMPLICITFAST))
        fprintf(stderr, "[mjmlx WARNING] SITE/SLIDERCRANK actuators with velocity gain/bias terms under integrator=implicit/implicitfast -- the implicit derivative of those terms is not included (the force itself is computed correctly).\n");
    for (int i = 0; i < m->nu && m->ntendon > 0; i++)
        if (m->actuator_trntype[i] == mjTRN_TENDON && m->tendon_actfrclimited[m->actuator_trnid[2 * i]]) {
            fprintf(stderr, "[mjmlx WARNING] Model has tendon actuatorfrcrange (tendon_actfrclimited) -- unsupported in the batched path; the total actuator force on the tendon is not clamped.\n");
            break;
        }
    for (int j = 0; j < m->njnt; j++)
        if (m->jnt_actgravcomp[j] && m->ngravcomp > 0) {
            fprintf(stderr, "[mjmlx WARNING] Model has joint actuatorgravcomp -- unsupported in the batched path (gravcomp is applied as a passive force, so actuatorfrcrange clamping and qfrc_actuator readings differ from MuJoCo).\n");
            break;
        }
    // 標準dyntype(none/integrator/filter/filterexact/muscle)のactnumは<=1。actnum>1になるのはUSER dyntype(mjcb_act_dynコールバック)だけ。
    for (int i = 0; i < m->nu; i++)
        if (m->actuator_dyntype[i] == mjDYN_USER || m->actuator_actnum[i] > 1) {
            fprintf(stderr, "[mjmlx WARNING] Model has USER dyntype / actnum>1 actuators -- unsupported in the batched path (mjcb_act_dyn is a CPU callback that cannot run on the GPU); activation stays at zero.\n");
            break;
        }

    // Check for spatial tendons (wrapping geometry types other than JOINT)
    if (m->nwrap > 0) {
        bool has_spatial = false;
        for (int i = 0; i < m->nwrap; i++) {
            if (m->wrap_type[i] != 1) {  // 1 = mjWRAP_JOINT
                has_spatial = true;
                break;
            }
        }
        if (has_spatial)
            fprintf(stderr, "[mjmlx WARNING] Model has spatial tendons (site/geom wrapping) -- supported only in the batched GPU path (use_gpu=1); the scalar/vmap paths handle fixed (joint) tendons only.\n");
    }

    // batched GPU経路が無視する機能。いずれもモデルは読めるが結果はMuJoCoと一致しない。
    // integratorはEuler/RK4/implicit/implicitfastに対応。RK4はmj_RungeKutta相当で位置・速度を4段で進めるが、actuatorのactivation(na>0)は各step Euler(1段)のまま。
    if (m->opt.integrator == mjINT_RK4 && m->na > 0)
        fprintf(stderr, "[mjmlx WARNING] integrator=RK4 with na=%d activation states -- qpos/qvel use RK4 but act is advanced once per step (Euler), not per RK4 stage.\n", (int)m->na);
    // elliptic coneはbatched GPUソルバがcondim 1/3(法線+接線2)のペアだけ対応する。condim 2/4/6を含むモデルは全体をピラミッド錐で解く(batched.cpp solver_use_elliptic)。スカラー/vmapパスは常にピラミッド錐。
    if (m->opt.cone == mjCONE_ELLIPTIC) {
        bool other_condim = false;
        for (int g = 0; g < m->ngeom; g++) other_condim |= (m->geom_condim[g] != 1 && m->geom_condim[g] != 3);
        for (int p = 0; p < m->npair; p++) other_condim |= (m->pair_dim[p] != 1 && m->pair_dim[p] != 3);
        if (other_condim)
            fprintf(stderr, "[mjmlx WARNING] cone=elliptic with condim other than 1/3 -- the batched GPU solver supports elliptic cones only for condim 1/3, so the whole model is solved with pyramidal cones instead.\n");
    }
    // hfieldはsphere/capsule/boxとの接触だけbatched GPU衝突カーネルが対応する。他の形状(contype/conaffinityが合うもの)との接触は出ない。
    if (has_hfield) {
        bool unsupported = false;
        for (int h = 0; h < m->ngeom && !unsupported; h++) {
            if (m->geom_type[h] != mjGEOM_HFIELD) continue;
            for (int g = 0; g < m->ngeom; g++) {
                int t = m->geom_type[g];
                if (g == h || t == mjGEOM_SPHERE || t == mjGEOM_CAPSULE || t == mjGEOM_BOX || t == mjGEOM_PLANE) continue;
                if ((m->geom_contype[h] & m->geom_conaffinity[g]) || (m->geom_contype[g] & m->geom_conaffinity[h])) { unsupported = true; break; }
            }
        }
        if (unsupported)
            fprintf(stderr, "[mjmlx WARNING] Model has hfield geoms that can collide with ellipsoid/cylinder/mesh/hfield/sdf geoms -- the batched GPU collision kernel supports hfield only against sphere/capsule/box (those other pairs give no contacts; cameras still render them).\n");
    }

    // sensorはbatched経路(mjmlx_batched_get_sensordata)のみ対応。単体経路では計算しない。
    if (m->nsensor > 0)
        fprintf(stderr, "[mjmlx WARNING] Model has %lld sensors -- computed only by the batched sim (mjmlx_batched_get_sensordata).\n", (long long)m->nsensor);
}

// Load a MuJoCo C model and convert to internal Model.
// Returns {Model, mjModel*} pair -- caller owns the mjModel*.
std::pair<Model, mjModel*> load_model_pair(const char* xml_path, const ModelLoadOptions& opts) {
    camera_prepare_device(); // mkxが最初にVulkanを使う前(配列確保前)に呼ぶ必要がある
    char error[1000] = "";
    mjModel* m = nullptr;
    if (opts.self_collision && opts.max_condim <= 0) {
        m = mj_loadXML(xml_path, nullptr, error, sizeof(error));
    } else {
        // オプション指定時はMJCFをspecとして読み、ロボットのgeomを書き換えてからコンパイルする(元ファイルは変更しない)
        mjSpec* spec = mj_parseXML(xml_path, nullptr, error, sizeof(error));
        if (!spec) throw std::runtime_error(std::string("mj_parseXML failed: ") + error);
        // 「ロボット」= 関節を持つbodyとその子孫。地形などの静的body(関節なし)のgeomは書き換えない
        mjsBody* world = mjs_findBody(spec, "world");
        std::unordered_set<mjsBody*> jointed;
        for (mjsElement* e = mjs_firstElement(spec, mjOBJ_JOINT); e; e = mjs_nextElement(spec, e)) jointed.insert(mjs_getParent(e));
        for (mjsElement* e = mjs_firstElement(spec, mjOBJ_GEOM); e; e = mjs_nextElement(spec, e)) {
            bool robot = false;
            for (mjsBody* b = mjs_getParent(e); b && b != world; b = mjs_getParent(b->element)) {
                if (jointed.count(b)) { robot = true; break; }
            }
            if (!robot) continue;
            mjsGeom* g = mjs_asGeom(e);
            if (!opts.self_collision) g->conaffinity = 0;
            if (opts.max_condim > 0 && g->condim > opts.max_condim) g->condim = opts.max_condim;
        }
        m = mj_compile(spec, nullptr);
        if (!m) {
            std::string msg = mjs_getError(spec);
            mj_deleteSpec(spec);
            throw std::runtime_error("mj_compile failed: " + msg);
        }
        mj_deleteSpec(spec);
    }
    if (!m) {
        throw std::runtime_error(std::string("mj_loadXML failed: ") + error);
    }
    validate_model(m);
    Model model = convert_model(m);
    return {std::move(model), m};
}

std::pair<Model, mjModel*> load_model_from_string_pair(const char* xml_string, const ModelLoadOptions& opts) {
    char tmppath[] = "/tmp/mjmlx_model_XXXXXX.xml";
    int fd = mkstemps(tmppath, 4);
    if (fd < 0) throw std::runtime_error("Failed to create temp file for XML");
    size_t len = strlen(xml_string);
    ssize_t written = write(fd, xml_string, len);
    close(fd);
    if (written != (ssize_t)len) {
        unlink(tmppath);
        throw std::runtime_error("Failed to write XML to temp file");
    }
    try {
        auto result = load_model_pair(tmppath, opts);
        unlink(tmppath);
        return result;
    } catch (...) {
        unlink(tmppath);
        throw;
    }
}

// Legacy load functions (for internal C++ use where mjModel* isn't needed)
Model load_model(const char* xml_path) {
    auto [model, mj] = load_model_pair(xml_path);
    mj_deleteModel(mj);
    return model;
}

Model load_model_from_string(const char* xml_string) {
    auto [model, mj] = load_model_from_string_pair(xml_string);
    mj_deleteModel(mj);
    return model;
}

Data make_data(const Model& model) {
    Data d;

    int nq = model.nq, nv = model.nv, nu = model.nu, na = model.na;
    int nbody = model.nbody;

    // State: copy qpos0 as initial position
    d.qpos = (model.qpos0.size() > 0) ? mx::array(model.qpos0) : mx::zeros({nq});
    d.qvel = mx::zeros({nv});
    d.qacc = mx::zeros({nv});
    d.ctrl = mx::zeros({nu > 0 ? nu : 1});
    if (nu == 0) d.ctrl = mx::array({});
    d.act = (na > 0) ? mx::zeros({na}) : mx::array({});

    // Kinematics
    d.xpos = mx::zeros({nbody, 3});
    auto ident_quat = mx::array({1.0f, 0.0f, 0.0f, 0.0f});
    d.xquat = mx::tile(ident_quat, {nbody, 1});
    d.xmat = mx::tile(mx::eye(3), {nbody, 1, 1});
    d.xipos = mx::zeros({nbody, 3});
    d.ximat = mx::tile(mx::eye(3), {nbody, 1, 1});
    if (model.ngeom > 0) {
        d.geom_xpos = mx::zeros({model.ngeom, 3});
        d.geom_xmat = mx::tile(mx::eye(3), {model.ngeom, 1, 1});
    }
    if (model.nsite > 0) {
        d.site_xpos = mx::zeros({model.nsite, 3});
        d.site_xmat = mx::tile(mx::eye(3), {model.nsite, 1, 1});
    }

    // Dynamics
    d.subtree_com = mx::zeros({nbody, 3});
    d.cinert = mx::zeros({nbody, 10});
    d.crb = mx::zeros({nbody, 10});
    d.cvel = mx::zeros({nbody, 6});
    d.cdof = mx::zeros({nv, 6});
    d.cdof_dot = mx::zeros({nv, 6});
    d.qM = (nv > 0) ? mx::eye(nv) : mx::zeros({0, 0});
    d.qfrc_bias = mx::zeros({nv});
    d.qfrc_passive = mx::zeros({nv});
    d.qfrc_actuator = mx::zeros({nv});
    d.qfrc_gravcomp = mx::zeros({nv});
    d.qfrc_smooth = mx::zeros({nv});
    d.qacc_smooth = mx::zeros({nv});

    // Applied forces
    d.xfrc_applied = mx::zeros({nbody, 6});
    d.qfrc_applied = mx::zeros({nv});

    // Actuator
    d.actuator_length = mx::zeros({nu});
    d.actuator_moment = mx::zeros({nu, nv});
    d.actuator_velocity = mx::zeros({nu});
    d.actuator_force = mx::zeros({nu});
    d.act_dot = mx::zeros({model.na});

    // Solver
    d.qfrc_constraint = mx::zeros({nv});
    d.qacc_warmstart = mx::zeros({nv});

    // Constraint
    d.efc_J = mx::zeros({0, nv});
    d.efc_D = mx::zeros({0});
    d.efc_aref = mx::zeros({0});
    d.efc_force = mx::zeros({0});
    d.efc_frictionloss = mx::zeros({0});
    d.nefc = 0;
    d.ne = 0; d.nf = 0; d.nl = 0;
    d.ncon = 0;
    d.time = mx::array(0.0f);

    return d;
}

// ── Model cache initialization ───────────────────────────────

void Model::init_cache() const {
    if (cache.initialized) return;

    // DECISION: Eagerly evaluate topology arrays here so their data<>() pointers are
    // safe to use for building C++ vectors. These are small model constants (O(nbody))
    // that are accessed repeatedly during graph construction. Eager eval here is fine
    // because init_cache() runs once at load time, NOT inside vmap.
    mx::eval(body_parentid); mx::eval(body_rootid);
    mx::eval(dof_bodyid);
    if (njnt > 0) {
        mx::eval(jnt_bodyid); mx::eval(jnt_type);
        mx::eval(jnt_dofadr); mx::eval(jnt_qposadr);
        mx::eval(jnt_limited);
    }

    // Plain C++ vectors for loop indexing
    auto parent_ptr = body_parentid.data<int>();
    auto rootid_ptr = body_rootid.data<int>();
    cache.body_parentid_vec.assign(parent_ptr, parent_ptr + nbody);
    cache.body_rootid_vec.assign(rootid_ptr, rootid_ptr + nbody);
    if (nv > 0) {
        auto dof_bid_ptr = dof_bodyid.data<int>();
        cache.dof_bodyid_vec.assign(dof_bid_ptr, dof_bid_ptr + nv);
    }

    // ── Tree levels (BFS from root) ──
    cache.tree_levels.push_back({0});
    std::vector<bool> visited(nbody, false);
    visited[0] = true;
    while (true) {
        auto& prev = cache.tree_levels.back();
        std::vector<int> next;
        for (int pid : prev) {
            for (int bid = 1; bid < nbody; bid++) {
                if (parent_ptr[bid] == pid && !visited[bid]) {
                    next.push_back(bid);
                    visited[bid] = true;
                }
            }
        }
        if (next.empty()) break;
        cache.tree_levels.push_back(next);
    }

    // ── Tree scatter cache (precomputed for zero-alloc backward accumulation) ──
    for (int lvl = 0; lvl < (int)cache.tree_levels.size(); lvl++) {
        ModelCache::ScatterLevel sl;
        if (lvl == 0 || cache.tree_levels[lvl].empty()) {
            cache.tree_scatter_levels.push_back(std::move(sl));
            continue;
        }
        const auto& level = cache.tree_levels[lvl];
        int nc = (int)level.size();
        sl.child_ids = mx::array(level.data(), {nc}, mx::int32);
        std::vector<int> pids(nc);
        for (int i = 0; i < nc; i++) pids[i] = parent_ptr[level[i]];
        std::vector<float> smat(nbody * nc, 0.0f);
        for (int i = 0; i < nc; i++) smat[pids[i] * nc + i] = 1.0f;
        sl.scatter_mat = mx::array(smat.data(), {nbody, nc}, mx::float32);
        cache.tree_scatter_levels.push_back(std::move(sl));
    }

    cache.body_rootid_arr = mx::array(cache.body_rootid_vec.data(), {nbody}, mx::int32);
    if (nv > 0) {
        cache.dof_bodyid_arr = mx::array(cache.dof_bodyid_vec.data(), {nv}, mx::int32);
    }

    // ── Body-DOF mapping ──
    cache.body_dofs.resize(nbody);
    if (njnt > 0) {
        auto jnt_bid_ptr = jnt_bodyid.data<int>();
        auto jnt_type_ptr = jnt_type.data<int>();
        auto jnt_da_ptr = jnt_dofadr.data<int>();
        auto jnt_qa_ptr = jnt_qposadr.data<int>();

        for (int di = 0; di < nv; di++) {
            int bid = cache.dof_bodyid_vec[di];
            cache.body_dofs[bid].push_back(di);

            for (int ji = 0; ji < njnt; ji++) {
                if (jnt_bid_ptr[ji] != bid) continue;
                int jt = jnt_type_ptr[ji];
                int dw = (jt == 0) ? 6 : (jt == 1) ? 3 : 1;
                int da = jnt_da_ptr[ji];
                if (da <= di && di < da + dw) {
                    cache.dof_info.push_back({di, bid, jt, ji, jnt_qa_ptr[ji]});
                    break;
                }
            }
        }
    }

    // ── CDoF plan (vectorized cdof masks) ──
    if (nv > 0) {
        std::vector<int> bids(nv), jidxs(nv), root_bids(nv);
        std::vector<float> is_h(nv,0), is_s(nv,0), is_ft(nv,0), is_fr(nv,0), is_b(nv,0);
        std::vector<float> ftu(nv*3, 0);
        std::vector<float> c0(nv,0), c1(nv,0), c2(nv,0);

        for (auto& di : cache.dof_info) {
            int idx = di.dof_idx;
            bids[idx] = di.body_id;
            jidxs[idx] = di.jnt_idx;
            root_bids[idx] = rootid_ptr[di.body_id];
            int local = idx - (njnt > 0 ?
                (int)(mx::eval(jnt_dofadr), jnt_dofadr.data<int>()[di.jnt_idx]) : 0);

            if (di.jnt_type == (int)JointType::HINGE) {
                is_h[idx] = 1.0f;
            } else if (di.jnt_type == (int)JointType::SLIDE) {
                is_s[idx] = 1.0f;
            } else if (di.jnt_type == (int)JointType::FREE) {
                auto da = jnt_dofadr.data<int>()[di.jnt_idx];
                int ld = idx - da;
                if (ld < 3) {
                    is_ft[idx] = 1.0f;
                    ftu[idx*3 + ld] = 1.0f;
                } else {
                    is_fr[idx] = 1.0f;
                    int col = ld - 3;
                    if (col == 0) c0[idx] = 1.0f;
                    else if (col == 1) c1[idx] = 1.0f;
                    else c2[idx] = 1.0f;
                }
            } else if (di.jnt_type == (int)JointType::BALL) {
                is_b[idx] = 1.0f;
                auto da = jnt_dofadr.data<int>()[di.jnt_idx];
                int ld = idx - da;
                if (ld == 0) c0[idx] = 1.0f;
                else if (ld == 1) c1[idx] = 1.0f;
                else c2[idx] = 1.0f;
            }
        }

        cache.cdof_plan.bids = mx::array(bids.data(), {nv}, mx::int32);
        cache.cdof_plan.jidxs = mx::array(jidxs.data(), {nv}, mx::int32);
        cache.cdof_plan.root_bids = mx::array(root_bids.data(), {nv}, mx::int32);
        cache.cdof_plan.is_hinge = mx::reshape(mx::array(is_h.data(), {nv}), {nv, 1});
        cache.cdof_plan.is_slide = mx::reshape(mx::array(is_s.data(), {nv}), {nv, 1});
        cache.cdof_plan.is_free_trans = mx::reshape(mx::array(is_ft.data(), {nv}), {nv, 1});
        cache.cdof_plan.is_free_rot = mx::reshape(mx::array(is_fr.data(), {nv}), {nv, 1});
        cache.cdof_plan.is_ball = mx::reshape(mx::array(is_b.data(), {nv}), {nv, 1});
        cache.cdof_plan.free_trans_unit = mx::array(ftu.data(), {nv, 3});
        cache.cdof_plan.rot_col0_mask = mx::reshape(mx::array(c0.data(), {nv}), {nv, 1});
        cache.cdof_plan.rot_col1_mask = mx::reshape(mx::array(c1.data(), {nv}), {nv, 1});
        cache.cdof_plan.rot_col2_mask = mx::reshape(mx::array(c2.data(), {nv}), {nv, 1});
    }

    // ── Body DOF ancestor masks (for Jacobian computation) ──
    cache.body_dof_masks.assign(nbody, mx::array(0.0f));
    for (int body_id = 0; body_id < nbody; body_id++) {
        std::set<int> ancestors;
        int bid = body_id;
        while (bid >= 0) {
            ancestors.insert(bid);
            bid = (bid > 0) ? parent_ptr[bid] : -1;
        }
        std::vector<float> mask(nv, 0.0f);
        for (int di = 0; di < nv; di++) {
            if (ancestors.count(cache.dof_bodyid_vec[di])) {
                mask[di] = 1.0f;
            }
        }
        cache.body_dof_masks[body_id] = mx::array(mask.data(), {nv}, mx::float32);
    }

    // ── Dense mass matrix tree mask ──
    // DECISION: make_m_mask is strictly lower-triangular. The mask encodes the DOF
    // parent-chain topology: for each DOF i, walk from i toward the root setting
    // mask[i][j]=1 for each ancestor j (which always satisfies j <= i). The full
    // symmetric mass matrix is recovered later in vmap_crb via: qm = qm + tril(qm,-1)^T.
    // An earlier bug had mask[j][i]=1 too (making it symmetric), which broke the
    // Cholesky factorization (error=30.34). The Python reference _get_mass_matrix_mask
    // in support.py is also strictly lower-triangular.
    // Always build the dense mask: even sparse-classified models (nv>=60) need it
    // for the GPU vmap path which always operates on dense matrices.
    if (nv > 0) {
        mx::eval(dof_parentid);
        auto dof_par_ptr = dof_parentid.data<int>();
        std::vector<float> mask_data(nv * nv, 0.0f);
        for (int i = 0; i < nv; i++) {
            int j = i;
            while (j > -1) {
                mask_data[i * nv + j] = 1.0f;
                j = dof_par_ptr[j];
            }
        }
        cache.make_m_mask = mx::array(mask_data.data(), {nv, nv}, mx::float32);
    }

    // ── Build exclude set for fast lookup ──
    std::set<int> exclude_set;
    if (nexclude > 0 && exclude_signature.size() > 0) {
        mx::eval(exclude_signature);
        auto ex_ptr = exclude_signature.data<int>();
        for (int i = 0; i < nexclude; i++) {
            exclude_set.insert(ex_ptr[i]);
        }
    }

    // ── Collision pairs (pre-computed from model topology) ──
    // Contact param mixing (MuJoCo C mj_contactParam): priority差があれば高priority側を採用、同priorityのみsolmix混合。旧実装はpriority無視で常に平均/maxしていた。
    bool has_priority = (geom_priority.size() > 0);
    bool has_solmix = (geom_solmix.size() > 0);
    if (has_priority) mx::eval(geom_priority);
    if (has_solmix) mx::eval(geom_solmix);
    auto gprio_ptr = has_priority ? geom_priority.data<int>() : nullptr;
    auto gsolmix_ptr = has_solmix ? geom_solmix.data<float>() : nullptr;

    auto mix_contact_param = [&](int g1_, int g2_, int cdim1, int cdim2,
                                  const float* fr1, const float* fr2,
                                  const float* sr1, const float* sr2,
                                  const float* si1, const float* si2,
                                  int& out_condim, float* out_friction /*[3]*/,
                                  float* out_solref /*[2]*/, float* out_solimp /*[5]*/) {
        int prio1 = gprio_ptr ? gprio_ptr[g1_] : 0;
        int prio2 = gprio_ptr ? gprio_ptr[g2_] : 0;
        if (prio1 != prio2) {
            bool use1 = prio1 > prio2;
            out_condim = use1 ? cdim1 : cdim2;
            const float* fr = use1 ? fr1 : fr2;
            const float* sr = use1 ? sr1 : sr2;
            const float* si = use1 ? si1 : si2;
            for (int k = 0; k < 3; k++) out_friction[k] = fr[k];
            for (int k = 0; k < 2; k++) out_solref[k] = sr[k];
            for (int k = 0; k < 5; k++) out_solimp[k] = si[k];
            return;
        }
        // same priority
        out_condim = std::max(cdim1, cdim2);
        float mix1 = gsolmix_ptr ? gsolmix_ptr[g1_] : 1.0f;
        float mix2 = gsolmix_ptr ? gsolmix_ptr[g2_] : 1.0f;
        float mix;
        constexpr float kMinVal = 1e-15f;
        if (mix1 >= kMinVal && mix2 >= kMinVal) mix = mix1 / (mix1 + mix2);
        else if (mix1 < kMinVal && mix2 < kMinVal) mix = 0.5f;
        else if (mix1 < kMinVal) mix = 0.0f;
        else mix = 1.0f;

        if (sr1[0] > 0 && sr2[0] > 0) {
            for (int k = 0; k < 2; k++) out_solref[k] = mix * sr1[k] + (1 - mix) * sr2[k];
        } else {
            for (int k = 0; k < 2; k++) out_solref[k] = std::min(sr1[k], sr2[k]);
        }
        for (int k = 0; k < 5; k++) out_solimp[k] = mix * si1[k] + (1 - mix) * si2[k];
        for (int k = 0; k < 3; k++) out_friction[k] = std::max(fr1[k], fr2[k]);
    };

    if (ngeom > 0) {
        mx::eval(geom_type); mx::eval(geom_bodyid);
        mx::eval(geom_contype); mx::eval(geom_conaffinity);
        mx::eval(body_weldid); mx::eval(geom_margin);
        mx::eval(geom_size);

        auto gtype = geom_type.data<int>();
        auto gbid = geom_bodyid.data<int>();
        auto gcon = geom_contype.data<int>();
        auto gaff = geom_conaffinity.data<int>();
        auto bwid_ptr = body_weldid.data<int>();
        auto gmargin_ptr = geom_margin.data<float>();
        auto gsize_ptr = geom_size.data<float>();

        for (int g1 = 0; g1 < ngeom; g1++) {
            for (int g2 = g1 + 1; g2 < ngeom; g2++) {
                int t1 = gtype[g1], t2 = gtype[g2];
                int g1_ = g1, g2_ = g2, t1_ = t1, t2_ = t2;
                if (t1 > t2) { std::swap(g1_, g2_); std::swap(t1_, t2_); }

                int mask = (gcon[g1_] & gaff[g2_]) | (gcon[g2_] & gaff[g1_]);
                if (!mask) continue;

                int b1 = gbid[g1_], b2 = gbid[g2_];
                int w1 = bwid_ptr[b1], w2 = bwid_ptr[b2];
                if (w1 == w2) continue;
                if (!(opt.disableflags & DisableBit::FILTERPARENT)) {
                    int w1p = (w1 > 0) ? bwid_ptr[parent_ptr[w1]] : 0;
                    int w2p = (w2 > 0) ? bwid_ptr[parent_ptr[w2]] : 0;
                    if (w1 != 0 && w2 != 0 && (w1 == w2p || w2 == w1p)) continue;
                }

                // Check exclude_signature: skip excluded body pairs
                // MuJoCo C signature format: (min(b1,b2) << 16) | max(b1,b2)
                if (!exclude_set.empty()) {
                    int bmin = std::min(b1, b2);
                    int bmax = std::max(b1, b2);
                    int sig = (bmin << 16) | bmax;
                    if (exclude_set.count(sig)) continue;
                }

                ModelCache::CollisionPair cp;
                cp.g1 = g1_; cp.g2 = g2_;
                cp.type1 = t1_; cp.type2 = t2_;
                cp.body1 = b1; cp.body2 = b2;
                cp.margin = std::max(gmargin_ptr[g1_], gmargin_ptr[g2_]);  // MuJoCo C mj_collideGeomPair: margin/gapは2geomの最大値(和ではない)
                float gap = 0.0f;
                if (geom_gap.size() > 0) {
                    mx::eval(geom_gap);
                    auto gp = geom_gap.data<float>();
                    gap = std::max(gp[g1_], gp[g2_]);
                }
                cp.gap = gap;
                for (int k = 0; k < 3; k++) {
                    cp.size1[k] = gsize_ptr[g1_ * 3 + k];
                    cp.size2[k] = gsize_ptr[g2_ * 3 + k];
                }
                // Mesh data ids
                if (geom_dataid.size() > 0) {
                    mx::eval(geom_dataid);
                    auto gdid = geom_dataid.data<int>();
                    cp.dataid1 = gdid[g1_];
                    cp.dataid2 = gdid[g2_];
                }
                {
                    const float def_fr[3] = {1.0f, 0.005f, 0.0001f};
                    const float def_sr[2] = {0.02f, 1.0f};
                    const float def_si[5] = {0.9f, 0.95f, 0.001f, 0.5f, 2.0f};
                    float fr1[3], fr2[3], sr1[2], sr2[2], si1[5], si2[5];
                    if (geom_friction.size() > 0) {
                        mx::eval(geom_friction);
                        auto gf = geom_friction.data<float>();
                        for (int k = 0; k < 3; k++) { fr1[k] = gf[g1_*3+k]; fr2[k] = gf[g2_*3+k]; }
                    } else {
                        for (int k = 0; k < 3; k++) { fr1[k] = def_fr[k]; fr2[k] = def_fr[k]; }
                    }
                    if (geom_solref.size() > 0) {
                        mx::eval(geom_solref);
                        auto sr = geom_solref.data<float>();
                        for (int k = 0; k < 2; k++) { sr1[k] = sr[g1_*2+k]; sr2[k] = sr[g2_*2+k]; }
                    } else {
                        for (int k = 0; k < 2; k++) { sr1[k] = def_sr[k]; sr2[k] = def_sr[k]; }
                    }
                    if (geom_solimp.size() > 0) {
                        mx::eval(geom_solimp);
                        auto si = geom_solimp.data<float>();
                        for (int k = 0; k < 5; k++) { si1[k] = si[g1_*5+k]; si2[k] = si[g2_*5+k]; }
                    } else {
                        for (int k = 0; k < 5; k++) { si1[k] = def_si[k]; si2[k] = def_si[k]; }
                    }
                    int cdim1 = 3, cdim2 = 3;
                    if (geom_condim.size() > 0) {
                        mx::eval(geom_condim);
                        auto cdp = geom_condim.data<int>();
                        cdim1 = cdp[g1_]; cdim2 = cdp[g2_];
                    }

                    float mixed_friction[3], mixed_solref[2], mixed_solimp[5];
                    mix_contact_param(g1_, g2_, cdim1, cdim2, fr1, fr2, sr1, sr2, si1, si2,
                                       cp.condim, mixed_friction, mixed_solref, mixed_solimp);
                    cp.friction[0] = mixed_friction[0]; cp.friction[1] = mixed_friction[0];
                    cp.friction[2] = mixed_friction[1];
                    cp.friction[3] = mixed_friction[2]; cp.friction[4] = mixed_friction[2];
                    cp.solref[0] = mixed_solref[0]; cp.solref[1] = mixed_solref[1];
                    for (int k = 0; k < 5; k++) cp.solimp[k] = mixed_solimp[k];
                }

                cache.collision_pairs.push_back(cp);
            }
        }

        // Add explicit <pair> directives (even if contype/conaffinity mask is 0)
        if (npair > 0 && pair_geom1.size() > 0) {
            mx::eval(pair_geom1); mx::eval(pair_geom2);
            auto pg1 = pair_geom1.data<int>();
            auto pg2 = pair_geom2.data<int>();

            // Optional pair properties
            bool has_dim = (pair_dim.size() > 0);
            bool has_margin = (pair_margin.size() > 0);
            bool has_gap = (pair_gap.size() > 0);
            bool has_solref = (pair_solref.size() > 0);
            bool has_solimp = (pair_solimp.size() > 0);
            bool has_friction = (pair_friction.size() > 0);
            if (has_dim) mx::eval(pair_dim);
            if (has_margin) mx::eval(pair_margin);
            if (has_gap) mx::eval(pair_gap);
            if (has_solref) mx::eval(pair_solref);
            if (has_solimp) mx::eval(pair_solimp);
            if (has_friction) mx::eval(pair_friction);

            for (int pi = 0; pi < npair; pi++) {
                int g1_ = pg1[pi], g2_ = pg2[pi];
                int t1_ = gtype[g1_], t2_ = gtype[g2_];
                // Canonical order: lower type first
                if (t1_ > t2_) { std::swap(g1_, g2_); std::swap(t1_, t2_); }

                // Check if this pair is already in the list (dedup)
                bool dup = false;
                for (auto& existing : cache.collision_pairs) {
                    if ((existing.g1 == g1_ && existing.g2 == g2_) ||
                        (existing.g1 == g2_ && existing.g2 == g1_)) {
                        dup = true; break;
                    }
                }
                if (dup) continue;

                ModelCache::CollisionPair cp;
                cp.g1 = g1_; cp.g2 = g2_;
                cp.type1 = t1_; cp.type2 = t2_;
                cp.body1 = gbid[g1_]; cp.body2 = gbid[g2_];
                cp.margin = has_margin ? pair_margin.data<float>()[pi] :
                            (gmargin_ptr[g1_] + gmargin_ptr[g2_]);
                cp.gap = has_gap ? pair_gap.data<float>()[pi] : 0.0f;
                for (int k = 0; k < 3; k++) {
                    cp.size1[k] = gsize_ptr[g1_ * 3 + k];
                    cp.size2[k] = gsize_ptr[g2_ * 3 + k];
                }
                if (geom_dataid.size() > 0) {
                    mx::eval(geom_dataid);
                    auto gdid = geom_dataid.data<int>();
                    cp.dataid1 = gdid[g1_];
                    cp.dataid2 = gdid[g2_];
                }
                if (has_friction) {
                    auto fp = pair_friction.data<float>();
                    for (int k = 0; k < 5; k++) cp.friction[k] = fp[pi * 5 + k];
                } else if (geom_friction.size() > 0) {
                    auto gf = geom_friction.data<float>();
                    float f0 = std::max(gf[g1_*3], gf[g2_*3]);
                    cp.friction[0] = f0; cp.friction[1] = f0;
                    cp.friction[2] = std::max(gf[g1_*3+1], gf[g2_*3+1]);
                    cp.friction[3] = std::max(gf[g1_*3+2], gf[g2_*3+2]);
                    cp.friction[4] = cp.friction[3];
                }
                if (has_solref) {
                    auto sr = pair_solref.data<float>();
                    cp.solref[0] = sr[pi * 2]; cp.solref[1] = sr[pi * 2 + 1];
                } else {
                    cp.solref[0] = 0.02f; cp.solref[1] = 1.0f;
                }
                if (has_solimp) {
                    auto si = pair_solimp.data<float>();
                    for (int k = 0; k < 5; k++) cp.solimp[k] = si[pi * 5 + k];
                } else {
                    float def[] = {0.9f, 0.95f, 0.001f, 0.5f, 2.0f};
                    for (int k = 0; k < 5; k++) cp.solimp[k] = def[k];
                }
                cp.condim = has_dim ? pair_dim.data<int>()[pi] : 3;

                cache.collision_pairs.push_back(cp);
            }
        }

        cache.max_ncon = (int)cache.collision_pairs.size();

        // Precompute body invweights for collision pairs
        if (!cache.collision_pairs.empty() && body_invweight0.size() > 0) {
            mx::eval(body_invweight0);
            auto biw = body_invweight0.data<float>();
            for (auto& cp : cache.collision_pairs) {
                cp.invweight_t = biw[cp.body1 * 2] + biw[cp.body2 * 2];
                cp.invweight_r = biw[cp.body1 * 2 + 1] + biw[cp.body2 * 2 + 1];
            }
        }

        // Pre-bake mesh vertex slices for vmap collision path
        if (mesh_vert.size() > 0 && mesh_vertadr.size() > 0 && mesh_vertnum.size() > 0) {
            mx::eval(mesh_vertadr); mx::eval(mesh_vertnum); mx::eval(mesh_vert);
            auto vadr = mesh_vertadr.data<int>();
            auto vnum = mesh_vertnum.data<int>();
            for (auto& cp : cache.collision_pairs) {
                if (cp.type1 == (int)GeomType::MESH && cp.dataid1 >= 0) {
                    int start = vadr[cp.dataid1];
                    int count = vnum[cp.dataid1];
                    if (count > 0)
                        cp.mesh_verts1 = mx::slice(mesh_vert, {start, 0}, {start + count, 3});
                }
                if (cp.type2 == (int)GeomType::MESH && cp.dataid2 >= 0) {
                    int start = vadr[cp.dataid2];
                    int count = vnum[cp.dataid2];
                    if (count > 0)
                        cp.mesh_verts2 = mx::slice(mesh_vert, {start, 0}, {start + count, 3});
                }
            }
        }

        // Pre-bake hfield data per collision pair for vmap path
        if (hfield_data.size() > 0 && hfield_adr.size() > 0) {
            mx::eval(hfield_adr); mx::eval(hfield_nrow); mx::eval(hfield_ncol);
            mx::eval(hfield_size); mx::eval(hfield_data);
            auto hadr = hfield_adr.data<int>();
            auto hnrow = hfield_nrow.data<int>();
            auto hncol = hfield_ncol.data<int>();
            auto hsz = hfield_size.data<float>();
            for (auto& cp : cache.collision_pairs) {
                int hf_type = -1, hf_dataid = -1;
                if (cp.type1 == (int)GeomType::HFIELD && cp.dataid1 >= 0) {
                    hf_type = 1; hf_dataid = cp.dataid1;
                } else if (cp.type2 == (int)GeomType::HFIELD && cp.dataid2 >= 0) {
                    hf_type = 2; hf_dataid = cp.dataid2;
                }
                if (hf_dataid >= 0) {
                    cp.hf_nrow = hnrow[hf_dataid];
                    cp.hf_ncol = hncol[hf_dataid];
                    for (int k = 0; k < 4; k++) cp.hf_size[k] = hsz[hf_dataid * 4 + k];
                    int start = hadr[hf_dataid];
                    int count = cp.hf_nrow * cp.hf_ncol;
                    if (count > 0) {
                        cp.hf_data = mx::reshape(
                            mx::slice(hfield_data, {start, 0}, {start + count, 1}),
                            {cp.hf_nrow, cp.hf_ncol});
                    }
                }
            }
        }
    }

    // ── Joint limits ──
    if (njnt > 0 && jnt_limited.size() > 0) {
        auto limited = jnt_limited.data<int>();
        auto jt_ptr = jnt_type.data<int>();
        auto jda_ptr = jnt_dofadr.data<int>();

        for (int j = 0; j < njnt; j++) {
            if (!limited[j]) continue;
            int jt = jt_ptr[j];
            if (jt != (int)JointType::SLIDE && jt != (int)JointType::HINGE) continue;

            ModelCache::LimitInfo li;
            li.jnt_idx = j;
            li.dof_adr = jda_ptr[j];
            mx::eval(jnt_range);
            auto jr = jnt_range.data<float>();
            li.range_low = jr[j * 2];
            li.range_high = jr[j * 2 + 1];
            if (jnt_solref.size() > 0) {
                mx::eval(jnt_solref);
                auto sp = jnt_solref.data<float>();
                li.solref[0] = sp[j*2]; li.solref[1] = sp[j*2+1];
            } else {
                li.solref[0] = 0.02f; li.solref[1] = 1.0f;
            }
            if (jnt_solimp.size() > 0) {
                mx::eval(jnt_solimp);
                auto sp = jnt_solimp.data<float>();
                for (int k = 0; k < 5; k++) li.solimp[k] = sp[j*5+k];
            } else {
                float def[] = {0.9f, 0.95f, 0.001f, 0.5f, 2.0f};
                for (int k = 0; k < 5; k++) li.solimp[k] = def[k];
            }
            li.margin = 0.0f;
            if (jnt_margin.size() > 0) {
                mx::eval(jnt_margin);
                li.margin = jnt_margin.data<float>()[j];
            }
            cache.limits.push_back(li);
        }

        // Precompute invweight + one-hot J_row for each joint limit
        if (!cache.limits.empty() && nv > 0) {
            mx::eval(dof_invweight0);
            auto diw = dof_invweight0.data<float>();
            for (auto& li : cache.limits) {
                li.invweight = diw[li.dof_adr];
                std::vector<float> jr(nv, 0.0f);
                jr[li.dof_adr] = 1.0f;
                li.J_row = mx::array(jr.data(), {nv}, mx::float32);
            }
        }
    }
    // Tendon limit + friction plans (for vmap)
    if (ntendon > 0) {
        // Precompute constant tendon Jacobians for fixed tendons
        // ten_J[t, dof] = wrap_prm for JOINT wraps
        std::vector<std::vector<float>> tenJ_rows(ntendon, std::vector<float>(nv, 0.0f));
        if (nwrap > 0) {
            mx::eval(wrap_type); mx::eval(wrap_objid); mx::eval(wrap_prm);
            mx::eval(tendon_adr); mx::eval(tendon_num);
            auto wt = wrap_type.data<int>();
            auto wid = wrap_objid.data<int>();
            auto wp = wrap_prm.data<float>();
            auto tadr = tendon_adr.data<int>();
            auto tnum = tendon_num.data<int>();
            mx::eval(jnt_dofadr);
            auto jda = jnt_dofadr.data<int>();

            for (int t = 0; t < ntendon; t++) {
                int a = tadr[t], n = tnum[t];
                for (int w = a; w < a + n; w++) {
                    if (wt[w] == 1) { // mjWRAP_JOINT
                        int ji = wid[w];
                        if (ji >= 0 && ji < njnt) {
                            int da = jda[ji];
                            tenJ_rows[t][da] = wp[w];
                        }
                    }
                }
            }
        }

        // ── Tendon vmap cache: precomputed for zero-eval vmap_tendon ──
        {
            std::vector<float> ten_j_flat(ntendon * nv, 0.0f);
            for (int t = 0; t < ntendon; t++)
                for (int d = 0; d < nv; d++)
                    ten_j_flat[t * nv + d] = tenJ_rows[t][d];
            cache.ten_J_const = mx::array(ten_j_flat.data(), {ntendon, nv}, mx::float32);

            std::vector<int> qpos_indices;
            std::vector<float> qpos_coefs;
            std::vector<int> tendon_ids;

            if (nwrap > 0) {
                auto wt = wrap_type.data<int>();
                auto wid = wrap_objid.data<int>();
                auto wp = wrap_prm.data<float>();
                auto tadr = tendon_adr.data<int>();
                auto tnum = tendon_num.data<int>();
                auto jqpa = jnt_qposadr.data<int>();

                for (int t = 0; t < ntendon; t++) {
                    int a = tadr[t], n = tnum[t];
                    for (int w = a; w < a + n; w++) {
                        if (wt[w] != 1) continue;  // mjWRAP_JOINT
                        int jnt = wid[w];
                        qpos_indices.push_back(jqpa[jnt]);
                        qpos_coefs.push_back(wp[w]);
                        tendon_ids.push_back(t);
                    }
                }
            }

            cache.ten_has_wraps = !qpos_indices.empty();
            if (!qpos_indices.empty()) {
                int nw = (int)qpos_indices.size();
                cache.ten_qpos_idxs = mx::array(qpos_indices.data(), {nw}, mx::int32);
                cache.ten_qpos_coefs = mx::array(qpos_coefs.data(), {nw}, mx::float32);
                std::vector<float> smat(nw * ntendon, 0.0f);
                for (int i = 0; i < nw; i++)
                    smat[i * ntendon + tendon_ids[i]] = 1.0f;
                cache.ten_scatter_mat = mx::array(smat.data(), {nw, ntendon}, mx::float32);
            }
        }

        if (tendon_limited.size() > 0) {
            mx::eval(tendon_limited); mx::eval(tendon_range);
            auto tlim = tendon_limited.data<int>();
            auto trange = tendon_range.data<float>();
            float* tmargin = nullptr;
            if (tendon_margin.size() > 0) { mx::eval(tendon_margin); tmargin = const_cast<float*>(tendon_margin.data<float>()); }
            float* tsolref_l = nullptr;
            if (tendon_solref_lim.size() > 0) { mx::eval(tendon_solref_lim); tsolref_l = const_cast<float*>(tendon_solref_lim.data<float>()); }
            float* tsolimp_l = nullptr;
            if (tendon_solimp_lim.size() > 0) { mx::eval(tendon_solimp_lim); tsolimp_l = const_cast<float*>(tendon_solimp_lim.data<float>()); }
            float* tinvw = nullptr;
            if (tendon_invweight0.size() > 0) { mx::eval(tendon_invweight0); tinvw = const_cast<float*>(tendon_invweight0.data<float>()); }

            for (int t = 0; t < ntendon; t++) {
                if (!tlim[t]) continue;
                ModelCache::TendonLimitInfo tli;
                tli.tendon_idx = t;
                tli.range_low = trange[t * 2];
                tli.range_high = trange[t * 2 + 1];
                tli.solref[0] = tsolref_l ? tsolref_l[t * 2] : 0.02f;
                tli.solref[1] = tsolref_l ? tsolref_l[t * 2 + 1] : 1.0f;
                tli.solimp[0] = tsolimp_l ? tsolimp_l[t*5] : 0.9f;
                tli.solimp[1] = tsolimp_l ? tsolimp_l[t*5+1] : 0.95f;
                tli.solimp[2] = tsolimp_l ? tsolimp_l[t*5+2] : 0.001f;
                tli.solimp[3] = tsolimp_l ? tsolimp_l[t*5+3] : 0.5f;
                tli.solimp[4] = tsolimp_l ? tsolimp_l[t*5+4] : 2.0f;
                tli.margin = tmargin ? tmargin[t] : 0.0f;
                tli.invweight = tinvw ? tinvw[t] : 1.0f;
                tli.tenJ_row = tenJ_rows[t];
                tli.J_row_arr = mx::array(tli.tenJ_row.data(), {nv}, mx::float32);
                cache.tendon_limits.push_back(tli);
            }
        }

        if (tendon_frictionloss.size() > 0) {
            mx::eval(tendon_frictionloss);
            auto tfl = tendon_frictionloss.data<float>();
            float* tsolref_f = nullptr;
            if (tendon_solref_fri.size() > 0) { mx::eval(tendon_solref_fri); tsolref_f = const_cast<float*>(tendon_solref_fri.data<float>()); }
            float* tsolimp_f = nullptr;
            if (tendon_solimp_fri.size() > 0) { mx::eval(tendon_solimp_fri); tsolimp_f = const_cast<float*>(tendon_solimp_fri.data<float>()); }
            float* tinvw = nullptr;
            if (tendon_invweight0.size() > 0) { mx::eval(tendon_invweight0); tinvw = const_cast<float*>(tendon_invweight0.data<float>()); }

            for (int t = 0; t < ntendon; t++) {
                if (tfl[t] <= 0.0f) continue;
                ModelCache::TendonFrictionInfo tfi;
                tfi.tendon_idx = t;
                tfi.frictionloss = tfl[t];
                tfi.solref[0] = tsolref_f ? tsolref_f[t * 2] : 0.02f;
                tfi.solref[1] = tsolref_f ? tsolref_f[t * 2 + 1] : 1.0f;
                tfi.solimp[0] = tsolimp_f ? tsolimp_f[t*5] : 0.9f;
                tfi.solimp[1] = tsolimp_f ? tsolimp_f[t*5+1] : 0.95f;
                tfi.solimp[2] = tsolimp_f ? tsolimp_f[t*5+2] : 0.001f;
                tfi.solimp[3] = tsolimp_f ? tsolimp_f[t*5+3] : 0.5f;
                tfi.solimp[4] = tsolimp_f ? tsolimp_f[t*5+4] : 2.0f;
                tfi.invweight = tinvw ? tinvw[t] : 1.0f;
                tfi.tenJ_row = tenJ_rows[t];
                tfi.J_row_arr = mx::array(tfi.tenJ_row.data(), {nv}, mx::float32);
                cache.tendon_frictions.push_back(tfi);
            }
        }
    }

    cache.max_nl = (int)cache.limits.size() + (int)cache.tendon_limits.size();
    // Compute max contact constraint rows accounting for condim and multi-contact pairs:
    // plane-box: up to 4 contacts, plane-cylinder: up to 6, capsule-box: up to 2, others: 1
    // condim=1: 1 row/contact, condim=3 pyramidal: 4 rows/contact, condim=4: 6, condim=6: 10
    int max_contact_rows = 0;
    for (auto& cp : cache.collision_pairs) {
        int rows_per_contact = (cp.condim <= 1) ? 1 : 2 * (cp.condim - 1);
        int max_contacts = 1;
        if (cp.type1 == (int)GeomType::PLANE && cp.type2 == (int)GeomType::BOX)
            max_contacts = 4;
        else if (cp.type1 == (int)GeomType::PLANE && cp.type2 == (int)GeomType::CYLINDER)
            max_contacts = 6; // 2 faces × (center + 2 rim points)
        else if (cp.type1 == (int)GeomType::CAPSULE && cp.type2 == (int)GeomType::BOX)
            max_contacts = 2;
        else if (cp.type1 == (int)GeomType::BOX && cp.type2 == (int)GeomType::BOX)
            max_contacts = 8;
        else if (cp.type1 == (int)GeomType::PLANE && cp.type2 == (int)GeomType::MESH) {
            // plane-mesh: up to all vertices can penetrate (use dataid to get count)
            int dataid = cp.dataid2;
            if (dataid >= 0 && mesh_vertnum.size() > 0) {
                mx::eval(mesh_vertnum);
                max_contacts = mesh_vertnum.data<int>()[dataid];
            } else {
                max_contacts = 8; // conservative fallback
            }
        }
        else if (cp.type1 == (int)GeomType::SDF || cp.type2 == (int)GeomType::SDF)
            max_contacts = std::min(opt.sdf_initpoints, 50); // 初期点ごとに最大1接触(mjMAXCONPAIR)。相手がSDF以外(mesh/プリミティブ)でも同じ
        else if (cp.type2 == (int)GeomType::MESH || cp.type1 == (int)GeomType::MESH)
            max_contacts = 1; // GJK/EPA returns 1 contact
        else if (cp.type1 == (int)GeomType::HFIELD || cp.type2 == (int)GeomType::HFIELD)
            max_contacts = 50; // MuJoCo C limit per hfield pair (mjMAXCONPAIR)
        max_contact_rows += max_contacts * rows_per_contact;
    }
    // Count equality constraint rows
    int max_ne = 0;
    if (neq > 0) {
        mx::eval(eq_type);
        auto eq_t = eq_type.data<int>();
        for (int i = 0; i < neq; i++) {
            if (eq_t[i] == 0) max_ne += 3;      // CONNECT
            else if (eq_t[i] == 1) max_ne += 6;  // WELD
            else if (eq_t[i] == 2) max_ne += 1;  // JOINT
        }
    }
    // Count DOF friction loss rows + build DOF friction cache
    int max_nf = 0;
    if (nv > 0) {
        mx::eval(dof_frictionloss); mx::eval(dof_invweight0);
        auto fl = dof_frictionloss.data<float>();
        auto diw = dof_invweight0.data<float>();
        float* dsolref_ptr = nullptr;
        if (dof_solref.size() > 0) { mx::eval(dof_solref); dsolref_ptr = const_cast<float*>(dof_solref.data<float>()); }
        float* dsolimp_ptr = nullptr;
        if (dof_solimp.size() > 0) { mx::eval(dof_solimp); dsolimp_ptr = const_cast<float*>(dof_solimp.data<float>()); }

        for (int i = 0; i < nv; i++) {
            if (fl[i] <= 0.0f) continue;
            max_nf++;
            ModelCache::DofFrictionCache dfc;
            dfc.dof_idx = i;
            dfc.invweight = diw[i];
            dfc.frictionloss = fl[i];
            dfc.solref[0] = dsolref_ptr ? dsolref_ptr[i * 2] : 0.02f;
            dfc.solref[1] = dsolref_ptr ? dsolref_ptr[i * 2 + 1] : 1.0f;
            float def_si[] = {0.9f, 0.95f, 0.001f, 0.5f, 2.0f};
            for (int k = 0; k < 5; k++)
                dfc.solimp[k] = dsolimp_ptr ? dsolimp_ptr[i * 5 + k] : def_si[k];
            std::vector<float> jr(nv, 0.0f);
            jr[i] = 1.0f;
            dfc.J_row = mx::array(jr.data(), {nv}, mx::float32);
            cache.dof_frictions.push_back(std::move(dfc));
        }
    }
    max_nf += (int)cache.tendon_frictions.size();
    cache.max_nefc = max_ne + max_nf + cache.max_nl + max_contact_rows;

    // ── Joint integration plan ──
    if (njnt > 0) {
        auto jt_ptr = jnt_type.data<int>();
        auto jqa_ptr = jnt_qposadr.data<int>();
        auto jda_ptr = jnt_dofadr.data<int>();
        for (int j = 0; j < njnt; j++) {
            int jt = jt_ptr[j];
            if (jt == (int)JointType::HINGE || jt == (int)JointType::SLIDE) {
                cache.simple_qa.push_back(jqa_ptr[j]);
                cache.simple_da.push_back(jda_ptr[j]);
            } else if (jt == (int)JointType::FREE) {
                cache.free_joints.push_back({jqa_ptr[j], jda_ptr[j]});
            } else if (jt == (int)JointType::BALL) {
                cache.ball_joints.push_back({jqa_ptr[j], jda_ptr[j]});
            }
        }
    }

    // ── DOF damping ──
    if (nv > 0) {
        mx::eval(dof_damping);
        auto dp = dof_damping.data<float>();
        cache.dof_damping_vals.assign(dp, dp + nv);
    }

    // ── Gravity 6D ──
    if (!(opt.disableflags & DisableBit::GRAVITY)) {
        cache.gravity_6d = mx::concatenate({mx::zeros({3}), mx::negative(opt.gravity)}, 0);
    } else {
        cache.gravity_6d = mx::zeros({6});
    }

    // ── Precomputed actuator matrices ──
    if (nu > 0 && njnt > 0) {
        std::vector<float> moment_data(nu * nv, 0.0f);
        std::vector<int> act_qpos_idx(nu, 0);
        std::vector<float> act_gear_vals(nu, 0.0f);

        mx::eval(actuator_trntype);
        mx::eval(actuator_trnid);
        mx::eval(actuator_gear);
        auto trn_type_ptr = actuator_trntype.data<int>();
        auto trn_id_ptr = actuator_trnid.data<int>();
        auto gear_ptr = actuator_gear.data<float>();

        for (int ai = 0; ai < nu; ai++) {
            int trnt = trn_type_ptr[ai];
            float g0 = gear_ptr[ai * 6];

            if (trnt == 0 || trnt == 1) {  // JOINT (0) or JOINTINPARENT (1)
                int ji = trn_id_ptr[ai * 2];

                int da = -1, qa = -1;
                for (auto& di : cache.dof_info) {
                    if (di.jnt_idx == ji) {
                        da = di.dof_idx;
                        qa = di.qpos_adr;
                        break;
                    }
                }
                if (da >= 0 && da < nv) {
                    moment_data[ai * nv + da] = g0;
                    act_qpos_idx[ai] = qa;
                    act_gear_vals[ai] = g0;
                    cache.actuator_info.push_back({ai, ji, da, qa, g0});
                }
            } else if (trnt == 3 && ntendon > 0) {  // TENDON transmission (mjTRN_TENDON=3)
                int ten_id = trn_id_ptr[ai * 2];
                if (ten_id >= 0 && ten_id < ntendon) {
                    // For fixed tendons, ten_J is constant. Pre-compute moment.
                    // ten_J was loaded as model data; compute it here.
                    mx::eval(wrap_type); mx::eval(wrap_objid); mx::eval(wrap_prm);
                    mx::eval(tendon_adr); mx::eval(tendon_num);
                    auto ta = tendon_adr.data<int>();
                    auto tn = tendon_num.data<int>();
                    auto wt = wrap_type.data<int>();
                    auto wo = wrap_objid.data<int>();
                    auto wp = wrap_prm.data<float>();

                    int adr = ta[ten_id];
                    int num = tn[ten_id];
                    for (int w = adr; w < adr + num; w++) {
                        if (wt[w] != 1) continue;  // mjWRAP_JOINT
                        int jnt = wo[w];
                        float coef = wp[w];
                        int da = -1, qa = -1;
                        for (auto& di : cache.dof_info) {
                            if (di.jnt_idx == jnt) {
                                da = di.dof_idx;
                                qa = di.qpos_adr;
                                break;
                            }
                        }
                        if (da >= 0 && da < nv) {
                            moment_data[ai * nv + da] += g0 * coef;
                        }
                    }
                    // For length: will be computed at runtime via ten_length
                    act_gear_vals[ai] = g0;
                }
            }
            // SITE transmission (trntype=3): handled at runtime in scalar path,
            // vmap path uses precomputed moment from scalar forward
        }
        cache.act_moment_const = mx::array(moment_data.data(), mx::Shape{nu, nv}, mx::float32);
        cache.act_qpos_idxs = mx::array(act_qpos_idx.data(), mx::Shape{nu}, mx::int32);
        cache.act_gear = mx::array(act_gear_vals.data(), mx::Shape{nu}, mx::float32);

        // ── Tendon-actuator cache for zero-eval vmap transmission ──
        if (ntendon > 0) {
            std::vector<float> is_tendon(nu, 0.0f);
            std::vector<int> tendon_idx(nu, 0);
            std::vector<float> tendon_gear(nu, 0.0f);
            bool has_any = false;

            for (int ai = 0; ai < nu; ai++) {
                if (trn_type_ptr[ai] == 3) {  // mjTRN_TENDON
                    int tid = trn_id_ptr[ai * 2];
                    if (tid >= 0 && tid < ntendon) {
                        is_tendon[ai] = 1.0f;
                        tendon_idx[ai] = tid;
                        tendon_gear[ai] = gear_ptr[ai * 6];
                        has_any = true;
                    }
                }
            }

            cache.ten_has_tendon_actuator = has_any;
            if (has_any) {
                cache.ten_act_is_tendon = mx::array(is_tendon.data(), {nu}, mx::float32);
                cache.ten_act_tendon_idx = mx::array(tendon_idx.data(), {nu}, mx::int32);
                cache.ten_act_tendon_gear = mx::array(tendon_gear.data(), {nu}, mx::float32);
            }
        }
    }

    // ── Activation dynamics cache for vmap ──
    if (nu > 0 && na > 0 && actuator_dyntype.size() > 0 && actuator_actadr.size() > 0) {
        constexpr int DYN_INTEGRATOR = 1, DYN_FILTER = 2, DYN_FILTEREXACT = 3;
        constexpr float MIN_TAU = 1e-15f;

        mx::eval(actuator_dyntype); mx::eval(actuator_dynprm);
        mx::eval(actuator_actadr); mx::eval(actuator_actnum);
        auto dyn_ptr = actuator_dyntype.data<int>();
        auto prm_ptr = actuator_dynprm.data<float>();
        auto adr_ptr = actuator_actadr.data<int>();

        std::vector<float> is_stateful(nu, 0.0f), tau_vals(nu, 1.0f);
        std::vector<int> adr_safe(nu, 0);
        std::vector<float> is_filter(nu, 0.0f), is_integrator(nu, 0.0f), is_filterexact(nu, 0.0f);
        std::vector<float> is_limited(nu, 0.0f), range_lo(nu, -1e10f), range_hi(nu, 1e10f);

        for (int i = 0; i < nu; i++) {
            int dyn = dyn_ptr[i];
            int aa = adr_ptr[i];
            if (dyn != 0 && aa >= 0) {
                is_stateful[i] = 1.0f;
                adr_safe[i] = aa;
                tau_vals[i] = std::max(prm_ptr[i * 10], MIN_TAU);
                if (dyn == DYN_FILTER) is_filter[i] = 1.0f;
                if (dyn == DYN_FILTEREXACT) { is_filter[i] = 1.0f; is_filterexact[i] = 1.0f; }
                if (dyn == DYN_INTEGRATOR) is_integrator[i] = 1.0f;
            }
        }

        if (actuator_actlimited.size() > 0) {
            mx::eval(actuator_actlimited); mx::eval(actuator_actrange);
            auto alim = actuator_actlimited.data<int>();
            auto arange = actuator_actrange.data<float>();
            for (int i = 0; i < nu; i++) {
                if (alim[i]) {
                    is_limited[i] = 1.0f;
                    range_lo[i] = arange[i * 2];
                    range_hi[i] = arange[i * 2 + 1];
                }
            }
        }

        cache.act_is_stateful = mx::array(is_stateful.data(), mx::Shape{nu}, mx::float32);
        cache.act_adr_safe = mx::array(adr_safe.data(), mx::Shape{nu}, mx::int32);
        cache.act_tau = mx::array(tau_vals.data(), mx::Shape{nu}, mx::float32);
        cache.act_is_filter = mx::array(is_filter.data(), mx::Shape{nu}, mx::float32);
        cache.act_is_integrator = mx::array(is_integrator.data(), mx::Shape{nu}, mx::float32);
        cache.act_is_filterexact = mx::array(is_filterexact.data(), mx::Shape{nu}, mx::float32);
        cache.act_is_limited = mx::array(is_limited.data(), mx::Shape{nu}, mx::float32);
        cache.act_range_lo = mx::array(range_lo.data(), mx::Shape{nu}, mx::float32);
        cache.act_range_hi = mx::array(range_hi.data(), mx::Shape{nu}, mx::float32);
    }

    // ── Precomputed passive force arrays ──
    if (nv > 0 && njnt > 0) {
        std::vector<float> stiff_per_dof(nv, 0.0f);
        std::vector<int> qpos_per_dof(nv, 0);

        mx::eval(jnt_stiffness);
        auto stiff_ptr = jnt_stiffness.data<float>();
        for (auto& di : cache.dof_info) {
            stiff_per_dof[di.dof_idx] = stiff_ptr[di.jnt_idx];
            qpos_per_dof[di.dof_idx] = di.qpos_adr;
        }
        cache.passive_stiffness = mx::array(stiff_per_dof.data(), mx::Shape{nv}, mx::float32);
        cache.passive_qpos_idxs = mx::array(qpos_per_dof.data(), mx::Shape{nv}, mx::int32);
    }

    // ── Equality constraint cache ──
    if (neq > 0) {
        mx::eval(eq_type); mx::eval(eq_obj1id); mx::eval(eq_obj2id);
        mx::eval(eq_data); mx::eval(eq_solref); mx::eval(eq_solimp);
        auto et = eq_type.data<int>();
        auto eo1 = eq_obj1id.data<int>();
        auto eo2 = eq_obj2id.data<int>();
        auto ed = eq_data.data<float>();
        auto esr = eq_solref.data<float>();
        auto esi = eq_solimp.data<float>();
        mx::eval(body_invweight0);
        auto biw = body_invweight0.data<float>();

        for (int i = 0; i < neq; i++) {
            ModelCache::EqualityCache ec;
            ec.eq_id = i;
            ec.active0 = eq_active0.empty() || eq_active0[i];
            ec.type = et[i];
            ec.id1 = eo1[i];
            ec.id2 = eo2[i];
            for (int k = 0; k < 11; k++)
                ec.data[k] = ed[i * 11 + k];
            ec.solref[0] = esr[i * 2];
            ec.solref[1] = esr[i * 2 + 1];
            for (int k = 0; k < 5; k++)
                ec.solimp[k] = esi[i * 5 + k];

            if (ec.type == 0 || ec.type == 1) {
                ec.invweight = biw[ec.id1 * 2] + biw[ec.id2 * 2];
            } else if (ec.type == 2) {
                mx::eval(jnt_dofadr); mx::eval(jnt_qposadr);
                auto jda = jnt_dofadr.data<int>();
                auto jqa = jnt_qposadr.data<int>();
                mx::eval(dof_invweight0);
                auto diw_ptr = dof_invweight0.data<float>();

                ec.da1 = jda[ec.id1];
                ec.invweight = diw_ptr[ec.da1];

                std::vector<float> jr(nv, 0.0f);
                jr[ec.da1] = 1.0f;
                ec.J_row = mx::array(jr.data(), {nv}, mx::float32);

                mx::eval(qpos0);
                ec.qpos0_ref1 = qpos0.data<float>()[jqa[ec.id1]];

                if (ec.id2 >= 0 && ec.id2 < njnt) {
                    ec.da2 = jda[ec.id2];
                    ec.invweight += diw_ptr[ec.da2];
                    ec.qpos0_ref2 = qpos0.data<float>()[jqa[ec.id2]];

                    std::vector<float> jr2(nv, 0.0f);
                    jr2[ec.da2] = 1.0f;
                    ec.J2_row = mx::array(jr2.data(), {nv}, mx::float32);
                }
            }
            cache.equality_cache.push_back(std::move(ec));
        }
    }

    cache.initialized = true;
}

} // namespace mjmlx

// ── C API wrappers ───────────────────────────────────────────

extern "C" {

static mjmlx::ModelLoadOptions to_load_options(const MjmlxModelOptions* o) {
    mjmlx::ModelLoadOptions r;
    if (o) { r.self_collision = o->self_collision != 0; r.max_condim = o->max_condim; }
    return r;
}

MJMLX_API MjmlxModelOptions mjmlx_default_model_options(void) { return MjmlxModelOptions{1, 0}; }

MJMLX_API MjmlxModel* mjmlx_load_model(const char* xml_path) { return mjmlx_load_model_ex(xml_path, nullptr); }

MJMLX_API MjmlxModel* mjmlx_load_model_from_string(const char* xml_string) { return mjmlx_load_model_from_string_ex(xml_string, nullptr); }

MJMLX_API MjmlxModel* mjmlx_load_model_ex(const char* xml_path, const MjmlxModelOptions* options) {
    try {
        auto* handle = new MjmlxModel();
        auto [model, mj] = mjmlx::load_model_pair(xml_path, to_load_options(options));
        handle->model = std::move(model);
        handle->mj_model = mj;
        return handle;
    } catch (const std::exception& e) {
        fprintf(stderr, "mjmlx_load_model error: %s\n", e.what());
        return nullptr;
    }
}

MJMLX_API MjmlxModel* mjmlx_load_model_from_string_ex(const char* xml_string, const MjmlxModelOptions* options) {
    try {
        auto* handle = new MjmlxModel();
        auto [model, mj] = mjmlx::load_model_from_string_pair(xml_string, to_load_options(options));
        handle->model = std::move(model);
        handle->mj_model = mj;
        return handle;
    } catch (const std::exception& e) {
        fprintf(stderr, "mjmlx_load_model_from_string error: %s\n", e.what());
        return nullptr;
    }
}

MJMLX_API void mjmlx_free_model(MjmlxModel* model) {
    delete model;
}

MJMLX_API MjmlxModelInfo mjmlx_model_info(const MjmlxModel* model) {
    if (!model) return {};
    auto& m = model->model;
    return MjmlxModelInfo{
        m.nq, m.nv, m.nu, m.na, m.nbody, m.njnt, m.ngeom, m.nsite, m.ncon
    };
}

MJMLX_API MjmlxData* mjmlx_make_data(const MjmlxModel* model) {
    if (!model) return nullptr;
    try {
        auto* handle = new MjmlxData();
        handle->data = mjmlx::make_data(model->model);
        handle->model_ref = &model->model;
        return handle;
    } catch (const std::exception& e) {
        fprintf(stderr, "mjmlx_make_data error: %s\n", e.what());
        return nullptr;
    }
}

MJMLX_API void mjmlx_free_data(MjmlxData* data) {
    delete data;
}

MJMLX_API void mjmlx_reset_data(const MjmlxModel* model, MjmlxData* data) {
    if (!model || !data) return;
    try {
        data->data = mjmlx::make_data(model->model);
        data->model_ref = &model->model;
    } catch (...) {}
}

MJMLX_API float mjmlx_model_opt_timestep(const MjmlxModel* model) {
    if (!model) return 0.0f;
    return model->model.opt.timestep;
}

MJMLX_API void mjmlx_model_set_opt_timestep(MjmlxModel* model, float dt) {
    if (!model) return;
    model->model.opt.timestep = dt;
}

MJMLX_API float mjmlx_model_body_mass(const MjmlxModel* model, int body_id) {
    if (!model || body_id < 0 || body_id >= model->model.nbody) return 0.0f;
    mx::eval(model->model.body_mass);
    return model->model.body_mass.data<float>()[body_id];
}

MJMLX_API int mjmlx_name2id(const MjmlxModel* model, int obj_type, const char* name) {
    if (!model || !model->mj_model || !name) return -1;
    return mj_name2id(model->mj_model, obj_type, name);
}

MJMLX_API const void* mjmlx_get_mj_model(const MjmlxModel* model) {
    if (!model) return nullptr;
    return static_cast<const void*>(model->mj_model);
}

} // extern "C"
