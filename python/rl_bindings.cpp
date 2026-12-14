// Minimal nanobind module for RL training: wraps mjmlx's plain C API (mjmlx.h) with numpy ndarrays instead of mlx::core::array, sidestepping bindings.cpp's NB_DOMAIN "mlx" cross-extension type sharing (requires the exact nanobind build mlx's own wheel used, which a locally pip-installed nanobind doesn't match in practice).

#include <cstring>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "mjmlx/mjmlx.h"
#include "mjmlx/mjmlx_types.h"

#include <memory>
#include <tuple>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nb = nanobind;

using FloatArray = nb::ndarray<float, nb::numpy, nb::c_contig>;
using IntArray = nb::ndarray<int32_t, nb::numpy, nb::c_contig>;
using ByteArray = nb::ndarray<uint8_t, nb::numpy, nb::c_contig>;

namespace {

// Copies an mjmlx C-API float* (num_envs * dim) into a freshly owned numpy array.
FloatArray copy_out(const float* src, int n, int num_envs) {
    if (num_envs <= 0 || n <= 0) throw std::runtime_error("mjmlx_rl: empty state array");
    int dim = n / num_envs;
    float* buf = new float[static_cast<size_t>(n)];
    std::copy(src, src + n, buf);
    nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<float*>(p); });
    size_t shape[2] = {static_cast<size_t>(num_envs), static_cast<size_t>(dim)};
    return FloatArray(buf, 2, shape, owner);
}

} // namespace

struct RlModel {
    MjmlxModel* handle = nullptr;
    ~RlModel() { if (handle) mjmlx_free_model(handle); }
};

struct RlBatchedSim {
    std::shared_ptr<RlModel> model_ref;  // simがmodelを参照し続けるので、Python側でModelが先に破棄されても生かしておく
    MjmlxBatchedSim* handle = nullptr;
    int num_envs = 0;
    int nq = 0, nv = 0, nu = 0, nbody = 0;
    ~RlBatchedSim() { if (handle) mjmlx_batched_free(handle); }

    void step(FloatArray ctrl, int n) {
        if (nu > 0) {
            if (ctrl.ndim() != 2 || static_cast<int>(ctrl.shape(0)) != num_envs || static_cast<int>(ctrl.shape(1)) != nu) {
                throw std::runtime_error("mjmlx_rl: ctrl must have shape (num_envs, nu)");
            }
            mjmlx_batched_step_n(handle, ctrl.data(), n);
        } else {
            mjmlx_batched_step_n(handle, nullptr, n);
        }
    }

    void reset(IntArray mask) {
        if (mask.ndim() != 1 || static_cast<int>(mask.shape(0)) != num_envs) {
            throw std::runtime_error("mjmlx_rl: mask must have shape (num_envs,)");
        }
        mjmlx_batched_reset(handle, mask.data());
    }

    void set_env_qpos(int env_idx, FloatArray qpos_row) { mjmlx_batched_set_env_qpos(handle, env_idx, qpos_row.data(), static_cast<int>(qpos_row.shape(0))); }
    void set_env_qvel(int env_idx, FloatArray qvel_row) { mjmlx_batched_set_env_qvel(handle, env_idx, qvel_row.data(), static_cast<int>(qvel_row.shape(0))); }

    // inverse dynamics: 現在のqpos/qvelとqacc(num_envs, nv)から qfrc_inverse(num_envs, nv) を返す(自由空間のみ。接触/limit/等式の拘束力は含まない)
    FloatArray inverse(FloatArray qacc) {
        if (qacc.ndim() != 2 || static_cast<int>(qacc.shape(0)) != num_envs || static_cast<int>(qacc.shape(1)) != nv)
            throw std::runtime_error("mjmlx_rl: qacc must have shape (num_envs, nv)");
        std::vector<float> out(static_cast<size_t>(num_envs) * nv);
        mjmlx_batched_inverse(handle, qacc.data(), out.data());
        return copy_out(out.data(), static_cast<int>(out.size()), num_envs);
    }

    void set_state(FloatArray qpos_full, FloatArray qvel_full) {
        if (static_cast<int>(qpos_full.shape(0)) != num_envs || static_cast<int>(qpos_full.shape(1)) != nq)
            throw std::runtime_error("mjmlx_rl: qpos must have shape (num_envs, nq)");
        if (static_cast<int>(qvel_full.shape(0)) != num_envs || static_cast<int>(qvel_full.shape(1)) != nv)
            throw std::runtime_error("mjmlx_rl: qvel must have shape (num_envs, nv)");
        mjmlx_batched_set_state(handle, qpos_full.data(), qvel_full.data());
    }

    // env別の物理ランダム化(create_batched(domain_rand=True)の時のみ)。env_idx=Noneなら全env、指定ならそのenvだけ更新する。Noneの引数は変更しない。
    //   mass_scale (n,nbody) 質量・慣性の倍率 / com_delta (n,nbody,3) body座標系のCOMずれ[m] / friction_scale (n,) 摩擦係数の倍率 / gain_scale (n,nu) アクチュエータ出力の倍率
    void set_env_params(std::optional<IntArray> env_idx, std::optional<FloatArray> mass_scale, std::optional<FloatArray> com_delta,
                        std::optional<FloatArray> friction_scale, std::optional<FloatArray> gain_scale) {
        int n = env_idx ? static_cast<int>(env_idx->shape(0)) : num_envs;
        auto check = [&](const std::optional<FloatArray>& a, std::initializer_list<int> shape, const char* name) {
            if (!a) return;
            if (a->ndim() != shape.size()) throw std::runtime_error(std::string("mjmlx_rl: bad ndim for ") + name);
            size_t d = 0;
            for (int want : shape) if (static_cast<int>(a->shape(d++)) != want) throw std::runtime_error(std::string("mjmlx_rl: bad shape for ") + name);
        };
        check(mass_scale, {n, nbody}, "mass_scale (n, nbody)");
        check(com_delta, {n, nbody, 3}, "com_delta (n, nbody, 3)");
        check(friction_scale, {n}, "friction_scale (n,)");
        check(gain_scale, {n, nu}, "gain_scale (n, nu)");
        int rc = mjmlx_batched_set_env_params(handle, env_idx ? env_idx->data() : nullptr, n, mass_scale ? mass_scale->data() : nullptr,
                                              com_delta ? com_delta->data() : nullptr, friction_scale ? friction_scale->data() : nullptr,
                                              gain_scale ? gain_scale->data() : nullptr);
        if (rc != 0) throw std::runtime_error("mjmlx_rl: set_env_params failed (create_batched(domain_rand=True) is required; env_idx must be in range)");
    }

    // 自由関節ごとの二乗空気抵抗係数 k [N s^2/m^2] (F=-k|v|v)。drag_k は (n, num_free_joints)。create_batched(domain_rand=True) が必要
    void set_free_drag(FloatArray drag_k, std::optional<IntArray> env_idx) {
        int nf = mjmlx_batched_num_free_joints(handle);
        int n = env_idx ? static_cast<int>(env_idx->shape(0)) : num_envs;
        if (drag_k.ndim() != 2 || static_cast<int>(drag_k.shape(0)) != n || static_cast<int>(drag_k.shape(1)) != nf)
            throw std::runtime_error("mjmlx_rl: drag_k must have shape (n, num_free_joints)");
        int rc = mjmlx_batched_set_free_drag(handle, env_idx ? env_idx->data() : nullptr, n, drag_k.data());
        if (rc != 0) throw std::runtime_error("mjmlx_rl: set_free_drag failed (create_batched(domain_rand=True) is required; the model needs a free joint)");
    }
    int num_free_joints() { return mjmlx_batched_num_free_joints(handle); }
    // (num_envs, 眠れる物体数): 眠っていれば1。create_batched(sleep_tolerance>0)の時だけ(無効なら(num_envs, 0))
    nb::ndarray<nb::numpy, float> sleeping() {
        int s = mjmlx_batched_sleep_state(handle, nullptr, 0);
        float* buf = new float[static_cast<size_t>(std::max(s * num_envs, 1))];
        if (s > 0) mjmlx_batched_sleep_state(handle, buf, s * num_envs);
        nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<float*>(p); });
        return nb::ndarray<nb::numpy, float>(buf, {static_cast<size_t>(num_envs), static_cast<size_t>(s)}, owner);
    }

    // 等式拘束のenv別on/off(create_batched(eq_toggle=True)の時のみ)。env_idx<0で全env
    void set_eq_active(int env_idx, int eq_id, bool active) {
        if (mjmlx_batched_set_eq_active(handle, env_idx, eq_id, active ? 1 : 0) != 0)
            throw std::runtime_error("mjmlx_rl: set_eq_active failed (create_batched(eq_toggle=True) is required; env_idx/eq_id must be in range)");
    }
    bool get_eq_active(int env_idx, int eq_id) {
        int r = mjmlx_batched_get_eq_active(handle, env_idx, eq_id);
        if (r < 0) throw std::runtime_error("mjmlx_rl: get_eq_active failed (create_batched(eq_toggle=True) is required; env_idx/eq_id must be in range)");
        return r != 0;
    }

    std::pair<FloatArray, FloatArray> state() {
        std::vector<float> qp(static_cast<size_t>(num_envs) * nq);
        std::vector<float> qv(static_cast<size_t>(num_envs) * nv);
        mjmlx_batched_get_state(handle, qp.data(), qv.data(), nullptr, nullptr);
        return {copy_out(qp.data(), static_cast<int>(qp.size()), num_envs),
                copy_out(qv.data(), static_cast<int>(qv.size()), num_envs)};
    }

    FloatArray qpos() { int n; auto* p = mjmlx_batched_get_qpos(handle, &n); return copy_out(p, n, num_envs); }
    FloatArray qvel() { int n; auto* p = mjmlx_batched_get_qvel(handle, &n); return copy_out(p, n, num_envs); }
    FloatArray xpos() { int n; auto* p = mjmlx_batched_get_xpos(handle, &n); return copy_out(p, n, num_envs); }
    FloatArray xquat() { int n; auto* p = mjmlx_batched_get_xquat(handle, &n); return copy_out(p, n, num_envs); }
    FloatArray cfrc_ext() { int n; auto* p = mjmlx_batched_get_cfrc_ext(handle, &n); return copy_out(p, n, num_envs); }
    // (num_envs, nsensordata)。MJCFの<sensor>をMuJoCoのsensor_adr順に並べたもの。sensorが無ければ(num_envs, 0)。
    FloatArray sensordata() {
        int n = 0;
        const float* p = mjmlx_batched_get_sensordata(handle, &n);
        int nsd = mjmlx_batched_nsensordata(handle);
        if (!p || nsd == 0) {
            float* buf = new float[1];
            nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<float*>(p); });
            size_t shape[2] = {static_cast<size_t>(num_envs), 0};
            return FloatArray(buf, 2, shape, owner);
        }
        return copy_out(p, n, num_envs);
    }
    FloatArray qfrc_actuator() { int n; auto* p = mjmlx_batched_get_qfrc_actuator(handle, &n); return copy_out(p, n, num_envs); }

    // pnt/vec: (num_envs, nray, 3) か、全envで共通の (nray, 3)。戻りは (dist, geomid) = それぞれ (num_envs, nray)。
    std::pair<FloatArray, IntArray> raycast(FloatArray pnt, FloatArray vec, int bodyexclude, std::optional<ByteArray> geomgroup, bool flg_static) {
        auto per_env = [&](const FloatArray& a, const char* name) {
            if (a.ndim() == 3 && static_cast<int>(a.shape(0)) == num_envs && a.shape(2) == 3) return true;
            if (a.ndim() == 2 && a.shape(1) == 3) return false;
            throw std::runtime_error(std::string("mjmlx_rl: ") + name + " must have shape (num_envs, nray, 3) or (nray, 3)");
        };
        const bool pe = per_env(pnt, "pnt"), ve = per_env(vec, "vec");
        const size_t nray = pe ? pnt.shape(1) : pnt.shape(0);
        if ((ve ? vec.shape(1) : vec.shape(0)) != nray) throw std::runtime_error("mjmlx_rl: pnt and vec must have the same number of rays");
        if (geomgroup && geomgroup->size() != 6) throw std::runtime_error("mjmlx_rl: geomgroup must have 6 entries");
        const size_t total = static_cast<size_t>(num_envs) * nray;
        std::vector<float> p(total * 3), v(total * 3);
        for (int e = 0; e < num_envs; e++) {
            std::memcpy(&p[static_cast<size_t>(e) * nray * 3], pnt.data() + (pe ? static_cast<size_t>(e) * nray * 3 : 0), nray * 3 * sizeof(float));
            std::memcpy(&v[static_cast<size_t>(e) * nray * 3], vec.data() + (ve ? static_cast<size_t>(e) * nray * 3 : 0), nray * 3 * sizeof(float));
        }
        float* dist = new float[total];
        int32_t* gid = new int32_t[total];
        nb::capsule od(dist, [](void* q) noexcept { delete[] static_cast<float*>(q); });
        nb::capsule og(gid, [](void* q) noexcept { delete[] static_cast<int32_t*>(q); });
        int rc = mjmlx_batched_raycast(handle, p.data(), v.data(), static_cast<int>(nray), bodyexclude, geomgroup ? geomgroup->data() : nullptr, flg_static ? 1 : 0, dist, gid);
        if (rc != 0) throw std::runtime_error("mjmlx_rl: raycast failed (GPU sim required)");
        size_t shape[2] = {static_cast<size_t>(num_envs), nray};
        return {FloatArray(dist, 2, shape, od), IntArray(gid, 2, shape, og)};
    }

    int pack_stride = 0;
    int set_pack_spec(IntArray body_ids, int dof_lo, int ndof) {
        pack_stride = mjmlx_batched_set_pack_spec(handle, body_ids.data(), static_cast<int>(body_ids.size()), dof_lo, ndof);
        if (pack_stride < 0) throw std::runtime_error("mjmlx_rl: set_pack_spec failed (GPU sim and valid body/dof ids required)");
        return pack_stride;
    }
    // 呼び出し側が確保した(ピン留め等の)バッファへ直接読む。毎stepの確保とページフォルトを避ける
    void read_pack_into(FloatArray out) {
        if (pack_stride <= 0) throw std::runtime_error("mjmlx_rl: call set_pack_spec first");
        if (out.ndim() != 2 || static_cast<int>(out.shape(0)) != num_envs || static_cast<int>(out.shape(1)) != pack_stride) throw std::runtime_error("mjmlx_rl: out must have shape (num_envs, stride)");
        if (mjmlx_batched_get_pack(handle, out.data()) != 0) throw std::runtime_error("mjmlx_rl: read_pack failed");
    }
    FloatArray read_pack() {
        if (pack_stride <= 0) throw std::runtime_error("mjmlx_rl: call set_pack_spec first");
        size_t n = static_cast<size_t>(num_envs) * pack_stride;
        float* buf = new float[n];
        nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<float*>(p); });
        if (mjmlx_batched_get_pack(handle, buf) != 0) throw std::runtime_error("mjmlx_rl: read_pack failed");
        size_t shape[2] = {static_cast<size_t>(num_envs), static_cast<size_t>(pack_stride)};
        return FloatArray(buf, 2, shape, owner);
    }
};

// カメラレンダラ。sim(の運動学)を参照するためshared_ptrで寿命を揃える。
struct RlCamera {
    std::shared_ptr<RlBatchedSim> sim;
    MjmlxCameraRenderer* handle = nullptr;
    int width = 0, height = 0;
    ~RlCamera() { if (handle) mjmlx_camera_free(handle); }

    int ncam() const { return mjmlx_camera_count(handle); }
    void render() { if (mjmlx_camera_render(handle) != 0) throw std::runtime_error("mjmlx_rl: camera render failed"); }

    nb::ndarray<nb::numpy, uint8_t> rgb() {
        size_t shape[5] = {static_cast<size_t>(sim->num_envs), static_cast<size_t>(ncam()), static_cast<size_t>(height), static_cast<size_t>(width), 3};
        size_t n = shape[0] * shape[1] * shape[2] * shape[3] * 3;
        uint8_t* buf = new uint8_t[n];
        nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<uint8_t*>(p); });
        if (mjmlx_camera_get_rgb(handle, buf) != 0) throw std::runtime_error("mjmlx_rl: render() must be called before rgb()");
        return nb::ndarray<nb::numpy, uint8_t>(buf, 5, shape, owner);
    }

    nb::ndarray<nb::numpy, float> depth() {
        size_t shape[4] = {static_cast<size_t>(sim->num_envs), static_cast<size_t>(ncam()), static_cast<size_t>(height), static_cast<size_t>(width)};
        size_t n = shape[0] * shape[1] * shape[2] * shape[3];
        float* buf = new float[n];
        nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<float*>(p); });
        if (mjmlx_camera_get_depth(handle, buf) != 0) throw std::runtime_error("mjmlx_rl: render() must be called before depth()");
        return nb::ndarray<nb::numpy, float>(buf, 4, shape, owner);
    }
};

NB_MODULE(vkmujoco, m) {
    m.doc() = "Minimal numpy-facing mjmlx bindings for RL training (no mlx.core dependency at the Python boundary)";

    nb::class_<RlModel>(m, "Model")
        .def_prop_ro("nq", [](const RlModel& m) { return mjmlx_model_info(m.handle).nq; })
        .def_prop_ro("nv", [](const RlModel& m) { return mjmlx_model_info(m.handle).nv; })
        .def_prop_ro("nu", [](const RlModel& m) { return mjmlx_model_info(m.handle).nu; })
        .def_prop_ro("nbody", [](const RlModel& m) { return mjmlx_model_info(m.handle).nbody; })
        .def_prop_ro("nsensordata", [](const RlModel& m) { return mjmlx_model_nsensordata(m.handle); })
        // [(name, mjtSensor type, adr, dim), ...]
        .def("sensors", [](const RlModel& m) {
            std::vector<std::tuple<std::string, int, int, int>> out;
            for (int i = 0; i < mjmlx_model_nsensor(m.handle); i++) {
                const char* nm = mjmlx_model_sensor_name(m.handle, i);
                out.emplace_back(nm ? nm : "", mjmlx_model_sensor_type(m.handle, i), mjmlx_model_sensor_adr(m.handle, i), mjmlx_model_sensor_dim(m.handle, i));
            }
            return out;
        })
        // mjtObj(body=1, joint=3, geom=5, site=6 ...)の名前からid。無ければ-1
        .def("name2id", [](const RlModel& m, int obj_type, const std::string& name) { return mjmlx_name2id(m.handle, obj_type, name.c_str()); })
        .def("body_mass", [](const RlModel& m, int body_id) { return mjmlx_model_body_mass(m.handle, body_id); });

    nb::class_<RlBatchedSim>(m, "BatchedSim")
        .def_prop_ro("num_envs", [](const RlBatchedSim& s) { return s.num_envs; })
        .def_prop_ro("nq", [](const RlBatchedSim& s) { return s.nq; })
        .def_prop_ro("nv", [](const RlBatchedSim& s) { return s.nv; })
        .def_prop_ro("nu", [](const RlBatchedSim& s) { return s.nu; })
        .def("step", &RlBatchedSim::step, nb::arg("ctrl"), nb::arg("n") = 1)
        .def("inverse", &RlBatchedSim::inverse, nb::arg("qacc"))
        .def("reset", &RlBatchedSim::reset, nb::arg("mask"))
        .def("set_env_qpos", &RlBatchedSim::set_env_qpos, nb::arg("env_idx"), nb::arg("qpos"))
        .def("set_env_qvel", &RlBatchedSim::set_env_qvel, nb::arg("env_idx"), nb::arg("qvel"))
        .def("set_state", &RlBatchedSim::set_state, nb::arg("qpos"), nb::arg("qvel"))
        .def("set_env_params", &RlBatchedSim::set_env_params, nb::arg("env_idx") = nb::none(), nb::arg("mass_scale") = nb::none(),
             nb::arg("com_delta") = nb::none(), nb::arg("friction_scale") = nb::none(), nb::arg("gain_scale") = nb::none())
        .def("set_free_drag", &RlBatchedSim::set_free_drag, nb::arg("drag_k"), nb::arg("env_idx") = nb::none())
        .def_prop_ro("num_free_joints", [](RlBatchedSim& s) { return s.num_free_joints(); })
        .def("sleeping", &RlBatchedSim::sleeping, "Sleep flags (num_envs, sleepable bodies): 1 = asleep. Needs create_batched(sleep_tolerance>0).")
        .def("set_eq_active", &RlBatchedSim::set_eq_active, nb::arg("env_idx"), nb::arg("eq_id"), nb::arg("active"))
        .def("get_eq_active", &RlBatchedSim::get_eq_active, nb::arg("env_idx"), nb::arg("eq_id"))
        .def_prop_ro("num_eq", [](RlBatchedSim& s) { return mjmlx_batched_num_eq(s.handle); })
        .def("sync", [](RlBatchedSim& s) { mjmlx_batched_eval_state(s.handle); }, "Wait until the queued steps have finished on the GPU (no host copy). step() is asynchronous, so use this to time it.")
        .def("state", &RlBatchedSim::state)
        .def("qpos", &RlBatchedSim::qpos)
        .def("qvel", &RlBatchedSim::qvel)
        .def("xpos", &RlBatchedSim::xpos)
        .def("xquat", &RlBatchedSim::xquat)
        .def("cfrc_ext", &RlBatchedSim::cfrc_ext)
        .def("sensordata", &RlBatchedSim::sensordata)
        .def("qfrc_actuator", &RlBatchedSim::qfrc_actuator)
        .def("raycast", &RlBatchedSim::raycast, nb::arg("pnt").noconvert(), nb::arg("vec").noconvert(), nb::arg("bodyexclude") = -1, nb::arg("geomgroup") = nb::none(), nb::arg("flg_static") = true)
        .def("set_pack_spec", &RlBatchedSim::set_pack_spec, nb::arg("body_ids"), nb::arg("dof_lo"), nb::arg("ndof"))
        .def("read_pack", &RlBatchedSim::read_pack)
        .def("read_pack_into", &RlBatchedSim::read_pack_into, nb::arg("out").noconvert());

    nb::class_<RlCamera>(m, "Camera")
        .def_prop_ro("num_cameras", &RlCamera::ncam)
        .def_prop_ro("width", [](const RlCamera& c) { return c.width; })
        .def_prop_ro("height", [](const RlCamera& c) { return c.height; })
        .def_prop_ro("num_envs", [](const RlCamera& c) { return c.sim->num_envs; })
        .def_prop_ro("draw_calls", [](const RlCamera& c) { return mjmlx_camera_draw_call_count(c.handle); })
        .def("render", &RlCamera::render)
        .def("rgb", &RlCamera::rgb)
        .def("depth", &RlCamera::depth)
        // CUDA interop(Linux): scripts/mjmlx_camera_cuda.py がfdをcudaImportExternalMemoryに渡してGPUテンソルにする
        .def_prop_ro("gpu_supported", [](const RlCamera& c) { return mjmlx_camera_gpu_supported(c.handle) != 0; })
        .def("gpu_copy", [](RlCamera& c) { if (mjmlx_camera_gpu_copy(c.handle) != 0) throw std::runtime_error("mjmlx_rl: gpu_copy failed (render() first; CUDA interop unsupported?)"); })
        .def("gpu_export_fd", [](RlCamera& c, int which) {
            uint64_t sz = 0;
            int fd = mjmlx_camera_gpu_export_fd(c.handle, which, &sz);
            if (fd < 0) throw std::runtime_error("mjmlx_rl: gpu_export_fd failed (call gpu_copy() once first)");
            return std::make_pair(fd, sz);
        }, nb::arg("which"));

    m.def("create_camera", [](std::shared_ptr<RlBatchedSim> sim, int width, int height) -> std::shared_ptr<RlCamera> {
        auto cam = std::make_shared<RlCamera>();
        cam->handle = mjmlx_camera_create(sim->handle, width, height);
        if (!cam->handle) throw std::runtime_error("mjmlx_rl: failed to create camera renderer (need GPU sim and <camera> in the model)");
        cam->sim = sim; cam->width = width; cam->height = height;
        return cam;
    }, nb::arg("sim"), nb::arg("width"), nb::arg("height"));

    m.def("load_model", [](const std::string& xml_path, bool self_collision, int max_condim) -> std::shared_ptr<RlModel> {
        auto model = std::make_shared<RlModel>();
        MjmlxModelOptions opts = mjmlx_default_model_options();
        opts.self_collision = self_collision ? 1 : 0;
        opts.max_condim = max_condim;
        model->handle = mjmlx_load_model_ex(xml_path.c_str(), &opts);
        if (!model->handle) throw std::runtime_error("mjmlx_rl: failed to load model: " + xml_path);
        return model;
    }, nb::arg("xml_path"), nb::arg("self_collision") = true, nb::arg("max_condim") = 0);

    m.def("create_batched", [](std::shared_ptr<RlModel> model, int num_envs, int frame_skip,
                                bool use_gpu, int solver_iterations, bool domain_rand, bool eq_toggle,
                                int max_contacts, int max_constraints, int cg_iterations, float sleep_tolerance, int sleep_steps, bool legacy) -> std::shared_ptr<RlBatchedSim> {
        MjmlxBatchedConfig cfg{};
        cfg.num_envs           = num_envs;
        cfg.integrator         = MJMLX_INTEGRATOR_EULER;
        cfg.use_gpu            = use_gpu ? 1 : 0;
        cfg.solver_iterations  = solver_iterations;
        cfg.domain_rand        = domain_rand ? 1 : 0;
        cfg.eq_toggle          = eq_toggle ? 1 : 0;
        cfg.max_contacts       = max_contacts;
        cfg.max_constraints    = max_constraints;
        cfg.cg_iterations      = cg_iterations;
        cfg.sleep_tolerance    = sleep_tolerance;
        cfg.sleep_steps        = sleep_steps;
        cfg.legacy             = legacy ? 1 : 0;
        (void)frame_skip; // frame skipping is done by calling step() repeatedly from Python

        auto sim = std::make_shared<RlBatchedSim>();
        sim->handle = mjmlx_batched_create(model->handle, &cfg);
        if (!sim->handle) throw std::runtime_error("mjmlx_rl: failed to create batched sim");
        sim->model_ref = model;
        sim->num_envs = num_envs;
        auto info = mjmlx_model_info(model->handle);
        sim->nq = info.nq; sim->nv = info.nv; sim->nu = info.nu; sim->nbody = info.nbody;
        return sim;
    }, nb::arg("model"), nb::arg("num_envs"), nb::arg("frame_skip") = 1,
       nb::arg("use_gpu") = true, nb::arg("solver_iterations") = 0, nb::arg("domain_rand") = false, nb::arg("eq_toggle") = false,
       nb::arg("max_contacts") = 0, nb::arg("max_constraints") = 0, nb::arg("cg_iterations") = 0, nb::arg("sleep_tolerance") = 0.0f, nb::arg("sleep_steps") = 0, nb::arg("legacy") = false);

    m.def("version", []() -> std::string { return mjmlx_version(); });
    m.attr("__version__") = mjmlx_version();
}
