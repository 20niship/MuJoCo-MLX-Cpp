// mocapのweld追従とenv別keyframeリセットを、MuJoCo C(毎step d->mocap_pos設定 / mj_resetDataKeyframe)と比較する。
#include "test_utils.h"
#include <algorithm>

static void mocap_traj(int e, int t, double* pos, double* quat, const mjModel* m) {
    // body_pos/body_quatを基準に、envごとの位相で動かす
    int k = 0;
    for (int b = 0; b < m->nbody; b++) {
        if (m->body_mocapid[b] < 0) continue;
        double ph = 0.7 * e + 1.3 * k, s = t * 0.002;
        pos[k * 3 + 0] = m->body_pos[b * 3 + 0] + 0.06 * std::sin(1.5 * s * 3.1416 + ph);
        pos[k * 3 + 1] = m->body_pos[b * 3 + 1] + 0.05 * std::cos(1.0 * s * 3.1416 + ph);
        pos[k * 3 + 2] = m->body_pos[b * 3 + 2] + 0.05 * std::sin(s * 3.1416 + ph);
        double ang = 0.5 * std::sin(s * 3.1416 + ph);  // z軸まわり回転をbody_quatに合成
        double qz[4] = {std::cos(ang / 2), 0, 0, std::sin(ang / 2)};
        double q0[4] = {m->body_quat[b * 4], m->body_quat[b * 4 + 1], m->body_quat[b * 4 + 2], m->body_quat[b * 4 + 3]};
        mju_mulQuat(quat + k * 4, qz, q0);
        k++;
    }
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "Usage: test_mocap_keyframe <model.xml> [--steps N] [--tol-q x] [--tol-v x]\n"); return 1; }
    int steps = 400;
    double tol_q = 1e-2, tol_v = 5e-2;
    for (int i = 2; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--steps") steps = atoi(argv[i + 1]);
        else if (a == "--tol-q") tol_q = atof(argv[i + 1]);
        else if (a == "--tol-v") tol_v = atof(argv[i + 1]);
    }
    printf("=== test_mocap_keyframe (%s) steps=%d ===\n", argv[1], steps);
    auto* model = mjmlx_load_model(argv[1]);
    if (!model) { fprintf(stderr, "FAIL: load\n"); return 1; }
    const mjModel* m = (const mjModel*)mjmlx_get_mj_model(model);
    const int nq = m->nq, nv = m->nv, nu = m->nu, na = m->na, nm = m->nmocap, nb = m->nbody, B = 6;

    MjmlxBatchedConfig cg = {};
    cg.num_envs = B; cg.use_gpu = 1; cg.integrator = MJMLX_INTEGRATOR_EULER;
    auto* gpu = mjmlx_batched_create(model, &cg);
    if (!gpu) { fprintf(stderr, "FAIL: create\n"); return 1; }
    std::vector<float> gq(B * nq), gv(B * nv), ctrl0(B * std::max(nu, 1), 0.f);

    TEST_BEGIN("num_mocap_keyframes");
    CHECK(mjmlx_batched_num_mocap(gpu) == nm, "num_mocap");
    CHECK(mjmlx_batched_num_keyframes(gpu) == m->nkey, "num_keyframes");
    TEST_END();

    // ---- mocap_weld ----
    {
        std::vector<double> cq(B * nq), cv(B * nv), cx(B * nb * 3);
        mjModel* mm = mj_copyModel(nullptr, m);
        mjData* d = mj_makeData(mm);
        std::vector<double> mp(nm * 3), mq(nm * 4);
        for (int e = 0; e < B; e++) {
            mj_resetData(mm, d);
            for (int t = 0; t < steps; t++) {
                mocap_traj(e, t, mp.data(), mq.data(), m);
                std::copy(mp.begin(), mp.end(), d->mocap_pos); std::copy(mq.begin(), mq.end(), d->mocap_quat);
                if (t == steps - 1) { mj_kinematics(mm, d); std::copy(d->xpos, d->xpos + nb * 3, cx.begin() + e * nb * 3); }
                mj_step(mm, d);
            }
            std::copy(d->qpos, d->qpos + nq, cq.begin() + e * nq); std::copy(d->qvel, d->qvel + nv, cv.begin() + e * nv);
        }
        mj_deleteData(d); mj_deleteModel(mm);

        std::vector<int> mask(B, 1);
        mjmlx_batched_reset(gpu, mask.data());
        std::vector<float> fp(B * nm * 3), fq(B * nm * 4);
        for (int t = 0; t < steps; t++) {
            for (int e = 0; e < B; e++) {
                mocap_traj(e, t, mp.data(), mq.data(), m);
                for (int i = 0; i < nm * 3; i++) fp[e * nm * 3 + i] = (float)mp[i];
                for (int i = 0; i < nm * 4; i++) fq[e * nm * 4 + i] = (float)mq[i];
            }
            mjmlx_batched_set_mocap(gpu, -1, fp.data(), fq.data());
            mjmlx_batched_step(gpu, nu ? ctrl0.data() : nullptr);
        }
        int a, b, n;
        mjmlx_batched_get_state(gpu, gq.data(), gv.data(), &a, &b);
        const float* gx = mjmlx_batched_get_xpos(gpu, &n);
        double dq = 0, dv = 0, dx = 0, moved = 0;
        bool finite = true;
        for (int i = 0; i < B * nq; i++) { finite &= std::isfinite(gq[i]); dq = std::max(dq, std::fabs(gq[i] - cq[i])); }
        for (int i = 0; i < B * nv; i++) { finite &= std::isfinite(gv[i]); dv = std::max(dv, std::fabs(gv[i] - cv[i])); }
        for (int i = 0; i < B * nb * 3; i++) dx = std::max(dx, std::fabs(gx[i] - cx[i]));
        // 追従していること: handのfree jointの位置が初期値から十分動いている
        for (int e = 0; e < B; e++) moved = std::max(moved, std::fabs((double)gq[e * nq + 0] - m->qpos0[0]) + std::fabs((double)gq[e * nq + 1] - m->qpos0[1]));
        printf("mocap_weld: dq=%.3e dv=%.3e dxpos=%.3e hand_moved=%.3f\n", dq, dv, dx, moved);
        TEST_BEGIN("mocap_weld_finite"); CHECK(finite, "NaN/Inf"); TEST_END();
        TEST_BEGIN("mocap_weld_qpos"); CHECK_LT(dq, tol_q, "qpos差"); TEST_END();
        TEST_BEGIN("mocap_weld_qvel"); CHECK_LT(dv, tol_v, "qvel差"); TEST_END();
        TEST_BEGIN("mocap_weld_xpos_incl_mocap_body"); CHECK_LT(dx, tol_q, "xpos差(mocap body/その子を含む)"); TEST_END();
        TEST_BEGIN("mocap_weld_follows"); CHECK_GT(moved, 0.05, "handがmocapに追従していない"); TEST_END();
    }

    // ---- set/get roundtrip と reset ----
    {
        std::vector<float> p(nm * 3), q(nm * 4);
        for (int i = 0; i < nm * 3; i++) p[i] = 0.1f * (i + 1);
        for (int k = 0; k < nm; k++) { q[k * 4] = 1; q[k * 4 + 1] = q[k * 4 + 2] = q[k * 4 + 3] = 0; }
        std::vector<float> po(nm * 3), qo(nm * 4);
        mjmlx_batched_set_mocap(gpu, 2, p.data(), q.data());
        mjmlx_batched_get_mocap(gpu, 2, po.data(), qo.data());
        TEST_BEGIN("mocap_set_get"); for (int i = 0; i < nm * 3; i++) CHECK_CLOSE(po[i], p[i], 1e-7, "set/get"); TEST_END();
        std::vector<int> mask(B, 0); mask[2] = 1;
        mjmlx_batched_reset(gpu, mask.data());
        mjmlx_batched_get_mocap(gpu, 2, po.data(), qo.data());
        TEST_BEGIN("mocap_reset_to_body_pos");
        for (int b = 0, k = 0; b < nb; b++) if (m->body_mocapid[b] >= 0) { for (int i = 0; i < 3; i++) CHECK_CLOSE(po[k * 3 + i], m->body_pos[b * 3 + i], 1e-6, "reset"); k++; }
        TEST_END();
    }

    // ---- keyframe ----
    if (m->nkey > 0) {
        std::vector<int> keys(B);
        for (int e = 0; e < B; e++) keys[e] = (e == 4) ? -1 : e % m->nkey;  // env4はkeyを適用しない(resetのまま)
        { std::vector<int> mask(B, 1); mjmlx_batched_reset(gpu, mask.data()); }
        int rc = mjmlx_batched_reset_keyframe(gpu, keys.data());
        std::vector<double> cq(B * nq), cv(B * nv), ca(B * std::max(na, 1)), cmp(B * nm * 3), cmq(B * nm * 4);
        std::vector<double> after_q(B * nq), after_v(B * nv);
        mjModel* mm = mj_copyModel(nullptr, m);
        mjData* d = mj_makeData(mm);
        for (int e = 0; e < B; e++) {
            if (keys[e] >= 0) mj_resetDataKeyframe(mm, d, keys[e]); else mj_resetData(mm, d);
            std::copy(d->qpos, d->qpos + nq, cq.begin() + e * nq); std::copy(d->qvel, d->qvel + nv, cv.begin() + e * nv);
            if (na) std::copy(d->act, d->act + na, ca.begin() + e * na);
            std::copy(d->mocap_pos, d->mocap_pos + nm * 3, cmp.begin() + e * nm * 3); std::copy(d->mocap_quat, d->mocap_quat + nm * 4, cmq.begin() + e * nm * 4);
            for (int t = 0; t < steps; t++) mj_step(mm, d);
            std::copy(d->qpos, d->qpos + nq, after_q.begin() + e * nq); std::copy(d->qvel, d->qvel + nv, after_v.begin() + e * nv);
        }
        mj_deleteData(d); mj_deleteModel(mm);

        int a, b;
        mjmlx_batched_get_state(gpu, gq.data(), gv.data(), &a, &b);
        std::vector<float> ga(B * std::max(na, 1)), gp(B * nm * 3), gqt(B * nm * 4);
        if (na) mjmlx_batched_get_act(gpu, ga.data());
        mjmlx_batched_get_mocap(gpu, -1, gp.data(), gqt.data());
        double dq = 0, dv = 0, da = 0, dm = 0;
        for (int i = 0; i < B * nq; i++) dq = std::max(dq, std::fabs(gq[i] - cq[i]));
        for (int i = 0; i < B * nv; i++) dv = std::max(dv, std::fabs(gv[i] - cv[i]));
        for (int i = 0; i < B * na; i++) da = std::max(da, std::fabs(ga[i] - ca[i]));
        for (int i = 0; i < B * nm * 3; i++) dm = std::max(dm, std::fabs(gp[i] - cmp[i]));
        for (int i = 0; i < B * nm * 4; i++) dm = std::max(dm, std::fabs(gqt[i] - cmq[i]));
        printf("keyframe reset: dq=%.2e dv=%.2e dact=%.2e dmocap=%.2e rc=%d\n", dq, dv, da, dm, rc);
        TEST_BEGIN("keyframe_reset_state");
        CHECK(rc == 0, "rc"); CHECK_LT(dq, 1e-6, "qpos"); CHECK_LT(dv, 1e-6, "qvel"); CHECK_LT(da, 1e-6, "act"); CHECK_LT(dm, 1e-6, "mocap");
        TEST_END();

        for (int t = 0; t < steps; t++) mjmlx_batched_step(gpu, nullptr);  // ctrlはkeyframeのもの
        mjmlx_batched_get_state(gpu, gq.data(), gv.data(), &a, &b);
        dq = dv = 0;
        for (int i = 0; i < B * nq; i++) dq = std::max(dq, std::fabs(gq[i] - after_q[i]));
        for (int i = 0; i < B * nv; i++) dv = std::max(dv, std::fabs(gv[i] - after_v[i]));
        printf("keyframe +%d steps: dq=%.3e dv=%.3e\n", steps, dq, dv);
        TEST_BEGIN("keyframe_then_step_qpos"); CHECK_LT(dq, tol_q, "qpos差"); TEST_END();
        TEST_BEGIN("keyframe_then_step_qvel"); CHECK_LT(dv, tol_v, "qvel差"); TEST_END();

        std::vector<int> badk(B, 0); badk[0] = m->nkey;
        TEST_BEGIN("keyframe_out_of_range"); CHECK(mjmlx_batched_reset_keyframe(gpu, badk.data()) == -2, "範囲外はエラー"); TEST_END();
    }
    mjmlx_batched_free(gpu);
    TEST_EXIT();
}
