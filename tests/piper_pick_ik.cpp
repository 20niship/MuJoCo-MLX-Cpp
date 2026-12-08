// 候補位置ごとに「接近・把持・持ち上げ」の関節角をIK(減衰最小二乗)で解いて、piper_pick_traj.h に貼る配列を標準出力に出す。実行は手動
#include <mujoco/mujoco.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
#include "piper_pick.h"

static mjModel* m; static mjData* d; static int tcp, b7;

static void err(const double tp[3], const double R[9], double e[6]) {
    for (int i = 0; i < 3; i++) e[i] = tp[i] - d->site_xpos[3 * tcp + i];
    const double* C = d->xmat + 9 * b7;  // 現在の link7 の回転(列 = 軸)
    double w[3] = {0, 0, 0};
    for (int c = 0; c < 3; c++) {
        double a[3] = {C[c], C[3 + c], C[6 + c]}, t[3] = {R[c], R[3 + c], R[6 + c]};
        w[0] += a[1] * t[2] - a[2] * t[1]; w[1] += a[2] * t[0] - a[0] * t[2]; w[2] += a[0] * t[1] - a[1] * t[0];
    }
    for (int i = 0; i < 3; i++) e[3 + i] = 0.5 * w[i];
}

static bool solve(const double tp[3], const double R[9], double q[6], double* en) {
    std::mt19937 rng(1);
    for (int seed = 0; seed < 300; seed++) {
        double x[6];
        for (int i = 0; i < 6; i++) {
            const double lo = m->jnt_range[2 * i], hi = m->jnt_range[2 * i + 1];
            x[i] = seed == 0 ? q[i] : lo + (hi - lo) * std::uniform_real_distribution<double>(0, 1)(rng);
        }
        for (int it = 0; it < 400; it++) {
            for (int i = 0; i < 6; i++) d->qpos[i] = x[i];
            mj_kinematics(m, d); mj_comPos(m, d);
            double e[6]; err(tp, R, e);
            double n = 0; for (int i = 0; i < 6; i++) n += e[i] * e[i];
            *en = std::sqrt(n);
            if (*en < 1e-5) { for (int i = 0; i < 6; i++) q[i] = x[i]; return true; }
            std::vector<double> jp(3 * m->nv), jr(3 * m->nv);
            mj_jacSite(m, d, jp.data(), jr.data(), tcp);
            double J[6][6];
            for (int i = 0; i < 6; i++) for (int j = 0; j < 3; j++) { J[j][i] = jp[j * m->nv + i]; J[3 + j][i] = jr[j * m->nv + i]; }
            // dq = J^T (J J^T + l I)^-1 e
            double A[6][6]; const double lam = 1e-4;
            for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) { A[i][j] = (i == j) * lam; for (int k = 0; k < 6; k++) A[i][j] += J[i][k] * J[j][k]; }
            double y[6]; for (int i = 0; i < 6; i++) y[i] = e[i];
            for (int i = 0; i < 6; i++) {  // ガウス消去
                int p = i; for (int r = i + 1; r < 6; r++) if (std::fabs(A[r][i]) > std::fabs(A[p][i])) p = r;
                for (int c = 0; c < 6; c++) std::swap(A[i][c], A[p][c]); std::swap(y[i], y[p]);
                for (int r = i + 1; r < 6; r++) { double f = A[r][i] / A[i][i]; for (int c = i; c < 6; c++) A[r][c] -= f * A[i][c]; y[r] -= f * y[i]; }
            }
            for (int i = 5; i >= 0; i--) { for (int c = i + 1; c < 6; c++) y[i] -= A[i][c] * y[c]; y[i] /= A[i][i]; }
            for (int i = 0; i < 6; i++) {
                double s = 0; for (int k = 0; k < 6; k++) s += J[k][i] * y[k];  // ここでは y は (JJ^T+λ)^-1 e
                x[i] += std::max(-0.2, std::min(0.2, s));
                x[i] = std::max(m->jnt_range[2 * i], std::min(m->jnt_range[2 * i + 1], x[i]));
            }
        }
    }
    return false;
}

int main(int argc, char** argv) {
    const int zsign = argc > 1 ? atoi(argv[1]) : 1;  // 閉じ方向(link7 の z 軸)を世界の +y / -y のどちらに向けるか
    char er[512];
    mjSpec* s = mj_parseXMLString(pp::model_xml(false, pp::OBJ_BOX).c_str(), nullptr, er, sizeof er);
    if (!s) { fprintf(stderr, "%s\n", er); return 1; }
    m = mj_compile(s, nullptr);
    if (!m) { fprintf(stderr, "compile: %s\n", mjs_getError(s)); return 1; }
    d = mj_makeData(m);
    tcp = mj_name2id(m, mjOBJ_SITE, "tcp"); b7 = mj_name2id(m, mjOBJ_BODY, "link7");
    // 目標姿勢: link7 の +y(指先の向き。パッドは先端より手前の -y 側)= 世界 -z、z(閉じ方向)= 世界 ±y。R の列は link7 の x,y,z 軸の世界表現
    const double zz[3] = {0, (double)zsign, 0}, yy[3] = {0, 0, -1};
    const double xx[3] = {yy[1] * zz[2] - yy[2] * zz[1], yy[2] * zz[0] - yy[0] * zz[2], yy[0] * zz[1] - yy[1] * zz[0]};
    const double R[9] = {xx[0], yy[0], zz[0], xx[1], yy[1], zz[1], xx[2], yy[2], zz[2]};
    const double zs[3] = {pp::kZApproach, pp::kZGrasp, pp::kZLift};
    int bad = 0;
    printf("static const double kIk[%d][3][6] = {\n", pp::NCAND);
    for (int c = 0; c < pp::NCAND; c++) {
        double qs[3][6];
        double q[6] = {0, 1.2, -1.2, 0, 0, 0};
        for (int k = 0; k < 3; k++) {
            const int p = k == 0 ? 1 : (k == 1 ? 0 : 2);  // 把持姿勢を先に解き、接近・持ち上げはそこから連続になるように解く
            const double tp[3] = {pp::kCand[c][0], pp::kCand[c][1], zs[p]};
            double en = 0;
            if (!solve(tp, R, q, &en)) { fprintf(stderr, "IK fail cand %d pose %d err %g\n", c, p, en); bad++; }
            for (int i = 0; i < 6; i++) qs[p][i] = q[i];
            if (k == 0) continue;
            for (int i = 0; i < 6; i++) q[i] = qs[1][i];
        }
        printf("  {");
        for (int p = 0; p < 3; p++) printf("%s{%.6f, %.6f, %.6f, %.6f, %.6f, %.6f}", p ? ", " : "", qs[p][0], qs[p][1], qs[p][2], qs[p][3], qs[p][4], qs[p][5]);
        printf("},\n");
    }
    printf("};\n");
    return bad;
}
