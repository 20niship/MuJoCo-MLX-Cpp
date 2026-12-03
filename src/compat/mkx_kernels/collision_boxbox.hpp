#pragma once
// MuJoCo mjc_BoxBox(engine_collision_box.c)のGLSL移植。box-boxペアがあるモデルだけ collision.hpp が header に追記する。

namespace mjmlx::mkx_kernels {

inline const char* boxbox_glsl() {
  return R"GLSL(
#define MJMLX_BB_MAXP 16
vec3 bb_mv(float m[9], vec3 v) { return vec3(m[0]*v.x+m[1]*v.y+m[2]*v.z, m[3]*v.x+m[4]*v.y+m[5]*v.z, m[6]*v.x+m[7]*v.y+m[8]*v.z); }
vec3 bb_mtv(float m[9], vec3 v) { return vec3(m[0]*v.x+m[3]*v.y+m[6]*v.z, m[1]*v.x+m[4]*v.y+m[7]*v.z, m[2]*v.x+m[5]*v.y+m[8]*v.z); }

// 面 q(0..5) を +z 面に回す置換 (rotaxis: v' = (v[i0]*f0, v[i1]*f1, v[i2]*f2)) と、その回転行列
void bb_face(int q, out ivec3 ix, out vec3 fs, out float rm[9]) {
    for (int i = 0; i < 9; i++) rm[i] = 0.0;
    ix = ivec3(0, 1, 2); fs = vec3(1.0);
    if (q == 0) { rm[2] = -1.0; rm[4] = 1.0; rm[6] = 1.0; ix = ivec3(2, 1, 0); fs = vec3(-1.0, 1.0, 1.0); }
    else if (q == 1) { rm[0] = 1.0; rm[5] = -1.0; rm[7] = 1.0; ix = ivec3(0, 2, 1); fs = vec3(1.0, -1.0, 1.0); }
    else if (q == 2) { rm[0] = 1.0; rm[4] = 1.0; rm[8] = 1.0; }
    else if (q == 3) { rm[2] = 1.0; rm[4] = 1.0; rm[6] = -1.0; ix = ivec3(2, 1, 0); fs = vec3(1.0, 1.0, -1.0); }
    else if (q == 4) { rm[0] = 1.0; rm[5] = 1.0; rm[7] = -1.0; ix = ivec3(0, 2, 1); fs = vec3(1.0, 1.0, -1.0); }
    else { rm[0] = -1.0; rm[4] = 1.0; rm[8] = -1.0; fs = vec3(-1.0, 1.0, -1.0); }
}
vec3 bb_rax(vec3 v, ivec3 ix, vec3 fs) { return vec3(v[ix.x]*fs.x, v[ix.y]*fs.y, v[ix.z]*fs.z); }
// rotmatx: 結果の行k = fs[k] * 入力の行ix[k]
void bb_rmat(float m[9], ivec3 ix, vec3 fs, out float r[9]) {
    for (int k = 0; k < 3; k++) for (int c = 0; c < 3; c++) r[k*3+c] = m[ix[k]*3+c] * fs[k];
}
void bb_transpose(float m[9], out float t[9]) { for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) t[i*3+j] = m[j*3+i]; }
vec3 bb_row(float m[9], int i) { return vec3(m[i*3], m[i*3+1], m[i*3+2]); }

// 本体(mjc_BoxBox)。法線は box1->box2 向き(全点共通)。戻り値は点数。
int mjmlx_boxbox_raw(vec3 pos1, float bm1[9], vec3 size1, vec3 pos2, float bm2[9], vec3 size2, float margin, out vec3 nrm, out vec3 opos[MJMLX_BB_MAXP], out float odep[MJMLX_BB_MAXP]) {
    const float MINVAL = 1e-15;
    float rot[9], rott[9], rotabs[9], rottabs[9];
    vec3 pos21 = bb_mtv(bm1, pos2 - pos1);
    vec3 pos12 = bb_mtv(bm2, pos1 - pos2);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        float v = 0.0;
        for (int k = 0; k < 3; k++) v += bm1[k*3+i] * bm2[k*3+j];
        rot[i*3+j] = v;
    }
    bb_transpose(rot, rott);
    for (int i = 0; i < 9; i++) { rotabs[i] = abs(rot[i]); rottabs[i] = abs(rott[i]); }
    vec3 plen2 = bb_mv(rotabs, size2);
    vec3 plen1 = bb_mtv(rotabs, size1);

    float penetration = margin;
    for (int i = 0; i < 3; i++) penetration += size1[i] * 3.0 + size2[i] * 3.0;
    int code = -1;
    nrm = vec3(0.0);
    for (int i = 0; i < 3; i++) {
        float c1 = -abs(pos21[i]) + size1[i] + plen2[i];
        float c2 = -abs(pos12[i]) + size2[i] + plen1[i];
        if (c1 < -margin || c2 < -margin) return 0;
        if (c1 < penetration) { penetration = c1; code = i + 3 * (pos21[i] < 0.0 ? 1 : 0); }
        if (c2 < penetration) { penetration = c2; code = i + 3 * (pos12[i] < 0.0 ? 1 : 0) + 6; }
    }

    int cle1 = 0, cle2 = 0;
    bool inn = false;
    vec3 clnorm = vec3(0.0);
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            vec3 t2 = vec3(0.0);
            if (i == 0) { t2.y = -rott[3*j+2]; t2.z = rott[3*j+1]; }
            else if (i == 1) { t2.x = rott[3*j+2]; t2.z = -rott[3*j+0]; }
            else { t2.x = -rott[3*j+1]; t2.y = rott[3*j+0]; }
            float c1 = length(t2);
            if (c1 < MINVAL) continue;
            t2 /= c1;
            float c2 = dot(pos21, t2);
            float c3 = 0.0;
            for (int k = 0; k < 3; k++) if (k != i) c3 += size1[k] * abs(t2[k]);
            for (int k = 0; k < 3; k++) if (k != j) c3 += size2[k] * rotabs[3*i + 3 - k - j] / c1;
            c3 -= abs(c2);
            if (c3 < -margin) return 0;
            if (c3 < penetration * (1.0 - 1e-12)) {
                penetration = c3;
                cle1 = 0;
                for (int k = 0; k < 3; k++) if (k != i) if ((t2[k] > 0.0) != (c2 < 0.0)) cle1 += 1 << k;
                cle2 = 0;
                for (int k = 0; k < 3; k++) if (k != j) if ((rot[3*i + 3 - k - j] > 0.0) != (c2 < 0.0) != (((k - j + 3) % 3) == 1)) cle2 += 1 << k;
                code = 12 + i * 3 + j;
                clnorm = t2;
                inn = c2 < 0.0;
            }
        }
    }
    if (code == -1) return 0;

    vec3 points[MJMLX_BB_MAXP];
    float depth[MJMLX_BB_MAXP];
    for (int i = 0; i < MJMLX_BB_MAXP; i++) { points[i] = vec3(0.0); depth[i] = 0.0; }
    int n = 0;
    ivec3 ix; vec3 fs; float rotmore[9], r[9], rt[9];

    if (code < 12) {
        // 面-頂点/面-辺: box q の面に対し、もう一方の箱の面をクリップする
        int q1 = code % 6, q2 = code / 6;
        bb_face(q1, ix, fs, rotmore);
        vec3 p, tmp1, s;
        if (q2 != 0) {
            for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { float v = 0.0; for (int k = 0; k < 3; k++) v += rotmore[i*3+k] * rot[j*3+k]; r[i*3+j] = v; }
            p = bb_rax(pos12, ix, fs); tmp1 = bb_rax(size2, ix, fs); s = size1;
        } else {
            bb_rmat(rot, ix, fs, r);
            p = bb_rax(pos21, ix, fs); tmp1 = bb_rax(size1, ix, fs); s = size2;
        }
        bb_transpose(r, rt);
        vec3 ss = abs(tmp1);
        float lx = ss[0], ly = ss[1], hz = ss[2];
        p.z -= hz;
        vec3 lp = p;
        int clcorner = 0;
        for (int i = 0; i < 3; i++) if (r[6+i] < 0.0) clcorner += 1 << i;
        lp += bb_row(rt, 0) * (s[0] * (((clcorner & 1) != 0) ? 1.0 : -1.0));
        lp += bb_row(rt, 1) * (s[1] * (((clcorner & 2) != 0) ? 1.0 : -1.0));
        lp += bb_row(rt, 2) * (s[2] * (((clcorner & 4) != 0) ? 1.0 : -1.0));

        vec3 pts[6];
        for (int i = 0; i < 6; i++) pts[i] = vec3(0.0);
        int m = 0;
        pts[m++] = lp;
        for (int i = 0; i < 3; i++) if (abs(r[6+i]) < 0.5) pts[m++] = bb_row(rt, i) * (s[i] * (((clcorner & (1 << i)) != 0) ? -2.0 : 2.0));
        pts[3] = pts[0] + pts[1];
        pts[4] = pts[0] + pts[2];
        pts[5] = pts[3] + pts[2];

        vec3 la[4], lb[4];
        int k = 0;
        if (m > 1) { la[k] = pts[0]; lb[k++] = pts[1]; }
        if (m > 2) {
            la[k] = pts[0]; lb[k++] = pts[2];
            la[k] = pts[3]; lb[k++] = pts[2];
            la[k] = pts[4]; lb[k++] = pts[1];
        }
        for (int i = 0; i < k; i++) {
            for (int q = 0; q < 2; q++) {
                float a = la[i][q], b = lb[i][q], c = la[i][1-q], d = lb[i][1-q];
                if (abs(b) > MINVAL) {
                    for (int j = -1; j <= 1; j += 2) {
                        float l = ss[q] * float(j);
                        float c1 = (l - a) * (1.0 / b);
                        if (c1 < 0.0 || c1 > 1.0) continue;
                        float c2 = c + d * c1;
                        if (abs(c2) > ss[1-q]) continue;
                        if (n < MJMLX_BB_MAXP) points[n++] = la[i] + lb[i] * c1;
                    }
                }
            }
        }
        {
            float a = pts[1][0], b = pts[2][0], c = pts[1][1], d = pts[2][1];
            float c1 = a * d - b * c;
            if (m > 2) {
                for (int i = 0; i < 4; i++) {
                    float llx = (i / 2 != 0) ? lx : -lx;
                    float lly = (i % 2 != 0) ? ly : -ly;
                    float x = llx - pts[0][0], y = lly - pts[0][1];
                    float u = (x * d - y * b) * (1.0 / c1);
                    float v = (y * a - x * c) * (1.0 / c1);
                    if (u <= 0.0 || v <= 0.0 || u >= 1.0 || v >= 1.0) continue;
                    if (n < MJMLX_BB_MAXP) points[n++] = vec3(llx, lly, pts[0][2] + u * pts[1][2] + v * pts[2][2]);
                }
            }
        }
        for (int i = 0; i < (1 << (m - 1)); i++) {
            vec3 t1 = pts[i == 0 ? 0 : i + 2];
            if (i != 0) { if (t1[0] <= -lx || t1[0] >= lx) continue; if (t1[1] <= -ly || t1[1] >= ly) continue; }
            if (n < MJMLX_BB_MAXP) points[n++] = t1;
        }
        // margin外を除き、深さ=2*z, 接触点はz半分
        int mm = n; n = 0;
        for (int i = 0; i < mm; i++) {
            if (points[i].z > margin) continue;
            points[n] = points[i];
            depth[n] = points[n].z;
            points[n].z *= 0.5;
            n++;
        }
        float rr[9], mx[9];
        for (int i = 0; i < 9; i++) mx[i] = (q2 != 0) ? bm2[i] : bm1[i];
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { float v = 0.0; for (int kk = 0; kk < 3; kk++) v += mx[i*3+kk] * rotmore[j*3+kk]; rr[i*3+j] = v; }
        vec3 pp = (q2 != 0) ? pos2 : pos1;
        nrm = vec3(rr[2], rr[5], rr[8]) * ((q2 != 0) ? -1.0 : 1.0);
        for (int i = 0; i < n; i++) {
            odep[i] = 2.0 * points[i].z;
            vec3 pl = vec3(points[i].xy, points[i].z + hz);
            opos[i] = bb_mv(rr, pl) + pp;
        }
        return n;
    }

    // 辺-辺
    int cc = code - 12;
    int q1 = cc / 3, q2 = cc % 3;
    int ax1 = 0, ax2 = 0, pax1 = 0, pax2 = 0;
    if (q2 == 0) { ax1 = 1; ax2 = 2; } else if (q2 == 1) { ax1 = 0; ax2 = 2; } else { ax1 = 1; ax2 = 0; }
    if (q1 == 0) { pax1 = 1; pax2 = 2; } else if (q1 == 1) { pax1 = 0; pax2 = 2; } else { pax1 = 1; pax2 = 0; }
    if (rotabs[3*q1 + ax1] < rotabs[3*q1 + ax2]) { ax1 = ax2; ax2 = 3 - q2 - ax1; }
    if (rottabs[3*q2 + pax1] < rottabs[3*q2 + pax2]) { pax1 = pax2; pax2 = 3 - q1 - pax1; }
    int clface = ((cle1 & (1 << pax2)) != 0) ? pax2 : pax2 + 3;
    bb_face(clface, ix, fs, rotmore);
    vec3 p = bb_rax(pos21, ix, fs);
    vec3 rnorm = bb_rax(clnorm, ix, fs);
    bb_rmat(rot, ix, fs, r);
    // mulMatTVec3(rotmore, size1)
    vec3 t1v = bb_mtv(rotmore, size1);
    vec3 s = abs(t1v);
    bb_transpose(r, rt);
    float lx = s[0], ly = s[1], hz = s[2];
    p.z -= hz;

    float sg1 = ((cle2 & (1 << ax1)) != 0) ? 1.0 : -1.0, sg2 = ((cle2 & (1 << ax2)) != 0) ? 1.0 : -1.0;
    vec3 base0 = p + bb_row(rt, ax1) * (size2[ax1] * sg1) + bb_row(rt, ax2) * (size2[ax2] * sg2);
    points[0] = base0 + bb_row(rt, q2) * size2[q2];
    points[1] = base0 - bb_row(rt, q2) * size2[q2];
    vec3 base2 = p + bb_row(rt, ax1) * (size2[ax1] * -sg1) + bb_row(rt, ax2) * (size2[ax2] * sg2);
    points[2] = base2 + bb_row(rt, q2) * size2[q2];
    points[3] = base2 - bb_row(rt, q2) * size2[q2];

    vec3 axi[3];
    axi[0] = points[0]; axi[1] = points[1] - points[0]; axi[2] = points[2] - points[0];
    if (abs(rnorm.z) < MINVAL) return 0;
    float innorm = (1.0 / rnorm.z) * (inn ? -1.0 : 1.0);
    vec3 pu[4]; vec2 ppts2[4];
    for (int i = 0; i < 4; i++) {
        float c1 = -points[i].z * (1.0 / rnorm.z);
        pu[i] = points[i];
        points[i] += rnorm * c1;
        ppts2[i] = points[i].xy;
    }
    vec3 pts[3];
    pts[0] = points[0]; pts[1] = points[1] - points[0]; pts[2] = points[2] - points[0];

    vec3 la[4], lb[4], ua[4], ub[4];
    la[0] = pts[0];           lb[0] = pts[1]; ua[0] = axi[0];           ub[0] = axi[1];
    la[1] = pts[0];           lb[1] = pts[2]; ua[1] = axi[0];           ub[1] = axi[2];
    la[2] = pts[0] + pts[1];  lb[2] = pts[2]; ua[2] = axi[0] + axi[1];  ub[2] = axi[2];
    la[3] = pts[0] + pts[2];  lb[3] = pts[1]; ua[3] = axi[0] + axi[2];  ub[3] = axi[1];

    n = 0;
    for (int i = 0; i < 4; i++) {
        for (int q = 0; q < 2; q++) {
            float a = la[i][q], b = lb[i][q], c = la[i][1-q], d = lb[i][1-q];
            if (abs(b) > MINVAL) {
                for (int j = -1; j <= 1; j += 2) {
                    if (n < MJMLX_BB_MAXP) {
                        float l = s[q] * float(j);
                        float c1 = (l - a) * (1.0 / b);
                        if (c1 < 0.0 || c1 > 1.0) continue;
                        float c2 = c + d * c1;
                        if (abs(c2) > s[1-q]) continue;
                        if ((ua[i].z + ub[i].z * c1) * innorm > margin) continue;
                        vec3 pt = ua[i] * 0.5 + ub[i] * (0.5 * c1);
                        pt[q] += 0.5 * l;
                        pt[1-q] += 0.5 * c2;
                        points[n] = pt;
                        depth[n] = pt.z * innorm * 2.0;
                        n++;
                    }
                }
            }
        }
    }
    int nl = n;
    float margin2 = margin * margin;
    float a = pts[1][0], b = pts[2][0], c = pts[1][1], d = pts[2][1];
    float c1 = a * d - b * c;
    for (int i = 0; i < 4; i++) {
        if (n < MJMLX_BB_MAXP) {
            float llx = (i / 2 != 0) ? lx : -lx;
            float lly = (i % 2 != 0) ? ly : -ly;
            float x = llx - pts[0][0], y = lly - pts[0][1];
            float u = (x * d - y * b) * (1.0 / c1);
            float v = (y * a - x * c) * (1.0 / c1);
            if (nl == 0) { if ((u < 0.0 || u > 1.0) && (v < 0.0 || v > 1.0)) continue; }
            else { if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0) continue; }
            u = clamp(u, 0.0, 1.0); v = clamp(v, 0.0, 1.0);
            vec3 t1 = pu[0] * (1.0 - u - v) + pu[1] * u + pu[2] * v;
            vec3 pn = vec3(llx, lly, 0.0);
            vec3 t2 = pn - t1;
            c1 = dot(t2, t2);   // MuJoCoも同じ変数を次の反復のu,vの分母に使い回す
            if (t1.z > 0.0) if (c1 > margin2) continue;
            points[n] = (pn + t1) * 0.5;
            depth[n] = sqrt(c1) * (t1.z < 0.0 ? -1.0 : 1.0);
            n++;
        }
    }
    int nf = n;
    for (int i = 0; i < 4; i++) {
        if (n < MJMLX_BB_MAXP) {
            float x = ppts2[i].x, y = ppts2[i].y;
            if (nl == 0) {
                if (nf != 0) { if (x < -lx || x > lx) if (y < -ly || y > ly) continue; }
            } else {
                if (x < -lx || x > lx || y < -ly || y > ly) continue;
            }
            float cs = 0.0;
            for (int j = 0; j < 2; j++) {
                if (ppts2[i][j] < -s[j]) cs += (ppts2[i][j] + s[j]) * (ppts2[i][j] + s[j]);
                else if (ppts2[i][j] > s[j]) cs += (ppts2[i][j] - s[j]) * (ppts2[i][j] - s[j]);
            }
            cs += pu[i].z * innorm * pu[i].z * innorm;
            if (pu[i].z > 0.0) if (cs > margin2) continue;
            vec3 t1 = vec3(ppts2[i].x * 0.5, ppts2[i].y * 0.5, 0.0);
            for (int j = 0; j < 2; j++) {
                if (ppts2[i][j] < -s[j]) t1[j] = -s[j] * 0.5;
                else if (ppts2[i][j] > s[j]) t1[j] = s[j] * 0.5;
            }
            t1 += pu[i] * 0.5;
            points[n] = t1;
            depth[n] = sqrt(cs) * (pu[i].z < 0.0 ? -1.0 : 1.0);
            n++;
        }
    }
    float rr[9];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { float v = 0.0; for (int kk = 0; kk < 3; kk++) v += bm1[i*3+kk] * rotmore[j*3+kk]; rr[i*3+j] = v; }
    nrm = bb_mv(rr, rnorm) * (inn ? -1.0 : 1.0);
    for (int i = 0; i < n; i++) {
        odep[i] = depth[i];
        vec3 pl = vec3(points[i].xy, points[i].z + hz);
        opos[i] = bb_mv(rr, pl) + pos1;
    }
    return n;
}

// 本体 + MuJoCoドライバ相当の後処理(どちらかの箱の外(1.01倍)にあり他方の内側でない接触と、完全に同じ位置の重複を除く)
int mjmlx_boxbox(vec3 pos1, float bm1[9], vec3 size1, vec3 pos2, float bm2[9], vec3 size2, float margin, out vec3 nrm, out vec3 opos[MJMLX_BB_MAXP], out float odep[MJMLX_BB_MAXP]) {
    int num = mjmlx_boxbox_raw(pos1, bm1, size1, pos2, bm2, size2, margin, nrm, opos, odep);
    bool bad[MJMLX_BB_MAXP];
    for (int i = 0; i < MJMLX_BB_MAXP; i++) bad[i] = false;
    vec3 sz1 = size1 + margin, sz2 = size2 + margin;
    for (int i = 0; i < num; i++) {
        vec3 v1 = bb_mtv(bm1, opos[i] - pos1), v2 = bb_mtv(bm2, opos[i] - pos2);
        int o1 = (any(greaterThan(abs(v1), sz1 * 1.01))) ? 1 : (all(lessThan(abs(v1), sz1 / 1.01)) ? -1 : 0);
        int o2 = (any(greaterThan(abs(v2), sz2 * 1.01))) ? 1 : (all(lessThan(abs(v2), sz2 / 1.01)) ? -1 : 0);
        if ((o1 == 1 && o2 != -1) || (o2 == 1 && o1 != -1)) bad[i] = true;
    }
    for (int i = 0; i < num - 1; i++) {
        if (bad[i]) continue;
        for (int j = i + 1; j < num; j++) {
            if (bad[j]) continue;
            if (opos[i] == opos[j]) { bad[i] = true; break; }
        }
    }
    int w = 0;
    for (int j = 0; j < num; j++) {
        if (bad[j]) continue;
        opos[w] = opos[j]; odep[w] = odep[j]; w++;
    }
    return w;
}
)GLSL";
}

// MuJoCo mjc_CapsuleBox(mjraw_CapsuleBox + mjraw_SphereBox)のGLSL移植。最近接点と、カプセルが箱に低い角度で寄るときの2点目を球-箱で返す(最大2点)。
inline const char* capsulebox_glsl() {
  return R"GLSL(
int mjmlx_spherebox_raw(vec3 spos, float rad, float margin, vec3 pos2, float R2[9], vec3 size2, out vec3 opos, out vec3 onrm, out float odist) {
    const float MINVAL = 1e-15;
    vec3 center = bb_mtv(R2, spos - pos2);
    vec3 clamped = center;
    for (int i = 0; i < 3; i++) if (size2[i] > 0.0) clamped[i] = clamp(clamped[i], -size2[i], size2[i]);
    vec3 deepest = center;
    vec3 tmp = clamped - center;
    float dist = length(tmp);
    if (dist > 0.0) tmp /= dist;
    if (dist - rad > margin) return 0;
    vec3 pos;
    if (dist <= MINVAL) {
        float closest = (size2.x + size2.y + size2.z) * 2.0;
        int k = 0;
        for (int i = 0; i < 6; i++) {
            float v = abs((((i % 2) != 0) ? 1.0 : -1.0) * size2[i / 2] - center[i / 2]);
            if (closest > v) { closest = v; k = i; }
        }
        vec3 nearest = vec3(0.0);
        nearest[k / 2] = ((k % 2) != 0) ? -1.0 : 1.0;
        pos = center + nearest * ((rad - closest) / 2.0);
        onrm = bb_mv(R2, nearest);
        dist = -closest;
    } else {
        deepest += tmp * rad;
        pos = clamped * 0.5 + deepest * 0.5;
        onrm = bb_mv(R2, tmp);
    }
    opos = bb_mv(R2, pos) + pos2;
    odist = dist - rad;
    return 1;
}

int mjmlx_capsulebox(vec3 pos1, float R1[9], vec3 size1, vec3 pos2, float R2[9], vec3 size2, float margin, out vec3 opos[2], out vec3 onrm[2], out float odist[2]) {
    const float MINVAL = 1e-15;
    float halflength = size1.y;
    float secondpos = -4.0;
    vec3 pos = bb_mtv(R2, pos1 - pos2);
    vec3 axis = bb_mtv(R2, vec3(R1[2], R1[5], R1[8]));
    vec3 halfaxis = axis * halflength;
    int axisdir = 0;
    if (halfaxis[0] > 0.0) axisdir += 1;
    if (halfaxis[1] > 0.0) axisdir += 2;
    if (halfaxis[2] > 0.0) axisdir += 4;
    float bestdistmax = margin + 2.0 * (size1.x + halflength + size2.x + size2.y + size2.z);
    float bestdist = bestdistmax, bestsegmentpos = 0.0, bestboxpos = 0.0;
    int cltype = -4, clface = 0, clcorner = 0, cledge = 0;

    for (int i = -1; i <= 1; i += 2) {
        vec3 t1 = pos + halfaxis * float(i);
        vec3 t2 = t1;
        int c1 = 0, c2 = -1;
        for (int j = 0; j < 3; j++) {
            if (t1[j] < -size2[j]) { c1++; c2 = j; t1[j] = -size2[j]; }
            else if (t1[j] > size2[j]) { c1++; c2 = j; t1[j] = size2[j]; }
        }
        if (c1 > 1) continue;
        t1 -= t2;
        float dist = dot(t1, t1);
        if (dist < bestdist) { bestdist = dist; bestsegmentpos = float(i); cltype = -2 + i; clface = c2; }
    }

    for (int j = 0; j < 3; j++) {
        for (int i = 0; i < 8; i++) {
            if ((i & (1 << j)) == 0) {
                vec3 t3 = vec3(((i & 1) != 0) ? size2.x : -size2.x, ((i & 2) != 0) ? size2.y : -size2.y, ((i & 4) != 0) ? size2.z : -size2.z);
                t3[j] = 0.0;
                vec3 dif = t3 - pos;
                float ma = size2[j] * size2[j];
                float mb = -size2[j] * halfaxis[j];
                float mc = size1.y * size1.y;
                float u = -size2[j] * dif[j];
                float v = dot(halfaxis, dif);
                float det = ma * mc - mb * mb;
                if (abs(det) < MINVAL) continue;
                float idet = 1.0 / det;
                float x1 = (mc * u - mb * v) * idet;
                float x2 = (ma * v - mb * u) * idet;
                int s1 = 1, s2 = 1;
                if (x1 > 1.0) { x1 = 1.0; s1 = 2; x2 = (v - mb) * (1.0 / mc); }
                else if (x1 < -1.0) { x1 = -1.0; s1 = 0; x2 = (v + mb) * (1.0 / mc); }
                if (x2 > 1.0) {
                    x2 = 1.0; s2 = 2; x1 = (u - mb) * (1.0 / ma);
                    if (x1 > 1.0) { x1 = 1.0; s1 = 2; } else if (x1 < -1.0) { x1 = -1.0; s1 = 0; }
                } else if (x2 < -1.0) {
                    x2 = -1.0; s2 = 0; x1 = (u + mb) * (1.0 / ma);
                    if (x1 > 1.0) { x1 = 1.0; s1 = 2; } else if (x1 < -1.0) { x1 = -1.0; s1 = 0; }
                }
                dif = t3 - pos;
                dif -= halfaxis * x2;
                dif[j] += size2[j] * x1;
                float dd = dot(dif, dif);
                int c1 = s1 * 3 + s2;
                if (dd < bestdist - MINVAL) {
                    bestdist = dd; bestsegmentpos = x2; bestboxpos = x1;
                    clcorner = i + (1 << j) * (c1 / 6);
                    cledge = j; cltype = c1;
                }
            }
        }
    }

    if (cltype == -4) return 0;

    bool skip = false;
    if (cltype >= 0 && cltype / 3 != 1) {
        int c1 = axisdir ^ clcorner;
        if (c1 == 0 || c1 == 7) skip = true;
        else {
            float mul = 1.0, de = 0.0, dp = 0.0;
            if (c1 == 1 || c1 == 2 || c1 == 4) { mul = 1.0; de = 1.0 - bestsegmentpos; dp = 1.0 + bestsegmentpos; }
            if (c1 == 3 || c1 == 5 || c1 == 6) { mul = -1.0; c1 = 7 - c1; dp = 1.0 - bestsegmentpos; de = 1.0 + bestsegmentpos; }
            int ax = 0, ax1 = 0, ax2 = 0;
            if (c1 == 1) { ax = 0; ax1 = 1; ax2 = 2; }
            if (c1 == 2) { ax = 1; ax1 = 2; ax2 = 0; }
            if (c1 == 4) { ax = 2; ax1 = 0; ax2 = 1; }
            if (axis[ax] * axis[ax] > 0.5) {
                secondpos = de;
                float e1 = 2.0 * size2[ax] / abs(halfaxis[ax]);
                if (e1 < secondpos) secondpos = e1;
                secondpos *= mul;
            } else {
                secondpos = dp;
                float e1 = 2.0 * size2[ax1] / abs(halfaxis[ax1]);
                if (e1 < secondpos) secondpos = e1;
                e1 = 2.0 * size2[ax2] / abs(halfaxis[ax2]);
                if (e1 < secondpos) secondpos = e1;
                secondpos *= -mul;
            }
        }
    } else if (cltype >= 0 && cltype / 3 == 1) {
        int c1 = axisdir ^ clcorner;
        c1 &= 7 - (1 << cledge);
        if (c1 != 1 && c1 != 2 && c1 != 4) skip = true;
        else {
            int ax1 = 0, ax2 = 0;
            if (cledge == 0) { ax1 = 1; ax2 = 2; }
            if (cledge == 1) { ax1 = 2; ax2 = 0; }
            if (cledge == 2) { ax1 = 0; ax2 = 1; }
            int ax = cledge;
            if (abs(axis[ax1]) > abs(axis[ax2])) ax1 = ax2;
            ax2 = 3 - ax - ax1;
            float mul;
            if ((c1 & (1 << ax2)) != 0) { mul = 1.0; secondpos = 1.0 - bestsegmentpos; }
            else { mul = -1.0; secondpos = 1.0 + bestsegmentpos; }
            float e1 = 2.0 * size2[ax2] / abs(halfaxis[ax2]);
            if (e1 < secondpos) secondpos = e1;
            float e2;
            if (((axisdir & (1 << ax)) != 0) == ((c1 & (1 << ax2)) != 0)) e2 = 1.0 - bestboxpos;
            else e2 = 1.0 + bestboxpos;
            e1 = size2[ax] * e2 / abs(halfaxis[ax]);
            if (e1 < secondpos) secondpos = e1;
            secondpos *= mul;
        }
    } else if (cltype < 0) {
        if (clface == -1) skip = true;
        else {
            float mul = (cltype == -3) ? 1.0 : -1.0;
            secondpos = 2.0;
            vec3 t1 = pos - halfaxis * mul;
            for (int i = 0; i < 3; i++) {
                if (i != clface) {
                    float e1 = (size2[i] - t1[i]) / halfaxis[i] * mul;
                    if (e1 > 0.0) if (e1 < secondpos) secondpos = e1;
                    e1 = (-size2[i] - t1[i]) / halfaxis[i] * mul;
                    if (e1 > 0.0) if (e1 < secondpos) secondpos = e1;
                }
            }
            secondpos *= mul;
        }
    }
    if (skip) secondpos = -4.0;
    // clfaceは最初の面の探索で全成分がbox内(c2=-1)のとき-1になる

    vec3 sp = bb_mv(R2, pos + halfaxis * bestsegmentpos) + pos2;
    vec3 cp, cn; float cdd;
    int n = mjmlx_spherebox_raw(sp, size1.x, margin, pos2, R2, size2, cp, cn, cdd);
    if (n > 0) { opos[0] = cp; onrm[0] = cn; odist[0] = cdd; }
    if (secondpos > -3.0) {
        sp = bb_mv(R2, pos + halfaxis * (secondpos + bestsegmentpos)) + pos2;
        int n2 = mjmlx_spherebox_raw(sp, size1.x, margin, pos2, R2, size2, cp, cn, cdd);
        if (n2 > 0) {
            // 1点目が無い場合は先頭に詰める
            opos[n] = cp; onrm[n] = cn; odist[n] = cdd;
            n += 1;
        }
    }
    return n;
}
)GLSL";
}

} // namespace mjmlx::mkx_kernels
