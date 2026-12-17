#pragma once
// MuJoCo 4.0 mjc_BoxBox(engine_collision_box.c、分離軸+面クリップに書き直された版)のGLSL移植。box-boxペアがあるモデルだけ collision.hpp が header に追記する。

namespace mjmlx::mkx_kernels {

inline const char* boxbox_glsl() {
  return R"GLSL(
#define MJMLX_BB_MAXP 16
#define MJMLX_BB_MAXV 12
vec3 bb_mv(float m[9], vec3 v) { return vec3(m[0]*v.x+m[1]*v.y+m[2]*v.z, m[3]*v.x+m[4]*v.y+m[5]*v.z, m[6]*v.x+m[7]*v.y+m[8]*v.z); }
vec3 bb_mtv(float m[9], vec3 v) { return vec3(m[0]*v.x+m[3]*v.y+m[6]*v.z, m[1]*v.x+m[4]*v.y+m[7]*v.z, m[2]*v.x+m[5]*v.y+m[8]*v.z); }

// MuJoCo 4.0 clipHalfPlane: 多角形(x,y,z。zは属性として補間)を sign*poly[coord] <= limit で切る。全点が内側なら何もしない。
int bb_clip(int nin, inout vec3 poly[MJMLX_BB_MAXV], int coord, float sgn, float limit) {
    float d[MJMLX_BB_MAXV];
    bool all_inside = true;
    for (int k = 0; k < nin; k++) { d[k] = sgn * poly[k][coord] - limit; all_inside = all_inside && (d[k] <= 0.0); }
    if (all_inside) return nin;
    vec3 outp[MJMLX_BB_MAXV];
    int nout = 0;
    for (int k = 0; k < nin; k++) {
        vec3 p = poly[k];
        int k1 = (k + 1 == nin) ? 0 : k + 1;
        float dp = d[k], dq = d[k1];
        if (dp <= 0.0 && nout < MJMLX_BB_MAXV) outp[nout++] = p;
        if (((dp < 0.0 && dq > 0.0) || (dp > 0.0 && dq < 0.0)) && nout < MJMLX_BB_MAXV) {
            outp[nout++] = p + (dp / (dp - dq)) * (poly[k1] - p);
        }
    }
    for (int k = 0; k < nout; k++) poly[k] = outp[k];
    return nout;
}

// MuJoCo 4.0 mjraw_BoxBox + mjc_BoxBox の移植(分離軸テスト→辺-辺1点 or 面クリップ多点)。法線は box1->box2 向き(全点共通)。戻り値は点数。float用の定数はmjUSESINGLE側。
int mjmlx_boxbox(vec3 pos1, float bm1[9], vec3 size1, vec3 pos2, float bm2[9], vec3 size2, float margin, out vec3 nrm, out vec3 opos[MJMLX_BB_MAXP], out float odep[MJMLX_BB_MAXP]) {
    const float SEPEPS = 1e-6, PAREPS = 1e-7, SGNEPS = 1e-5, DUPEPS = 1e-10, EDGEBIAS = 1e-6, MINVAL = 1e-15, MAXVAL = 1e10;
    nrm = vec3(0.0);
    vec3 pos21 = bb_mtv(bm1, pos2 - pos1);
    vec3 pos12 = bb_mtv(bm2, pos1 - pos2);
    float rot[9], rotabs[9];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        float v = 0.0;
        for (int k = 0; k < 3; k++) v += bm1[k*3+i] * bm2[k*3+j];
        rot[i*3+j] = v; rotabs[i*3+j] = abs(v);
    }

    // 段1: 分離軸テスト
    float septol = margin + SEPEPS * (size1.x + size1.y + size1.z + size2.x + size2.y + size2.z);
    float sep_best = -MAXVAL, sep_face = -MAXVAL;
    int code = -1;
    for (int i = 0; i < 3; i++) {
        float radius2 = rotabs[3*i]*size2.x + rotabs[3*i+1]*size2.y + rotabs[3*i+2]*size2.z;
        float sep = abs(pos21[i]) - size1[i] - radius2;
        if (sep > septol) return 0;
        if (sep > sep_best) { sep_best = sep; code = i; }
    }
    for (int j = 0; j < 3; j++) {
        float radius1 = rotabs[j]*size1.x + rotabs[3+j]*size1.y + rotabs[6+j]*size1.z;
        float sep = abs(pos12[j]) - size2[j] - radius1;
        if (sep > septol) return 0;
        if (sep > sep_best) { sep_best = sep; code = 3 + j; }
    }
    sep_face = sep_best;
    int code_face = code;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            int i1 = (i + 1) % 3, i2 = (i + 2) % 3;
            float ax1 = -rot[3*i2+j], ax2 = rot[3*i1+j];
            float norm2 = ax1*ax1 + ax2*ax2;
            if (norm2 < PAREPS) continue;
            float inv = 1.0 / sqrt(norm2);
            ax1 *= inv; ax2 *= inv;
            float radius1 = size1[i1]*abs(ax1) + size1[i2]*abs(ax2);
            int j1 = (j + 1) % 3, j2 = (j + 2) % 3;
            float a2_1 = ax1*rot[3*i1+j1] + ax2*rot[3*i2+j1];
            float a2_2 = ax1*rot[3*i1+j2] + ax2*rot[3*i2+j2];
            float radius2 = size2[j1]*abs(a2_1) + size2[j2]*abs(a2_2);
            float sep = abs(ax1*pos21[i1] + ax2*pos21[i2]) - radius1 - radius2;
            if (sep > septol) return 0;
            if (sep - EDGEBIAS*abs(sep) > sep_best && sep > sep_face) { sep_best = sep; code = 6 + 3*i + j; }
        }
    }
    if (code < 0) return 0;

    // 勝った辺軸が最良の面軸とほぼ平行(約8度以内)なら、面で置き換える(深さの5%まで辺を優遇しない)
    if (code >= 6) {
        int i = (code - 6) / 3, j = (code - 6) % 3;
        int i1 = (i + 1) % 3, i2 = (i + 2) % 3;
        vec3 axis; axis[i] = 0.0; axis[i1] = -rot[3*i2+j]; axis[i2] = rot[3*i1+j];
        axis = normalize(axis);
        float face_dot;
        if (code_face < 3) face_dot = abs(axis[code_face]);
        else { int f = code_face - 3; face_dot = abs(axis[0]*rot[f] + axis[1]*rot[3+f] + axis[2]*rot[6+f]); }
        if (face_dot > 0.99 && sep_best < sep_face + 0.05*abs(sep_face) + MINVAL) { code = code_face; sep_best = sep_face; }
    }

    // 段2a: 辺-辺(1点)
    if (code >= 6) {
        int i = (code - 6) / 3, j = (code - 6) % 3;
        int i1 = (i + 1) % 3, i2 = (i + 2) % 3;
        int j1 = (j + 1) % 3, j2 = (j + 2) % 3;
        vec3 axis; axis[i] = 0.0; axis[i1] = -rot[3*i2+j]; axis[i2] = rot[3*i1+j];
        axis = normalize(axis);
        if (dot(axis, pos21) < 0.0) axis = -axis;
        vec3 a2 = vec3(axis[0]*rot[0] + axis[1]*rot[3] + axis[2]*rot[6],
                       axis[0]*rot[1] + axis[1]*rot[4] + axis[2]*rot[7],
                       axis[0]*rot[2] + axis[1]*rot[5] + axis[2]*rot[8]);
        int amb1 = -1, amb2 = -1;
        if (abs(axis[i1]) < SGNEPS) amb1 = i1; else if (abs(axis[i2]) < SGNEPS) amb1 = i2;
        if (abs(a2[j1]) < SGNEPS) amb2 = j1; else if (abs(a2[j2]) < SGNEPS) amb2 = j2;
        vec3 d2 = vec3(rot[j], rot[3+j], rot[6+j]);
        float b = d2[i];
        float denom = 1.0 - b*b;
        vec3 w1 = vec3(0.0), w2 = vec3(0.0);
        float best_d2 = MAXVAL;
        for (int v1 = 0; v1 < (amb1 >= 0 ? 2 : 1); v1++) {
            for (int v2 = 0; v2 < (amb2 >= 0 ? 2 : 1); v2++) {
                vec3 c1; c1[i] = 0.0;
                c1[i1] = axis[i1] >= 0.0 ? size1[i1] : -size1[i1];
                c1[i2] = axis[i2] >= 0.0 ? size1[i2] : -size1[i2];
                if (amb1 >= 0 && v1 != 0) c1[amb1] = -c1[amb1];
                vec3 cc; cc[j] = 0.0;
                cc[j1] = a2[j1] >= 0.0 ? -size2[j1] : size2[j1];
                cc[j2] = a2[j2] >= 0.0 ? -size2[j2] : size2[j2];
                if (amb2 >= 0 && v2 != 0) cc[amb2] = -cc[amb2];
                vec3 c2 = vec3(rot[0]*cc.x + rot[1]*cc.y + rot[2]*cc.z, rot[3]*cc.x + rot[4]*cc.y + rot[5]*cc.z, rot[6]*cc.x + rot[7]*cc.y + rot[8]*cc.z) + pos21;
                vec3 e = c2 - c1;
                float d1e = e[i], d2e = dot(d2, e);
                float s = denom < MINVAL ? 0.0 : (d1e - b*d2e) / denom;
                s = clamp(s, -size1[i], size1[i]);
                float t = clamp(b*s - d2e, -size2[j], size2[j]);
                s = clamp(d1e + b*t, -size1[i], size1[i]);
                vec3 p1 = c1; p1[i] += s;
                vec3 p2 = c2 + t * d2;
                vec3 gap = p2 - p1;
                float gap2 = dot(gap, gap);
                if (gap2 < best_d2) { best_d2 = gap2; w1 = p1; w2 = p2; }
            }
        }
        float dist = dot(w2 - w1, axis);
        if (dist > septol) return 0;
        vec3 mid = 0.5 * (w1 + w2);
        odep[0] = dist;
        opos[0] = bb_mv(bm1, mid) + pos1;
        nrm = bb_mv(bm1, axis);
        return 1;
    }

    // 段2b: 面クリップ(多点)。基準箱は勝った面の持ち主、入射箱はもう一方
    bool ref1 = code < 3;
    int a = ref1 ? code : code - 3;
    vec3 sizeref = ref1 ? size1 : size2;
    vec3 sizeinc = ref1 ? size2 : size1;
    vec3 posref = ref1 ? pos1 : pos2;
    float matref[9];
    for (int k = 0; k < 9; k++) matref[k] = ref1 ? bm1[k] : bm2[k];
    vec3 posoi = ref1 ? pos21 : pos12;
    float rinc[9];
    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) rinc[3*r+c] = ref1 ? rot[3*r+c] : rot[3*c+r];
    float sgn = posoi[a] >= 0.0 ? 1.0 : -1.0;
    int binc = 0;
    for (int k = 1; k < 3; k++) if (abs(rinc[3*a+k]) > abs(rinc[3*a+binc])) binc = k;
    float tinc = sgn * rinc[3*a+binc] > 0.0 ? -1.0 : 1.0;
    int ax = (a + 1) % 3, ay = (a + 2) % 3;
    int bu = (binc + 1) % 3, bv = (binc + 2) % 3;
    vec3 cx, du, dv;
    for (int r = 0; r < 3; r++) {
        int c = r == 0 ? ax : (r == 1 ? ay : a);
        cx[r] = posoi[c] + tinc*sizeinc[binc]*rinc[3*c+binc];
        du[r] = sizeinc[bu]*rinc[3*c+bu];
        dv[r] = sizeinc[bv]*rinc[3*c+bv];
    }
    cx[2] = sgn*cx[2] - sizeref[a];
    du[2] *= sgn; dv[2] *= sgn;
    const vec2 csign[4] = vec2[](vec2(1.0, 1.0), vec2(-1.0, 1.0), vec2(-1.0, -1.0), vec2(1.0, -1.0));
    vec3 poly[MJMLX_BB_MAXV];
    for (int k = 0; k < 4; k++) poly[k] = cx + csign[k].x*du + csign[k].y*dv;
    int nvert = 4;
    nvert = bb_clip(nvert, poly, 0, 1.0, sizeref[ax]);
    nvert = bb_clip(nvert, poly, 0, -1.0, sizeref[ax]);
    nvert = bb_clip(nvert, poly, 1, 1.0, sizeref[ay]);
    nvert = bb_clip(nvert, poly, 1, -1.0, sizeref[ay]);

    vec3 acc[MJMLX_BB_MAXV];
    int naccept = 0;
    float dupe2 = DUPEPS * (sizeref[ax]*sizeref[ax] + sizeref[ay]*sizeref[ay]);
    for (int k = 0; k < nvert; k++) {
        if (poly[k].z > margin) continue;
        bool dupe = false;
        for (int q = 0; q < naccept; q++) {
            float dx = acc[q].x - poly[k].x, dy = acc[q].y - poly[k].y;
            if (dx*dx + dy*dy < dupe2) { dupe = true; break; }
        }
        if (!dupe) acc[naccept++] = poly[k];
    }
    if (naccept == 0) return 0;

    float nsign = ref1 ? sgn : -sgn;
    nrm = nsign * vec3(matref[a], matref[3+a], matref[6+a]);
    for (int k = 0; k < naccept; k++) {
        vec3 posc;
        posc[ax] = acc[k].x; posc[ay] = acc[k].y;
        posc[a] = sgn * (sizeref[a] + 0.5*acc[k].z);
        odep[k] = acc[k].z;
        opos[k] = bb_mv(matref, posc) + posref;
    }
    return naccept;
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
