/*
 * Standalone cross-language numerical consistency test for LEVIO.
 *
 * Tests pure-math functions that are mirrored in C (GAP9 port), Python
 * (NumPy reference), and Rust.  No GAP9 SDK dependency — all types and
 * functions are defined inline.
 *
 * Build:  cc -O2 -lm -o test_numerics test_numerics.c && ./test_numerics
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* ── Minimal type stubs (mirrors GAP9 vio_definitions.h) ──────────────── */

typedef struct { float x, y, z; } vec3_t;
typedef struct { float m[9]; } mat3x3_t;
typedef uint32_t orb_descriptor_t[8];

/* ── mat3x3 helpers ────────────────────────────────────────────────────── */

static void mat3x3_identity(mat3x3_t *A)
{
    memset(A->m, 0, sizeof(A->m));
    A->m[0] = A->m[4] = A->m[8] = 1.0f;
}

static void mat3x3_add(const mat3x3_t *A, const mat3x3_t *B, mat3x3_t *C)
{
    for (int i = 0; i < 9; ++i) C->m[i] = A->m[i] + B->m[i];
}

static void mat3x3_mul(const mat3x3_t *A, const mat3x3_t *B, mat3x3_t *C)
{
    mat3x3_t tmp;
    memset(tmp.m, 0, sizeof(tmp.m));
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k)
            for (int j = 0; j < 3; ++j)
                tmp.m[i*3+j] += A->m[i*3+k] * B->m[k*3+j];
    *C = tmp;
}

static void mat3x3_scale(const mat3x3_t *A, float s, mat3x3_t *B)
{
    for (int i = 0; i < 9; ++i) B->m[i] = A->m[i] * s;
}

static void mat3x3_transpose(const mat3x3_t *A, mat3x3_t *B)
{
    mat3x3_t tmp;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            tmp.m[r*3+c] = A->m[c*3+r];
    *B = tmp;
}

static void mat3x3_skew_symmetric(const vec3_t *v, mat3x3_t *out)
{
    out->m[0] =  0.0f;  out->m[1] = -v->z; out->m[2] =  v->y;
    out->m[3] =  v->z;  out->m[4] =  0.0f; out->m[5] = -v->x;
    out->m[6] = -v->y;  out->m[7] =  v->x; out->m[8] =  0.0f;
}

static float vec3_norm(const vec3_t *v)
{
    return sqrtf(v->x*v->x + v->y*v->y + v->z*v->z);
}

/* Scalar 3-vector dot product. */
static float vec3_dot_arr(const float a[3], const float b[3])
{
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

/* Direct copy of the GAP9 mat3x3_rodrigues_exp implementation. */
static void mat3x3_rodrigues_exp(const vec3_t *phi, mat3x3_t *R)
{
    float theta = vec3_norm(phi);
    mat3x3_t I;
    mat3x3_identity(&I);
    if (theta < 1e-6f) { *R = I; return; }

    mat3x3_t S;
    mat3x3_skew_symmetric(phi, &S);
    mat3x3_t S2;
    mat3x3_mul(&S, &S, &S2);

    float a = sinf(theta) / theta;
    float b = (1.0f - cosf(theta)) / (theta * theta);

    mat3x3_t aS, bS2;
    mat3x3_scale(&S,  a, &aS);
    mat3x3_scale(&S2, b, &bS2);
    mat3x3_add(&I,  &aS,  R);
    mat3x3_add(R,   &bS2, R);
}

/* det of a 3×3 row-major matrix. */
static float det3(const mat3x3_t *M)
{
    const float *m = M->m;
    return m[0]*(m[4]*m[8]-m[5]*m[7])
          -m[1]*(m[3]*m[8]-m[5]*m[6])
          +m[2]*(m[3]*m[7]-m[4]*m[6]);
}

/* ── Hamming distance ──────────────────────────────────────────────────── */

/*
 * NOTE: The C GAP9 port accumulates into uint8_t, which wraps at 256.
 * In practice this never triggers because the Hamming threshold is 35.
 * The Rust implementation returns u32 (correct for the full range).
 * Tests below stay within [0, 127] to avoid the documented divergence.
 */
static uint8_t hamming_distance(const orb_descriptor_t d0, const orb_descriptor_t d1)
{
    uint8_t dist = 0;
    for (int i = 0; i < 8; ++i)
        dist += (uint8_t)__builtin_popcount(d0[i] ^ d1[i]);
    return dist;
}

/* ── Test helpers ──────────────────────────────────────────────────────── */

static int total = 0;
static int passed = 0;

static void check_f32(const char *name, float got, float expected, float tol)
{
    ++total;
    float diff = fabsf(got - expected);
    if (diff <= tol) {
        ++passed;
        printf("  PASS  %-50s  got=%+.7f  exp=%+.7f\n",
               name, (double)got, (double)expected);
    } else {
        printf("  FAIL  %-50s  got=%+.7f  exp=%+.7f  diff=%.2e\n",
               name, (double)got, (double)expected, (double)diff);
    }
}

static void check_u8(const char *name, uint8_t got, uint8_t expected)
{
    ++total;
    if (got == expected) {
        ++passed;
        printf("  PASS  %-50s  got=%u  exp=%u\n", name, got, expected);
    } else {
        printf("  FAIL  %-50s  got=%u  exp=%u\n", name, got, expected);
    }
}

/*
 * Verify a rotation matrix R:
 *   (a) det(R) ≈ +1  (proper rotation, not reflection)
 *   (b) R * Rᵀ ≈ I   (orthogonality: columns are orthonormal)
 */
static void check_rotation(const char *tag, const mat3x3_t *R)
{
    /* det = +1 */
    char name[128];
    snprintf(name, sizeof(name), "%s det=+1", tag);
    check_f32(name, det3(R), 1.0f, 2e-5f);

    /* R * Rᵀ = I */
    mat3x3_t Rt, RRt;
    mat3x3_transpose(R, &Rt);
    mat3x3_mul(R, &Rt, &RRt);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            float exp = (i == j) ? 1.0f : 0.0f;
            snprintf(name, sizeof(name), "%s RRt[%d,%d]", tag, i, j);
            check_f32(name, RRt.m[i*3+j], exp, 2e-5f);
        }
    }
}

/* ── Tests ─────────────────────────────────────────────────────────────── */

static void test_skew(void)
{
    printf("\n=== skew (mat3x3_skew_symmetric) ===\n");

    /* v = [1, 2, 3] */
    vec3_t v = {1.0f, 2.0f, 3.0f};
    mat3x3_t S;
    mat3x3_skew_symmetric(&v, &S);
    float exp[9] = {0.0f,-3.0f, 2.0f, 3.0f, 0.0f,-1.0f,-2.0f, 1.0f, 0.0f};
    for (int i = 0; i < 9; ++i) {
        char label[64];
        snprintf(label, sizeof(label), "skew_v123[%d]", i);
        check_f32(label, S.m[i], exp[i], 1e-7f);
    }

    /* Anti-symmetry: S = -Sᵀ */
    mat3x3_t St;
    mat3x3_transpose(&S, &St);
    for (int i = 0; i < 9; ++i) {
        char label[64];
        snprintf(label, sizeof(label), "skew_antisym[%d]", i);
        check_f32(label, S.m[i], -St.m[i], 1e-7f);
    }

    /* Diagonal is always zero */
    check_f32("skew_diag[0]", S.m[0], 0.0f, 1e-7f);
    check_f32("skew_diag[4]", S.m[4], 0.0f, 1e-7f);
    check_f32("skew_diag[8]", S.m[8], 0.0f, 1e-7f);
}

static void test_mat3_mul(void)
{
    printf("\n=== mat3x3_mul ===\n");

    /* General: A*B with known result */
    mat3x3_t A = {{1,2,3,4,5,6,7,8,9}};
    mat3x3_t B = {{9,8,7,6,5,4,3,2,1}};
    mat3x3_t C;
    mat3x3_mul(&A, &B, &C);
    float exp[9] = {30.0f,24.0f,18.0f, 84.0f,69.0f,54.0f, 138.0f,114.0f,90.0f};
    for (int i = 0; i < 9; ++i) {
        char label[64];
        snprintf(label, sizeof(label), "mat_mul_AB[%d]", i);
        check_f32(label, C.m[i], exp[i], 1e-4f);
    }

    /* Rotation composition: Rx(π/2) * Rz(π/2) = known exact matrix */
    float pi = (float)M_PI;
    vec3_t ox = {pi/2.0f, 0.0f, 0.0f};
    vec3_t oz = {0.0f, 0.0f, pi/2.0f};
    mat3x3_t Rx, Rz, RxRz;
    mat3x3_rodrigues_exp(&ox, &Rx);
    mat3x3_rodrigues_exp(&oz, &Rz);
    mat3x3_mul(&Rx, &Rz, &RxRz);
    /* Expected: [[0,-1,0],[0,0,-1],[1,0,0]] */
    float exp_rxrz[9] = {0.0f,-1.0f,0.0f, 0.0f,0.0f,-1.0f, 1.0f,0.0f,0.0f};
    for (int i = 0; i < 9; ++i) {
        char label[64];
        snprintf(label, sizeof(label), "Rx_Rz[%d]", i);
        check_f32(label, RxRz.m[i], exp_rxrz[i], 2e-5f);
    }
    check_rotation("Rx_Rz", &RxRz);
}

static void test_rodrigues(void)
{
    printf("\n=== mat3x3_rodrigues_exp ===\n");

    float pi = (float)M_PI;

    /* ── Test 1: general omega = [0.3, 0.2, 0.1] ──────────────────────── */
    {
        vec3_t omega = {0.3f, 0.2f, 0.1f};
        mat3x3_t R;
        mat3x3_rodrigues_exp(&omega, &R);
        float exp[9] = {
             0.97529031f, -0.06803132f,  0.21019171f,
             0.12733457f,  0.95058062f, -0.28316496f,
            -0.18054008f,  0.30293271f,  0.93575480f,
        };
        for (int i = 0; i < 9; ++i) {
            char label[64];
            snprintf(label, sizeof(label), "rodrigues_0.3_0.2_0.1[%d]", i);
            check_f32(label, R.m[i], exp[i], 2e-5f);
        }
        check_rotation("rodrigues_0.3_0.2_0.1", &R);
    }

    /* ── Test 2: zero → identity ──────────────────────────────────────── */
    {
        vec3_t zero = {0.0f, 0.0f, 0.0f};
        mat3x3_t Id;
        mat3x3_rodrigues_exp(&zero, &Id);
        check_f32("rodrigues_zero[0,0]", Id.m[0], 1.0f, 1e-7f);
        check_f32("rodrigues_zero[1,1]", Id.m[4], 1.0f, 1e-7f);
        check_f32("rodrigues_zero[2,2]", Id.m[8], 1.0f, 1e-7f);
        check_f32("rodrigues_zero[0,1]", Id.m[1], 0.0f, 1e-7f);
    }

    /* ── Test 3: π/2 around X axis (analytically exact) ──────────────── */
    {
        vec3_t ox = {pi/2.0f, 0.0f, 0.0f};
        mat3x3_t Rx;
        mat3x3_rodrigues_exp(&ox, &Rx);
        /* R_x(π/2) = [[1,0,0],[0,0,-1],[0,1,0]] */
        float exp[9] = {1.0f,0.0f,0.0f, 0.0f,0.0f,-1.0f, 0.0f,1.0f,0.0f};
        for (int i = 0; i < 9; ++i) {
            char label[64];
            snprintf(label, sizeof(label), "rodrigues_Rx90[%d]", i);
            check_f32(label, Rx.m[i], exp[i], 2e-5f);
        }
        check_rotation("rodrigues_Rx90", &Rx);
        /* Axis preserved: R * [1,0,0] = [1,0,0] */
        float axis[3] = {1.0f, 0.0f, 0.0f};
        float out[3] = {
            Rx.m[0]*axis[0]+Rx.m[1]*axis[1]+Rx.m[2]*axis[2],
            Rx.m[3]*axis[0]+Rx.m[4]*axis[1]+Rx.m[5]*axis[2],
            Rx.m[6]*axis[0]+Rx.m[7]*axis[1]+Rx.m[8]*axis[2],
        };
        check_f32("Rx90_axis_x", out[0], 1.0f, 2e-5f);
        check_f32("Rx90_axis_y", out[1], 0.0f, 2e-5f);
        check_f32("Rx90_axis_z", out[2], 0.0f, 2e-5f);
    }

    /* ── Test 4: π/2 around Z axis (analytically exact) ──────────────── */
    {
        vec3_t oz = {0.0f, 0.0f, pi/2.0f};
        mat3x3_t Rz;
        mat3x3_rodrigues_exp(&oz, &Rz);
        /* R_z(π/2) = [[0,-1,0],[1,0,0],[0,0,1]] */
        float exp[9] = {0.0f,-1.0f,0.0f, 1.0f,0.0f,0.0f, 0.0f,0.0f,1.0f};
        for (int i = 0; i < 9; ++i) {
            char label[64];
            snprintf(label, sizeof(label), "rodrigues_Rz90[%d]", i);
            check_f32(label, Rz.m[i], exp[i], 2e-5f);
        }
        check_rotation("rodrigues_Rz90", &Rz);
        /* Z axis preserved */
        float axis[3] = {0.0f, 0.0f, 1.0f};
        float out[3] = {
            Rz.m[0]*axis[0]+Rz.m[1]*axis[1]+Rz.m[2]*axis[2],
            Rz.m[3]*axis[0]+Rz.m[4]*axis[1]+Rz.m[5]*axis[2],
            Rz.m[6]*axis[0]+Rz.m[7]*axis[1]+Rz.m[8]*axis[2],
        };
        check_f32("Rz90_axis_x", out[0], 0.0f, 2e-5f);
        check_f32("Rz90_axis_y", out[1], 0.0f, 2e-5f);
        check_f32("Rz90_axis_z", out[2], 1.0f, 2e-5f);
    }

    /* ── Test 5: π around [1,1,1]/√3 (120° permutation rotation) ──────── */
    {
        float s3 = sqrtf(3.0f);
        vec3_t od = {pi/s3, pi/s3, pi/s3};
        mat3x3_t R120;
        mat3x3_rodrigues_exp(&od, &R120);
        /* R = -I + (2/3)*[[1,1,1],[1,1,1],[1,1,1]]
         *   = [[-1/3, 2/3, 2/3],[2/3,-1/3, 2/3],[2/3, 2/3,-1/3]]
         */
        float exp[9] = {
            -1.0f/3, 2.0f/3, 2.0f/3,
             2.0f/3,-1.0f/3, 2.0f/3,
             2.0f/3, 2.0f/3,-1.0f/3,
        };
        for (int i = 0; i < 9; ++i) {
            char label[64];
            snprintf(label, sizeof(label), "rodrigues_R120[%d]", i);
            check_f32(label, R120.m[i], exp[i], 2e-5f);
        }
        check_rotation("rodrigues_R120", &R120);
        /* Diagonal axis [1,1,1]/√3 is preserved */
        float axis[3] = {1.0f/s3, 1.0f/s3, 1.0f/s3};
        float out[3] = {
            R120.m[0]*axis[0]+R120.m[1]*axis[1]+R120.m[2]*axis[2],
            R120.m[3]*axis[0]+R120.m[4]*axis[1]+R120.m[5]*axis[2],
            R120.m[6]*axis[0]+R120.m[7]*axis[1]+R120.m[8]*axis[2],
        };
        float dot = vec3_dot_arr(out, axis);
        check_f32("R120_axis_preserved_dot", dot, 1.0f, 2e-5f);
    }
}

static void test_hamming(void)
{
    printf("\n=== hamming_distance ===\n");

    orb_descriptor_t d_base = {0xDEADBEEFu, 0xCAFEBABEu, 0x12345678u, 0x9ABCDEF0u,
                                0x0F0F0F0Fu, 0xA5A5A5A5u, 0xFFFF0000u, 0x00FFFF00u};

    /* Same → 0 */
    orb_descriptor_t d_same;
    memcpy(d_same, d_base, sizeof(d_base));
    check_u8("hamming_equal", hamming_distance(d_base, d_same), 0);

    /* One bit → 1 */
    orb_descriptor_t d_onebit;
    memcpy(d_onebit, d_base, sizeof(d_base));
    d_onebit[0] ^= 1u;
    check_u8("hamming_one_bit", hamming_distance(d_base, d_onebit), 1);

    /* One bit in each of the last four words */
    orb_descriptor_t d_4bits;
    memcpy(d_4bits, d_base, sizeof(d_base));
    d_4bits[4] ^= 1u; d_4bits[5] ^= 1u; d_4bits[6] ^= 1u; d_4bits[7] ^= 1u;
    check_u8("hamming_4bits_words4567", hamming_distance(d_base, d_4bits), 4);

    /* Full 8-word additive test: d0[i]=popcount_i, d1={0...}
     * d0 = {0x01, 0x03, 0x07, 0x0F, 0x1F, 0x3F, 0x7F, 0xFF}
     * popcount: 1+2+3+4+5+6+7+8 = 36  (safely within uint8 range)
     */
    orb_descriptor_t d_steps = {0x01u,0x03u,0x07u,0x0Fu,0x1Fu,0x3Fu,0x7Fu,0xFFu};
    orb_descriptor_t d_zeros = {0};
    check_u8("hamming_additive_36", hamming_distance(d_steps, d_zeros), 36);

    /* Symmetry: dist(a,b) == dist(b,a) */
    check_u8("hamming_symmetric",
             hamming_distance(d_steps, d_base),
             hamming_distance(d_base, d_steps));

    /* Triangle inequality: dist(a,c) <= dist(a,b) + dist(b,c) */
    uint8_t ab = hamming_distance(d_base, d_steps);
    uint8_t bc = hamming_distance(d_steps, d_zeros);
    uint8_t ac = hamming_distance(d_base, d_zeros);
    ++total;
    if (ac <= (uint8_t)(ab + bc)) {
        ++passed;
        printf("  PASS  %-50s  ac=%u <= ab=%u+bc=%u\n",
               "hamming_triangle_ineq", ac, ab, bc);
    } else {
        printf("  FAIL  %-50s  ac=%u > ab=%u+bc=%u\n",
               "hamming_triangle_ineq", ac, ab, bc);
    }

    /* Zero vs zero */
    orb_descriptor_t z0 = {0}, z1 = {0};
    check_u8("hamming_zero_zero", hamming_distance(z0, z1), 0);
}

/* ── DLT row construction (triangulation) ────────────────────────────── */

static void test_dlt_rows(void)
{
    printf("\n=== DLT row construction (triangulation setup) ===\n");

    float fx = 200.0f, fy = 200.0f, cx = 80.0f, cy = 60.0f;

    /* ── Camera 1: identity pose, off-centre pixel (90, 70) ────────────── */
    {
        float u = (90.0f - cx) / fx;   /* 0.05 */
        float v = (70.0f - cy) / fy;   /* 0.05 */
        float p[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        float row0[4], row1[4];
        for (int j = 0; j < 4; ++j) {
            row0[j] = u * p[8+j] - p[j];
            row1[j] = v * p[8+j] - p[4+j];
        }
        float exp0[4] = {-1.0f, 0.0f, 0.05f, 0.0f};
        float exp1[4] = { 0.0f,-1.0f, 0.05f, 0.0f};
        for (int j = 0; j < 4; ++j) {
            char label[64];
            snprintf(label, sizeof(label), "dlt_identity_row0[%d]", j);
            check_f32(label, row0[j], exp0[j], 1e-6f);
            snprintf(label, sizeof(label), "dlt_identity_row1[%d]", j);
            check_f32(label, row1[j], exp1[j], 1e-6f);
        }
    }

    /* ── Camera 2: 1 m translation along X, pixel at principal point ───── */
    {
        /* u2=0, v2=0 (pixel exactly at principal point) */
        float u = 0.0f, v = 0.0f;
        /* pose2: [[1,0,0,-1],[0,1,0,0],[0,0,1,0],[0,0,0,1]] */
        float p[16] = {1,0,0,-1, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        float row0[4], row1[4];
        for (int j = 0; j < 4; ++j) {
            row0[j] = u * p[8+j] - p[j];
            row1[j] = v * p[8+j] - p[4+j];
        }
        /* row0: 0*[0,0,1,0] - [1,0,0,-1] = [-1, 0, 0, 1]
         * row1: 0*[0,0,1,0] - [0,1,0, 0] = [ 0,-1, 0, 0]
         */
        float exp0[4] = {-1.0f, 0.0f, 0.0f, 1.0f};
        float exp1[4] = { 0.0f,-1.0f, 0.0f, 0.0f};
        for (int j = 0; j < 4; ++j) {
            char label[64];
            snprintf(label, sizeof(label), "dlt_translated_row0[%d]", j);
            check_f32(label, row0[j], exp0[j], 1e-6f);
            snprintf(label, sizeof(label), "dlt_translated_row1[%d]", j);
            check_f32(label, row1[j], exp1[j], 1e-6f);
        }
    }
}

/* ── Parametrized edge cases ─────────────────────────────────────────── */

/*
 * For each omega: verify det(R)=+1, R*Rᵀ=I, and exp(-ω)*exp(ω)=I.
 * This covers the small-angle path, pure-axis rotations, near-π, 2π, etc.
 */
static void rodrigues_edge_case(const char *tag,
                                 float ox, float oy, float oz)
{
    char label[128];
    vec3_t omega = {ox, oy, oz};
    mat3x3_t R;
    mat3x3_rodrigues_exp(&omega, &R);

    /* det = +1 */
    snprintf(label, sizeof(label), "%s det=+1", tag);
    check_f32(label, det3(&R), 1.0f, 2e-5f);

    /* R*Rᵀ = I */
    mat3x3_t Rt, RRt;
    mat3x3_transpose(&R, &Rt);
    mat3x3_mul(&R, &Rt, &RRt);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            float exp = (i == j) ? 1.0f : 0.0f;
            snprintf(label, sizeof(label), "%s RRt[%d,%d]", tag, i, j);
            check_f32(label, RRt.m[i*3+j], exp, 2e-5f);
        }
    }

    /* exp(-ω)*exp(ω) = I */
    vec3_t neg = {-ox, -oy, -oz};
    mat3x3_t Rneg, prod;
    mat3x3_rodrigues_exp(&neg, &Rneg);
    mat3x3_mul(&Rneg, &R, &prod);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            float exp = (i == j) ? 1.0f : 0.0f;
            snprintf(label, sizeof(label), "%s inv[%d,%d]", tag, i, j);
            check_f32(label, prod.m[i*3+j], exp, 2e-4f);
        }
    }
}

static void test_rodrigues_edge_cases(void)
{
    printf("\n=== rodrigues edge cases ===\n");
    float pi = (float)M_PI;

    /* Small-angle / zero path */
    rodrigues_edge_case("near_zero_x",   1e-13f, 0.0f,  0.0f);
    rodrigues_edge_case("near_zero_xyz", 5e-13f, 3e-13f, 2e-13f);

    /* Between C threshold (1e-6) and Rust threshold (1e-12):
     * C returns identity; Rust uses full formula.
     * On the C side we just check orthogonality of the identity result. */
    rodrigues_edge_case("between_thresholds", 3e-7f, 0.0f, 0.0f);

    /* Small but above both thresholds */
    rodrigues_edge_case("small_0001", 0.001f, 0.0f, 0.0f);
    rodrigues_edge_case("small_mixed", 0.001f, 0.002f, 0.003f);

    /* Pure-axis angles */
    rodrigues_edge_case("x_pi6",  pi/6.0f,  0.0f, 0.0f);
    rodrigues_edge_case("x_pi4",  pi/4.0f,  0.0f, 0.0f);
    rodrigues_edge_case("x_pi3",  pi/3.0f,  0.0f, 0.0f);
    rodrigues_edge_case("x_2pi3", 2.0f*pi/3.0f, 0.0f, 0.0f);
    rodrigues_edge_case("y_pi4",  0.0f, pi/4.0f, 0.0f);
    rodrigues_edge_case("y_pi",   0.0f, pi,      0.0f);
    rodrigues_edge_case("z_pi3",  0.0f, 0.0f, pi/3.0f);

    /* Near π */
    rodrigues_edge_case("near_pi", pi - 1e-4f, 0.0f, 0.0f);

    /* 2π → near identity */
    rodrigues_edge_case("2pi_x", 2.0f*pi, 0.0f, 0.0f);
    rodrigues_edge_case("2pi_z", 0.0f, 0.0f, 2.0f*pi);

    /* Mixed axes */
    rodrigues_edge_case("mixed_111",   1.0f,  1.0f,  1.0f);
    rodrigues_edge_case("mixed_neg",  -0.5f,  0.7f, -0.3f);
    rodrigues_edge_case("arbitrary",   0.123f,-0.456f, 0.789f);
}

/* ── Skew parametrized ───────────────────────────────────────────────── */

static void skew_edge_case(const char *tag, float vx, float vy, float vz)
{
    char label[128];
    vec3_t v = {vx, vy, vz};
    mat3x3_t S;
    mat3x3_skew_symmetric(&v, &S);

    /* Diagonal zero */
    snprintf(label, sizeof(label), "%s diag[0]", tag);
    check_f32(label, S.m[0], 0.0f, 1e-7f);
    snprintf(label, sizeof(label), "%s diag[4]", tag);
    check_f32(label, S.m[4], 0.0f, 1e-7f);
    snprintf(label, sizeof(label), "%s diag[8]", tag);
    check_f32(label, S.m[8], 0.0f, 1e-7f);

    /* Anti-symmetric */
    mat3x3_t St;
    mat3x3_transpose(&S, &St);
    for (int i = 0; i < 9; ++i) {
        snprintf(label, sizeof(label), "%s antisym[%d]", tag, i);
        check_f32(label, S.m[i], -St.m[i], 1e-7f);
    }

    /* S * v = 0  (v × v = 0) */
    float sv[3] = {
        S.m[0]*vx + S.m[1]*vy + S.m[2]*vz,
        S.m[3]*vx + S.m[4]*vy + S.m[5]*vz,
        S.m[6]*vx + S.m[7]*vy + S.m[8]*vz,
    };
    snprintf(label, sizeof(label), "%s Sv=0[0]", tag);
    check_f32(label, sv[0], 0.0f, 1e-5f);
    snprintf(label, sizeof(label), "%s Sv=0[1]", tag);
    check_f32(label, sv[1], 0.0f, 1e-5f);
    snprintf(label, sizeof(label), "%s Sv=0[2]", tag);
    check_f32(label, sv[2], 0.0f, 1e-5f);
}

static void test_skew_edge_cases(void)
{
    printf("\n=== skew edge cases ===\n");
    skew_edge_case("zero",       0.0f,   0.0f,   0.0f);
    skew_edge_case("unit_x",     1.0f,   0.0f,   0.0f);
    skew_edge_case("unit_y",     0.0f,   1.0f,   0.0f);
    skew_edge_case("unit_z",     0.0f,   0.0f,   1.0f);
    skew_edge_case("negative",  -1.0f,  -2.0f,  -3.0f);
    skew_edge_case("fractional", 0.5f,  -0.25f,  0.125f);
}

/* ── Parametrized Hamming ─────────────────────────────────────────────── */

static void hamming_case(const char *tag,
                          uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                          uint32_t a4, uint32_t a5, uint32_t a6, uint32_t a7,
                          uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
                          uint32_t b4, uint32_t b5, uint32_t b6, uint32_t b7,
                          uint8_t expected)
{
    orb_descriptor_t da = {a0,a1,a2,a3,a4,a5,a6,a7};
    orb_descriptor_t db = {b0,b1,b2,b3,b4,b5,b6,b7};
    check_u8(tag, hamming_distance(da, db), expected);
    /* symmetry */
    char sym_tag[128];
    snprintf(sym_tag, sizeof(sym_tag), "%s_sym", tag);
    check_u8(sym_tag, hamming_distance(db, da), expected);
}

static void test_hamming_edge_cases(void)
{
    printf("\n=== hamming edge cases ===\n");
    #define Z 0u
    hamming_case("zero_zero",    Z,Z,Z,Z,Z,Z,Z,Z, Z,Z,Z,Z,Z,Z,Z,Z, 0);
    hamming_case("bit0_w0",      1u,Z,Z,Z,Z,Z,Z,Z, Z,Z,Z,Z,Z,Z,Z,Z, 1);
    hamming_case("bit31_w0",     0x80000000u,Z,Z,Z,Z,Z,Z,Z, Z,Z,Z,Z,Z,Z,Z,Z, 1);
    hamming_case("bit0_w7",      Z,Z,Z,Z,Z,Z,Z,1u, Z,Z,Z,Z,Z,Z,Z,Z, 1);
    hamming_case("bit31_w7",     Z,Z,Z,Z,Z,Z,Z,0x80000000u, Z,Z,Z,Z,Z,Z,Z,Z, 1);
    hamming_case("nibble_lo",    0xFu,Z,Z,Z,Z,Z,Z,Z, Z,Z,Z,Z,Z,Z,Z,Z, 4);
    hamming_case("nibble_hi",    0xF0000000u,Z,Z,Z,Z,Z,Z,Z, Z,Z,Z,Z,Z,Z,Z,Z, 4);
    hamming_case("half_word",    0xFFFFu,Z,Z,Z,Z,Z,Z,Z, Z,Z,Z,Z,Z,Z,Z,Z, 16);
    hamming_case("full_word",    0xFFFFFFFFu,Z,Z,Z,Z,Z,Z,Z, Z,Z,Z,Z,Z,Z,Z,Z, 32);
    hamming_case("two_words",    0xFFFFFFFFu,0xFFFFFFFFu,Z,Z,Z,Z,Z,Z, Z,Z,Z,Z,Z,Z,Z,Z, 64);
    hamming_case("alternating",  0xAAAAAAAAu,Z,Z,Z,Z,Z,Z,Z, 0x55555555u,Z,Z,Z,Z,Z,Z,Z, 32);
    hamming_case("additive_36",
        0x01u,0x03u,0x07u,0x0Fu,0x1Fu,0x3Fu,0x7Fu,0xFFu,
        Z,Z,Z,Z,Z,Z,Z,Z, 36);
    hamming_case("one_bit_per_word",
        1u,2u,4u,8u,16u,32u,64u,128u, Z,Z,Z,Z,Z,Z,Z,Z, 8);
    #undef Z
}

/* ── Timing (run with --bench flag) ─────────────────────────────────── */

#ifdef BENCH
#include <time.h>
static double ns_per_iter(struct timespec t0, struct timespec t1, long iters)
{
    double ns = (double)(t1.tv_sec - t0.tv_sec) * 1e9
              + (double)(t1.tv_nsec - t0.tv_nsec);
    return ns / (double)iters;
}

static void run_benchmarks(void)
{
    printf("\n=== timing (1 000 000 iterations each) ===\n");
    const long N = 1000000L;
    struct timespec t0, t1;

    /* mat3x3_rodrigues_exp — vary input slightly to prevent loop elimination */
    {
        volatile float acc = 0.0f;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (long i = 0; i < N; ++i) {
            vec3_t omega = {0.3f + (float)i * 1e-10f, 0.2f, 0.1f};
            mat3x3_t R;
            mat3x3_rodrigues_exp(&omega, &R);
            acc += R.m[0];
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        (void)acc;
        printf("  rodrigues_exp         %7.1f ns/op\n", ns_per_iter(t0, t1, N));
    }

    /* hamming_distance */
    {
        orb_descriptor_t d0 = {0xDEADBEEFu,0xCAFEBABEu,0x12345678u,0x9ABCDEF0u,
                                0x0F0F0F0Fu,0xA5A5A5A5u,0xFFFF0000u,0x00FFFF00u};
        orb_descriptor_t d1 = {0x5A5A5A5Au,0xA5A5A5A5u,0xF0F0F0F0u,0x0F0F0F0Fu,
                                0xCCCCCCCCu,0x33333333u,0x00FF00FFu,0xFF00FF00u};
        volatile uint32_t acc = 0;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (long i = 0; i < N; ++i) {
            d0[0] ^= (uint32_t)(i & 1);   /* vary input */
            acc += hamming_distance(d0, d1);
            d0[0] ^= (uint32_t)(i & 1);   /* restore */
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        (void)acc;
        printf("  hamming_distance      %7.1f ns/op\n", ns_per_iter(t0, t1, N));
    }

    /* mat3x3_mul */
    {
        mat3x3_t A = {{1,2,3,4,5,6,7,8,9}};
        mat3x3_t B = {{9,8,7,6,5,4,3,2,1}};
        volatile float acc = 0.0f;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (long i = 0; i < N; ++i) {
            mat3x3_t C;
            mat3x3_mul(&A, &B, &C);
            acc += C.m[0];
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        (void)acc;
        printf("  mat3x3_mul            %7.1f ns/op\n", ns_per_iter(t0, t1, N));
    }

    /* mat3x3_skew_symmetric */
    {
        volatile float acc = 0.0f;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (long i = 0; i < N; ++i) {
            vec3_t v = {0.1f + (float)i * 1e-10f, 0.2f, 0.3f};
            mat3x3_t S;
            mat3x3_skew_symmetric(&v, &S);
            acc += S.m[1];
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        (void)acc;
        printf("  skew_symmetric        %7.1f ns/op\n", ns_per_iter(t0, t1, N));
    }
}
#endif /* BENCH */

/* ── main ─────────────────────────────────────────────────────────────── */

int main(int argc, char *argv[])
{
    int do_bench = 0;
    for (int i = 1; i < argc; ++i)
        if (strcmp(argv[i], "--bench") == 0) do_bench = 1;

    printf("LEVIO cross-language numerical consistency test (C)\n");
    printf("====================================================\n");

    test_skew();
    test_mat3_mul();
    test_rodrigues();
    test_hamming();
    test_dlt_rows();
    test_rodrigues_edge_cases();
    test_skew_edge_cases();
    test_hamming_edge_cases();

    printf("\n====================================================\n");
    printf("Result: %d / %d tests passed\n", passed, total);

#ifdef BENCH
    if (do_bench) run_benchmarks();
#else
    if (do_bench) printf("(rebuild with -DBENCH to enable timing)\n");
#endif

    return (passed == total) ? 0 : 1;
}
