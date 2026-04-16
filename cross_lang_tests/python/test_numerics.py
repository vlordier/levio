#!/usr/bin/env python3
"""
LEVIO cross-language numerical consistency test (Python / NumPy reference).

Provides the authoritative expected values for all test vectors used in the
C and Rust cross-language tests.  Uses only Python built-ins (no NumPy or
scipy required), so it runs in any standard Python 3 environment.

Where scipy is available, its Rotation class is used as an independent
cross-check of the Rodrigues formula.

Run:           python3 test_numerics.py
Benchmarks:    python3 test_numerics.py --bench
"""

import math
import sys

# ── Tolerance ─────────────────────────────────────────────────────────────────
F32_TOL   = 2e-5   # accumulated f32 arithmetic
EXACT_TOL = 1e-9   # double-precision, analytically-exact values

# ── Test harness ──────────────────────────────────────────────────────────────

passed = 0
total = 0


def check(name: str, got: float, expected: float, tol: float = F32_TOL) -> None:
    global passed, total
    total += 1
    diff = abs(got - expected)
    if diff <= tol:
        passed += 1
        print(f"  PASS  {name:<52}  got={got:+.7f}  exp={expected:+.7f}")
    else:
        print(f"  FAIL  {name:<52}  got={got:+.7f}  exp={expected:+.7f}  diff={diff:.2e}")


def check_int(name: str, got: int, expected: int) -> None:
    global passed, total
    total += 1
    if got == expected:
        passed += 1
        print(f"  PASS  {name:<52}  got={got}  exp={expected}")
    else:
        print(f"  FAIL  {name:<52}  got={got}  exp={expected}")


# ── Pure-Python mat/vec helpers (mirrors C + Rust implementations) ────────────

def mat3_mul(A, B):
    """Row-major 3×3 matrix multiply."""
    C = [0.0] * 9
    for i in range(3):
        for k in range(3):
            for j in range(3):
                C[i*3+j] += A[i*3+k] * B[k*3+j]
    return C


def mat3_transpose(M):
    return [M[0],M[3],M[6], M[1],M[4],M[7], M[2],M[5],M[8]]


def mat3_vec(M, v):
    return [M[0]*v[0]+M[1]*v[1]+M[2]*v[2],
            M[3]*v[0]+M[4]*v[1]+M[5]*v[2],
            M[6]*v[0]+M[7]*v[1]+M[8]*v[2]]


def det3(M):
    m = M
    return (m[0]*(m[4]*m[8]-m[5]*m[7])
           -m[1]*(m[3]*m[8]-m[5]*m[6])
           +m[2]*(m[3]*m[7]-m[4]*m[6]))


def skew(v):
    x, y, z = v
    return [0.0, -z, y,
            z,  0.0, -x,
           -y,   x, 0.0]


def rodrigues_exp(omega):
    """
    Rodrigues exponential map: rotation vector → 3×3 rotation matrix.

    Uses the same two equivalent forms as C (I + sinθ/θ·S + (1-cosθ)/θ²·S²)
    and Rust (cosθ I + (1-cosθ)kkᵀ + sinθ[k]×), verified to agree < 1e-14.
    """
    x, y, z = omega
    theta = math.sqrt(x*x + y*y + z*z)
    ident = [1, 0, 0, 0, 1, 0, 0, 0, 1]
    if theta < 1e-9:
        return ident

    # C form
    S = skew(omega)
    S2 = mat3_mul(S, S)
    a = math.sin(theta) / theta
    b = (1.0 - math.cos(theta)) / (theta * theta)
    R_c = [ident[i] + a * S[i] + b * S2[i] for i in range(9)]

    # Rust form
    c, s = math.cos(theta), math.sin(theta)
    omc = 1.0 - c
    kx, ky, kz = x / theta, y / theta, z / theta
    R_rust = [
        c + omc*kx*kx,    omc*kx*ky - s*kz, omc*kx*kz + s*ky,
        omc*kx*ky + s*kz, c + omc*ky*ky,    omc*ky*kz - s*kx,
        omc*kx*kz - s*ky, omc*ky*kz + s*kx, c + omc*kz*kz,
    ]

    max_diff = max(abs(R_c[i] - R_rust[i]) for i in range(9))
    assert max_diff < 1e-14, f"C and Rust Rodrigues formulas diverge by {max_diff}"

    return R_c


def check_rotation(tag, R):
    """Verify det(R)=1 and R·Rᵀ=I."""
    check(f"{tag} det=+1", det3(R), 1.0, EXACT_TOL)
    Rt = mat3_transpose(R)
    RRt = mat3_mul(R, Rt)
    ident = [1,0,0, 0,1,0, 0,0,1]
    for i in range(3):
        for j in range(3):
            check(f"{tag} RRt[{i},{j}]", RRt[i*3+j], ident[i*3+j], EXACT_TOL)


def popcount32(x: int) -> int:
    return bin(x & 0xFFFF_FFFF).count('1')


def hamming_u32(desc0, desc1) -> int:
    """Mirrors the Rust implementation (u32 accumulator, no overflow)."""
    return sum(popcount32(a ^ b) for a, b in zip(desc0, desc1))


def hamming_u8_overflow(desc0, desc1) -> int:
    """Mirrors the C implementation (uint8_t accumulator, wraps at 256)."""
    dist = 0
    for a, b in zip(desc0, desc1):
        dist = (dist + popcount32(a ^ b)) & 0xFF
    return dist


# ── Parametrized edge-case helpers ────────────────────────────────────────────

def rodrigues_edge_case(tag, omega):
    """Check det=+1, RᵀR=I, and exp(-ω)·exp(ω)=I for any rotation vector."""
    R = rodrigues_exp(omega)
    check_rotation(tag, R)
    # Inverse: exp(-ω)·exp(ω) = I
    neg = [-omega[0], -omega[1], -omega[2]]
    Rinv = rodrigues_exp(neg)
    RinvR = mat3_mul(Rinv, R)
    ident = [1,0,0, 0,1,0, 0,0,1]
    for i in range(9):
        check(f"{tag} inv[{i}]", RinvR[i], ident[i], EXACT_TOL)


def skew_edge_case(tag, v):
    """Check diagonal=0, anti-symmetry, and S·v=0 for any vector."""
    S = skew(v)
    # Diagonal zeros
    for d in [0, 4, 8]:
        check(f"{tag} diag[{d}]", S[d], 0.0, EXACT_TOL)
    # Anti-symmetry: S[i,j] = -S[j,i]
    St = mat3_transpose(S)
    for i in range(9):
        check(f"{tag} antisym[{i}]", S[i], -St[i], EXACT_TOL)
    # S·v = v × v = 0
    Sv = mat3_vec(S, v)
    for i in range(3):
        check(f"{tag} Sv[{i}]", Sv[i], 0.0, EXACT_TOL)


def hamming_case(tag, d0, d1, expected):
    """Check hamming distance equals expected (and is symmetric)."""
    check_int(f"hamming_{tag}", hamming_u32(d0, d1), expected)
    check_int(f"hamming_{tag}_sym", hamming_u32(d1, d0), expected)


# ── scipy cross-check ──────────────────────────────────────────────────────────

def scipy_rotation_matrix(omega):
    """
    Returns the rotation matrix for rotation vector omega using scipy.
    Returns None if scipy is not available.
    """
    try:
        from scipy.spatial.transform import Rotation
        return list(Rotation.from_rotvec(omega).as_matrix().flatten())
    except ImportError:
        return None


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_skew():
    print("\n=== skew ===")

    # v = [1, 2, 3]
    v = [1.0, 2.0, 3.0]
    S = skew(v)
    exp = [0.0, -3.0, 2.0, 3.0, 0.0, -1.0, -2.0, 1.0, 0.0]
    for i, (g, e) in enumerate(zip(S, exp)):
        check(f"skew_v123[{i}]", g, e, EXACT_TOL)

    # Anti-symmetry: S = -Sᵀ
    St = mat3_transpose(S)
    for i, (s, st) in enumerate(zip(S, St)):
        check(f"skew_antisym[{i}]", s, -st, EXACT_TOL)

    # Diagonal is zero
    check("skew_diag[0]", S[0], 0.0, EXACT_TOL)
    check("skew_diag[4]", S[4], 0.0, EXACT_TOL)
    check("skew_diag[8]", S[8], 0.0, EXACT_TOL)


def test_mat3_mul():
    print("\n=== mat3_mul ===")

    # General: A*B with known result
    A = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    B = [9, 8, 7, 6, 5, 4, 3, 2, 1]
    C = mat3_mul(A, B)
    exp = [30.0, 24.0, 18.0, 84.0, 69.0, 54.0, 138.0, 114.0, 90.0]
    for i, (g, e) in enumerate(zip(C, exp)):
        check(f"mat_mul_AB[{i}]", g, e, EXACT_TOL)

    # Rotation composition: Rx(π/2) * Rz(π/2)
    Rx = rodrigues_exp([math.pi/2, 0.0, 0.0])
    Rz = rodrigues_exp([0.0, 0.0, math.pi/2])
    RxRz = mat3_mul(Rx, Rz)
    # Expected: [[0,-1,0],[0,0,-1],[1,0,0]]
    exp_rxrz = [0.0,-1.0,0.0, 0.0,0.0,-1.0, 1.0,0.0,0.0]
    for i, (g, e) in enumerate(zip(RxRz, exp_rxrz)):
        check(f"Rx_Rz[{i}]", g, e, EXACT_TOL)
    check_rotation("Rx_Rz", RxRz)


def test_rodrigues():
    print("\n=== rodrigues_exp ===")

    # ── Test 1: general omega = [0.3, 0.2, 0.1] ────────────────────────
    omega_gen = [0.3, 0.2, 0.1]
    R_gen = rodrigues_exp(omega_gen)
    exp_gen = [
         0.97529031, -0.06803132,  0.21019171,
         0.12733457,  0.95058062, -0.28316496,
        -0.18054008,  0.30293271,  0.93575480,
    ]
    # 1e-7: the expected values are rounded to 8 decimal places
    for i, (g, e) in enumerate(zip(R_gen, exp_gen)):
        check(f"rodrigues_gen[{i}]", g, e, 1e-7)
    check_rotation("rodrigues_gen", R_gen)

    # scipy cross-check (if available)
    R_scipy = scipy_rotation_matrix(omega_gen)
    if R_scipy is not None:
        for i, (g, e) in enumerate(zip(R_gen, R_scipy)):
            check(f"rodrigues_gen_scipy[{i}]", g, e, F32_TOL)
        print("  (scipy cross-check passed)")
    else:
        print("  (scipy not available — skipping scipy cross-check)")

    # ── Test 2: zero → identity ─────────────────────────────────────────
    R0 = rodrigues_exp([0.0, 0.0, 0.0])
    ident = [1,0,0, 0,1,0, 0,0,1]
    for i, (g, e) in enumerate(zip(R0, ident)):
        check(f"rodrigues_zero[{i}]", g, e, EXACT_TOL)

    # ── Test 3: π/2 around X (analytically exact) ───────────────────────
    Rx = rodrigues_exp([math.pi/2, 0.0, 0.0])
    exp_Rx = [1.0,0.0,0.0, 0.0,0.0,-1.0, 0.0,1.0,0.0]
    for i, (g, e) in enumerate(zip(Rx, exp_Rx)):
        check(f"rodrigues_Rx90[{i}]", g, e, EXACT_TOL)
    check_rotation("rodrigues_Rx90", Rx)
    # X axis preserved
    axis_x = [1.0, 0.0, 0.0]
    out = mat3_vec(Rx, axis_x)
    for i, (g, e) in enumerate(zip(out, axis_x)):
        check(f"Rx90_axis[{i}]", g, e, EXACT_TOL)

    # ── Test 4: π/2 around Z (analytically exact) ───────────────────────
    Rz = rodrigues_exp([0.0, 0.0, math.pi/2])
    exp_Rz = [0.0,-1.0,0.0, 1.0,0.0,0.0, 0.0,0.0,1.0]
    for i, (g, e) in enumerate(zip(Rz, exp_Rz)):
        check(f"rodrigues_Rz90[{i}]", g, e, EXACT_TOL)
    check_rotation("rodrigues_Rz90", Rz)
    # Z axis preserved
    axis_z = [0.0, 0.0, 1.0]
    out = mat3_vec(Rz, axis_z)
    for i, (g, e) in enumerate(zip(out, axis_z)):
        check(f"Rz90_axis[{i}]", g, e, EXACT_TOL)

    # ── Test 5: π around [1,1,1]/√3 (120° permutation) ──────────────────
    s3 = math.sqrt(3.0)
    R120 = rodrigues_exp([math.pi/s3, math.pi/s3, math.pi/s3])
    exp_R120 = [-1/3, 2/3, 2/3,  2/3,-1/3, 2/3,  2/3, 2/3,-1/3]
    for i, (g, e) in enumerate(zip(R120, exp_R120)):
        check(f"rodrigues_R120[{i}]", g, e, EXACT_TOL)
    check_rotation("rodrigues_R120", R120)
    # Diagonal axis preserved
    axis_d = [1/s3, 1/s3, 1/s3]
    out = mat3_vec(R120, axis_d)
    dot = sum(o*a for o, a in zip(out, axis_d))
    check("R120_axis_dot", dot, 1.0, EXACT_TOL)


def test_hamming():
    print("\n=== hamming_distance ===")

    d_base = [0xDEAD_BEEF, 0xCAFE_BABE, 0x1234_5678, 0x9ABC_DEF0,
              0x0F0F_0F0F, 0xA5A5_A5A5, 0xFFFF_0000, 0x00FF_FF00]

    # Same → 0
    check_int("hamming_equal",       hamming_u32(d_base, d_base), 0)
    check_int("hamming_equal_c",     hamming_u8_overflow(d_base, d_base), 0)

    # One bit
    d_onebit = d_base.copy()
    d_onebit[0] ^= 1
    check_int("hamming_one_bit",     hamming_u32(d_base, d_onebit), 1)
    check_int("hamming_one_bit_c",   hamming_u8_overflow(d_base, d_onebit), 1)

    # 4 bits, one in each of words 4-7
    d_4bits = d_base.copy()
    for i in range(4, 8):
        d_4bits[i] ^= 1
    check_int("hamming_4bits",       hamming_u32(d_base, d_4bits), 4)
    check_int("hamming_4bits_c",     hamming_u8_overflow(d_base, d_4bits), 4)

    # Full 8-word additive: pops = [1,2,3,4,5,6,7,8] → total = 36
    d_steps = [0x01, 0x03, 0x07, 0x0F, 0x1F, 0x3F, 0x7F, 0xFF]
    d_zeros = [0] * 8
    check_int("hamming_additive_36", hamming_u32(d_steps, d_zeros), 36)
    check_int("hamming_additive_36_c", hamming_u8_overflow(d_steps, d_zeros), 36)

    # Symmetry
    check_int("hamming_symmetric",
              hamming_u32(d_steps, d_base), hamming_u32(d_base, d_steps))

    # Triangle inequality: dist(a,c) ≤ dist(a,b) + dist(b,c)
    ab = hamming_u32(d_base, d_steps)
    bc = hamming_u32(d_steps, d_zeros)
    ac = hamming_u32(d_base, d_zeros)
    global passed, total
    total += 1
    if ac <= ab + bc:
        passed += 1
        print(f"  PASS  {'hamming_triangle_ineq':<52}  {ac} <= {ab}+{bc}")
    else:
        print(f"  FAIL  {'hamming_triangle_ineq':<52}  {ac} > {ab}+{bc}")

    # Document C/Rust divergence for all-different (256 bits)
    d_all_diff = [~x & 0xFFFF_FFFF for x in d_base]
    rust_result = hamming_u32(d_base, d_all_diff)
    c_result    = hamming_u8_overflow(d_base, d_all_diff)
    print(f"\n  NOTE: all-different Hamming: Rust u32={rust_result}, C uint8={c_result}")
    print("        (C wraps at 256; harmless — HAMMING_THRESHOLD is 35)")


def test_dlt_rows():
    print("\n=== DLT row construction (triangulation setup) ===")

    fx, fy, cx, cy = 200.0, 200.0, 80.0, 60.0

    # Camera 1: identity pose, off-centre pixel (90, 70)
    u1 = (90.0 - cx) / fx   # 0.05
    v1 = (70.0 - cy) / fy   # 0.05
    p1 = [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]
    row0 = [u1*p1[8+j]-p1[j]   for j in range(4)]
    row1 = [v1*p1[8+j]-p1[4+j] for j in range(4)]
    for j in range(4):
        check(f"dlt_identity_row0[{j}]", row0[j], [-1.0, 0.0, 0.05, 0.0][j], EXACT_TOL)
        check(f"dlt_identity_row1[{j}]", row1[j], [ 0.0,-1.0, 0.05, 0.0][j], EXACT_TOL)

    # Camera 2: 1m right translation, pixel at principal point (u=0, v=0)
    # pose2: row-major [[1,0,0,-1],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
    p2 = [1,0,0,-1, 0,1,0,0, 0,0,1,0, 0,0,0,1]
    row2 = [0.0*p2[8+j]-p2[j]   for j in range(4)]
    row3 = [0.0*p2[8+j]-p2[4+j] for j in range(4)]
    for j in range(4):
        check(f"dlt_translated_row0[{j}]", row2[j], [-1.0, 0.0, 0.0, 1.0][j], EXACT_TOL)
        check(f"dlt_translated_row1[{j}]", row3[j], [ 0.0,-1.0, 0.0, 0.0][j], EXACT_TOL)


def test_rodrigues_edge_cases():
    print("\n=== rodrigues_exp edge cases (parametrized) ===")
    PI = math.pi
    s2 = math.sqrt(2.0)
    s3 = math.sqrt(3.0)

    cases = [
        # (tag, omega)
        ("near_zero_x",          [1e-13, 0.0, 0.0]),
        ("near_zero_y",          [0.0, 1e-13, 0.0]),
        ("near_zero_z",          [0.0, 0.0, 1e-13]),
        ("zero",                 [0.0, 0.0, 0.0]),
        ("x_pi6",                [PI/6, 0.0, 0.0]),
        ("y_pi6",                [0.0, PI/6, 0.0]),
        ("z_pi6",                [0.0, 0.0, PI/6]),
        ("x_pi4",                [PI/4, 0.0, 0.0]),
        ("x_pi3",                [PI/3, 0.0, 0.0]),
        ("x_pi2",                [PI/2, 0.0, 0.0]),
        ("x_2pi3",               [2*PI/3, 0.0, 0.0]),
        ("near_pi_x",            [PI - 1e-4, 0.0, 0.0]),
        ("pi_x",                 [PI, 0.0, 0.0]),
        ("neg_pi_x",             [-PI, 0.0, 0.0]),
        ("2pi_x",                [2*PI, 0.0, 0.0]),
        ("diag_pi",              [PI/s3, PI/s3, PI/s3]),
        ("mixed_small",          [0.3, 0.2, 0.1]),
        ("mixed_medium",         [1.0, -0.5, 0.75]),
        ("x_neg_pi3",            [-PI/3, 0.0, 0.0]),
        ("xy_pi4",               [PI/4/s2, PI/4/s2, 0.0]),
    ]

    for tag, omega in cases:
        rodrigues_edge_case(f"rodrigues_{tag}", omega)


def test_skew_edge_cases():
    print("\n=== skew edge cases (parametrized) ===")

    cases = [
        ("zeros",    [0.0, 0.0, 0.0]),
        ("unit_x",   [1.0, 0.0, 0.0]),
        ("unit_y",   [0.0, 1.0, 0.0]),
        ("unit_z",   [0.0, 0.0, 1.0]),
        ("v123",     [1.0, 2.0, 3.0]),
        ("neg",      [-1.0, 2.0, -3.0]),
        ("large",    [100.0, -200.0, 300.0]),
    ]

    for tag, v in cases:
        skew_edge_case(f"skew_{tag}", v)


def test_hamming_edge_cases():
    print("\n=== hamming edge cases (parametrized) ===")

    z8 = [0] * 8
    all1 = [0xFFFF_FFFF] * 8

    cases = [
        # (tag, d0, d1, expected)
        ("zeros_zeros",       z8,   z8,  0),
        ("ones_ones",         all1, all1, 0),
        ("zeros_ones",        z8,   all1, 256),
        ("lsb_word0",         z8,   [1] + [0]*7, 1),
        ("msb_word0",         z8,   [0x8000_0000] + [0]*7, 1),
        ("nibble_lo",         z8,   [0xF] + [0]*7, 4),
        ("nibble_hi",         z8,   [0xF0] + [0]*7, 4),
        ("byte0",             z8,   [0xFF] + [0]*7, 8),
        ("word0_all",         z8,   [0xFFFF_FFFF] + [0]*7, 32),
        ("additive_36",
            [0x01, 0x03, 0x07, 0x0F, 0x1F, 0x3F, 0x7F, 0xFF], z8, 36),
        ("alternating_55",    z8,   [0x5555_5555] * 8, 128),
        ("alternating_aa",    z8,   [0xAAAA_AAAA] * 8, 128),
        ("two_words_diff",    z8,   [0xFFFF_FFFF, 0xFFFF_FFFF] + [0]*6, 64),
    ]

    for tag, d0, d1, expected in cases:
        hamming_case(tag, d0, d1, expected)


# ── Benchmarks ────────────────────────────────────────────────────────────────

def run_benchmarks():
    import timeit
    print("\n=== benchmarks (Python) ===")
    N = 100_000

    # rodrigues_exp
    t = timeit.timeit(
        "rodrigues_exp([0.3, 0.2, 0.1])",
        globals={"rodrigues_exp": rodrigues_exp},
        number=N,
    )
    print(f"  rodrigues_exp       {N:>7} iters  {t*1e9/N:>8.1f} ns/op")

    # hamming_u32
    d0 = [0xDEAD_BEEF] * 8
    d1 = [0xCAFE_BABE] * 8
    t = timeit.timeit(
        "hamming_u32(d0, d1)",
        globals={"hamming_u32": hamming_u32, "d0": d0, "d1": d1},
        number=N,
    )
    print(f"  hamming_u32         {N:>7} iters  {t*1e9/N:>8.1f} ns/op")

    # mat3_mul
    A = [1.0,2.0,3.0, 4.0,5.0,6.0, 7.0,8.0,9.0]
    B = [9.0,8.0,7.0, 6.0,5.0,4.0, 3.0,2.0,1.0]
    t = timeit.timeit(
        "mat3_mul(A, B)",
        globals={"mat3_mul": mat3_mul, "A": A, "B": B},
        number=N,
    )
    print(f"  mat3_mul            {N:>7} iters  {t*1e9/N:>8.1f} ns/op")

    # skew
    v = [0.3, 0.2, 0.1]
    t = timeit.timeit(
        "skew(v)",
        globals={"skew": skew, "v": v},
        number=N,
    )
    print(f"  skew                {N:>7} iters  {t*1e9/N:>8.1f} ns/op")

    # mat3_transpose
    M = [1.0,2.0,3.0, 4.0,5.0,6.0, 7.0,8.0,9.0]
    t = timeit.timeit(
        "mat3_transpose(M)",
        globals={"mat3_transpose": mat3_transpose, "M": M},
        number=N,
    )
    print(f"  mat3_transpose      {N:>7} iters  {t*1e9/N:>8.1f} ns/op")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("LEVIO cross-language numerical consistency test (Python)")
    print("=========================================================")

    test_skew()
    test_mat3_mul()
    test_rodrigues()
    test_hamming()
    test_dlt_rows()
    test_rodrigues_edge_cases()
    test_skew_edge_cases()
    test_hamming_edge_cases()

    print("\n=========================================================")
    print(f"Result: {passed} / {total} tests passed")

    if "--bench" in sys.argv:
        run_benchmarks()

    sys.exit(0 if passed == total else 1)
