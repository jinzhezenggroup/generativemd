"""Typed Python DSL helpers for constructing ``generative_compiler.low_ir`` MD kernels.

All GenerativeMD structural, spatial, cluster, water, and auxiliary GPU kernels
are built as verified, hardware-agnostic ``low_ir.KernelFunc`` ASTs using these
helpers, then compiled through ``generative-compiler`` to CUDA, AMD ROCm HIP,
Apple Metal, CPU C++17, and WebGPU WGSL with zero hand-written ``__global__``
device code in ``src/``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from generative_compiler.low_ir.ir import (
    Assign,
    AtomicAdd,
    AtomicOp,
    AtomicOpKind,
    Barrier,
    BinaryOp,
    BitCastOp,
    BreakStmt,
    BufferParam,
    CastOp,
    Const,
    DeclVar,
    Expr,
    FmaOp,
    ForLoop,
    IfStmt,
    IntrinsicIdx,
    IsNull,
    Let,
    Load,
    MathCall,
    MemSpace,
    ReturnStmt,
    ScalarParam,
    ScalarType,
    SelectOp,
    Stmt,
    Store,
    UnaryOp,
    Var,
    WarpBallot,
    WarpShuffle,
    WhileLoop,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

# ---------------------------------------------------------------------------
# Constants, Variables, and Intrinsics
# ---------------------------------------------------------------------------


def v(name: str, dt: ScalarType) -> Var:
    return Var(name, dt)


def c_i32(val: int) -> Const:
    return Const(int(val), "i32")


def c_i64(val: int) -> Const:
    return Const(int(val), "i64")


def c_u8(val: int) -> Const:
    return Const(int(val), "u8")


def c_u32(val: int) -> Const:
    return Const(int(val), "u32")


def c_u64(val: int) -> Const:
    return Const(int(val), "u64")


def c_f32(val: float) -> Const:
    return Const(float(val), "f32")


def c_f64(val: float) -> Const:
    return Const(float(val), "f64")


def c_bool(val: bool) -> Const:
    return Const(bool(val), "bool")


def tid(dt: ScalarType = "i32") -> IntrinsicIdx:
    return IntrinsicIdx("thread_id", 0, dt)


def bid(dt: ScalarType = "i32") -> IntrinsicIdx:
    return IntrinsicIdx("block_id", 0, dt)


def bdim(dt: ScalarType = "i32") -> IntrinsicIdx:
    return IntrinsicIdx("block_dim", 0, dt)


def gid(dt: ScalarType = "i32") -> IntrinsicIdx:
    return IntrinsicIdx("global_id", 0, dt)


def lane_id(dt: ScalarType = "i32") -> IntrinsicIdx:
    return IntrinsicIdx("lane_id", 0, dt)


def warp_id(dt: ScalarType = "i32") -> IntrinsicIdx:
    return IntrinsicIdx("warp_id", 0, dt)


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------


def buf_ro(name: str, dt: ScalarType) -> BufferParam:
    return BufferParam(name, dt, readonly=True)


def buf_rw(name: str, dt: ScalarType) -> BufferParam:
    return BufferParam(name, dt, readonly=False)


def sp(name: str, dt: ScalarType) -> ScalarParam:
    return ScalarParam(name, dt)


# ---------------------------------------------------------------------------
# Pure Expressions
# ---------------------------------------------------------------------------


def add(a: Expr, b: Expr, dt: ScalarType | None = None) -> BinaryOp:
    return BinaryOp("+", a, b, a.dtype if dt is None else dt)


def sub(a: Expr, b: Expr, dt: ScalarType | None = None) -> BinaryOp:
    return BinaryOp("-", a, b, a.dtype if dt is None else dt)


def mul(a: Expr, b: Expr, dt: ScalarType | None = None) -> BinaryOp:
    return BinaryOp("*", a, b, a.dtype if dt is None else dt)


def div(a: Expr, b: Expr, dt: ScalarType | None = None) -> BinaryOp:
    return BinaryOp("/", a, b, a.dtype if dt is None else dt)


def mod(a: Expr, b: Expr, dt: ScalarType | None = None) -> BinaryOp:
    return BinaryOp("%", a, b, a.dtype if dt is None else dt)


def bit_and(a: Expr, b: Expr, dt: ScalarType | None = None) -> BinaryOp:
    return BinaryOp("&", a, b, a.dtype if dt is None else dt)


def bit_or(a: Expr, b: Expr, dt: ScalarType | None = None) -> BinaryOp:
    return BinaryOp("|", a, b, a.dtype if dt is None else dt)


def bit_xor(a: Expr, b: Expr, dt: ScalarType | None = None) -> BinaryOp:
    return BinaryOp("^", a, b, a.dtype if dt is None else dt)


def shl(a: Expr, b: Expr, dt: ScalarType | None = None) -> BinaryOp:
    return BinaryOp("<<", a, b, a.dtype if dt is None else dt)


def shr(a: Expr, b: Expr, dt: ScalarType | None = None) -> BinaryOp:
    return BinaryOp(">>", a, b, a.dtype if dt is None else dt)


def eq(a: Expr, b: Expr) -> BinaryOp:
    return BinaryOp("==", a, b, "bool")


def ne(a: Expr, b: Expr) -> BinaryOp:
    return BinaryOp("!=", a, b, "bool")


def lt(a: Expr, b: Expr) -> BinaryOp:
    return BinaryOp("<", a, b, "bool")


def le(a: Expr, b: Expr) -> BinaryOp:
    return BinaryOp("<=", a, b, "bool")


def gt(a: Expr, b: Expr) -> BinaryOp:
    return BinaryOp(">", a, b, "bool")


def ge(a: Expr, b: Expr) -> BinaryOp:
    return BinaryOp(">=", a, b, "bool")


def land(a: Expr, b: Expr) -> BinaryOp:
    return BinaryOp("&&", a, b, "bool")


def lor(a: Expr, b: Expr) -> BinaryOp:
    return BinaryOp("||", a, b, "bool")


def neg(a: Expr) -> UnaryOp:
    return UnaryOp("neg", a, a.dtype)


def abs_(a: Expr) -> UnaryOp:
    return UnaryOp("abs", a, a.dtype)


def lnot(a: Expr) -> UnaryOp:
    return UnaryOp("not", a, "bool")


def fma(a: Expr, b: Expr, c: Expr, dt: ScalarType | None = None) -> FmaOp:
    return FmaOp(a, b, c, a.dtype if dt is None else dt)


def sel(cond: Expr, t: Expr, f: Expr, dt: ScalarType | None = None) -> SelectOp:
    return SelectOp(cond, t, f, t.dtype if dt is None else dt)


def cast(val: Expr, dt: ScalarType) -> CastOp:
    return CastOp(val, dt)


def bitcast(val: Expr, dt: ScalarType) -> BitCastOp:
    return BitCastOp(val, dt)


def is_null(buf: str) -> IsNull:
    return IsNull(buf)


def is_not_null(buf: str) -> UnaryOp:
    return UnaryOp("not", IsNull(buf), "bool")


def call(fn: str, *args: Expr, dt: ScalarType | None = None) -> MathCall:
    return MathCall(fn, tuple(args), args[0].dtype if dt is None else dt)


def load(
    buf: str,
    idx: Expr,
    dt: ScalarType,
    *,
    ldg: bool = False,
    memspace: MemSpace = "global",
) -> Load:
    return Load(buf, idx, dt, readonly_cache=ldg, memspace=memspace)


def sload(buf: str, idx: Expr, dt: ScalarType) -> Load:
    return Load(buf, idx, dt, readonly_cache=False, memspace="shared")


# ---------------------------------------------------------------------------
# Statements
# ---------------------------------------------------------------------------


def let(name: str, val: Expr, dt: ScalarType | None = None) -> Let:
    return Let(name, val.dtype if dt is None else dt, val)


def decl(name: str, dt: ScalarType, init: Expr | None = None) -> DeclVar:
    return DeclVar(name, dt, init)


def set_(
    name: str,
    val: Expr,
    op: Literal["=", "+=", "-=", "*=", "|=", "&="] = "=",
) -> Assign:
    return Assign(name, val, op)


def store(buf: str, idx: Expr, val: Expr, *, memspace: MemSpace = "global") -> Store:
    return Store(buf, idx, val, memspace=memspace)


def sstore(buf: str, idx: Expr, val: Expr) -> Store:
    return Store(buf, idx, val, memspace="shared")


def atomic_add(
    buf: str, idx: Expr, val: Expr, *, memspace: MemSpace = "global"
) -> AtomicAdd:
    return AtomicAdd(buf, idx, val, memspace=memspace)


def atomic_op(
    op: AtomicOpKind,
    buf: str,
    idx: Expr,
    val: Expr,
    *,
    dst: str | None = None,
    dt: ScalarType | None = None,
    memspace: MemSpace = "global",
) -> AtomicOp:
    return AtomicOp(
        op,
        buf,
        idx,
        val,
        dst=dst,
        dtype=val.dtype if dt is None else dt,
        memspace=memspace,
    )


def if_(
    cond: Expr,
    then_body: Sequence[Stmt],
    else_body: Sequence[Stmt] = (),
    *,
    uniform: bool = False,
) -> IfStmt:
    return IfStmt(cond, tuple(then_body), tuple(else_body), uniform=uniform)


def for_(
    var: str,
    start: Expr,
    stop: Expr,
    body: Sequence[Stmt],
    *,
    step: Expr | None = None,
    dt: ScalarType = "i32",
    unroll: int | bool | None = None,
) -> ForLoop:
    st = Const(1, dt) if step is None else step
    return ForLoop(var, start, stop, tuple(body), step=st, var_dtype=dt, unroll=unroll)


def while_(cond: Expr, body: Sequence[Stmt], *, uniform: bool = False) -> WhileLoop:
    return WhileLoop(cond, tuple(body), uniform=uniform)


def sync() -> Barrier:
    return Barrier("block_sync")


def ballot(dst: str, pred: Expr, width: int = 32) -> WarpBallot:
    return WarpBallot(dst, pred, width=width)


def shfl_idx(
    dst: str,
    src: Expr,
    lane_expr: Expr,
    *,
    width: int = 32,
    dt: ScalarType | None = None,
) -> WarpShuffle:
    return WarpShuffle(
        "idx", dst, src, lane_expr, width=width, dtype=src.dtype if dt is None else dt
    )


def shfl_down(
    dst: str, src: Expr, offset: Expr, *, width: int = 32, dt: ScalarType | None = None
) -> WarpShuffle:
    return WarpShuffle(
        "down", dst, src, offset, width=width, dtype=src.dtype if dt is None else dt
    )


def shfl_xor(
    dst: str, src: Expr, mask: Expr, *, width: int = 32, dt: ScalarType | None = None
) -> WarpShuffle:
    return WarpShuffle(
        "xor", dst, src, mask, width=width, dtype=src.dtype if dt is None else dt
    )


def brk() -> BreakStmt:
    return BreakStmt()


def ret() -> ReturnStmt:
    return ReturnStmt()


# ---------------------------------------------------------------------------
# Reusable MD Periodic Cell, AABB, and SplitMix64 IR Subroutines
# ---------------------------------------------------------------------------


def cell_full_params() -> tuple[ScalarParam, ...]:
    """Scalar parameter list encoding a ``GmdBox`` without C++ struct coupling."""
    return (
        sp("c_lo0", "f64"),
        sp("c_lo1", "f64"),
        sp("c_lo2", "f64"),
        sp("c_lx", "f64"),
        sp("c_ly", "f64"),
        sp("c_lz", "f64"),
        sp("c_xy", "f64"),
        sp("c_xz", "f64"),
        sp("c_yz", "f64"),
        sp("c_inv_lx", "f64"),
        sp("c_inv_ly", "f64"),
        sp("c_inv_lz", "f64"),
        sp("c_hinv_xy", "f64"),
        sp("c_hinv_xz", "f64"),
        sp("c_hinv_yz", "f64"),
        sp("c_hp0", "f64"),
        sp("c_hp1", "f64"),
        sp("c_hp2", "f64"),
        sp("c_r_vor_sq", "f64"),
        sp("c_pbc0", "i32"),
        sp("c_pbc1", "i32"),
        sp("c_pbc2", "i32"),
        sp("c_is_tri", "i32"),
    )


def emit_cart_to_frac(
    rx: Expr,
    ry: Expr,
    rz: Expr,
    out_sx: str,
    out_sy: str,
    out_sz: str,
) -> list[Stmt]:
    """Assign fractional coordinates ``s = H^{-1} r`` into declared ``f64`` vars."""
    return [
        if_(
            eq(v("c_is_tri", "i32"), c_i32(0)),
            [
                set_(out_sx, mul(rx, v("c_inv_lx", "f64"))),
                set_(out_sy, mul(ry, v("c_inv_ly", "f64"))),
                set_(out_sz, mul(rz, v("c_inv_lz", "f64"))),
            ],
            [
                set_(out_sz, mul(rz, v("c_inv_lz", "f64"))),
                set_(
                    out_sy,
                    add(mul(ry, v("c_inv_ly", "f64")), mul(v("c_hinv_yz", "f64"), rz)),
                ),
                set_(
                    out_sx,
                    add(
                        add(
                            mul(rx, v("c_inv_lx", "f64")),
                            mul(v("c_hinv_xy", "f64"), ry),
                        ),
                        mul(v("c_hinv_xz", "f64"), rz),
                    ),
                ),
            ],
        )
    ]


def emit_frac_to_cart(
    sx: Expr,
    sy: Expr,
    sz: Expr,
    out_rx: str,
    out_ry: str,
    out_rz: str,
    *,
    lx: Expr | None = None,
    ly: Expr | None = None,
    lz: Expr | None = None,
    xy: Expr | None = None,
    xz: Expr | None = None,
    yz: Expr | None = None,
    is_tri: Expr | None = None,
) -> list[Stmt]:
    """Assign Cartesian vector ``r = H s`` into declared ``f64`` vars."""
    v_lx = v("c_lx", "f64") if lx is None else lx
    v_ly = v("c_ly", "f64") if ly is None else ly
    v_lz = v("c_lz", "f64") if lz is None else lz
    v_xy = v("c_xy", "f64") if xy is None else xy
    v_xz = v("c_xz", "f64") if xz is None else xz
    v_yz = v("c_yz", "f64") if yz is None else yz
    v_tri = v("c_is_tri", "i32") if is_tri is None else is_tri
    return [
        if_(
            eq(v_tri, c_i32(0)),
            [
                set_(out_rx, mul(v_lx, sx)),
                set_(out_ry, mul(v_ly, sy)),
                set_(out_rz, mul(v_lz, sz)),
            ],
            [
                set_(out_rx, add(add(mul(v_lx, sx), mul(v_xy, sy)), mul(v_xz, sz))),
                set_(out_ry, add(mul(v_ly, sy), mul(v_yz, sz))),
                set_(out_rz, mul(v_lz, sz)),
            ],
        )
    ]


def emit_wrap_point(x_var: str, y_var: str, z_var: str, pfx: str = "wp") -> list[Stmt]:
    """Wrap mutable ``f64`` point ``(x_var, y_var, z_var)`` into primary cell."""
    vx, vy, vz = v(x_var, "f64"), v(y_var, "f64"), v(z_var, "f64")
    sx, sy, sz = f"{pfx}_sx", f"{pfx}_sy", f"{pfx}_sz"
    rx, ry, rz = f"{pfx}_rx", f"{pfx}_ry", f"{pfx}_rz"
    ortho_body: list[Stmt] = [
        if_(
            land(ne(v("c_pbc0", "i32"), c_i32(0)), gt(v("c_lx", "f64"), c_f64(0.0))),
            [
                set_(
                    x_var,
                    mul(
                        v("c_lx", "f64"),
                        call(
                            "floor",
                            mul(sub(vx, v("c_lo0", "f64")), v("c_inv_lx", "f64")),
                        ),
                    ),
                    "-=",
                ),
                if_(
                    ge(vx, add(v("c_lo0", "f64"), v("c_lx", "f64"))),
                    [set_(x_var, v("c_lx", "f64"), "-=")],
                ),
            ],
        ),
        if_(
            land(ne(v("c_pbc1", "i32"), c_i32(0)), gt(v("c_ly", "f64"), c_f64(0.0))),
            [
                set_(
                    y_var,
                    mul(
                        v("c_ly", "f64"),
                        call(
                            "floor",
                            mul(sub(vy, v("c_lo1", "f64")), v("c_inv_ly", "f64")),
                        ),
                    ),
                    "-=",
                ),
                if_(
                    ge(vy, add(v("c_lo1", "f64"), v("c_ly", "f64"))),
                    [set_(y_var, v("c_ly", "f64"), "-=")],
                ),
            ],
        ),
        if_(
            land(ne(v("c_pbc2", "i32"), c_i32(0)), gt(v("c_lz", "f64"), c_f64(0.0))),
            [
                set_(
                    z_var,
                    mul(
                        v("c_lz", "f64"),
                        call(
                            "floor",
                            mul(sub(vz, v("c_lo2", "f64")), v("c_inv_lz", "f64")),
                        ),
                    ),
                    "-=",
                ),
                if_(
                    ge(vz, add(v("c_lo2", "f64"), v("c_lz", "f64"))),
                    [set_(z_var, v("c_lz", "f64"), "-=")],
                ),
            ],
        ),
    ]
    tri_body: list[Stmt] = [
        decl(sx, "f64", c_f64(0.0)),
        decl(sy, "f64", c_f64(0.0)),
        decl(sz, "f64", c_f64(0.0)),
        *emit_cart_to_frac(
            sub(vx, v("c_lo0", "f64")),
            sub(vy, v("c_lo1", "f64")),
            sub(vz, v("c_lo2", "f64")),
            sx,
            sy,
            sz,
        ),
        if_(
            ne(v("c_pbc0", "i32"), c_i32(0)),
            [
                set_(sx, call("floor", v(sx, "f64")), "-="),
                if_(ge(v(sx, "f64"), c_f64(1.0)), [set_(sx, c_f64(1.0), "-=")]),
            ],
        ),
        if_(
            ne(v("c_pbc1", "i32"), c_i32(0)),
            [
                set_(sy, call("floor", v(sy, "f64")), "-="),
                if_(ge(v(sy, "f64"), c_f64(1.0)), [set_(sy, c_f64(1.0), "-=")]),
            ],
        ),
        if_(
            ne(v("c_pbc2", "i32"), c_i32(0)),
            [
                set_(sz, call("floor", v(sz, "f64")), "-="),
                if_(ge(v(sz, "f64"), c_f64(1.0)), [set_(sz, c_f64(1.0), "-=")]),
            ],
        ),
        decl(rx, "f64", c_f64(0.0)),
        decl(ry, "f64", c_f64(0.0)),
        decl(rz, "f64", c_f64(0.0)),
        *emit_frac_to_cart(v(sx, "f64"), v(sy, "f64"), v(sz, "f64"), rx, ry, rz),
        set_(x_var, add(v("c_lo0", "f64"), v(rx, "f64"))),
        set_(y_var, add(v("c_lo1", "f64"), v(ry, "f64"))),
        set_(z_var, add(v("c_lo2", "f64"), v(rz, "f64"))),
    ]
    return [if_(eq(v("c_is_tri", "i32"), c_i32(0)), ortho_body, tri_body)]


def emit_mic_delta(
    ax: Expr,
    ay: Expr,
    az: Expr,
    bx: Expr,
    by: Expr,
    bz: Expr,
    out_dx: str,
    out_dy: str,
    out_dz: str,
    pfx: str = "mic",
) -> list[Stmt]:
    """Compute exact minimum-image displacement ``dr = b - a`` into declared ``f64`` vars."""
    vdx, vdy, vdz = v(out_dx, "f64"), v(out_dy, "f64"), v(out_dz, "f64")
    sx, sy, sz = f"{pfx}_sx", f"{pfx}_sy", f"{pfx}_sz"
    best_r2 = f"{pfx}_br2"
    ix_lim, iy_lim, iz_lim = f"{pfx}_ixl", f"{pfx}_iyl", f"{pfx}_izl"
    imp = f"{pfx}_imp"
    cx, cy, cz = f"{pfx}_cx", f"{pfx}_cy", f"{pfx}_cz"
    iz_v, iy_v, ix_v = f"{pfx}_iz", f"{pfx}_iy", f"{pfx}_ix"
    tz, ty = f"{pfx}_tz", f"{pfx}_ty"
    cand_x, cand_y, cand_z = f"{pfx}_kx", f"{pfx}_ky", f"{pfx}_kz"
    yz2, r2 = f"{pfx}_yz2", f"{pfx}_r2"

    ortho_body: list[Stmt] = [
        if_(
            land(ne(v("c_pbc0", "i32"), c_i32(0)), gt(v("c_lx", "f64"), c_f64(0.0))),
            [
                set_(
                    out_dx,
                    mul(
                        v("c_lx", "f64"), call("round", mul(vdx, v("c_inv_lx", "f64")))
                    ),
                    "-=",
                )
            ],
        ),
        if_(
            land(ne(v("c_pbc1", "i32"), c_i32(0)), gt(v("c_ly", "f64"), c_f64(0.0))),
            [
                set_(
                    out_dy,
                    mul(
                        v("c_ly", "f64"), call("round", mul(vdy, v("c_inv_ly", "f64")))
                    ),
                    "-=",
                )
            ],
        ),
        if_(
            land(ne(v("c_pbc2", "i32"), c_i32(0)), gt(v("c_lz", "f64"), c_f64(0.0))),
            [
                set_(
                    out_dz,
                    mul(
                        v("c_lz", "f64"), call("round", mul(vdz, v("c_inv_lz", "f64")))
                    ),
                    "-=",
                )
            ],
        ),
    ]

    tri_body: list[Stmt] = [
        decl(sx, "f64", c_f64(0.0)),
        decl(sy, "f64", c_f64(0.0)),
        decl(sz, "f64", c_f64(0.0)),
        *emit_cart_to_frac(vdx, vdy, vdz, sx, sy, sz),
        if_(
            ne(v("c_pbc0", "i32"), c_i32(0)),
            [set_(sx, call("round", v(sx, "f64")), "-=")],
        ),
        if_(
            ne(v("c_pbc1", "i32"), c_i32(0)),
            [set_(sy, call("round", v(sy, "f64")), "-=")],
        ),
        if_(
            ne(v("c_pbc2", "i32"), c_i32(0)),
            [set_(sz, call("round", v(sz, "f64")), "-=")],
        ),
        *emit_frac_to_cart(
            v(sx, "f64"), v(sy, "f64"), v(sz, "f64"), out_dx, out_dy, out_dz
        ),
        decl(best_r2, "f64", add(add(mul(vdx, vdx), mul(vdy, vdy)), mul(vdz, vdz))),
        if_(
            ge(v(best_r2, "f64"), v("c_r_vor_sq", "f64")),
            [
                let(ix_lim, sel(ne(v("c_pbc0", "i32"), c_i32(0)), c_i32(1), c_i32(0))),
                let(iy_lim, sel(ne(v("c_pbc1", "i32"), c_i32(0)), c_i32(1), c_i32(0))),
                let(iz_lim, sel(ne(v("c_pbc2", "i32"), c_i32(0)), c_i32(1), c_i32(0))),
                for_(
                    f"{pfx}_pass",
                    c_i32(0),
                    c_i32(2),
                    [
                        decl(imp, "bool", c_bool(False)),
                        let(cx, vdx),
                        let(cy, vdy),
                        let(cz, vdz),
                        for_(
                            iz_v,
                            neg(v(iz_lim, "i32")),
                            add(v(iz_lim, "i32"), c_i32(1)),
                            [
                                let(tz, cast(v(iz_v, "i32"), "f64")),
                                for_(
                                    iy_v,
                                    neg(v(iy_lim, "i32")),
                                    add(v(iy_lim, "i32"), c_i32(1)),
                                    [
                                        let(ty, cast(v(iy_v, "i32"), "f64")),
                                        let(
                                            cand_y,
                                            add(
                                                add(
                                                    v(cy, "f64"),
                                                    mul(v(ty, "f64"), v("c_ly", "f64")),
                                                ),
                                                mul(v(tz, "f64"), v("c_yz", "f64")),
                                            ),
                                        ),
                                        let(
                                            cand_z,
                                            add(
                                                v(cz, "f64"),
                                                mul(v(tz, "f64"), v("c_lz", "f64")),
                                            ),
                                        ),
                                        let(
                                            yz2,
                                            add(
                                                mul(v(cand_y, "f64"), v(cand_y, "f64")),
                                                mul(v(cand_z, "f64"), v(cand_z, "f64")),
                                            ),
                                        ),
                                        if_(
                                            lt(v(yz2, "f64"), v(best_r2, "f64")),
                                            [
                                                for_(
                                                    ix_v,
                                                    neg(v(ix_lim, "i32")),
                                                    add(v(ix_lim, "i32"), c_i32(1)),
                                                    [
                                                        if_(
                                                            lor(
                                                                lor(
                                                                    ne(
                                                                        v(ix_v, "i32"),
                                                                        c_i32(0),
                                                                    ),
                                                                    ne(
                                                                        v(iy_v, "i32"),
                                                                        c_i32(0),
                                                                    ),
                                                                ),
                                                                ne(
                                                                    v(iz_v, "i32"),
                                                                    c_i32(0),
                                                                ),
                                                            ),
                                                            [
                                                                let(
                                                                    cand_x,
                                                                    add(
                                                                        add(
                                                                            add(
                                                                                v(
                                                                                    cx,
                                                                                    "f64",
                                                                                ),
                                                                                mul(
                                                                                    cast(
                                                                                        v(
                                                                                            ix_v,
                                                                                            "i32",
                                                                                        ),
                                                                                        "f64",
                                                                                    ),
                                                                                    v(
                                                                                        "c_lx",
                                                                                        "f64",
                                                                                    ),
                                                                                ),
                                                                            ),
                                                                            mul(
                                                                                v(
                                                                                    ty,
                                                                                    "f64",
                                                                                ),
                                                                                v(
                                                                                    "c_xy",
                                                                                    "f64",
                                                                                ),
                                                                            ),
                                                                        ),
                                                                        mul(
                                                                            v(
                                                                                tz,
                                                                                "f64",
                                                                            ),
                                                                            v(
                                                                                "c_xz",
                                                                                "f64",
                                                                            ),
                                                                        ),
                                                                    ),
                                                                ),
                                                                let(
                                                                    r2,
                                                                    add(
                                                                        mul(
                                                                            v(
                                                                                cand_x,
                                                                                "f64",
                                                                            ),
                                                                            v(
                                                                                cand_x,
                                                                                "f64",
                                                                            ),
                                                                        ),
                                                                        v(yz2, "f64"),
                                                                    ),
                                                                ),
                                                                if_(
                                                                    lt(
                                                                        v(r2, "f64"),
                                                                        sub(
                                                                            v(
                                                                                best_r2,
                                                                                "f64",
                                                                            ),
                                                                            c_f64(
                                                                                1e-14
                                                                            ),
                                                                        ),
                                                                    ),
                                                                    [
                                                                        set_(
                                                                            best_r2,
                                                                            v(
                                                                                r2,
                                                                                "f64",
                                                                            ),
                                                                        ),
                                                                        set_(
                                                                            out_dx,
                                                                            v(
                                                                                cand_x,
                                                                                "f64",
                                                                            ),
                                                                        ),
                                                                        set_(
                                                                            out_dy,
                                                                            v(
                                                                                cand_y,
                                                                                "f64",
                                                                            ),
                                                                        ),
                                                                        set_(
                                                                            out_dz,
                                                                            v(
                                                                                cand_z,
                                                                                "f64",
                                                                            ),
                                                                        ),
                                                                        set_(
                                                                            imp,
                                                                            c_bool(
                                                                                True
                                                                            ),
                                                                        ),
                                                                    ],
                                                                ),
                                                            ],
                                                        )
                                                    ],
                                                )
                                            ],
                                        ),
                                    ],
                                ),
                            ],
                        ),
                        if_(lnot(v(imp, "bool")), [brk()]),
                    ],
                ),
            ],
        ),
    ]

    return [
        set_(out_dx, sub(bx, ax)),
        set_(out_dy, sub(by, ay)),
        set_(out_dz, sub(bz, az)),
        if_(eq(v("c_is_tri", "i32"), c_i32(0)), ortho_body, tri_body),
    ]


def aabb_dist2_expr(
    a0x: Expr,
    a0y: Expr,
    a0z: Expr,
    a1x: Expr,
    a1y: Expr,
    a1z: Expr,
    b0x: Expr,
    b0y: Expr,
    b0z: Expr,
    b1x: Expr,
    b1y: Expr,
    b1z: Expr,
) -> Expr:
    """Squared minimum distance between two FP32 axis-aligned bounding boxes."""
    dx = call("max", c_f32(0.0), call("max", sub(a0x, b1x), sub(b0x, a1x)))
    dy = call("max", c_f32(0.0), call("max", sub(a0y, b1y), sub(b0y, a1y)))
    dz = call("max", c_f32(0.0), call("max", sub(a0z, b1z), sub(b0z, a1z)))
    return fma(dx, dx, fma(dy, dy, mul(dz, dz)))


def image_in_slab_expr(u: Expr, length: Expr, shift: Expr, r_pad: Expr) -> Expr:
    """Check whether periodic image ``shift`` overlaps slab ``[0, r_pad)``."""
    pos_cond = lt(add(u, mul(cast(sub(shift, c_i32(1)), "f64"), length)), r_pad)
    neg_cond = lt(
        add(sub(length, u), mul(cast(sub(neg(shift), c_i32(1)), "f64"), length)),
        r_pad,
    )
    return lor(
        eq(shift, c_i32(0)),
        sel(gt(shift, c_i32(0)), pos_cond, neg_cond, "bool"),
    )


def emit_splitmix64_u01(x_init: Expr, out_u01: str, pfx: str) -> list[Stmt]:
    """Emit SplitMix64 hash + uniform ``(0, 1)`` FP64 sample into ``Let(out_u01)``."""
    z0, z1, z2, z3 = f"{pfx}_z0", f"{pfx}_z1", f"{pfx}_z2", f"{pfx}_z3"
    return [
        let(z0, add(x_init, c_u64(0x9E3779B97F4A7C15))),
        let(
            z1,
            mul(
                bit_xor(v(z0, "u64"), shr(v(z0, "u64"), c_u64(30))),
                c_u64(0xBF58476D1CE4E5B9),
            ),
        ),
        let(
            z2,
            mul(
                bit_xor(v(z1, "u64"), shr(v(z1, "u64"), c_u64(27))),
                c_u64(0x94D049BB133111EB),
            ),
        ),
        let(z3, bit_xor(v(z2, "u64"), shr(v(z2, "u64"), c_u64(31)))),
        let(
            out_u01,
            mul(
                add(cast(shr(v(z3, "u64"), c_u64(11)), "f64"), c_f64(0.5)),
                c_f64(1.0 / 9007199254740992.0),
            ),
        ),
    ]
