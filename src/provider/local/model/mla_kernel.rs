//! The latent attention of a `mistral4` layer (and of the EAGLE drafter's
//! layers) on the GPU around its matrix-vector products: three launches
//! where the tensor operations of the norms, the rotations, the per-head
//! absorption products, the concatenations and the cache write were about
//! twenty.
//!
//! The layer's input goes through one stacked projection `[q_a | kv_a]`
//! (see `gpu`'s `Weights::mla`), then:
//!
//! - [`mla_prep`]: per row, the RMS norm of the `q_a` part (`q_lora`
//!   values, `attn_q_a_norm`) for the query up-projection, and the row the
//!   layer caches: the latent `c` (`kv_lora` values, normed with
//!   `attn_kv_a_norm`) and the rotary key (`rot` values, rotated), written
//!   into pool row `dest[r]` or, for a call without one, into a `[rows,
//!   kv_lora + rot]` tensor;
//! - [`mla_query`]: per row and head of the up-projected query `[nope |
//!   rot]`, the query against the cached row: `q_nope . k_b` (the key
//!   up-projection absorbed into the latent space) beside the rotated `rot`
//!   part, times the row's Llama 4 query scale, `[rows, n_head, kv_lora +
//!   rot]`;
//! - [`mla_out`]: per row and head of the attended latent, the head's value
//!   `latent . v_b`, `[rows, n_head * v_head]`, the output projection's
//!   input.
//!
//! The expressions are the tensor operations' (`rms`, `rope`, the batched
//! products); the sums of squares meet in a shared-memory tree of fixed
//! shape and the products sum in index order, so a row's result does not
//! depend on the other rows and agrees with the tensor operations to float
//! rounding.
//!
//! The kernels are written in safe Rust (`#[cube(launch)]` with the checked
//! `launch`) and reach the backend through burn's `backend_extension`, like
//! [`norm_kernel`](super::norm_kernel).

#![allow(
    clippy::eq_op,
    clippy::assign_op_pattern,
    clippy::collapsible_if,
    clippy::manual_div_ceil,
    clippy::too_many_arguments
)]

use burn::backend::fusion::custom::TensorSpec;
use burn::backend::{backend_extension, tensor::FloatTensor, tensor::IntTensor};
use burn::cubecl::CubeDim;
use burn::cubecl::prelude::*;
use burn::tensor::Shape;
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::{CubeBackend, tensor::CubeTensor};

use super::gpu::f32_tensor;

/// Most units of a cube: the widest of `q_lora`, `kv_lora + rot`, a query
/// head and `v_head` a launch takes.
pub(crate) const MAX_UNITS: usize = 1024;

/// The shape of one latent-attention layer's calls.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MlaCall {
    pub(crate) rows: usize,
    pub(crate) n_head: usize,
    pub(crate) q_lora: usize,
    pub(crate) kv_lora: usize,
    pub(crate) nope: usize,
    pub(crate) rot: usize,
    pub(crate) v_head: usize,
    pub(crate) eps: f32,
    /// NEOX rotation pairs (element `i` with `i + rot / 2`), else adjacent
    /// ones.
    pub(crate) neox: bool,
    /// [`mla_prep`] writes the cached rows into the pool rows `dest`, else
    /// into a tensor of its own.
    pub(crate) to_pool: bool,
    /// [`mla_query`] scales each row by `q_scale`.
    pub(crate) q_scale: bool,
}

impl MlaCall {
    /// Floats of a cached row.
    fn row(&self) -> usize {
        self.kv_lora + self.rot
    }

    /// Whether every width fits a cube.
    pub(crate) fn fits(&self) -> bool {
        [
            self.q_lora,
            self.row(),
            self.nope + self.rot,
            self.v_head,
            self.kv_lora,
        ]
        .iter()
        .all(|&w| w <= MAX_UNITS)
            && self.rot.is_multiple_of(2)
    }
}

/// `x` rotated as element `u` of a `rot`-wide part staged in `buf` from
/// `at`, by row `r` of `cos` and `sin` (`rot / 2` values per row).
#[cube]
fn rotate(
    buf: &Shared<[f32]>,
    at: usize,
    u: usize,
    r: usize,
    cos: &Tensor<f32>,
    sin: &Tensor<f32>,
    #[comptime] rot: usize,
    #[comptime] neox: bool,
) -> f32 {
    let half = comptime![rot / 2];
    let c0 = r * half;
    // The element and its partner, and which of the pair it is.
    let mut first = (u & 1usize) == 0usize;
    let mut p = u / 2usize;
    let mut a = at + u;
    let mut b = at + u + 1usize;
    if comptime![neox] {
        first = u < half;
        p = u;
        b = at + u + half;
        if !first {
            p = u - half;
            a = at + p;
            b = at + u;
        }
    } else if !first {
        a = at + u - 1usize;
        b = at + u;
    }
    let mut x = buf[a] * sin[c0 + p] + buf[b] * cos[c0 + p];
    if first {
        x = buf[a] * cos[c0 + p] - buf[b] * sin[c0 + p];
    }
    x
}

/// Cube `(0, r)`: `cq[r] = rms(y[r, ..q_lora]) * q_norm`; cube `(1, r)`:
/// the cached row `[rms(y[r, q_lora..q_lora + kv_lora]) * kv_norm |
/// rope(y[r, q_lora + kv_lora..])]` into pool row `dest[r]` (with
/// `to_pool`) or row `r` of `rows_out`. `y` rows are `y_row` apart.
#[cube(launch)]
fn mla_prep_kernel(
    y: &Tensor<f32>,
    q_norm: &Tensor<f32>,
    kv_norm: &Tensor<f32>,
    cos: &Tensor<f32>,
    sin: &Tensor<f32>,
    dest: &Tensor<u32>,
    cq: &mut Tensor<f32>,
    out: &mut Tensor<f32>,
    y_row: u32,
    eps: f32,
    #[comptime] q_lora: usize,
    #[comptime] kv_lora: usize,
    #[comptime] rot: usize,
    #[comptime] neox: bool,
    #[comptime] to_pool: bool,
    #[comptime] units: usize,
    #[comptime] steps: usize,
) {
    let c = CUBE_POS_X as usize;
    let r = CUBE_POS_Y as usize;
    let u = UNIT_POS_X as usize;
    let width = comptime![kv_lora + rot];
    let y0 = r * usize::cast_from(y_row);
    let zero = eps - eps;
    let mut red = Shared::<[f32]>::new_slice(units);
    let mut buf = Shared::<[f32]>::new_slice(units);
    let mut x = zero;
    // The query part, or the latent part then the rotary key.
    let mut n = (u - u) + comptime![kv_lora];
    if c == 0usize {
        n = (u - u) + comptime![q_lora];
        if u < comptime![q_lora] {
            x = y[y0 + u];
        }
    } else if u < width {
        x = y[y0 + comptime![q_lora] + u];
    }
    let mut part = zero;
    if u < n {
        part = x * x;
    }
    red[u] = part;
    buf[u] = x;
    sync_cube();
    let mut s = (u - u) + units / 2usize;
    for _ in 0..steps {
        if u < s {
            red[u] = red[u] + red[u + s];
        }
        sync_cube();
        s = s / 2usize;
    }
    let inv = 1.0f32 / (red[0] / f32::cast_from(n) + eps).sqrt();
    if c == 0usize {
        if u < comptime![q_lora] {
            cq[r * comptime![q_lora] + u] = x * inv * q_norm[u];
        }
    } else if u < width {
        let mut v = x * inv;
        if u < comptime![kv_lora] {
            v = v * kv_norm[u];
        } else {
            v = rotate(
                &buf,
                comptime![kv_lora],
                u - comptime![kv_lora],
                r,
                cos,
                sin,
                rot,
                neox,
            );
        }
        if comptime![to_pool] {
            out[usize::cast_from(dest[r]) * width + u] = v;
        } else {
            out[r * width + u] = v;
        }
    }
}

/// Cube `(h, r)`: query head `h` of row `r` of `q`
/// (`[rows, n_head * (nope + rot)]`) against the cached rows,
/// `out[r, h] = [q_nope . k_b[h] | rope(q_rot)] * q_scale[r]`
/// (`k_b` `[n_head, nope, kv_lora]`).
#[cube(launch)]
fn mla_query_kernel(
    q: &Tensor<f32>,
    k_b: &Tensor<f32>,
    cos: &Tensor<f32>,
    sin: &Tensor<f32>,
    q_scale: &Tensor<f32>,
    out: &mut Tensor<f32>,
    n_head: u32,
    #[comptime] nope: usize,
    #[comptime] rot: usize,
    #[comptime] kv_lora: usize,
    #[comptime] neox: bool,
    #[comptime] has_q_scale: bool,
    #[comptime] units: usize,
) {
    let h = CUBE_POS_X as usize;
    let r = CUBE_POS_Y as usize;
    let u = UNIT_POS_X as usize;
    let head = comptime![nope + rot];
    let width = comptime![kv_lora + rot];
    let nh = usize::cast_from(n_head);
    let mut buf = Shared::<[f32]>::new_slice(units);
    let mut x = f32::cast_from(u - u);
    if u < head {
        x = q[(r * nh + h) * head + u];
    }
    buf[u] = x;
    sync_cube();
    if u < width {
        let mut v = f32::cast_from(u - u);
        if u < comptime![kv_lora] {
            let kb = h * comptime![nope * kv_lora] + u;
            for i in 0..comptime![nope] {
                v += buf[i] * k_b[kb + i * comptime![kv_lora]];
            }
        } else {
            v = rotate(
                &buf,
                comptime![nope],
                u - comptime![kv_lora],
                r,
                cos,
                sin,
                rot,
                neox,
            );
        }
        if comptime![has_q_scale] {
            v = v * q_scale[r];
        }
        out[(r * nh + h) * width + u] = v;
    }
}

/// Cube `(h, r)`: head `h` of row `r` of the attended latent `att` (`[rows,
/// n_head, kv_lora]`) through `v_b[h]` (`[n_head, kv_lora, v_head]`) into
/// `out[r, h * v_head..]`.
#[cube(launch)]
fn mla_out_kernel(
    att: &Tensor<f32>,
    v_b: &Tensor<f32>,
    out: &mut Tensor<f32>,
    n_head: u32,
    #[comptime] kv_lora: usize,
    #[comptime] v_head: usize,
    #[comptime] units: usize,
) {
    let h = CUBE_POS_X as usize;
    let r = CUBE_POS_Y as usize;
    let u = UNIT_POS_X as usize;
    let nh = usize::cast_from(n_head);
    let mut buf = Shared::<[f32]>::new_slice(units);
    let mut x = f32::cast_from(u - u);
    if u < comptime![kv_lora] {
        x = att[(r * nh + h) * comptime![kv_lora] + u];
    }
    buf[u] = x;
    sync_cube();
    if u < comptime![v_head] {
        let vb = h * comptime![kv_lora * v_head] + u;
        let mut v = f32::cast_from(u - u);
        for c in 0..comptime![kv_lora] {
            v += buf[c] * v_b[vb + c * comptime![v_head]];
        }
        out[(r * nh + h) * comptime![v_head] + u] = v;
    }
}

// --------------------------------------------------------------- extension

/// The latent-attention kernels (see the module docs).
#[backend_extension(Cube, Fusion: cfg(feature = "provider-local-gpu"))]
pub trait MlaKernels: burn::backend::Backend {
    /// The normed `q_a` rows `[rows, q_lora]` and the cached rows: `pool`
    /// with them written into its rows `dest` (in place when nothing else
    /// holds it), or `[rows, kv_lora + rot]` without `to_pool`.
    #[fusion(meta = |y, _q_norm, _kv_norm, _cos, _sin, pool, _dest, call| (
        TensorSpec::new(Shape::new([call.rows, call.q_lora]), y.dtype),
        if call.to_pool {
            pool.clone()
        } else {
            TensorSpec::new(Shape::new([call.rows, call.kv_lora + call.rot]), y.dtype)
        },
    ))]
    fn mla_prep(
        y: FloatTensor<Self>,
        q_norm: FloatTensor<Self>,
        kv_norm: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
        pool: FloatTensor<Self>,
        dest: IntTensor<Self>,
        call: MlaCall,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    /// The query rows against the cached rows, `[rows, n_head, kv_lora +
    /// rot]`.
    #[fusion(dtype = q, shape = Shape::new([call.rows, call.n_head, call.kv_lora + call.rot]))]
    fn mla_query(
        q: FloatTensor<Self>,
        k_b: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
        q_scale: FloatTensor<Self>,
        call: MlaCall,
    ) -> FloatTensor<Self>;

    /// The heads' values of the attended latent, `[rows, n_head * v_head]`.
    #[fusion(dtype = att, shape = Shape::new([call.rows, call.n_head * call.v_head]))]
    fn mla_out(att: FloatTensor<Self>, v_b: FloatTensor<Self>, call: MlaCall) -> FloatTensor<Self>;
}

/// `x` as is when its rows are unit-stride, else a contiguous copy; and
/// its row stride.
fn rows_of(x: CubeTensor) -> (CubeTensor, usize) {
    let strides = x.meta.strides();
    if strides.len() == 2 && strides[1] == 1 {
        let s = strides[0];
        (x, s)
    } else {
        let x = into_contiguous(x);
        let s = x.meta.shape()[1];
        (x, s)
    }
}

/// Units of a cube over `width` elements: a power of two.
fn units(width: usize) -> usize {
    width.next_power_of_two().max(32)
}

impl MlaKernels for CubeBackend {
    fn mla_prep(
        y: CubeTensor,
        q_norm: CubeTensor,
        kv_norm: CubeTensor,
        cos: CubeTensor,
        sin: CubeTensor,
        pool: CubeTensor,
        dest: CubeTensor,
        call: MlaCall,
    ) -> (CubeTensor, CubeTensor) {
        let (y, y_row) = rows_of(y);
        let [q_norm, kv_norm, cos, sin, dest] =
            [q_norm, kv_norm, cos, sin, dest].map(into_contiguous);
        let cq = f32_tensor(&y, Shape::new([call.rows, call.q_lora]));
        // In place when nothing else holds a contiguous pool (the kernel
        // writes row `dest[r]` at `dest[r] * width`), else into a copy.
        let out = if call.to_pool {
            let pool = into_contiguous(pool);
            if pool.can_mut() { pool } else { pool.copy() }
        } else {
            f32_tensor(&y, Shape::new([call.rows, call.row()]))
        };
        let units = units(call.q_lora.max(call.row()));
        let client = y.client.clone();
        mla_prep_kernel::launch(
            &client,
            CubeCount::Static(2, call.rows as u32, 1),
            CubeDim::new_1d(units as u32),
            y.into_tensor_arg(),
            q_norm.into_tensor_arg(),
            kv_norm.into_tensor_arg(),
            cos.into_tensor_arg(),
            sin.into_tensor_arg(),
            dest.into_tensor_arg(),
            cq.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            y_row as u32,
            call.eps,
            call.q_lora,
            call.kv_lora,
            call.rot,
            call.neox,
            call.to_pool,
            units,
            units.trailing_zeros() as usize,
        );
        (cq, out)
    }

    fn mla_query(
        q: CubeTensor,
        k_b: CubeTensor,
        cos: CubeTensor,
        sin: CubeTensor,
        q_scale: CubeTensor,
        call: MlaCall,
    ) -> CubeTensor {
        let [q, k_b, cos, sin, q_scale] = [q, k_b, cos, sin, q_scale].map(into_contiguous);
        let out = f32_tensor(&q, Shape::new([call.rows, call.n_head, call.row()]));
        let units = units((call.nope + call.rot).max(call.row()));
        let client = q.client.clone();
        mla_query_kernel::launch(
            &client,
            CubeCount::Static(call.n_head as u32, call.rows as u32, 1),
            CubeDim::new_1d(units as u32),
            q.into_tensor_arg(),
            k_b.into_tensor_arg(),
            cos.into_tensor_arg(),
            sin.into_tensor_arg(),
            q_scale.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            call.n_head as u32,
            call.nope,
            call.rot,
            call.kv_lora,
            call.neox,
            call.q_scale,
            units,
        );
        out
    }

    fn mla_out(att: CubeTensor, v_b: CubeTensor, call: MlaCall) -> CubeTensor {
        let [att, v_b] = [att, v_b].map(into_contiguous);
        let out = f32_tensor(&att, Shape::new([call.rows, call.n_head * call.v_head]));
        let units = units(call.kv_lora.max(call.v_head));
        let client = att.client.clone();
        mla_out_kernel::launch(
            &client,
            CubeCount::Static(call.n_head as u32, call.rows as u32, 1),
            CubeDim::new_1d(units as u32),
            att.into_tensor_arg(),
            v_b.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            call.n_head as u32,
            call.kv_lora,
            call.v_head,
            units,
        );
        out
    }
}

// ---------------------------------------------------------- tensor wrapper

use burn::backend::Dispatch;
use burn::tensor::{Int, Tensor as BTensor};

/// [`MlaKernels::mla_prep`] on tensors: `y` `[rows, q_lora + kv_lora +
/// rot]` (the stacked `[q_a | kv_a]` projection), the norm weights, the
/// RoPE rows `[1, 1, rows, rot / 2]` and the pool `[n_blocks, 1, 16,
/// kv_lora + rot]` with the pool rows `dest` (any tensors without
/// `to_pool`). Returns the normed `q_a` rows and the pool, or the cached
/// rows `[rows, kv_lora + rot]`.
pub(crate) fn mla_prep<const P: usize>(
    y: BTensor<2>,
    q_norm: BTensor<1>,
    kv_norm: BTensor<1>,
    rope: (BTensor<4>, BTensor<4>),
    pool: BTensor<P>,
    dest: BTensor<1, Int>,
    call: &MlaCall,
) -> (BTensor<2>, BTensor<P>) {
    assert!(call.fits(), "latent attention widths {call:?}");
    let (cq, out) = <Dispatch as MlaKernels>::mla_prep(
        y.into_dispatch(),
        q_norm.into_dispatch(),
        kv_norm.into_dispatch(),
        rope.0.into_dispatch(),
        rope.1.into_dispatch(),
        pool.into_dispatch(),
        dest.into_dispatch(),
        *call,
    );
    (BTensor::from_dispatch(cq), BTensor::from_dispatch(out))
}

/// [`MlaKernels::mla_query`] on tensors: `q` `[rows, n_head * (nope +
/// rot)]`, `k_b` `[n_head, nope, kv_lora]`, the RoPE rows and the per-row
/// query scale `[rows]` (any tensor without [`MlaCall::q_scale`]).
pub(crate) fn mla_query(
    q: BTensor<2>,
    k_b: BTensor<3>,
    rope: (BTensor<4>, BTensor<4>),
    q_scale: BTensor<1>,
    call: &MlaCall,
) -> BTensor<3> {
    assert!(call.fits(), "latent attention widths {call:?}");
    BTensor::from_dispatch(<Dispatch as MlaKernels>::mla_query(
        q.into_dispatch(),
        k_b.into_dispatch(),
        rope.0.into_dispatch(),
        rope.1.into_dispatch(),
        q_scale.into_dispatch(),
        *call,
    ))
}

/// [`MlaKernels::mla_out`] on tensors: `att` `[rows, n_head, kv_lora]`,
/// `v_b` `[n_head, kv_lora, v_head]`.
pub(crate) fn mla_out(att: BTensor<3>, v_b: BTensor<3>, call: &MlaCall) -> BTensor<2> {
    assert!(call.fits(), "latent attention widths {call:?}");
    BTensor::from_dispatch(<Dispatch as MlaKernels>::mla_out(
        att.into_dispatch(),
        v_b.into_dispatch(),
        *call,
    ))
}
