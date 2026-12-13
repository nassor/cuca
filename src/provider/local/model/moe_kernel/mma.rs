//! Matrix-core kernels of a prefill: the quantized matrix products of a pass
//! of more than `GEMV_ROWS` rows (see `gpu`), where the matrix-vector kernels
//! of [`super`] would read every weight once per row.
//!
//! One kernel ([`qmm_kernel`]) serves the dense weights and the experts of a
//! resident pool. A cube owns a `bm x bn` tile of the output (`bm` activation
//! rows, `bn` weight rows) and walks the shared dimension [`TK`] values at a
//! time:
//!
//! 1. the tile's activation rows come from [`prep_kernel`]'s copy of the
//!    input (one launch per product): each row times the power of two that
//!    puts its largest magnitude in `[2^13, 2^14)`, rounded to f16, so that
//!    no value overflows and small ones stay clear of f16's subnormals (the
//!    product is multiplied back, exactly); the cube reads it as vectors of
//!    [`AV`] values;
//! 2. each thread decodes a 32-value run of the weight's file blocks (a whole
//!    Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL or MXFP4 block, or one 32-value
//!    run of a Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K or IQ4_XS super-block, with
//!    the decoders' own f32 expressions; [`supports`] lists the formats)
//!    into a transposed tile,
//!    the threads of consecutive rows reading consecutive words of the
//!    block-major layout;
//! 3. the cube's planes multiply the tiles in 16x16x16 steps on the device's
//!    matrix cores (cooperative matrices on Vulkan, WMMA on HIP): f16
//!    operands, f32 accumulators, `fm x fnn` fragments per plane ([`Tile`]).
//!
//! The weight is never stored dequantized: each cube decodes the blocks of
//! its tile into shared memory and drops them. No load sits behind a branch
//! (rows past the matrix or the pass repeat its last row and are never
//! written), so the loads of a step are in flight together. A device without
//! f16 matrix cores runs the same kernel with f32 tiles and a multiply-add
//! loop in place of step 3 ([`MmaKernels`] picks per launch from the
//! device's reported matrix configurations).
//!
//! On matrix cores the operands are rounded to f16 (half a unit in the 11th
//! bit, about 0.05 %), so a prefill row differs from the f32 decode kernels
//! by that rounding. A row's result depends neither on the other rows of
//! the pass nor on the tile: each output element is its own sum over the
//! shared dimension in a fixed order, and a row keeps its place in its
//! 16-row fragments whatever the tile.
//!
//! The experts of a pass are grouped by expert first ([`MmaKernels::moe_group`],
//! each expert's pairs in ascending order): a cube computes rows of one
//! expert for up to `bm` of its pairs, so an expert's weights are read once
//! per tile of its pairs instead of once per pair. The gate/up product
//! writes `act(gate) * up` per pair, the down product the routing-weighted
//! result per pair into the scratch that [`super::MoeKernels::moe_sum`] adds
//! in pair order.

// The `#[cube]` kernels are Rust the CubeCL macro translates (see the notes in
// `super`).
#![allow(
    clippy::eq_op,
    clippy::assign_op_pattern,
    clippy::collapsible_if,
    clippy::manual_div_ceil,
    clippy::too_many_arguments
)]

use burn::backend::{backend_extension, tensor::FloatTensor, tensor::IntTensor};
use burn::cubecl::ir::{ElemType, FloatKind};
use burn::cubecl::prelude::*;
use burn::tensor::{DType, Shape};
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::ops::numeric::empty_device_contiguous_dtype;
use burn_cubecl::{CubeBackend, tensor::CubeTensor};
use half::f16;

use super::super::gpu::f32_tensor;
use super::native::{block_elems_of, byte_of, code, k4_scale_min, kv4, rbyte, rhalf, rword, sext8};
use super::{
    DenseCall, ExpertFormat, MoeCall, byte_at, glu, half_at, half_to_f32, mxfp4_scaled, mxfp4_value,
};

/// Values of the shared dimension per step: one decoded run (a 32-value
/// block or sub-block) per weight row.
const TK: usize = 32;

/// Shared-memory stride of an activation row of a tile: [`TK`] plus a pad
/// that spreads the rows of a fragment over the memory banks.
const SA: usize = TK + 8;

/// Activation values per vector load and shared-memory store.
const AV: usize = 4;

/// A vector of [`AV`] activation values.
type AVec<F> = Vector<F, Const<4>>;

/// Threads of a cube without matrix cores.
const FMA_THREADS: usize = 64;

/// Threads of a cube of [`group_kernel`].
const GROUP_THREADS: usize = 64;

/// [`qmm_kernel`]'s `mode` for `out[m] = w . x[m]` over the rows of a dense
/// weight.
const DENSE: u32 = 0;
/// [`qmm_kernel`]'s `mode` for `out[pair] = act(gate . x[token]) * (up .
/// x[token])` per expert.
const UP: u32 = 1;
/// [`qmm_kernel`]'s `mode` for `out[pair] = weight * (down . hidden[pair])`
/// per expert.
const DOWN: u32 = 2;

/// Whether the matrix-core kernels decode `format`: the 32-value legacy
/// blocks and the super-blocks whose 32-value runs read their own scales
/// (no grid lookups).
/// f32 weights (routers) keep their exact product.
pub(crate) fn supports(format: ExpertFormat) -> bool {
    matches!(
        format,
        ExpertFormat::Q4_0
            | ExpertFormat::Q4_1
            | ExpertFormat::Q5_0
            | ExpertFormat::Q5_1
            | ExpertFormat::Q8_0
            | ExpertFormat::Iq4Nl
            | ExpertFormat::Mxfp4
            | ExpertFormat::Q2K
            | ExpertFormat::Q3K
            | ExpertFormat::Q4K
            | ExpertFormat::Q5K
            | ExpertFormat::Q6K
            | ExpertFormat::Q8K
            | ExpertFormat::Iq4Xs
    )
}

// ---------------------------------------------------------------- kernels

/// Words of a run of the decoder loops of `format` (each word yields a fixed
/// set of the run's 32 values).
const fn run_words(format: u32) -> usize {
    if format == code::Q8_0
        || format == code::Q2_K
        || format == code::Q3_K
        || format == code::Q4_K
        || format == code::Q5_K
        || format == code::Q6_K
        || format == code::Q8_K
    {
        8
    } else {
        4
    }
}

/// Whether `format` looks its values up in `kvalues_iq4nl`.
const fn uses_kv4(format: u32) -> bool {
    format == code::IQ4_NL || format == code::IQ4_XS
}

/// Part `part` of `parts` of the values `32 * sub ..` (32 of them) of block
/// `block` of a matrix whose value words start at `base` (scales at `scl`,
/// Q4_1 minimums at `mns`; a super-block matrix has `nblk` blocks, stored
/// word-major) into `dst[at + e * step]` (`e` from 0 to 31): the part's share of the decoder's
/// word loop.
#[cube]
fn decode_run<F: Float>(
    pool: &Tensor<u32>,
    kvt: &Shared<[f32]>,
    base: usize,
    scl: usize,
    mns: usize,
    nblk: usize,
    block: usize,
    sub: usize,
    dst: &mut Shared<[F]>,
    at: usize,
    part: usize,
    #[comptime] parts: usize,
    #[comptime] step: usize,
    #[comptime] format: u32,
) {
    let per = comptime![run_words(format) / parts];
    let w0 = part * per;
    if comptime![format == code::Q8_0] {
        let d = half_at(pool, scl, block);
        #[unroll]
        for wi in 0..per {
            let w = w0 + wi;
            let word = pool[base + block * 8usize + w];
            #[unroll]
            for k in 0..4usize {
                let byte = byte_of(word, k);
                let q = i32::cast_from(byte & 0x7Fu32) - i32::cast_from(byte & 0x80u32);
                dst[at + (w * 4usize + k) * step] = F::cast_from(d * f32::cast_from(q));
            }
        }
    } else if comptime![format == code::MXFP4] {
        let e = byte_at(pool, scl, block);
        #[unroll]
        for wi in 0..per {
            let w = w0 + wi;
            let word = pool[base + block * 4usize + w];
            #[unroll]
            for k in 0..4usize {
                let byte = byte_of(word, k);
                let j = w * 4usize + k;
                dst[at + j * step] = F::cast_from(mxfp4_scaled(mxfp4_value(byte & 0xFu32), e));
                dst[at + (j + 16usize) * step] =
                    F::cast_from(mxfp4_scaled(mxfp4_value(byte >> 4u32), e));
            }
        }
    } else if comptime![format == code::Q4_0 || format == code::Q4_1 || format == code::IQ4_NL] {
        let d = half_at(pool, scl, block);
        let mut m = 0.0f32;
        if comptime![format == code::Q4_1] {
            m = half_at(pool, mns, block);
        }
        #[unroll]
        for wi in 0..per {
            let w = w0 + wi;
            let word = pool[base + block * 4usize + w];
            #[unroll]
            for k in 0..8usize {
                let q = (word >> (u32::cast_from(k) * 4u32)) & 0xFu32;
                let mut v = d * f32::cast_from(q) + m;
                if comptime![format == code::Q4_0] {
                    v = d * (f32::cast_from(q) - 8.0f32);
                } else if comptime![format == code::IQ4_NL] {
                    v = d * kvt[usize::cast_from(q)];
                }
                dst[at + (w * 8usize + k) * step] = F::cast_from(v);
            }
        }
    } else if comptime![format == code::Q4_K || format == code::Q5_K] {
        let i0 = base + block;
        let dm = pool[i0];
        let d = half_to_f32(dm & 0xFFFFu32);
        let dmin = half_to_f32(dm >> 16u32);
        let s = k4_scale_min(
            pool[i0 + nblk],
            pool[i0 + 2usize * nblk],
            pool[i0 + 3usize * nblk],
            sub,
        );
        let dl = d * f32::cast_from(s & 0xFFu32);
        let ml = dmin * f32::cast_from(s >> 8u32);
        let j = sub / 2usize;
        let shift = u32::cast_from(sub % 2usize) * 4u32;
        #[unroll]
        for wi in 0..per {
            let wd = w0 + wi;
            if comptime![format == code::Q4_K] {
                let q = pool[i0 + (4usize + 8usize * j + wd) * nblk];
                #[unroll]
                for k in 0..4usize {
                    let nib = (byte_of(q, k) >> shift) & 0xFu32;
                    dst[at + (4usize * wd + k) * step] =
                        F::cast_from(dl * f32::cast_from(nib) - ml);
                }
            } else {
                let q = pool[i0 + (12usize + 8usize * j + wd) * nblk];
                let h = pool[i0 + (4usize + wd) * nblk];
                #[unroll]
                for k in 0..4usize {
                    let nib = (byte_of(q, k) >> shift) & 0xFu32;
                    let bit = (byte_of(h, k) >> u32::cast_from(sub)) & 1u32;
                    dst[at + (4usize * wd + k) * step] =
                        F::cast_from(dl * f32::cast_from(nib + (bit << 4u32)) - ml);
                }
            }
        }
    } else if comptime![format == code::Q5_0 || format == code::Q5_1] {
        // `d` (and Q5_1's `m`), 32 high bits, then 16 bytes of nibbles:
        // byte `j` is element `j` low and element `j + 16` high.
        let i0 = base + block;
        let d = half_to_f32(rhalf(pool, i0, nblk, 0usize));
        let mut m = d - d;
        let mut qs = 2usize;
        if comptime![format == code::Q5_1] {
            m = half_to_f32(rhalf(pool, i0, nblk, 2usize));
            qs = 4usize;
        }
        let qh = rword(pool, i0, nblk, qs);
        #[unroll]
        for wi in 0..per {
            let w = w0 + wi;
            #[unroll]
            for k in 0..4usize {
                let j = 4usize * w + k;
                let q = rbyte(pool, i0, nblk, qs + 4usize + j);
                let ju = u32::cast_from(j);
                let lo = (q & 0xFu32) | (((qh >> ju) << 4u32) & 0x10u32);
                let hi = (q >> 4u32) | ((qh >> (ju + 12u32)) & 0x10u32);
                let mut v0 = (f32::cast_from(lo) - 16.0f32) * d;
                let mut v1 = (f32::cast_from(hi) - 16.0f32) * d;
                if comptime![format == code::Q5_1] {
                    v0 = f32::cast_from(lo) * d + m;
                    v1 = f32::cast_from(hi) * d + m;
                }
                dst[at + j * step] = F::cast_from(v0);
                dst[at + (j + 16usize) * step] = F::cast_from(v1);
            }
        }
    } else if comptime![format == code::Q2_K] {
        // Sub-block `sub` is the 2-bit plane `sub % 4` of the 32 bytes of
        // half `sub / 4`; each 16 values have their own scale and minimum.
        let i0 = base + block;
        let dm = pool[i0 + 20usize * nblk];
        let d = half_to_f32(dm & 0xFFFFu32);
        let dmin = half_to_f32(dm >> 16u32);
        let n = sub / 4usize;
        let j = sub % 4usize;
        let shift = 2u32 * u32::cast_from(j);
        #[unroll]
        for wi in 0..per {
            let w = w0 + wi;
            let si = 8usize * n + 2usize * j + w / 4usize;
            let sb = byte_of(pool[i0 + (si / 4usize) * nblk], si % 4usize);
            let dl = d * f32::cast_from(sb & 0xFu32);
            let ml = dmin * f32::cast_from(sb >> 4u32);
            let q = pool[i0 + (4usize + 8usize * n + w) * nblk];
            #[unroll]
            for k in 0..4usize {
                dst[at + (4usize * w + k) * step] =
                    F::cast_from(dl * f32::cast_from((byte_of(q, k) >> shift) & 3u32) - ml);
            }
        }
    } else if comptime![format == code::Q3_K] {
        // Sub-block `sub` is the 2-bit plane `sub % 4` of the 32 bytes of
        // half `sub / 4` with its high bit; 6-bit scales per 16 values.
        let i0 = base + block;
        let d = half_to_f32(pool[i0 + 27usize * nblk] & 0xFFFFu32);
        let sw0 = pool[i0 + 24usize * nblk];
        let sw1 = pool[i0 + 25usize * nblk];
        let tmp = pool[i0 + 26usize * nblk];
        let n = sub / 4usize;
        let j = sub % 4usize;
        let shift = 2u32 * u32::cast_from(j);
        let hshift = u32::cast_from(4usize * n + j);
        #[unroll]
        for wi in 0..per {
            let w = w0 + wi;
            let si = 8usize * n + 2usize * j + w / 4usize;
            let mut aw =
                ((sw1 >> 4u32) & 0x0F0F_0F0Fu32) | (((tmp >> 6u32) & 0x0303_0303u32) << 4u32);
            if si < 4usize {
                aw = (sw0 & 0x0F0F_0F0Fu32) | ((tmp & 0x0303_0303u32) << 4u32);
            } else if si < 8usize {
                aw = (sw1 & 0x0F0F_0F0Fu32) | (((tmp >> 2u32) & 0x0303_0303u32) << 4u32);
            } else if si < 12usize {
                aw = ((sw0 >> 4u32) & 0x0F0F_0F0Fu32) | (((tmp >> 4u32) & 0x0303_0303u32) << 4u32);
            }
            let dl = d * (f32::cast_from(byte_of(aw, si % 4usize)) - 32.0f32);
            let q = pool[i0 + (8usize + 8usize * n + w) * nblk];
            let h = pool[i0 + w * nblk];
            #[unroll]
            for k in 0..4usize {
                let q2 = (byte_of(q, k) >> shift) & 3u32;
                let hm = (byte_of(h, k) >> hshift) & 1u32;
                dst[at + (4usize * w + k) * step] =
                    F::cast_from(dl * (f32::cast_from(q2) - 4.0f32 * f32::cast_from(1u32 - hm)));
            }
        }
    } else if comptime![format == code::Q8_K] {
        // An f32 `d`, then 256 signed bytes.
        let i0 = base + block;
        let d = f32::reinterpret(pool[i0]);
        #[unroll]
        for wi in 0..per {
            let w = w0 + wi;
            let word = pool[i0 + (1usize + 8usize * sub + w) * nblk];
            #[unroll]
            for k in 0..4usize {
                dst[at + (4usize * w + k) * step] = F::cast_from(d * sext8(byte_of(word, k)));
            }
        }
    } else if comptime![format == code::Q6_K] {
        let i0 = base + block;
        let d = half_to_f32(pool[i0 + 52usize * nblk] & 0xFFFFu32);
        let n = sub / 4usize;
        let quarter = sub % 4usize;
        let sw = pool[i0 + (48usize + 2usize * n + quarter / 2usize) * nblk];
        let shift = u32::cast_from(quarter / 2usize) * 4u32;
        let hshift = u32::cast_from(quarter) * 2u32;
        #[unroll]
        for wi in 0..per {
            let lw = w0 + wi;
            let c = d * sext8(byte_of(sw, lw / 4usize + 2usize * (quarter % 2usize)));
            let q = pool[i0 + (16usize * n + 8usize * (quarter % 2usize) + lw) * nblk];
            let h = pool[i0 + (32usize + 8usize * n + lw) * nblk];
            #[unroll]
            for k in 0..4usize {
                let low = (byte_of(q, k) >> shift) & 0xFu32;
                let high = (byte_of(h, k) >> hshift) & 3u32;
                dst[at + (4usize * lw + k) * step] =
                    F::cast_from(c * (f32::cast_from(low | (high << 4u32)) - 32.0f32));
            }
        }
    } else {
        // IQ4_XS: `d`, the high scale bits, 4 bytes of low scale bits, then
        // 16 bytes of nibbles per sub-block.
        let i0 = base + block;
        let head = pool[i0];
        let d = half_to_f32(head & 0xFFFFu32);
        let low = (byte_of(pool[i0 + nblk], sub / 2usize) >> (4u32 * u32::cast_from(sub % 2usize)))
            & 0xFu32;
        let hi2 = (head >> (16u32 + 2u32 * u32::cast_from(sub))) & 3u32;
        let dl = d * (f32::cast_from(low | (hi2 << 4u32)) - 32.0f32);
        #[unroll]
        for wi in 0..per {
            let w = w0 + wi;
            let q = pool[i0 + (2usize + 4usize * sub + w) * nblk];
            #[unroll]
            for k in 0..4usize {
                let b = byte_of(q, k);
                dst[at + (4usize * w + k) * step] =
                    F::cast_from(dl * kvt[usize::cast_from(b & 0xFu32)]);
                dst[at + (16usize + 4usize * w + k) * step] =
                    F::cast_from(dl * kvt[usize::cast_from(b >> 4u32)]);
            }
        }
    }
}

/// The weight rows `n0 ..` (`bn` of them) of step `ks` (values `TK * ks
/// ..`, one run) of a block-major matrix (block `b * rows + row`) into
/// `dst`, transposed: value `k` of row `r` at `k * bn + r`, rows past the
/// matrix repeating its last row (decoded, never written: no branch around
/// the loads). A thread decodes a run, or a part of it when there are more
/// threads than rows, the consecutive threads the same run of consecutive
/// rows: their reads of the block-major words and their shared-memory
/// writes are both consecutive.
#[cube]
fn load_weight<F: Float>(
    pool: &Tensor<u32>,
    kvt: &Shared<[f32]>,
    base: usize,
    scl: usize,
    mns: usize,
    rows: usize,
    cols: usize,
    n0: usize,
    ks: usize,
    dst: &mut Shared<[F]>,
    #[comptime] format: u32,
    #[comptime] bn: usize,
    #[comptime] threads: usize,
) {
    let tid = UNIT_POS as usize;
    let parts = comptime![if threads > bn { threads / bn } else { 1 }];
    let per_block = comptime![block_elems_of(format) / TK];
    let bpr = cols / comptime![block_elems_of(format)];
    #[unroll]
    for j in 0..bn * parts / threads {
        let u = tid + j * threads;
        let r = u % bn;
        let row = min(n0 + r, rows - 1usize);
        decode_run::<F>(
            pool,
            kvt,
            base,
            scl,
            mns,
            rows * bpr,
            (ks / per_block) * rows + row,
            ks % per_block,
            dst,
            r,
            u / bn,
            parts,
            bn,
            format,
        );
    }
}

/// `acc[f] += a . b` over one step of the shared tiles for the plane at
/// tile rows `m0 ..` and columns `n0 ..`: its `fm x fn` fragments, 16
/// values of the shared dimension at a time. The weight tile `sw` is
/// transposed (see [`load_weight`]).
#[cube]
fn mma_step<F: Float>(
    sa: &Shared<[AVec<F>]>,
    sw: &Shared<[F]>,
    acc: &mut Sequence<cmma::Matrix<f32>>,
    m0: usize,
    n0: usize,
    #[comptime] fm: usize,
    #[comptime] fnn: usize,
    #[comptime] bn: usize,
) {
    #[unroll]
    for kk in 0..TK / 16 {
        let mut a = Sequence::<cmma::Matrix<F>>::new();
        #[unroll]
        for i in 0..fm {
            let mut m = cmma::Matrix::<F>::from_value(
                cmma::MatrixIdent::A,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::RowMajor,
                F::cast_from(0.0f32),
            );
            cmma::load(
                &mut m,
                sa.slice(((m0 + i * 16) * SA + kk * 16) / AV, sa.len()),
                SA as u32,
            );
            a.push(m);
        }
        #[unroll]
        for j in 0..fnn {
            let b = cmma::Matrix::<F>::from_slice(
                cmma::MatrixIdent::B,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::RowMajor,
                sw.slice(kk * 16 * bn + n0 + j * 16, sw.len()),
                bn as u32,
            );
            #[unroll]
            for i in 0..fm {
                let c = acc.index(i * fnn + j);
                cmma::execute(a.index(i), &b, c, c);
            }
        }
    }
}

/// `acc[j] += a . b` for the outputs `tid + j * threads` of the `bm x bn`
/// tile, with f32 multiply-adds (no matrix cores); `sw` transposed as in
/// [`mma_step`].
#[cube]
fn fma_step<F: Float>(
    sa: &Shared<[AVec<F>]>,
    sw: &Shared<[F]>,
    acc: &mut Array<f32>,
    #[comptime] bm: usize,
    #[comptime] bn: usize,
    #[comptime] threads: usize,
) {
    let tid = UNIT_POS as usize;
    for j in 0..comptime![bm * bn / threads] {
        let o = tid + j * threads;
        let m = o / bn;
        let n = o % bn;
        let mut s = acc[j];
        #[unroll]
        for c in 0..TK {
            let a = sa[(m * SA + c) / AV].extract(c % AV);
            s += f32::cast_from(a) * f32::cast_from(sw[c * bn + n]);
        }
        acc[j] = s;
    }
}

/// Zeroed accumulators of `count` fragments, into `acc`.
#[cube]
fn zero_acc(acc: &mut Sequence<cmma::Matrix<f32>>, #[comptime] count: usize) {
    #[unroll]
    for _ in 0..count {
        acc.push(cmma::Matrix::<f32>::from_value(
            cmma::MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            cmma::MatrixLayout::Undefined,
            0.0f32,
        ));
    }
}

/// Write the output of activation row `row`, weight row `n`, from the
/// accumulated `v` (and the up product `v2` of [`UP`]), each times the
/// row's factor `f`.
#[cube]
fn finish(
    route: &Tensor<f32>,
    out: &mut Tensor<f32>,
    row: usize,
    n: usize,
    rows: usize,
    width: usize,
    v: f32,
    v2: f32,
    f: f32,
    act: u32,
    clamp: f32,
    #[comptime] mode: u32,
) {
    let mut y = v * f;
    if comptime![mode == UP] {
        y = glu(y, v2 * f, act, clamp);
    } else if comptime![mode == DOWN] {
        y = route[width + row] * y;
    }
    out[row * rows + n] = y;
}

/// Row `CUBE_POS_X` of `x [rows, cols]` times a power of two `s` that puts
/// its largest magnitude in `[2^13, 2^14)` (no f16 overflow, the small
/// values clear of f16's subnormals), as `F` into `xa`; `1 / s` into
/// `xs[row]`. Both factors are exact.
#[cube(launch)]
fn prep_kernel<F: Float>(
    x: &Tensor<f32>,
    xa: &mut Tensor<F>,
    xs: &mut Tensor<f32>,
    cols: u32,
    #[comptime] threads: usize,
) {
    let tid = UNIT_POS as usize;
    let row = CUBE_POS_X as usize;
    let cols = usize::cast_from(cols);
    let at = row * cols;
    let mut red = Shared::<[f32]>::new_slice(threads);
    let mut top = 0.0f32;
    for j in 0..(cols + threads - 1) / threads {
        let c = tid + j * threads;
        if c < cols {
            let v = f32::abs(x[at + c]);
            if v > top {
                top = v;
            }
        }
    }
    red[tid] = top;
    sync_cube();
    let mut half = tid - tid + threads / 2;
    #[unroll]
    for _ in 0..comptime![threads.trailing_zeros()] {
        if tid < half {
            if red[tid + half] > red[tid] {
                red[tid] = red[tid + half];
            }
        }
        sync_cube();
        half = half / 2;
    }
    // `top` in [2^(ex - 127), 2^(ex - 126)): s = 2^(140 - ex), biased 267 - ex.
    let ex = (u32::reinterpret(red[0]) >> 23u32) & 0xFFu32;
    let mut s = 1.0f32;
    let mut inv = 1.0f32;
    if ex != 0u32 {
        let mut se = 267u32 - ex;
        if ex > 266u32 - 1u32 {
            se = 1u32;
        }
        if se > 253u32 {
            se = 253u32;
        }
        s = f32::reinterpret(se << 23u32);
        inv = f32::reinterpret((254u32 - se) << 23u32);
    }
    for j in 0..(cols + threads - 1) / threads {
        let c = tid + j * threads;
        if c < cols {
            xa[at + c] = F::cast_from(x[at + c] * s);
        }
    }
    if tid == 0usize {
        xs[row] = inv;
    }
}

/// One `bm x bn` output tile per cube `(n tile, m tile, expert)`, `bm = pm *
/// fm * 16`, `bn = pn * fnn * 16`; see the module docs. `xa` holds the
/// activation rows as [`prep_kernel`] left them (`[tokens, cols]` for
/// [`DENSE`] and [`UP`], the per-pair `[pairs, cols]` for [`DOWN`]) and `xs`
/// their factors; `group` is [`group_kernel`]'s output (unread for
/// [`DENSE`]); the matrix sits at words `at`, `scales`, `mins` (of expert
/// `e`'s slot, `e * slot_words` further, unless dense), the up matrix of
/// [`UP`] at `at2`, `scales2`, `mins2`. On matrix cores (`cores`) the cube
/// is `pm x pn` planes of `plane` threads, each owning `fm x fnn` fragments;
/// else [`FMA_THREADS`] threads each own the outputs `tid + j * threads`.
#[cube(launch)]
fn qmm_kernel<F: Float>(
    xa: &Tensor<AVec<F>>,
    xs: &Tensor<f32>,
    pool: &Tensor<u32>,
    tables: &Tensor<u32>,
    route: &Tensor<f32>,
    group: &Tensor<u32>,
    out: &mut Tensor<f32>,
    tokens: u32,
    rows: u32,
    cols: u32,
    n_used: u32,
    n_expert: u32,
    slot_words: u32,
    at: u32,
    scales: u32,
    mins: u32,
    at2: u32,
    scales2: u32,
    mins2: u32,
    act: u32,
    clamp: f32,
    #[comptime] fmt: u32,
    #[comptime] fmt2: u32,
    #[comptime] mode: u32,
    #[comptime] tile: Tile,
    #[comptime] plane: usize,
    #[comptime] cores: bool,
) {
    let bm = comptime![tile.pm * tile.fm * 16];
    let bn = comptime![tile.pn * tile.fnn * 16];
    let threads = comptime![if cores {
        plane * tile.pm * tile.pn
    } else {
        FMA_THREADS
    }];
    let frags = comptime![tile.fm * tile.fnn];
    let tid = UNIT_POS as usize;
    let n0 = CUBE_POS_X as usize * bn;
    let m0 = CUBE_POS_Y as usize * bm;
    let e = CUBE_POS_Z as usize;
    let tokens = usize::cast_from(tokens);
    let rows = usize::cast_from(rows);
    let cols = usize::cast_from(cols);
    let dense = comptime![mode == DENSE];
    let up = comptime![mode == UP];
    let mut count = tokens;
    let list = usize::cast_from(n_expert) + e * tokens;
    if comptime![!dense] {
        count = usize::cast_from(group[e]);
    }
    if m0 >= count {
        terminate!();
    }
    let valid = count - m0;
    // The activation row and the output row of each row of the tile; the
    // rows past the last valid one repeat it (loaded, never written).
    let mut src = Shared::<[u32]>::new_slice(bm);
    let mut dst = Shared::<[u32]>::new_slice(bm);
    #[unroll]
    for j in 0..(bm + threads - 1) / threads {
        let r = tid + j * threads;
        if r < bm {
            let rr = min(r, valid - 1usize);
            let mut row = m0 + rr;
            let mut input = row;
            if comptime![!dense] {
                row = usize::cast_from(group[list + m0 + rr]);
                input = row;
                if comptime![up] {
                    input = row / usize::cast_from(n_used);
                }
            }
            src[r] = u32::cast_from(input);
            dst[r] = u32::cast_from(row);
        }
    }
    let mut base = usize::cast_from(at);
    let mut scl = usize::cast_from(scales);
    let mut mns = usize::cast_from(mins);
    let mut base2 = usize::cast_from(at2);
    let mut scl2 = usize::cast_from(scales2);
    let mut mns2 = usize::cast_from(mins2);
    if comptime![!dense] {
        let slot = e * usize::cast_from(slot_words);
        base += slot;
        scl += slot;
        mns += slot;
        base2 += slot;
        scl2 += slot;
        mns2 += slot;
    }
    let mut sa = Shared::<[AVec<F>]>::new_slice(bm * SA / AV);
    let mut sw = Shared::<[F]>::new_slice(bn * TK);
    let mut sw2 = Shared::<[F]>::new_slice(comptime![if up { bn * TK } else { 1 }]);
    // The plane's place in the tile.
    let pi = tid / plane;
    let pm0 = (pi / comptime![tile.pn]) * comptime![tile.fm * 16];
    let pn0 = (pi % comptime![tile.pn]) * comptime![tile.fnn * 16];
    let mut acc = Sequence::<cmma::Matrix<f32>>::new();
    let mut acc2 = Sequence::<cmma::Matrix<f32>>::new();
    let fma_len = comptime![if cores { 1 } else { bm * bn / threads }];
    let mut facc = Array::<f32>::new(fma_len);
    let mut facc2 = Array::<f32>::new(comptime![if up { fma_len } else { 1 }]);
    if comptime![cores] {
        zero_acc(&mut acc, frags);
        if comptime![up] {
            zero_acc(&mut acc2, frags);
        }
    } else {
        for j in 0..fma_len {
            facc[j] = 0.0f32;
            if comptime![up] {
                facc2[j] = 0.0f32;
            }
        }
    }
    // `kvalues_iq4nl` for the formats that read it, from shared memory.
    let mut kvt = Shared::<[f32]>::new_slice(16usize);
    if comptime![uses_kv4(fmt) || uses_kv4(fmt2)] {
        if tid < 16usize {
            kvt[tid] = kv4(tables, u32::cast_from(tid));
        }
    }
    sync_cube();
    for ks in 0..cols / TK {
        // With fewer vectors than threads, the last one is loaded and stored
        // by several threads (the same value).
        #[unroll]
        for j in 0..(bm * TK / AV + threads - 1) / threads {
            let i = min(tid + j * threads, comptime![bm * TK / AV - 1]);
            let r = i / (TK / AV);
            let c = i % (TK / AV);
            sa[r * (SA / AV) + c] = xa[(usize::cast_from(src[r]) * cols + ks * TK) / AV + c];
        }
        load_weight::<F>(
            pool, &kvt, base, scl, mns, rows, cols, n0, ks, &mut sw, fmt, bn, threads,
        );
        if comptime![up] {
            load_weight::<F>(
                pool, &kvt, base2, scl2, mns2, rows, cols, n0, ks, &mut sw2, fmt2, bn, threads,
            );
        }
        sync_cube();
        if comptime![cores] {
            mma_step::<F>(&sa, &sw, &mut acc, pm0, pn0, tile.fm, tile.fnn, bn);
            if comptime![up] {
                mma_step::<F>(&sa, &sw2, &mut acc2, pm0, pn0, tile.fm, tile.fnn, bn);
            }
        } else {
            fma_step::<F>(&sa, &sw, &mut facc, bm, bn, threads);
            if comptime![up] {
                fma_step::<F>(&sa, &sw2, &mut facc2, bm, bn, threads);
            }
        }
        sync_cube();
    }
    let width = usize::cast_from(n_used) * tokens;
    if comptime![cores] {
        // One fragment at a time through each plane's 16x16 staging tile.
        let planes = comptime![tile.pm * tile.pn];
        let mut stage = Shared::<[f32]>::new_slice(planes * 256);
        let mut stage2 = Shared::<[f32]>::new_slice(comptime![if up { planes * 256 } else { 1 }]);
        let lane = tid % plane;
        #[unroll]
        for f in 0..frags {
            cmma::store(
                stage.slice_mut(pi * 256, pi * 256 + 256),
                acc.index(f),
                16u32,
                cmma::MatrixLayout::RowMajor,
            );
            if comptime![up] {
                cmma::store(
                    stage2.slice_mut(pi * 256, pi * 256 + 256),
                    acc2.index(f),
                    16u32,
                    cmma::MatrixLayout::RowMajor,
                );
            }
            sync_cube();
            #[unroll]
            for j in 0..256 / plane {
                let o = lane + j * plane;
                let r = pm0 + comptime![(f / tile.fnn) * 16] + o / 16;
                let n = n0 + pn0 + comptime![(f % tile.fnn) * 16] + o % 16;
                if r < valid && n < rows {
                    let mut v2 = 0.0f32;
                    if comptime![up] {
                        v2 = stage2[pi * 256 + o];
                    }
                    finish(
                        route,
                        out,
                        usize::cast_from(dst[r]),
                        n,
                        rows,
                        width,
                        stage[pi * 256 + o],
                        v2,
                        xs[usize::cast_from(src[r])],
                        act,
                        clamp,
                        mode,
                    );
                }
            }
            sync_cube();
        }
    } else {
        for j in 0..fma_len {
            let o = tid + j * threads;
            let r = o / bn;
            let n = n0 + o % bn;
            if r < valid && n < rows {
                let mut v2 = 0.0f32;
                if comptime![up] {
                    v2 = facc2[j];
                }
                finish(
                    route,
                    out,
                    usize::cast_from(dst[r]),
                    n,
                    rows,
                    width,
                    facc[j],
                    v2,
                    xs[usize::cast_from(src[r])],
                    act,
                    clamp,
                    mode,
                );
            }
        }
    }
}

/// `group[e]`: the number of pairs routed to expert `e`; `group[n_expert + e
/// * tokens + j]`: the `j`th of them, ascending. A cube per expert; thread
/// `tid` scans a contiguous run of the pairs and writes its matches after
/// those of the threads before it.
#[cube(launch)]
fn group_kernel(
    route: &Tensor<f32>,
    group: &mut Tensor<u32>,
    pairs: u32,
    tokens: u32,
    n_expert: u32,
    #[comptime] threads: usize,
) {
    let tid = UNIT_POS as usize;
    let e = CUBE_POS_X as usize;
    let pairs = usize::cast_from(pairs);
    let per = (pairs + threads - 1) / threads;
    let start = tid * per;
    let mut end = start + per;
    if end > pairs {
        end = pairs;
    }
    let mut counts = Shared::<[u32]>::new_slice(threads);
    let mut c = 0u32;
    for p in start..end {
        if usize::cast_from(route[p]) == e {
            c += 1u32;
        }
    }
    counts[tid] = c;
    sync_cube();
    let mut before = 0u32;
    for j in 0..tid {
        before += counts[j];
    }
    let mut at =
        usize::cast_from(n_expert) + e * usize::cast_from(tokens) + usize::cast_from(before);
    for p in start..end {
        if usize::cast_from(route[p]) == e {
            group[at] = u32::cast_from(p);
            at += 1usize;
        }
    }
    if tid == threads - 1usize {
        group[e] = before + c;
    }
}

// --------------------------------------------------------------- extension

/// Backend operations of the matrix-core kernels (see the module docs).
#[backend_extension(Cube, Fusion: cfg(feature = "provider-local-gpu"))]
pub trait MmaKernels: burn::backend::Backend {
    /// `x [tokens, cols]` through the dense weight in `pool`: `[tokens,
    /// rows]`.
    #[fusion(dtype = x, shape = Shape::new([call.tokens, call.layout.rows]))]
    fn dense_mm(
        x: FloatTensor<Self>,
        pool: IntTensor<Self>,
        tables: IntTensor<Self>,
        call: DenseCall,
    ) -> FloatTensor<Self>;

    /// The pairs of the router output `route` grouped by expert:
    /// `[n_expert + n_expert * tokens]` (see [`group_kernel`]).
    #[fusion(dtype = DType::I32, shape = Shape::new([call.n_expert * (call.tokens + 1)]))]
    fn moe_group(route: FloatTensor<Self>, call: MoeCall) -> IntTensor<Self>;

    /// `act(gate . x) * (up . x)` of every pair of a resident pool, by
    /// expert: `[pairs, ff]`.
    #[fusion(dtype = x, shape = Shape::new([call.pairs, call.slot.gate.rows]))]
    fn moe_up_mm(
        x: FloatTensor<Self>,
        route: FloatTensor<Self>,
        group: IntTensor<Self>,
        pool: IntTensor<Self>,
        tables: IntTensor<Self>,
        call: MoeCall,
        clamp: f32,
    ) -> FloatTensor<Self>;

    /// The routing-weighted down projection of every pair of a resident
    /// pool, by expert: `[pairs, n_embd]`.
    #[fusion(dtype = hidden, shape = Shape::new([call.pairs, call.slot.down.rows]))]
    fn moe_down_mm(
        hidden: FloatTensor<Self>,
        route: FloatTensor<Self>,
        group: IntTensor<Self>,
        pool: IntTensor<Self>,
        tables: IntTensor<Self>,
        call: MoeCall,
    ) -> FloatTensor<Self>;
}

/// Whether the device of `like` multiplies 16x16x16 f16 tiles into f32.
fn has_cores(like: &CubeTensor) -> bool {
    let f16 = ElemType::Float(FloatKind::F16);
    let f32 = ElemType::Float(FloatKind::F32);
    like.client
        .properties()
        .features
        .matmul
        .cmma
        .iter()
        .any(|c| {
            c.a_type == f16
                && c.b_type == f16
                && c.cd_type == f32
                && c.m == 16
                && c.n == 16
                && c.k == 16
        })
}

/// A cube's output tile: `pm x pn` planes of `fm x fnn` 16x16 fragments
/// each (the multiply-add fallback reads only the tile's size).
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct Tile {
    pm: usize,
    pn: usize,
    fm: usize,
    fnn: usize,
}

impl Tile {
    /// Activation rows of the tile.
    fn bm(self) -> usize {
        self.pm * self.fm * 16
    }

    /// Weight rows of the tile.
    fn bn(self) -> usize {
        self.pn * self.fnn * 16
    }

    /// The tile of a launch: for a dense product the largest of 64 x 128,
    /// 32 x 64 and 16 x 64 that still makes [`MIN_CUBES`] cubes of the
    /// `tokens x rows` output (else the smallest); 16 x 128 for experts
    /// averaging at most 16 pairs, else 32 x 128. Without matrix cores a
    /// cube computes `bm x 64`. The tile never changes a result: a row
    /// keeps its place in its 16x16 fragments and its sums their order.
    fn of(mode: u32, pairs_per_expert: usize, rows: usize, tokens: usize, cores: bool) -> Self {
        let (pm, pn, fm, fnn) = if mode == DENSE {
            let cubes = |(pm, pn, fm, fnn): (usize, usize, usize, usize)| {
                rows.div_ceil(pn * fnn * 16) * tokens.div_ceil(pm * fm * 16)
            };
            [(2, 2, 2, 4), (2, 2, 1, 2)]
                .into_iter()
                .find(|&t| cubes(t) >= MIN_CUBES)
                .unwrap_or((1, 4, 1, 1))
        } else if pairs_per_expert <= 16 {
            (1, 4, 1, 2)
        } else {
            (2, 2, 1, 4)
        };
        if cores {
            Self { pm, pn, fm, fnn }
        } else {
            Self {
                pm: 1,
                pn: 1,
                fm: pm * fm,
                fnn: 4,
            }
        }
    }
}

/// Cubes a dense product's tile aims for: a few per compute unit.
const MIN_CUBES: usize = 256;

#[cfg(test)]
thread_local! {
    /// Whether launches from this thread run as on a device without matrix
    /// cores.
    static NO_CORES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` with the products launched from this thread on the f32
/// multiply-add fallback, as on a device without matrix cores.
#[cfg(test)]
pub(crate) fn without_cores<R>(f: impl FnOnce() -> R) -> R {
    let before = NO_CORES.replace(true);
    let r = f();
    NO_CORES.set(before);
    r
}

/// Threads of a cube of [`prep_kernel`].
const PREP_THREADS: usize = 256;

/// A launch of [`prep_kernel`] and [`qmm_kernel`]: the operands, the matrix
/// geometry and the comptime choices.
struct Launch {
    /// The activation rows `[x_rows, cols]`, f32.
    x: CubeTensor,
    x_rows: usize,
    pool: CubeTensor,
    tables: CubeTensor,
    route: CubeTensor,
    group: CubeTensor,
    out: CubeTensor,
    tokens: usize,
    rows: usize,
    cols: usize,
    /// Cubes along the third grid axis (experts).
    experts: usize,
    n_used: usize,
    slot_words: usize,
    first: [usize; 3],
    second: [usize; 3],
    act: u32,
    clamp: f32,
    fmt: u32,
    fmt2: u32,
    mode: u32,
    /// Pairs per expert on average (experts only).
    pairs_per_expert: usize,
}

impl Launch {
    fn run(self) {
        let client = self.x.client.clone();
        let cores = has_cores(&self.x);
        #[cfg(test)]
        let cores = cores && !NO_CORES.get();
        let plane = client.properties().hardware.plane_size_max as usize;
        let tile = Tile::of(
            self.mode,
            self.pairs_per_expert,
            self.rows,
            self.tokens,
            cores,
        );
        let threads = if cores {
            plane * tile.pm * tile.pn
        } else {
            FMA_THREADS
        };
        let dtype = if cores { DType::F16 } else { DType::F32 };
        let xa = empty_device_contiguous_dtype(
            client.clone(),
            self.x.device.clone(),
            Shape::new([self.x_rows, self.cols]),
            dtype,
        );
        let xs = f32_tensor(&self.x, Shape::new([self.x_rows]));
        let count = CubeCount::Static(
            self.rows.div_ceil(tile.bn()) as u32,
            self.tokens.div_ceil(tile.bm()) as u32,
            self.experts as u32,
        );
        macro_rules! go {
            ($f:ty) => {{
                prep_kernel::launch::<$f>(
                    &client,
                    CubeCount::Static(self.x_rows as u32, 1, 1),
                    CubeDim::new_1d(PREP_THREADS as u32),
                    self.x.into_tensor_arg(),
                    xa.clone().into_tensor_arg(),
                    xs.clone().into_tensor_arg(),
                    self.cols as u32,
                    PREP_THREADS,
                );
                qmm_kernel::launch::<$f>(
                    &client,
                    count,
                    CubeDim::new_1d(threads as u32),
                    xa.into_tensor_arg(),
                    xs.into_tensor_arg(),
                    self.pool.into_tensor_arg(),
                    self.tables.into_tensor_arg(),
                    self.route.into_tensor_arg(),
                    self.group.into_tensor_arg(),
                    self.out.into_tensor_arg(),
                    self.tokens as u32,
                    self.rows as u32,
                    self.cols as u32,
                    self.n_used as u32,
                    self.experts as u32,
                    self.slot_words as u32,
                    self.first[0] as u32,
                    self.first[1] as u32,
                    self.first[2] as u32,
                    self.second[0] as u32,
                    self.second[1] as u32,
                    self.second[2] as u32,
                    self.act,
                    self.clamp,
                    self.fmt,
                    self.fmt2,
                    self.mode,
                    tile,
                    plane,
                    cores,
                );
            }};
        }
        if cores {
            go!(f16);
        } else {
            go!(f32);
        }
    }
}

impl MmaKernels for CubeBackend {
    fn dense_mm(
        x: CubeTensor,
        pool: CubeTensor,
        tables: CubeTensor,
        call: DenseCall,
    ) -> CubeTensor {
        let x = into_contiguous(x);
        let l = call.layout;
        let out = f32_tensor(&x, Shape::new([call.tokens, l.rows]));
        Launch {
            route: x.clone(),
            group: tables.clone(),
            out: out.clone(),
            x,
            x_rows: call.tokens,
            pool,
            tables,
            tokens: call.tokens,
            rows: l.rows,
            cols: l.cols,
            experts: 1,
            n_used: 1,
            slot_words: 0,
            first: [0, l.scale_offset(), l.min_offset()],
            second: [0; 3],
            act: 0,
            clamp: 0.0,
            fmt: l.format.code(),
            fmt2: l.format.code(),
            mode: DENSE,
            pairs_per_expert: 0,
        }
        .run();
        out
    }

    fn moe_group(route: CubeTensor, call: MoeCall) -> CubeTensor {
        let client = route.client.clone();
        let out = empty_device_contiguous_dtype(
            client.clone(),
            route.device.clone(),
            Shape::new([call.n_expert * (call.tokens + 1)]),
            DType::I32,
        );
        group_kernel::launch(
            &client,
            CubeCount::Static(call.n_expert as u32, 1, 1),
            CubeDim::new_1d(GROUP_THREADS as u32),
            route.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            (call.tokens * call.n_used) as u32,
            call.tokens as u32,
            call.n_expert as u32,
            GROUP_THREADS,
        );
        out
    }

    fn moe_up_mm(
        x: CubeTensor,
        route: CubeTensor,
        group: CubeTensor,
        pool: CubeTensor,
        tables: CubeTensor,
        call: MoeCall,
        clamp: f32,
    ) -> CubeTensor {
        let x = into_contiguous(x);
        let (g, u) = (call.slot.gate, call.slot.up);
        let out = f32_tensor(&x, Shape::new([call.pairs, g.rows]));
        Launch {
            out: out.clone(),
            x,
            x_rows: call.tokens,
            pool,
            tables,
            route,
            group,
            tokens: call.tokens,
            rows: g.rows,
            cols: g.cols,
            experts: call.n_expert,
            n_used: call.n_used,
            slot_words: call.slot.words,
            first: [g.offset, g.scale_offset(), g.min_offset()],
            second: [u.offset, u.scale_offset(), u.min_offset()],
            act: call.act,
            clamp,
            fmt: g.format.code(),
            fmt2: u.format.code(),
            mode: UP,
            pairs_per_expert: call.pairs.div_ceil(call.n_expert),
        }
        .run();
        out
    }

    fn moe_down_mm(
        hidden: CubeTensor,
        route: CubeTensor,
        group: CubeTensor,
        pool: CubeTensor,
        tables: CubeTensor,
        call: MoeCall,
    ) -> CubeTensor {
        let hidden = into_contiguous(hidden);
        let d = call.slot.down;
        let out = f32_tensor(&hidden, Shape::new([call.pairs, d.rows]));
        Launch {
            out: out.clone(),
            x: hidden,
            x_rows: call.pairs,
            pool,
            tables,
            route,
            group,
            tokens: call.tokens,
            rows: d.rows,
            cols: d.cols,
            experts: call.n_expert,
            n_used: call.n_used,
            slot_words: call.slot.words,
            first: [d.offset, d.scale_offset(), d.min_offset()],
            second: [0; 3],
            act: 0,
            clamp: 0.0,
            fmt: d.format.code(),
            fmt2: d.format.code(),
            mode: DOWN,
            pairs_per_expert: call.pairs.div_ceil(call.n_expert),
        }
        .run();
        out
    }
}

// ---------------------------------------------------------- tensor wrappers

use burn::backend::Dispatch;
use burn::tensor::{Int, Tensor as BTensor};

/// [`MmaKernels::dense_mm`] on tensors.
pub(crate) fn dense_mm(
    x: BTensor<2>,
    pool: BTensor<1, Int>,
    tables: BTensor<1, Int>,
    call: &DenseCall,
) -> BTensor<2> {
    BTensor::from_dispatch(<Dispatch as MmaKernels>::dense_mm(
        x.into_dispatch(),
        pool.into_dispatch(),
        tables.into_dispatch(),
        call.clone(),
    ))
}

/// The routed experts of a resident pool for a pass of many rows: the pairs
/// grouped by expert ([`MmaKernels::moe_group`]), their gate/up and down
/// products by expert, and the per-pair results summed in pair order
/// ([`super::sum`]): `[tokens, n_embd]`.
pub(crate) fn experts(
    f: BTensor<2>,
    route: BTensor<1>,
    pool: BTensor<1, Int>,
    tables: BTensor<1, Int>,
    call: &MoeCall,
    clamp: f32,
) -> BTensor<2> {
    let group = BTensor::<1, Int>::from_dispatch(<Dispatch as MmaKernels>::moe_group(
        route.clone().into_dispatch(),
        call.clone(),
    ));
    let hidden = BTensor::<2>::from_dispatch(<Dispatch as MmaKernels>::moe_up_mm(
        f.into_dispatch(),
        route.clone().into_dispatch(),
        group.clone().into_dispatch(),
        pool.clone().into_dispatch(),
        tables.clone().into_dispatch(),
        call.clone(),
        clamp,
    ));
    let scratch = BTensor::<2>::from_dispatch(<Dispatch as MmaKernels>::moe_down_mm(
        hidden.into_dispatch(),
        route.into_dispatch(),
        group.into_dispatch(),
        pool.into_dispatch(),
        tables.into_dispatch(),
        call.clone(),
    ));
    super::sum(scratch, call)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The dense products of `moe_kernel`'s large-tile tests take the
    /// 64 x 128 and 32 x 64 tiles on matrix cores, a small one the
    /// smallest, and the fallback `bm x 64`.
    #[test]
    fn large_products_take_the_large_tiles() {
        let dims = |rows, tokens, cores| {
            let t = Tile::of(DENSE, 0, rows, tokens, cores);
            (t.bm(), t.bn())
        };
        assert_eq!(dims(8192, 256, true), (64, 128));
        assert_eq!(dims(8192, 250, true), (64, 128));
        assert_eq!(dims(4096, 128, true), (32, 64));
        assert_eq!(dims(4096, 121, true), (32, 64));
        assert_eq!(dims(130, 70, true), (16, 64));
        assert_eq!(dims(8192, 256, false), (64, 64));
        assert_eq!(dims(130, 70, false), (16, 64));
    }
}
