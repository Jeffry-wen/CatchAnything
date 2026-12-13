"""Triton sampling implementation; imported only by the CUDA fused backend."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(
    do_not_specialize=["W", "ix", "iy", "iw", "ih", "ox", "oy", "ow", "oh", "SX", "SY"]
)
def sample(
    Image,
    Background,
    Output,
    W,
    OW: tl.constexpr,
    OH: tl.constexpr,
    ix,
    iy,
    iw,
    ih,
    ox,
    oy,
    ow,
    oh,
    SX,
    SY,
    VALID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = offsets < 3 * OW * OH
    c = offsets // (OW * OH)
    y = offsets // OW % OH
    x = offsets % OW
    inside = live & (x >= ox) & (x < ox + ow) & (y >= oy) & (y < oy + oh) & VALID
    fx = tl.maximum(tl.fma(SX, x - ox + 0.5, -0.5), 0.0)
    fy = tl.maximum(tl.fma(SY, y - oy + 0.5, -0.5), 0.0)
    x0 = fx.to(tl.int32)
    y0 = fy.to(tl.int32)
    x1 = tl.minimum(x0 + 1, iw - 1)
    y1 = tl.minimum(y0 + 1, ih - 1)
    wx = fx - x0
    wy = fy - y0
    a = tl.load(Image + ((iy + y0) * W + ix + x0) * 3 + c, inside, 0).to(tl.float32)
    b = tl.load(Image + ((iy + y0) * W + ix + x1) * 3 + c, inside, 0).to(tl.float32)
    d = tl.load(Image + ((iy + y1) * W + ix + x0) * 3 + c, inside, 0).to(tl.float32)
    e = tl.load(Image + ((iy + y1) * W + ix + x1) * 3 + c, inside, 0).to(tl.float32)
    value = (1.0 - wy) * ((1.0 - wx) * a + wx * b) + wy * ((1.0 - wx) * d + wx * e)
    bg = tl.load(Background + c, live, 0)
    value = tl.where(inside, value, bg)
    mean = tl.where(c == 0, 0.485, tl.where(c == 1, 0.456, 0.406))
    std = tl.where(c == 0, 0.229, tl.where(c == 1, 0.224, 0.225))
    # Match separate PyTorch scalar divide and normalize kernels: their FP32
    # intermediate rounds before subtraction; fusing this into FMA changes bits.
    value = tl.div_rn(libdevice.mul_rn(value, 1.0 / 255.0) - mean, std)
    tl.store(Output + offsets, value, live)
