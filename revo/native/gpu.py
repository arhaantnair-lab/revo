"""revo's engine on a GPU.

The same token, computed by the graphics processor instead of the cores:
every matrix product, the delta-net and attention layers, choosing the
experts and the vocabulary head run as compute shaders, and the only thing
that comes back to Python per token is the row of scores to pick the next
token from. It goes through WebGPU (the `wgpu` package), which is Metal on
a Mac, Vulkan on Linux and Direct3D or Vulkan on Windows, so there is one
set of shaders for all of them.

The weights stay in the form the file stores them in. A 2-bit expert is
2 bits a weight in GPU memory too, unpacked inside the shader as it is
multiplied; nothing is expanded to floats, so a model takes the same room
on the GPU as its file. On an Apple Silicon Mac that memory is the same
memory the processor uses (there is no separate VRAM), so "fits on the
GPU" there means "fits in RAM".

What it covers: the Qwen3 and Qwen3.5 layouts (ordinary attention, gated
attention, delta-net layers, a mixture of experts with or without a shared
expert) stored as F32, F16, Q4_K, Q5_K, Q6_K, IQ2_XXS or IQ3_XXS. Anything
else, or a model that does not fit, runs on the processor exactly as
before: `plan()` says which and why.

Activations are float32 here, where the processor path rounds a layer's
input to 8 bits and the cached keys and values to 16. So the two paths
agree to about a percent, not bit for bit; the GPU is the closer of the
two to the file's weights.
"""
from __future__ import annotations

import ctypes
import os
import re
import sys
from pathlib import Path
from typing import Optional

import numpy as np

NONE = 0xFFFFFFFF
# file type -> (shader, 32-bit words per 256-weight block once packed)
FORMATS = {12: ("q4k", 36), 13: ("q5k", 44), 14: ("q6k", 53),
           16: ("iq2xxs", 17), 18: ("iq3xxs", 25)}
BLOCK_BYTES = {12: 144, 13: 176, 14: 210, 16: 66, 18: 98}


class GpuUnavailable(Exception):
    """This model, or this machine, stays on the processor. The message
    says why, in words meant for the person."""


# ----------------------------------------------------------------- shaders
_HEAD = """
struct Op { a: u32, b: u32, c: u32, d: u32, e: u32, f: u32, g: u32, h: u32,
            i: u32, j: u32, k: u32, l: u32, fa: f32, fb: f32, fc: f32, fd: f32 }
@group(0) @binding(0) var<uniform> op: Op;
@group(0) @binding(1) var<storage, read_write> A: array<f32>;
fn silu(g: f32) -> f32 { return g / (1.0 + exp(-g)); }
fn x4(o: u32) -> vec4<f32> { return vec4<f32>(A[o], A[o + 1u], A[o + 2u], A[o + 3u]); }
"""
_P = "@group(0) @binding(2) var<storage, read> P: array<f32>;\n"
_S = "@group(0) @binding(3) var<storage, read_write> S: array<f32>;\n"
_TOK = ("struct Tok { pos: u32, p1: u32, p2: u32, p3: u32 }\n"
        "@group(0) @binding(4) var<uniform> tok: Tok;\n")
_W = "@group(0) @binding(5) var<storage, read> W: array<u32>;\n"
_WF = "@group(0) @binding(5) var<storage, read> W: array<f32>;\n"
_T = "@group(0) @binding(6) var<storage, read> T: array<u32>;\n"

# y = W x, three ways. e = 0: plain. e = 1: the rows of the k chosen experts'
# gate (or up) matrices, one after another. e = 2: the chosen experts' down
# matrices, each on its own input, summed with the experts' weights.
#   a rows  b blocks (or columns) per row  c x  d y  f chosen experts (k
#   indices then k weights, in A)  g k  h rows per expert
_GEMV_MAIN = """
fn rowdot(w0: u32, xo: u32) -> f32 {
  var acc = 0.0;
  for (var b = 0u; b < op.b; b++) { acc += bdot(w0 + b * BW, xo + b * 256u); }
  return acc;
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let r = gid.x;
  if (r >= op.a) { return; }
  let rw = op.b * BW;
  if (op.e == 0u) {
    A[op.d + r] = rowdot(r * rw, op.c);
  } else if (op.e == 1u) {
    let E = u32(A[op.f + r / op.h]);
    A[op.d + r] = rowdot((E * op.h + r % op.h) * rw, op.c);
  } else {
    var acc = 0.0;
    for (var e = 0u; e < op.g; e++) {
      let E = u32(A[op.f + e]);
      acc += A[op.f + op.g + e] * rowdot((E * op.h + r) * rw, op.c + e * op.b * 256u);
    }
    A[op.d + r] = acc;
  }
}
"""
_BYTES = """
fn bytes4(w: u32) -> vec4<u32> {
  return (vec4<u32>(w) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(255u);
}
fn by(wb: u32, i: u32) -> u32 { return (W[wb + (i >> 2u)] >> ((i & 3u) * 8u)) & 255u; }
fn sum4(v: vec4<f32>) -> f32 { return v.x + v.y + v.z + v.w; }
"""
# the 6-bit scale and offset of sub-block j of a Q4_K or Q5_K block
_KSCALE = """
fn smk(wb: u32, j: u32) -> vec2<f32> {
  if (j < 4u) { return vec2<f32>(f32(by(wb, 4u + j) & 63u), f32(by(wb, 8u + j) & 63u)); }
  let a = by(wb, 8u + j);
  return vec2<f32>(f32((a & 15u) | ((by(wb, j) >> 6u) << 4u)),
                   f32((a >> 4u) | ((by(wb, 4u + j) >> 6u) << 4u)));
}
"""
_BDOT = {
    "q4k": _KSCALE + """
const BW = 36u;
fn bdot(wb: u32, xo: u32) -> f32 {
  let dd = unpack2x16float(W[wb]);
  var acc = 0.0;
  for (var c = 0u; c < 4u; c++) {
    var ql = 0.0; var qh = 0.0; var sl = 0.0; var sh = 0.0;
    for (var k = 0u; k < 8u; k++) {
      let b = bytes4(W[wb + 4u + c * 8u + k]);
      let xl = x4(xo + c * 64u + k * 4u);
      let xh = x4(xo + c * 64u + 32u + k * 4u);
      ql += dot(vec4<f32>(b & vec4<u32>(15u)), xl);
      qh += dot(vec4<f32>(b >> vec4<u32>(4u)), xh);
      sl += sum4(xl); sh += sum4(xh);
    }
    let s0 = smk(wb, 2u * c); let s1 = smk(wb, 2u * c + 1u);
    acc += dd.x * (s0.x * ql + s1.x * qh) - dd.y * (s0.y * sl + s1.y * sh);
  }
  return acc;
}
""",
    "q5k": _KSCALE + """
const BW = 44u;
fn bdot(wb: u32, xo: u32) -> f32 {
  let dd = unpack2x16float(W[wb]);
  var acc = 0.0;
  for (var c = 0u; c < 4u; c++) {
    var ql = 0.0; var qh = 0.0; var sl = 0.0; var sh = 0.0;
    for (var k = 0u; k < 8u; k++) {
      let b = bytes4(W[wb + 12u + c * 8u + k]);
      let hb = bytes4(W[wb + 4u + k]);
      let lo = (b & vec4<u32>(15u)) + ((hb >> vec4<u32>(2u * c)) & vec4<u32>(1u)) * 16u;
      let hi = (b >> vec4<u32>(4u)) + ((hb >> vec4<u32>(2u * c + 1u)) & vec4<u32>(1u)) * 16u;
      let xl = x4(xo + c * 64u + k * 4u);
      let xh = x4(xo + c * 64u + 32u + k * 4u);
      ql += dot(vec4<f32>(lo), xl); qh += dot(vec4<f32>(hi), xh);
      sl += sum4(xl); sh += sum4(xh);
    }
    let s0 = smk(wb, 2u * c); let s1 = smk(wb, 2u * c + 1u);
    acc += dd.x * (s0.x * ql + s1.x * qh) - dd.y * (s0.y * sl + s1.y * sh);
  }
  return acc;
}
""",
    "q6k": """
const BW = 53u;
fn sc6(wb: u32, g: u32) -> f32 { return f32(i32(by(wb, 192u + g) ^ 128u) - 128); }
fn bdot(wb: u32, xo: u32) -> f32 {
  let d = unpack2x16float(W[wb + 52u]).x;
  let m4 = vec4<u32>(15u); let m2 = vec4<u32>(3u); let off = vec4<f32>(32.0);
  var acc = 0.0;
  for (var n = 0u; n < 2u; n++) {
    for (var half = 0u; half < 2u; half++) {
      var s1 = 0.0; var s2 = 0.0; var s3 = 0.0; var s4 = 0.0;
      for (var kk = 0u; kk < 4u; kk++) {
        let k = half * 4u + kk;
        let la = bytes4(W[wb + 16u * n + k]);
        let lb = bytes4(W[wb + 16u * n + 8u + k]);
        let h = bytes4(W[wb + 32u + 8u * n + k]);
        let xb = xo + 128u * n + 4u * k;
        s1 += dot(vec4<f32>((la & m4) | ((h & m2) << vec4<u32>(4u))) - off, x4(xb));
        s2 += dot(vec4<f32>((lb & m4) | (((h >> vec4<u32>(2u)) & m2) << vec4<u32>(4u))) - off, x4(xb + 32u));
        s3 += dot(vec4<f32>((la >> vec4<u32>(4u)) | (((h >> vec4<u32>(4u)) & m2) << vec4<u32>(4u))) - off, x4(xb + 64u));
        s4 += dot(vec4<f32>((lb >> vec4<u32>(4u)) | (((h >> vec4<u32>(6u)) & m2) << vec4<u32>(4u))) - off, x4(xb + 96u));
      }
      let g = 8u * n + half;
      acc += d * (sc6(wb, g) * s1 + sc6(wb, g + 2u) * s2 + sc6(wb, g + 4u) * s3 + sc6(wb, g + 6u) * s4);
    }
  }
  return acc;
}
""",
    # T: the 2-bit codebook (256 entries of 8 bytes) at 0, the 3-bit one
    # (256 of 4 bytes) at 512, the sign patterns (128) at 768
    "iq2xxs": """
const BW = 17u;
fn signs(s: u32, sh: u32) -> vec4<f32> {
  return vec4<f32>(1.0) - 2.0 * vec4<f32>((vec4<u32>(s) >> (vec4<u32>(0u, 1u, 2u, 3u) + vec4<u32>(sh))) & vec4<u32>(1u));
}
fn bdot(wb: u32, xo: u32) -> f32 {
  let d = unpack2x16float(W[wb]).x * 0.125;
  var acc = 0.0;
  for (var ib = 0u; ib < 8u; ib++) {
    let a = W[wb + 1u + 2u * ib]; let b = W[wb + 2u + 2u * ib];
    var s = 0.0;
    for (var l = 0u; l < 4u; l++) {
      let gi = (a >> (8u * l)) & 255u;
      let sg = T[768u + ((b >> (7u * l)) & 127u)];
      let xb = xo + 32u * ib + 8u * l;
      s += dot(vec4<f32>(bytes4(T[2u * gi])) * signs(sg, 0u), x4(xb))
         + dot(vec4<f32>(bytes4(T[2u * gi + 1u])) * signs(sg, 4u), x4(xb + 4u));
    }
    acc += d * f32(2u * (b >> 28u) + 1u) * s;
  }
  return acc;
}
""",
    "iq3xxs": """
const BW = 25u;
fn signs(s: u32, sh: u32) -> vec4<f32> {
  return vec4<f32>(1.0) - 2.0 * vec4<f32>((vec4<u32>(s) >> (vec4<u32>(0u, 1u, 2u, 3u) + vec4<u32>(sh))) & vec4<u32>(1u));
}
fn bdot(wb: u32, xo: u32) -> f32 {
  let d = unpack2x16float(W[wb]).x * 0.25;
  var acc = 0.0;
  for (var ib = 0u; ib < 8u; ib++) {
    let aux = W[wb + 17u + ib];
    var s = 0.0;
    for (var l = 0u; l < 4u; l++) {
      let i1 = by(wb, 4u + 8u * ib + 2u * l); let i2 = by(wb, 5u + 8u * ib + 2u * l);
      let sg = T[768u + ((aux >> (7u * l)) & 127u)];
      let xb = xo + 32u * ib + 8u * l;
      s += dot(vec4<f32>(bytes4(T[512u + i1])) * signs(sg, 0u), x4(xb))
         + dot(vec4<f32>(bytes4(T[512u + i2])) * signs(sg, 4u), x4(xb + 4u));
    }
    acc += d * f32(2u * (aux >> 28u) + 1u) * s;
  }
  return acc;
}
""",
}

_GEMV_F32 = _HEAD + _WF + """
fn rowdot(w0: u32, xo: u32) -> f32 {
  var acc = vec4<f32>(0.0);
  var c = 0u;
  for (; c + 4u <= op.b; c += 4u) {
    acc += vec4<f32>(W[w0 + c], W[w0 + c + 1u], W[w0 + c + 2u], W[w0 + c + 3u]) * x4(xo + c);
  }
  var t = acc.x + acc.y + acc.z + acc.w;
  for (; c < op.b; c++) { t += W[w0 + c] * A[xo + c]; }
  return t;
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let r = gid.x;
  if (r >= op.a) { return; }
  if (op.e == 0u) {
    A[op.d + r] = rowdot(r * op.b, op.c);
  } else if (op.e == 1u) {
    let E = u32(A[op.f + r / op.h]);
    A[op.d + r] = rowdot((E * op.h + r % op.h) * op.b, op.c);
  } else {
    var acc = 0.0;
    for (var e = 0u; e < op.g; e++) {
      let E = u32(A[op.f + e]);
      acc += A[op.f + op.g + e] * rowdot((E * op.h + r) * op.b, op.c + e * op.b);
    }
    A[op.d + r] = acc;
  }
}
"""

_SHADERS = {
    # a src  b dst  c n  d weights (P)  fa eps
    "norm": (_HEAD + _P + """
@compute @workgroup_size(1)
fn main() {
  var ss = 0.0;
  for (var i = 0u; i < op.c; i++) { let v = A[op.a + i]; ss += v * v; }
  let sc = inverseSqrt(ss / f32(op.c) + op.fa);
  for (var i = 0u; i < op.c; i++) { A[op.b + i] = A[op.a + i] * sc * P[op.d + i]; }
}"""),
    # A[b + i] += fa * A[a + i], i < c
    "add": (_HEAD + """
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= op.c) { return; }
  A[op.b + gid.x] += op.fa * A[op.a + gid.x];
}"""),
    # A[d + i] = silu(A[a + i]) * A[b + i], i < c
    "glu": (_HEAD + """
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= op.c) { return; }
  A[op.d + gid.x] = silu(A[op.a + gid.x]) * A[op.b + gid.x];
}"""),
    # a scores (overwritten)  b experts  c k  d out: k indices, k weights
    # e 1 = weights sum to one
    "route": (_HEAD + """
@compute @workgroup_size(1)
fn main() {
  var mx = -1e30;
  for (var e = 0u; e < op.b; e++) { mx = max(mx, A[op.a + e]); }
  var sum = 0.0;
  for (var e = 0u; e < op.b; e++) { let p = exp(A[op.a + e] - mx); A[op.a + e] = p; sum += p; }
  var tot = 0.0;
  for (var j = 0u; j < op.c; j++) {
    var best = 0u; var bv = -1.0;
    for (var e = 0u; e < op.b; e++) { if (A[op.a + e] > bv) { bv = A[op.a + e]; best = e; } }
    A[op.d + j] = f32(best);
    A[op.d + op.c + j] = bv / sum;
    tot += bv / sum;
    A[op.a + best] = -2.0;
  }
  if (op.e == 1u) { for (var j = 0u; j < op.c; j++) { A[op.d + op.c + j] /= tot; } }
}"""),
    # the shared expert joins in: A[f + i] += gate * A[b + i]
    # a x  b its output  c n  d gate weights (P)  e 1 = has a gate
    "shadd": (_HEAD + _P + """
@compute @workgroup_size(1)
fn main() {
  var g = 1.0;
  if (op.e == 1u) {
    var t = 0.0;
    for (var i = 0u; i < op.c; i++) { t += P[op.d + i] * A[op.a + i]; }
    g = 1.0 / (1.0 + exp(-t));
  }
  for (var i = 0u; i < op.c; i++) { A[op.f + i] += g * A[op.b + i]; }
}"""),
    # delta net, the short convolution over the last few tokens, per channel
    # a in  b out  c channels  d kernel  e state (S)  f weights (P)
    "conv": (_HEAD + _P + _S + """
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= op.c) { return; }
  let kc = op.d; let st = op.e + c * (kc - 1u); let w = op.f + c * kc;
  let v = A[op.a + c];
  var sum = v * P[w + kc - 1u];
  for (var i = 0u; i + 1u < kc; i++) { sum += S[st + i] * P[w + i]; }
  for (var i = 0u; i + 2u < kc; i++) { S[st + i] = S[st + i + 1u]; }
  S[st + kc - 2u] = v;
  A[op.b + c] = silu(sum);
}"""),
    # unit length, per group: a base  b groups  c size  fa eps
    "l2n": (_HEAD + """
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= op.b) { return; }
  let o = op.a + gid.x * op.c;
  var ss = 0.0;
  for (var j = 0u; j < op.c; j++) { ss += A[o + j] * A[o + j]; }
  let sc = inverseSqrt(ss + op.fa);
  for (var j = 0u; j < op.c; j++) { A[o + j] *= sc; }
}"""),
    # delta net, one head: decay the matrix, write key -> value, read with
    # the query.  a conv output  b output gate  c beta/alpha  d out  e key
    # heads  f value heads  g state size  h bit 0: beta and alpha are two
    # matrices, bit 1: key heads cycle  i dt (P)  j a (P)  k norm (P)
    # l matrices (S)  fa eps
    "heads": (_HEAD + _P + _S + """
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let hh = gid.x;
  if (hh >= op.f) { return; }
  let nk = op.e; let nv = op.f; let ds = op.g; let rf = nv / nk; let key = nk * ds;
  var g = hh / rf;
  if ((op.h & 2u) != 0u) { g = hh % nk; }
  let r = hh % rf;
  var bi = A[op.c + g * 2u * rf + r];
  var ai = A[op.c + g * 2u * rf + rf + r];
  if ((op.h & 1u) != 0u) { bi = A[op.c + hh]; ai = A[op.c + nv + hh]; }
  let beta = 1.0 / (1.0 + exp(-bi));
  let al = ai + P[op.i + hh];
  var sp = al;
  if (al <= 20.0) { sp = log(1.0 + exp(al)); }
  let decay = exp(sp * P[op.j + hh]);
  let qo = op.a + g * ds; let ko = op.a + key + g * ds; let vo = op.a + 2u * key + hh * ds;
  let M = op.l + hh * ds * ds; let oo = op.d + hh * ds;
  let oscale = inverseSqrt(f32(ds));
  var ss = 0.0;
  for (var j = 0u; j < ds; j++) {
    let mj = M + j * ds;
    var dk = 0.0;
    for (var i = 0u; i < ds; i++) { let m = S[mj + i] * decay; S[mj + i] = m; dk += m * A[ko + i]; }
    let dl = (A[vo + j] - dk) * beta;
    var dq = 0.0;
    for (var i = 0u; i < ds; i++) { let m = S[mj + i] + dl * A[ko + i]; S[mj + i] = m; dq += m * A[qo + i]; }
    let ov = dq * oscale;
    A[oo + j] = ov;
    ss += ov * ov;
  }
  let sc = inverseSqrt(ss / f32(ds) + op.fa);
  for (var j = 0u; j < ds; j++) {
    A[oo + j] = A[oo + j] * sc * P[op.k + j] * silu(A[op.b + hh * ds + j]);
  }
}"""),
    # attention, a query head: its norm, then the rotation for this position
    # a raw q  b stride between heads  c head size  d out  e norm (P) or none
    # f rotated dims  g cos (P)  h sin (P)  i 1 = neighbours turn together
    "qprep": (_HEAD + _P + _TOK + """
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let src = op.a + gid.x * op.b; let dst = op.d + gid.x * op.c;
  var sc = 1.0;
  if (op.e != 0xFFFFFFFFu) {
    var ss = 0.0;
    for (var j = 0u; j < op.c; j++) { ss += A[src + j] * A[src + j]; }
    sc = inverseSqrt(ss / f32(op.c) + op.fa);
  }
  for (var j = 0u; j < op.c; j++) {
    var v = A[src + j] * sc;
    if (op.e != 0xFFFFFFFFu) { v *= P[op.e + j]; }
    A[dst + j] = v;
  }
  let half = op.f / 2u; let co = op.g + tok.pos * half; let so = op.h + tok.pos * half;
  for (var i = 0u; i < half; i++) {
    var ia = dst + i; var ib = dst + i + half;
    if (op.i == 1u) { ia = dst + 2u * i; ib = ia + 1u; }
    let a = A[ia]; let b = A[ib];
    A[ia] = a * P[co + i] - b * P[so + i];
    A[ib] = b * P[co + i] + a * P[so + i];
  }
}"""),
    # attention, a key/value head: norm and rotate the key, keep both
    # a k  b v  c head size  d key/value heads  e norm (P) or none
    # f rotated dims  g cos  h sin  i pairs  j keys (S)  k values (S)
    "kvprep": (_HEAD + _P + _S + _TOK + """
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let src = op.a + gid.x * op.c;
  let kd = op.j + (tok.pos * op.d + gid.x) * op.c;
  let vd = op.k + (tok.pos * op.d + gid.x) * op.c;
  var sc = 1.0;
  if (op.e != 0xFFFFFFFFu) {
    var ss = 0.0;
    for (var j = 0u; j < op.c; j++) { ss += A[src + j] * A[src + j]; }
    sc = inverseSqrt(ss / f32(op.c) + op.fa);
  }
  for (var j = 0u; j < op.c; j++) {
    var v = A[src + j] * sc;
    if (op.e != 0xFFFFFFFFu) { v *= P[op.e + j]; }
    S[kd + j] = v;
    S[vd + j] = A[op.b + gid.x * op.c + j];
  }
  let half = op.f / 2u; let co = op.g + tok.pos * half; let so = op.h + tok.pos * half;
  for (var i = 0u; i < half; i++) {
    var ia = kd + i; var ib = kd + i + half;
    if (op.i == 1u) { ia = kd + 2u * i; ib = ia + 1u; }
    let a = S[ia]; let b = S[ib];
    S[ia] = a * P[co + i] - b * P[so + i];
    S[ib] = b * P[co + i] + a * P[so + i];
  }
}"""),
    # attention, a head over every token so far
    # a q  b head size  c key/value heads  d query heads per key head
    # e scratch  f scratch per head  g out  h gate source or none
    # i stride of the gate source  j keys (S)  k values (S)  fa scale
    "attn": (_HEAD + _S + _TOK + """
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let h = gid.x; let hd = op.b; let g = h / op.d;
  let q = op.a + h * hd; let sc = op.e + h * op.f; let o = op.g + h * hd;
  let T = tok.pos + 1u;
  var mx = -1e30;
  for (var t = 0u; t < T; t++) {
    let ko = op.j + (t * op.c + g) * hd;
    var s = 0.0;
    for (var j = 0u; j < hd; j++) { s += A[q + j] * S[ko + j]; }
    s *= op.fa;
    A[sc + t] = s;
    mx = max(mx, s);
  }
  var sum = 0.0;
  for (var t = 0u; t < T; t++) { let p = exp(A[sc + t] - mx); A[sc + t] = p; sum += p; }
  for (var j = 0u; j < hd; j++) { A[o + j] = 0.0; }
  for (var t = 0u; t < T; t++) {
    let p = A[sc + t] / sum;
    let vo = op.k + (t * op.c + g) * hd;
    for (var j = 0u; j < hd; j++) { A[o + j] += p * S[vo + j]; }
  }
  if (op.h != 0xFFFFFFFFu) {
    let go = op.h + h * op.i + hd;
    for (var j = 0u; j < hd; j++) { A[o + j] *= 1.0 / (1.0 + exp(-A[go + j])); }
  }
}"""),
}
# which of P, S, the per-token block, the weights and the tables each uses
_USES = {"norm": "P", "add": "", "glu": "", "route": "", "shadd": "P",
         "conv": "PS", "l2n": "", "heads": "PS", "qprep": "PK", "kvprep": "PSK",
         "attn": "SK"}


def _tables() -> np.ndarray:
    """The two codebooks and the sign patterns, from the core's own header."""
    s = (Path(__file__).parent / "core" / "tables.h").read_text()

    def arr(name):
        m = re.search(name + r"\[\d+\]\s*=\s*\{(.*?)\};", s, re.S)
        return [int(v, 0) for v in re.findall(r"0x[0-9a-fA-F]+|\d+", m.group(1))]
    g2 = np.array(arr("iq2xxs_grid"), dtype=np.uint64).view(np.uint32)     # 512
    g3 = np.array(arr("iq3xxs_grid"), dtype=np.uint32)                     # 256
    ks = np.array(arr("ksigns_iq2xs"), dtype=np.uint32)                    # 128
    if (g2.size, g3.size, ks.size) != (512, 256, 128):
        raise GpuUnavailable("the weight tables could not be read")
    return np.concatenate([g2, g3, ks])


def pack(raw: np.ndarray, ftype: int) -> np.ndarray:
    """A tensor's bytes as the shader reads them: every block starting on a
    32-bit word. Q4_K and Q5_K already do. The others get two bytes of
    padding per block (after the scale for the IQ formats, so the words that
    follow line up; at the end for Q6_K)."""
    raw = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1)
    if ftype in (12, 13):
        return raw.view(np.uint32)
    b = BLOCK_BYTES[ftype]
    blocks = raw.reshape(-1, b)
    out = np.zeros((blocks.shape[0], FORMATS[ftype][1] * 4), dtype=np.uint8)
    if ftype == 14:
        out[:, :b] = blocks
    else:
        out[:, :2] = blocks[:, :2]
        out[:, 4:] = blocks[:, 2:]
    return out.reshape(-1).view(np.uint32)


# ---------------------------------------------------------- which adapter
def adapters() -> list[dict]:
    """Every graphics processor WebGPU can see, best first."""
    try:
        import wgpu
    except Exception as e:
        raise GpuUnavailable(f"the wgpu package is not installed (pip install wgpu): {e}")
    out = []
    try:
        found = wgpu.gpu.enumerate_adapters_sync()
    except Exception as e:
        raise GpuUnavailable(f"no graphics processor could be opened: {e}")
    for a in found:
        info = dict(a.info)
        kind = str(info.get("adapter_type", ""))
        backend = str(info.get("backend_type", ""))
        if kind == "CPU" or backend == "OpenGL":
            continue
        rank = (2 if kind == "DiscreteGPU" else 1,
                {"Metal": 3, "Vulkan": 2, "D3D12": 1}.get(backend, 0))
        out.append({"adapter": a, "name": str(info.get("device", "")), "kind": kind,
                    "backend": backend, "rank": rank})
    out.sort(key=lambda d: d["rank"], reverse=True)
    return out


def wanted() -> str:
    """auto, cpu or gpu: REVO_DEVICE, else auto."""
    v = os.environ.get("REVO_DEVICE", "").strip().lower()
    return v if v in ("cpu", "gpu") else "auto"


def choose(device: str = "auto") -> dict:
    """The adapter to use, or GpuUnavailable saying why not.

    auto and gpu both take the best graphics processor there is: a separate
    card first, then one built into the processor (an Apple Silicon Mac's,
    or Intel or AMD graphics). With none, the processor runs the model as
    it always has."""
    if device == "cpu":
        raise GpuUnavailable("the processor was asked for")
    found = adapters()
    if not found:
        raise GpuUnavailable("no graphics processor found")
    return found[0]


def shared_memory_fits(fm, ad: dict) -> None:
    """A GPU built into the processor keeps its copy of the weights in the
    machine's own RAM. When that copy does not fit in what is free, the
    model stays on the processor, which reads the file in place."""
    if ad["kind"] == "DiscreteGPU":
        return
    try:
        import psutil
        free = psutil.virtual_memory().available
        size = sum(os.path.getsize(p) for p in fm.file.paths)
    except Exception:
        return
    if size + (2 << 30) > free:
        raise GpuUnavailable(
            f"{ad['name']} shares the machine's RAM, and the model "
            f"({size / 2**30:.1f} GB) does not fit in the {free / 2**30:.1f} GB "
            f"that is free")


# ------------------------------------------------------------- the decoder
class GpuDecoder:
    """One token at a time on the GPU, for a FastModel that is already open."""

    def __init__(self, fm, device: str = "auto"):
        import wgpu
        self.wgpu = wgpu
        self.fm = fm
        self._why_not(fm)
        ad = choose(device)
        if device != "gpu":               # asked for outright: try it anyway
            shared_memory_fits(fm, ad)
        self.name, self.backend = ad["name"], ad["backend"]
        lim = ad["adapter"].limits
        self.max_bind = int(lim["max-storage-buffer-binding-size"])
        self.max_buf = int(lim["max-buffer-size"])
        self.dev = ad["adapter"].request_device_sync(required_limits={
            "max-buffer-size": self.max_buf,
            "max-storage-buffer-binding-size": self.max_bind})
        self._pipes: dict = {}
        self._ops: list = []          # (pipeline, bind group, work groups)
        self._keep: list = []
        self.weight_bytes = 0
        self._snaps: dict = {}
        self._build()

    # -- can this model run here at all ------------------------------------
    @staticmethod
    def _why_not(fm) -> None:
        g = lambda n, d=None: getattr(fm, n, d)
        if g("_c") is None:
            raise GpuUnavailable("this model is not one the compiled core runs a token at a time")
        if g("xc_on"):
            raise GpuUnavailable("the model is bigger than its RAM limit, and the GPU "
                                 "path needs all of it in memory")
        for flag, what in (("mla", "latent attention"), ("hc", "Qwen4's streams"),
                           ("gpt_oss", "gpt-oss"), ("gemma", "Gemma"), ("glimmer", "Muse Glimmer"),
                           ("step", "Step 3.5"),
                           ("llama4", "Llama 4"), ("nemo", "Mistral 5 Nano"),
                           ("sigmoid_gate", "sigmoid gating"),
                           ("granite", "Granite's scales")):
            if g(flag):
                raise GpuUnavailable(f"{what} is not on the GPU yet")
        if g("resid_scale") or g("attn_scale") or g("temp_beta") or g("w_scale") \
                or g("min_w") or (g("n_group") or 0) > 1 or g("ple") is not None:
            raise GpuUnavailable("this model's attention or expert weighting is not on the GPU yet")
        c = fm.cfg
        if c.head_dim % 2 or c.n_head % c.n_head_kv:
            raise GpuUnavailable("unexpected head sizes")
        for L in range(c.n_layer):
            p = f"blk.{L}."
            if fm._own_tables(L) or fm._windowed(L) or fm._no_rope(L):
                raise GpuUnavailable("per-layer rotation or windows are not on the GPU yet")
            for nm in ("post_attn", "post_ffn", "attn_sinks"):
                if fm._norm.get(p + nm) is not None:
                    raise GpuUnavailable(f"{nm} is not on the GPU yet")
            if any(fm._bias.get(p + nm) is not None
                   for nm in ("attn_q", "attn_k", "attn_v", "attn_output")):
                raise GpuUnavailable("attention biases are not on the GPU yet")
            e = fm._exp[L]
            if e is not None and (e.fused or e.b_router is not None or e.probs_b is not None
                                  or any(b is not None for b in e.bias)):
                raise GpuUnavailable("this expert layout is not on the GPU yet")

    # -- buffers -------------------------------------------------------------
    def _buffer(self, nbytes: int, usage) -> object:
        nbytes = max(16, (int(nbytes) + 3) & ~3)
        if nbytes > self.max_buf:
            raise GpuUnavailable(f"a {nbytes / 2**30:.1f} GB buffer is more than "
                                 f"{self.name} allows")
        return self.dev.create_buffer(size=nbytes, usage=usage)

    def _upload(self, arr: np.ndarray, usage=None, step: int = 32 << 20) -> object:
        U = self.wgpu.BufferUsage
        usage = usage if usage is not None else U.STORAGE | U.COPY_DST
        a = np.ascontiguousarray(arr).reshape(-1)
        raw = a.view(np.uint8)
        buf = self._buffer(raw.size, usage)
        for off in range(0, raw.size, step):
            part = raw[off:off + step]
            if part.size % 4:
                part = np.concatenate([part, np.zeros(4 - part.size % 4, np.uint8)])
            self.dev.queue.write_buffer(buf, off, part)
        return buf

    def _weights(self, ftype: int, ptr: int, dense, rows: int, cols: int):
        """A matrix on the GPU: (shader, buffer, blocks or columns per row)."""
        if ftype < 0 or dense is not None:
            a = np.ascontiguousarray(dense, dtype=np.float32).reshape(rows, cols)
            if a.nbytes > self.max_bind:
                raise GpuUnavailable("a float matrix is too large for one GPU binding")
            self.weight_bytes += a.nbytes
            return "f32", self._upload(a), cols
        if ftype not in FORMATS or cols % 256:
            raise GpuUnavailable(f"weight format {ftype} is not on the GPU yet")
        kind, bw = FORMATS[ftype]
        nb = cols // 256
        total = rows * nb * BLOCK_BYTES[ftype]
        if rows * nb * bw * 4 > self.max_bind:
            raise GpuUnavailable(f"a {rows * nb * bw * 4 / 2**30:.1f} GB tensor is more "
                                 f"than {self.name} lets a shader see at once")
        raw = np.ctypeslib.as_array((ctypes.c_uint8 * total).from_address(int(ptr)))
        U = self.wgpu.BufferUsage
        buf = self._buffer(rows * nb * bw * 4, U.STORAGE | U.COPY_DST)
        per = max(1, (32 << 20) // (nb * BLOCK_BYTES[ftype])) * nb    # whole rows
        bb, done = BLOCK_BYTES[ftype], 0
        for r0 in range(0, rows * nb, per):
            part = pack(raw[r0 * bb:(r0 + per) * bb], ftype)
            self.dev.queue.write_buffer(buf, done, part)       # no second copy
            done += part.nbytes
        self.weight_bytes += done
        return kind, buf, nb

    def _mat(self, m):
        if getattr(m, "half", 0):          # 16-bit floats: sent as float32
            return self._weights(-1, 0, m.as_float(), m.rows, m.cols)
        return self._weights(m.ctype, 0 if m.dense is not None else m.ptr, m.dense,
                             m.rows, m.cols)

    # -- pipelines and operations -------------------------------------------
    def _pipe(self, name: str):
        if name not in self._pipes:
            if name == "gemv_f32":
                src, uses = _GEMV_F32, "W"
            elif name.startswith("gemv_"):
                kind = name[5:]
                src = _HEAD + _W + (_T if kind.startswith("iq") else "") + _BYTES \
                    + _BDOT[kind] + _GEMV_MAIN
                uses = "W" + ("T" if kind.startswith("iq") else "")
            else:
                src, uses = _SHADERS[name], _USES[name]
            mod = self.dev.create_shader_module(code=src)
            pipe = self.dev.create_compute_pipeline(
                layout="auto", compute={"module": mod, "entry_point": "main"})
            self._pipes[name] = (pipe, uses)
        return self._pipes[name]

    def _op(self, name: str, groups: int, ints=(), floats=(), S=None, W=None) -> None:
        U = self.wgpu.BufferUsage
        pipe, uses = self._pipe(name)
        data = np.zeros(16, dtype=np.uint32)
        data[:len(ints)] = np.asarray(ints, dtype=np.uint64).astype(np.uint32)
        data[12:12 + len(floats)] = np.asarray(floats, dtype=np.float32).view(np.uint32)
        ub = self.dev.create_buffer_with_data(data=data.tobytes(), usage=U.UNIFORM)
        entries = [{"binding": 0, "resource": {"buffer": ub}},
                   {"binding": 1, "resource": {"buffer": self.A}}]
        if "P" in uses:
            entries.append({"binding": 2, "resource": {"buffer": self.P}})
        if "S" in uses:
            entries.append({"binding": 3, "resource": {"buffer": S}})
        if "K" in uses:
            entries.append({"binding": 4, "resource": {"buffer": self.tok}})
        if "W" in uses:
            entries.append({"binding": 5, "resource": {"buffer": W}})
        if "T" in uses:
            entries.append({"binding": 6, "resource": {"buffer": self.T}})
        bg = self.dev.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=entries)
        self._keep.append(ub)
        self._ops.append((pipe, bg, int(groups)))

    def _gemv(self, w, rows: int, x: int, y: int, mode: int = 0, sel: int = 0,
              k: int = 0, per: int = 0) -> None:
        kind, buf, n = w
        self._op("gemv_" + kind, (rows + 63) // 64,
                 ints=(rows, n, x, y, mode, sel, k, per), W=buf)

    # -- the model -----------------------------------------------------------
    def _build(self) -> None:
        fm, U = self.fm, self.wgpu.BufferUsage
        c = fm.cfg
        E, nh, nkv, hd = c.hidden, c.n_head, c.n_head_kv, c.head_dim
        self.E, self.n_ctx, self.n_vocab = E, int(fm.n_ctx), int(fm.out.rows)
        eps = float(c.rms_eps)
        rec = bool(fm.rec)
        nk, nv, ds, kc = (fm.nk, fm.nv, fm.d_state, fm.d_conv) if rec else (0, 0, 0, 0)
        key, val = nk * ds, nv * ds
        cd = 2 * key + val
        Aq = nh * hd
        QW = 2 * Aq if rec else Aq               # a gated layer's q carries its gate
        nrot = int(fm.n_rot) or hd
        k_used, ne = int(fm.n_used or 0), int(fm.n_expert or 0)
        first = next((e for e in fm._exp if e is not None), None)
        n_ff = first.n_ff if first is not None else 0
        wide = max([n_ff * max(k_used, 1)] + [m.rows for nm, m in fm._mat.items()
                                              if nm.endswith(("ffn_gate", "ffn_gate_shexp"))])

        # the float parameters, one buffer
        parts, at = [], 0

        def par(a) -> int:
            nonlocal at
            a = np.ascontiguousarray(a, dtype=np.float32).reshape(-1)
            parts.append(a)
            at += a.size
            return at - a.size
        half = nrot // 2
        cos = par(np.asarray(fm._cos)[:self.n_ctx, :half])
        sin = par(np.asarray(fm._sin)[:self.n_ctx, :half])

        # the activations, one buffer
        off, sizes = {}, (("h", E), ("x", E), ("ao", E), ("tmp", E),
                          ("q", max(QW, cd, 4)), ("qr", Aq), ("kk", nkv * hd),
                          ("vv", nkv * hd), ("att", Aq), ("z", max(val, 4)),
                          ("ba", max(2 * nv, 4)), ("cv", max(cd, 4)), ("o", max(val, 4)),
                          ("probs", max(ne, 4)), ("sel", max(2 * k_used, 4)),
                          ("fg", wide), ("fu", wide), ("fa", wide),
                          ("sc", nh * self.n_ctx), ("logits", self.n_vocab))
        n_act = 0
        for name, n in sizes:
            off[name] = n_act
            n_act += (int(n) + 3) & ~3
        self.off = off
        if n_act * 4 > self.max_bind:
            raise GpuUnavailable("the context is too long for one GPU binding")
        self.A = self._buffer(n_act * 4, U.STORAGE | U.COPY_DST | U.COPY_SRC)
        self.tok = self.dev.create_buffer(size=16, usage=U.UNIFORM | U.COPY_DST)
        self.T = self._upload(_tables())

        # the running state: delta-net layers in one buffer, keys and values
        # in one per attention layer
        n_rec = sum(fm._rec_layers) if rec else 0
        per_rec = cd * (kc - 1) + nv * ds * ds if rec else 0
        self.S = self._buffer(max(n_rec * per_rec, 4) * 4,
                              U.STORAGE | U.COPY_DST | U.COPY_SRC)
        kv_floats = self.n_ctx * nkv * hd
        if 2 * kv_floats * 4 > self.max_bind:
            raise GpuUnavailable("the context is too long for one GPU binding")
        self.KV = []
        self.kv_bytes = 0

        pairs = 1 if fm.rope_pairs else 0
        plan: list = []                         # filled after P exists
        ri = 0
        for L in range(c.n_layer):
            p = f"blk.{L}."
            nm = fm._norm
            plan.append(("norm", 1, (off["h"], off["x"], E, par(nm[p + "attn_norm"])), (eps,)))
            if rec and fm._rec_layers[L]:
                has_al = p + "ssm_alpha" in fm._mat
                wq = self._mat(fm._mat[p + "attn_qkv"])
                wz = self._mat(fm._mat[p + "attn_gate"])
                wso = self._mat(fm._mat[p + "ssm_out"])
                plan.append(("gemv", wq, cd, off["x"], off["q"]))
                plan.append(("gemv", wz, val, off["x"], off["z"]))
                if has_al:
                    plan.append(("gemv", self._mat(fm._mat[p + "ssm_beta"]), nv,
                                 off["x"], off["ba"]))
                    plan.append(("gemv", self._mat(fm._mat[p + "ssm_alpha"]), nv,
                                 off["x"], off["ba"] + nv))
                else:
                    plan.append(("gemv", self._mat(fm._mat[p + "ssm_ba"]), 2 * nv,
                                 off["x"], off["ba"]))
                base = ri * per_rec
                plan.append(("conv", (cd + 63) // 64,
                             (off["q"], off["cv"], cd, kc, base,
                              par(nm[p + "ssm_conv1d.weight"])), (), self.S))
                plan.append(("l2n", 2 * nk, (off["cv"], 2 * nk, ds), (eps,)))
                plan.append(("heads", nv,
                             (off["cv"], off["z"], off["ba"], off["o"], nk, nv, ds,
                              (1 if has_al else 0) | (2 if has_al else 0),
                              par(nm[p + "ssm_dt.bias"]), par(nm[p + "ssm_a"]),
                              par(nm[p + "ssm_norm.weight"]), base + cd * (kc - 1)),
                             (eps,), self.S))
                plan.append(("gemv", wso, E, off["o"], off["ao"]))
                ri += 1
            else:
                kv = self._buffer(2 * kv_floats * 4, U.STORAGE | U.COPY_DST)
                self.KV.append(kv)
                self.kv_bytes += 2 * kv_floats * 4
                stride = 2 * hd if rec else hd
                qn, kn = nm.get(p + "attn_q_norm"), nm.get(p + "attn_k_norm")
                plan.append(("gemv", self._mat(fm._mat[p + "attn_q"]), nh * stride,
                             off["x"], off["q"]))
                plan.append(("gemv", self._mat(fm._mat[p + "attn_k"]), nkv * hd,
                             off["x"], off["kk"]))
                plan.append(("gemv", self._mat(fm._mat[p + "attn_v"]), nkv * hd,
                             off["x"], off["vv"]))
                plan.append(("qprep", nh,
                             (off["q"], stride, hd, off["qr"],
                              par(qn) if qn is not None else NONE, nrot, cos, sin, pairs),
                             (eps,)))
                plan.append(("kvprep", nkv,
                             (off["kk"], off["vv"], hd, nkv,
                              par(kn) if kn is not None else NONE, nrot, cos, sin, pairs,
                              0, kv_floats), (eps,), kv))
                plan.append(("attn", nh,
                             (off["qr"], hd, nkv, nh // nkv, off["sc"], self.n_ctx,
                              off["att"], off["q"] if rec else NONE, stride, 0, kv_floats),
                             (1.0 / float(np.sqrt(hd)),), kv))
                plan.append(("gemv", self._mat(fm._mat[p + "attn_output"]), E,
                             off["att"], off["ao"]))
            plan.append(("add", (E + 63) // 64, (off["ao"], off["h"], E), (1.0,)))

            plan.append(("norm", 1, (off["h"], off["x"], E, par(nm[p + "ffn_norm"])), (eps,)))
            e = fm._exp[L]
            if e is None:
                g_, u_, d_ = (fm._mat[p + n] for n in ("ffn_gate", "ffn_up", "ffn_down"))
                nf = g_.rows
                plan.append(("gemv", self._mat(g_), nf, off["x"], off["fg"]))
                plan.append(("gemv", self._mat(u_), nf, off["x"], off["fu"]))
                plan.append(("glu", (nf + 63) // 64, (off["fg"], off["fu"], nf, off["fa"])))
                plan.append(("gemv", self._mat(d_), E, off["fa"], off["tmp"]))
            else:
                k = min(k_used, e.n_expert)
                router = self._weights(-1, 0, e.router, e.n_expert, E)
                plan.append(("gemv", router, e.n_expert, off["x"], off["probs"]))
                plan.append(("route", 1, (off["probs"], e.n_expert, k, off["sel"],
                                          1 if fm.moe_norm else 0)))
                ws = []
                for i, (rows, cols) in enumerate(((e.n_ff, E), (e.n_ff, E), (E, e.n_ff))):
                    dense = e.keep[i] if e.t[i] < 0 else None
                    ws.append(self._weights(e.t[i], e.p[i], dense, e.n_expert * rows, cols))
                plan.append(("gemv", ws[0], k * e.n_ff, off["x"], off["fg"], 1,
                             off["sel"], k, e.n_ff))
                plan.append(("gemv", ws[1], k * e.n_ff, off["x"], off["fu"], 1,
                             off["sel"], k, e.n_ff))
                plan.append(("glu", (k * e.n_ff + 63) // 64,
                             (off["fg"], off["fu"], k * e.n_ff, off["fa"])))
                plan.append(("gemv", ws[2], E, off["fa"], off["tmp"], 2, off["sel"], k, E))
                if p + "ffn_gate_shexp" in fm._mat:
                    sg, su, sd = (fm._mat[p + n] for n in
                                  ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"))
                    fs = sg.rows
                    gate = nm.get(p + "ffn_gate_inp_shexp.weight")
                    plan.append(("gemv", self._mat(sg), fs, off["x"], off["fg"]))
                    plan.append(("gemv", self._mat(su), fs, off["x"], off["fu"]))
                    plan.append(("glu", (fs + 63) // 64, (off["fg"], off["fu"], fs, off["fa"])))
                    plan.append(("gemv", self._mat(sd), E, off["fa"], off["ao"]))
                    plan.append(("shadd", 1, (off["x"], off["ao"], E,
                                              par(gate) if gate is not None else 0,
                                              1 if gate is not None else 0, off["tmp"])))
            plan.append(("add", (E + 63) // 64, (off["tmp"], off["h"], E), (1.0,)))
        n_body = len(plan)
        plan.append(("norm", 1, (off["h"], off["x"], E, par(fm._norm["output_norm"])), (eps,)))
        plan.append(("gemv", self._mat(fm.out), self.n_vocab, off["x"], off["logits"]))

        self.P = self._upload(np.concatenate(parts) if parts else np.zeros(4, np.float32))
        for item in plan:
            if item[0] == "gemv":
                self._gemv(*item[1:])
            else:
                name, groups, ints = item[0], item[1], item[2]
                floats = item[3] if len(item) > 3 else ()
                S = item[4] if len(item) > 4 else None
                self._op(name, groups, ints, floats, S=S)
        self._n_body = n_body
        self._zero = np.zeros(1 << 20, dtype=np.uint8).tobytes()
        self.reset()

    # -- running -------------------------------------------------------------
    def decode(self, h: np.ndarray, pos: int, want_logits: bool = True):
        """One token: h is its embedding, pos its place. Returns the scores
        for the next token, or None when they were not asked for."""
        if pos >= self.n_ctx:
            raise ValueError(f"the window of {self.n_ctx} tokens is full")
        q = self.dev.queue
        q.write_buffer(self.tok, 0, np.array([pos, 0, 0, 0], dtype=np.uint32).tobytes())
        q.write_buffer(self.A, self.off["h"] * 4,
                       np.ascontiguousarray(h, dtype=np.float32).reshape(-1)[:self.E].tobytes())
        enc = self.dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        last = None
        for pipe, bg, groups in (self._ops if want_logits else self._ops[:self._n_body]):
            if pipe is not last:
                cp.set_pipeline(pipe)
                last = pipe
            cp.set_bind_group(0, bg)
            cp.dispatch_workgroups(groups)
        cp.end()
        q.submit([enc.finish()])
        if not want_logits:
            return None
        raw = q.read_buffer(self.A, self.off["logits"] * 4, self.n_vocab * 4)
        return np.frombuffer(raw, dtype=np.float32).reshape(1, -1).copy()

    def _clear(self, buf) -> None:
        enc = self.dev.create_command_encoder()
        enc.clear_buffer(buf)
        self.dev.queue.submit([enc.finish()])

    def reset(self) -> None:
        """Forget the conversation. Keys and values need no clearing: a
        token only ever reads the places before its own."""
        self._clear(self.S)
        self._snaps = {}

    def snapshot(self, pos: int) -> None:
        """Keep the delta-net state as it is after `pos` tokens (the newest
        three are kept), so a later prompt that shares that beginning does
        not have to be read again."""
        if not self.fm.rec:
            return
        U = self.wgpu.BufferUsage
        buf = self._buffer(self.S.size, U.STORAGE | U.COPY_DST | U.COPY_SRC)
        enc = self.dev.create_command_encoder()
        enc.copy_buffer_to_buffer(self.S, 0, buf, 0, self.S.size)
        self.dev.queue.submit([enc.finish()])
        self._snaps[int(pos)] = buf
        for old in sorted(self._snaps)[:-3]:
            self._snaps.pop(old).destroy()

    def truncate(self, n: int) -> int:
        """Go back to the newest kept state at or before n tokens; returns
        where that is (0 when there is none)."""
        if not self.fm.rec:
            return int(n)
        at = max((p for p in self._snaps if p <= n), default=0)
        if at > 0:
            enc = self.dev.create_command_encoder()
            enc.copy_buffer_to_buffer(self._snaps[at], 0, self.S, 0, self.S.size)
            self.dev.queue.submit([enc.finish()])
        else:
            self._clear(self.S)
        for p in [p for p in self._snaps if p > at]:
            self._snaps.pop(p).destroy()
        return at

    def describe(self) -> str:
        return (f"{self.name} ({self.backend}), "
                f"{self.weight_bytes / 2**30:.1f} GB of weights on it")

    def close(self) -> None:
        for b in list(self._snaps.values()) + self.KV + self._keep:
            try:
                b.destroy()
            except Exception:
                pass
        self._snaps, self.KV, self._keep, self._ops = {}, [], [], []
        for name in ("A", "P", "S", "T", "tok"):
            b = getattr(self, name, None)
            if b is not None:
                try:
                    b.destroy()
                except Exception:
                    pass
        self.dev = None


def gemv(ftype: int, raw: np.ndarray, rows: int, cols: int, x: np.ndarray,
         device: str = "gpu") -> np.ndarray:
    """y = W x on the GPU for one stored matrix: what the tests check the
    shaders with."""
    import wgpu
    ad = choose(device)
    lim = ad["adapter"].limits
    dev = ad["adapter"].request_device_sync(required_limits={
        "max-storage-buffer-binding-size": int(lim["max-storage-buffer-binding-size"])})
    U = wgpu.BufferUsage
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    act = np.zeros(cols + rows + 8, dtype=np.float32)
    act[:cols] = x
    A = dev.create_buffer_with_data(data=act.tobytes(),
                                    usage=U.STORAGE | U.COPY_SRC | U.COPY_DST)
    if ftype < 0:
        src, n = _GEMV_F32, cols
        Wb = dev.create_buffer_with_data(
            data=np.ascontiguousarray(raw, dtype=np.float32).tobytes(), usage=U.STORAGE)
    else:
        kind, _ = FORMATS[ftype]
        src = _HEAD + _W + (_T if kind.startswith("iq") else "") + _BYTES + _BDOT[kind] + _GEMV_MAIN
        n = cols // 256
        Wb = dev.create_buffer_with_data(data=pack(raw, ftype).tobytes(), usage=U.STORAGE)
    op = np.zeros(16, dtype=np.uint32)
    op[:4] = (rows, n, 0, cols)
    ub = dev.create_buffer_with_data(data=op.tobytes(), usage=U.UNIFORM)
    pipe = dev.create_compute_pipeline(layout="auto", compute={
        "module": dev.create_shader_module(code=src), "entry_point": "main"})
    entries = [{"binding": 0, "resource": {"buffer": ub}},
               {"binding": 1, "resource": {"buffer": A}},
               {"binding": 5, "resource": {"buffer": Wb}}]
    if ftype >= 0 and FORMATS[ftype][0].startswith("iq"):
        entries.append({"binding": 6, "resource": {"buffer": dev.create_buffer_with_data(
            data=_tables().tobytes(), usage=U.STORAGE)}})
    bg = dev.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=entries)
    enc = dev.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(pipe)
    cp.set_bind_group(0, bg)
    cp.dispatch_workgroups((rows + 63) // 64)
    cp.end()
    dev.queue.submit([enc.finish()])
    out = np.frombuffer(dev.queue.read_buffer(A, cols * 4, rows * 4), dtype=np.float32).copy()
    return out
