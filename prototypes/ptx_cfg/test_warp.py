"""The 32-lane warp lockstep executor (warp.py) on real nvcc PTX, proved in Bend.

    PYTHONPATH=<repo>:<repo>/prototypes/ptx_cfg python -m pytest -q prototypes/ptx_cfg/test_warp.py

k/warp_kernels.ptx is k/warp_kernels.cu as nvcc 13.3 writes it
(`nvcc -ptx -O3 -arch=compute_120a --use_fast_math`); k/backup_kernel.ptx is Scacchi's
backup_kernel<9>. Every positive case is a Bend derivation of each stored value against its
spec (vc._flat, LEMMA_STRICT=1); every negative case must be refused, for the stated reason.
"""
from __future__ import annotations

import os
import re
import time
import unittest
from pathlib import Path

os.environ["LEMMA_LLM"] = "0"

from lemma.core import Add, Const, Fn, IBin, IConst, Input, IVar, Max, Mul, Neg, Read, Sum

import backup_cases as bc
import fragment
import prover_patch  # noqa: F401  (the proof-writer patch the other drivers use)
import ptx
import sem
import symbolic
import warp
from ints import Unknown, const
from symbolic import F, I
from uop import Refused
from warp import Buf, Half, Spec, WarpRefused

HERE = Path(__file__).resolve().parent
TEXT = (HERE / "k/warp_kernels.ptx").read_text()
KERNELS = ptx.read_module(TEXT)
BACKUP = (HERE / bc.BACKUP_PTX).read_text()
C = IConst
TIMES = {}


def kernel(name, text=None):
    return ptx.read_module(text)[name] if text else KERNELS[name]


def entry_text(name):
    """The PTX text of one entry, for mutants."""
    m = re.search(r"\.visible \.entry " + name + r"\(.*?\n}\n", TEXT, re.S)
    return m.group(0)


def mutate(name, old, new, count=1):
    """The module with entry `name` changed: `old` -> `new`, exactly `count` occurrences."""
    body = entry_text(name)
    assert body.count(old) == count, (name, old, body.count(old))
    return TEXT.replace(body, body.replace(old, new))


def x(k):
    return Read("x", (C(k),))


def total(t="x"):
    return Sum("k", 32, Read(t, (IVar("k"),)))


# --- fa-5090 row softmax ----------------------------------------------------------------------

def s(t, r, c):
    return Read(t, (C(r), C(c) if isinstance(c, int) else c))


def row_max(t, r):
    """max over the 8 columns of row r: max[j:7](init = t[r, 0], t[r, j + 1])."""
    return Max("j", 7, s(t, r, IBin("+", IVar("j"), C(1))), s(t, r, 0))


def row_sum(t, r, m=None):
    m = m if m is not None else row_max(t, r)
    return Sum("k", 8, Fn("exp", Add(s(t, r, IVar("k")), Neg(m))))


def softmax(r, c, div=None):
    return Mul(Fn("exp", Add(s("s", r, c), Neg(row_max("s", r)))), Fn("recip", div or row_sum("s", r)))


def fa_args():
    return [Buf("s", (16, 8), 4), Buf("p", (16, 8), 4, out=True),
            Buf("row_max", (16,), 4, out=True), Buf("row_sum", (16,), 4, out=True)]


def fa_spec(p=softmax, m=lambda r: row_max("s", r), l=lambda r: row_sum("s", r)):
    # the row claims first: a wrong row spec fails before the 128 element claims run
    return Spec([Input("s", (16, 8))], {"row_max": ((16,), lambda i: m(i[0])), "row_sum": ((16,), lambda i: l(i[0])),
                                        "p": ((16, 8), lambda i: p(*i))})


def online_spec(rescale=True):
    """row_max: the max over both key tiles (16 columns). row_sum: the online-softmax
    recurrence, l1 * exp(m1 - m) + sum_k exp(s2[r, k] - m), with l1 tile 1's row sum at its
    own max m1 and m the max over both tiles. The closed form sum over all 16 columns of
    exp(s - m) is the same real, but Lemma's proof writer does not derive it (it does not
    distribute exp(m1 - m) over a sum before exp_add; a false negative, reported).
    `rescale=False` drops the exp(m1 - m) factor: a wrong spec."""
    def m(r):        # max over both key tiles: tile 1's row max, then tile 2's 8 columns
        return Max("j2", 8, s("s2", r, IVar("j2")), row_max("s1", r))

    def l(r):
        old = row_sum("s1", r)
        if rescale:
            old = Mul(old, Fn("exp", Add(row_max("s1", r), Neg(m(r)))))
        return Add(old, row_sum("s2", r, m(r)))
    return Spec([Input("s1", (16, 8)), Input("s2", (16, 8))],
                {"row_max": ((16,), lambda i: m(i[0])), "row_sum": ((16,), lambda i: l(i[0]))})


def online_args():
    return [Buf("s1", (16, 8), 4), Buf("s2", (16, 8), 4),
            Buf("row_max", (16,), 4, out=True), Buf("row_sum", (16,), 4, out=True)]


# --- Scacchi warp kernels --------------------------------------------------------------------

def sum_args(elem=4):
    return [Buf("x", (32,), elem), Buf("out", (32,), elem, out=True)]


def sum_spec(f=lambda i: total()):
    return Spec([Input("x", (32,))], {"out": ((32,), f)})


def product():
    out = x(0)
    for k in range(1, 32):
        out = Mul(out, x(k))
    return out


def suffix_spec():
    return Spec([Input("x", (32,))], {
        "suffix": ((32,), lambda i: Sum("k", 32 - i[0], Read("x", (IBin("+", IVar("k"), C(i[0])),)))),
        "total": ((32,), lambda i: total())})


def suffix_args():
    return [Buf("x", (32,), 4), Buf("suffix", (32,), 4, out=True), Buf("total", (32,), 4, out=True)]


ILLEGAL = (0, 3, 7, 8, 20, 31)


def ballot_case(illegal=ILLEGAL):
    inv = tuple(1 if a in illegal else 0 for a in range(32))
    kept = [a for a in range(32) if not inv[a]]
    args = [Buf("inv", (32,), 1, "int", data=inv), Buf("x", (32,), 4), Buf("idx", (32,), 4, "int", out=True),
            Buf("val", (32,), 4, out=True), Buf("count", (1,), 4, "int", out=True)]
    spec = Spec([Input("x", (32,))], {"val": ((len(kept),), lambda i: x(kept[i[0]]))},
                {"idx": {(j,): a for j, a in enumerate(kept)}, "count": {(0,): len(kept)}})
    return args, spec


# --- Scacchi backup_kernel<9>: the f64 warp total into stage 2 ------------------------------------

def stage2_values(nv, swap=False, tiny=bc.FLT_MIN):
    """S.wv[v] after stage 2, with tot the warp's sum of the 32 lane partials."""
    t = total("part")
    good = bc.gt(t, Const(0.0))
    uniform = symbolic.recip(Const(float(max(nv, 1))))
    out = []
    for v in range(nv):
        share = bc.divide(Read("wv", (C(v),)), bc.maximum(t, Const(tiny)))
        out.append(bc.where(good, uniform, share) if swap else bc.where(good, share, uniform))
    return out


def backup_stage2(nv=5, A=5, vlist=None, values=None, text=None, timeout=600):
    """backup_kernel<9> from the top of the block holding the f64 butterfly (`mov.b64 {lo, hi},
    %rd74`, five rounds of two 32-bit shuffles) through `bar.warp.sync`, stage 2's
    normalisation, to the next `bar.warp.sync`: all 32 lanes, lockstep.

    Hypotheses (entry registers and shared memory, not checked against the code before):
      %rd74   lane l's partial of tot: the real part[l]       %r12   the lane
      %r2285  nv          %r16, %r17, %r32   &S.w, &S.wv, &S.vlist (warp 0's region)
      S.wv[v] = wv[v] (real) and S.vlist[v] = vlist[v] for v < nv, S.w[a] = 0 for a < A.
    %rd10 (tot) is not a hypothesis: the warp computes it from the partials."""
    vlist = vlist if vlist is not None else list(range(nv))
    values = values if values is not None else stage2_values(nv)
    k = bc.entry(ptx.read_module(text or BACKUP))
    o = bc.offsets(A, 9)
    addr = {n: 4 * o[n] for n in ("w", "wv", "vlist")}
    label, _ = fragment.locate(k, "max.f64")
    block = k.blocks[label]
    first, split = block.instrs[0], block.instrs[1]
    if first.args != ("%p84", "%r12", "%r2285") or ".".join(split.op) != "mov.b64" or split.args[1] != "%rd74":
        raise Unknown(f"block {label} does not open with lane >= nv and the split of %rd74")
    cells = {}
    for v in range(nv):
        cells[addr["wv"] + 4 * v] = (4, F(Read("wv", (C(v),))))
        cells[addr["vlist"] + 4 * v] = (4, I(const(vlist[v]), 32))
    for a in range(A):
        cells[addr["w"] + 4 * a] = (4, F(Const(0.0)))

    def regs(lane):
        return {"%rd74": F(Read("part", (C(lane),))), "%r12": I(const(lane), 32), "%r2285": I(const(nv), 32),
                "%r16": I(const(addr["w"]), 32), "%r17": I(const(addr["wv"]), 32),
                "%r32": I(const(addr["vlist"]), 32)}
    run = warp.Warp(k, None, shared=cells).run(start=(label, 0), regs=regs, max_syncs=2)
    want = {}
    for v in range(nv):
        want[addr["wv"] + 4 * v] = (f"wv_{v}", values[v])
        want[addr["w"] + 4 * vlist[v]] = (f"w_{vlist[v]}", values[v])
    if set(run.mem.shared_written) != set(want):
        raise WarpRefused(f"stage 2 writes {sorted(set(run.mem.shared_written) ^ set(want))[:6]} beyond or "
                          "short of the spec's elements")
    claims = [(name, run.mem.cells[a][1].e, value) for a, (name, value) in sorted(want.items())]
    return run, warp.prove([Input("wv", (nv,)), Input("part", (32,))], claims, timeout)


# --- tests ---------------------------------------------------------------------------------------

class Timed(unittest.TestCase):
    def proves(self, name, args, spec, label=None, **kw):
        t0 = time.time()
        v = warp.verify(kernel(name, kw.pop("text", None)), args, spec, **kw)
        TIMES[label or name] = (time.time() - t0, v.claims, v.reason)
        self.assertTrue(v.proved, v.reason)
        return v

    def refused(self, name, args, spec, pattern, text=None, **kw):
        v = warp.verify(kernel(name, text), args, spec, **kw)
        self.assertFalse(v.proved, v.reason)
        self.assertRegex(v.reason, pattern)
        return v


HAND = r"""
.version 8.8
.target sm_120a
.address_size 64

.visible .entry votes(
	.param .u64 .ptr .align 1 votes_param_0,
	.param .u64 .ptr .align 1 votes_param_1
)
{
	.reg .pred 	%p<8>;
	.reg .b32 	%r<16>;
	.reg .b64 	%rd<8>;
	ld.param.b64 	%rd1, [votes_param_0];
	ld.param.b64 	%rd2, [votes_param_1];
	cvta.to.global.u64 	%rd3, %rd1;
	cvta.to.global.u64 	%rd4, %rd2;
	mov.u32 	%r1, %tid.x;
	mul.wide.u32 	%rd5, %r1, 4;
	add.s64 	%rd6, %rd3, %rd5;
	ld.global.nc.b32 	%r2, [%rd6];
	setp.ne.b32 	%p1, %r2, 0;
	vote.sync.all.pred 	%p2, %p1, -1;
	vote.sync.any.pred 	%p3, %p1, -1;
	vote.sync.uni.pred 	%p4, %p1, -1;
	selp.b32 	%r3, 1, 0, %p2;
	selp.b32 	%r4, 2, 0, %p3;
	selp.b32 	%r5, 4, 0, %p4;
	add.s32 	%r6, %r3, %r4;
	add.s32 	%r7, %r6, %r5;
	shfl.sync.up.b32 	%r8|%p5, %r1, 1, 0, -1;
	selp.b32 	%r9, %r8, 99, %p5;
	shl.b32 	%r10, %r9, 4;
	add.s32 	%r11, %r7, %r10;
	add.s64 	%rd7, %rd4, %rd5;
	st.global.b32 	[%rd7], %r11;
	ret;
}

.visible .entry twosites(
	.param .u64 .ptr .align 1 twosites_param_0
)
{
	.reg .pred 	%p<4>;
	.reg .b32 	%r<8>;
	mov.u32 	%r1, %tid.x;
	setp.lt.u32 	%p1, %r1, 16;
	@%p1 bra 	$L__A;
	shfl.sync.bfly.b32 	%r2|%p2, %r1, 1, 31, -1;
	bra.uni 	$L__END;
$L__A:
	shfl.sync.bfly.b32 	%r3|%p3, %r1, 2, 31, -1;
$L__END:
	ret;
}

.visible .entry waw(
	.param .u64 .ptr .align 1 waw_param_0
)
{
	.reg .b32 	%r<4>;
	.shared .align 4 .b8 sm[4];
	mov.u32 	%r1, %tid.x;
	mov.b32 	%r2, sm;
	st.shared.b32 	[%r2], %r1;
	bar.warp.sync 	-1;
	ret;
}

.visible .entry epoch(
	.param .u64 .ptr .align 1 epoch_param_0
)
{
	.reg .pred 	%p<2>;
	.reg .b32 	%r<6>;
	.reg .b64 	%rd<6>;
	.shared .align 4 .b8 sm[4];
	ld.param.b64 	%rd1, [epoch_param_0];
	cvta.to.global.u64 	%rd2, %rd1;
	mov.u32 	%r1, %tid.x;
	mov.b32 	%r2, sm;
	setp.eq.b32 	%p1, %r1, 0;
	@%p1 st.shared.b32 	[%r2], 42;
	bar.warp.sync 	-1;
	ld.shared.b32 	%r3, [%r2];
	mul.wide.u32 	%rd3, %r1, 4;
	add.s64 	%rd4, %rd2, %rd3;
	st.global.b32 	[%rd4], %r3;
	ret;
}
"""


def int_out():
    return Buf("out", (32,), 4, "int", out=True)


class Collectives(unittest.TestCase):
    """The executor's rendezvous and split-half rules, on small hand-written PTX."""

    def test_votes_and_shfl_up(self):
        k = ptx.read_module(HAND)["votes"]
        up = [99 if l == 0 else l - 1 for l in range(32)]          # shfl.up 1: lane l - 1, or own (p = 0)
        for data, bits in (([1] * 32, 1 | 2 | 4), ([l % 3 for l in range(32)], 2), ([0] * 32, 4)):
            spec = Spec([], ints={"out": {(l,): bits | up[l] << 4 for l in range(32)}})
            v = warp.verify(k, [Buf("a", (32,), 4, "int", data=tuple(data)), int_out()], spec)
            self.assertTrue(v.proved, v.reason)
            self.assertEqual((v.claims, v.int_stores), (0, 32))

    def test_lanes_at_two_collectives_are_refused(self):
        k = ptx.read_module(HAND)["twosites"]
        with self.assertRaisesRegex(WarpRefused, r"different collectives: lanes 0-15 at .*; lanes 16-31 at"):
            warp.Warp(k, [int_out()]).run()

    def test_write_write_shared_race_is_refused(self):
        k = ptx.read_module(HAND)["waw"]
        with self.assertRaisesRegex(WarpRefused, "shared race: byte 0 written by lane 0 and written by lane 1"):
            warp.Warp(k, [int_out()]).run()

    def test_bar_warp_sync_orders_a_guarded_store_before_every_read(self):
        k = ptx.read_module(HAND)["epoch"]
        v = warp.verify(k, [int_out()], Spec([], ints={"out": {(l,): 42 for l in range(32)}}))
        self.assertTrue(v.proved, v.reason)
        racy = ptx.read_module(HAND.replace("\tbar.warp.sync \t-1;\n\tld.shared", "\tld.shared"))["epoch"]
        with self.assertRaisesRegex(WarpRefused, "shared race: byte 0 written by lane 0 and read by lane 1"):
            warp.Warp(racy, [int_out()]).run()

    def test_half_rules(self):
        k = kernel("warp_sum_f64")
        dom = warp.WarpLane(k)
        regs = {"%rd1": F(x(0))}
        dom.vector_mov(ptx.read_instruction("mov.b64 {%r1,%r2}, %rd1"), regs)
        self.assertEqual((regs["%r1"], regs["%r2"]), (Half(F(x(0)), 0), Half(F(x(0)), 1)))
        dom.vector_mov(ptx.read_instruction("mov.b64 %rd2, {%r1,%r2}"), regs)
        self.assertEqual(regs["%rd2"], F(x(0)))
        with self.assertRaisesRegex(WarpRefused, "wrong order"):
            dom.vector_mov(ptx.read_instruction("mov.b64 %rd3, {%r2,%r1}"), regs)
        regs["%r3"] = Half(F(x(1)), 1)
        with self.assertRaisesRegex(WarpRefused, "two different values"):
            dom.vector_mov(ptx.read_instruction("mov.b64 %rd3, {%r1,%r3}"), regs)
        regs["%rd4"] = I(const(0x0123456789ABCDEF), 64)        # concrete integers split exactly
        dom.vector_mov(ptx.read_instruction("mov.b64 {%r4,%r5}, %rd4"), regs)
        self.assertEqual((regs["%r4"].p.const(), regs["%r5"].p.const()), (0x89ABCDEF, 0x01234567))
        # a half is neither F nor I: arithmetic on it refuses
        with self.assertRaises((Unknown, Refused)):
            sem.step(ptx.read_instruction("add.f32 %r6, %r1, %r1"), regs, dom, None)

    def test_shfl_semantics_match_the_isa(self):
        out = sem.shfl_sync("down", list(range(32)), 1, 31)
        self.assertEqual(out[30], (31, 1))
        self.assertEqual(out[31], (31, 0))          # out of range: own value, p = 0


class FlashAttention5090(Timed):
    def test_4lane_softmax_proves(self):
        v = self.proves("fa5090_4lane_softmax", fa_args(), fa_spec())
        self.assertEqual(v.stores, 128 + 16 + 16)

    def test_wrong_specs_are_refused(self):
        # swapped: the row max spec'd as the row sum and the row sum as the row max
        swapped = fa_spec(m=lambda r: row_sum("s", r), l=lambda r: row_max("s", r))
        self.refused("fa5090_4lane_softmax", fa_args(), swapped, "Bend did not derive (row_max|row_sum)")
        # wrong divisor: the next row's sum
        wrong = fa_spec(p=lambda r, c: softmax(r, c, row_sum("s", (r + 1) % 16)))
        self.refused("fa5090_4lane_softmax", fa_args(), wrong, "Bend did not derive p_")

    def test_dropped_quad_step_is_refused(self):
        # the row max without its xor-1 step: two of the four lanes' columns only
        text = mutate("fa5090_4lane_softmax", "shfl.sync.bfly.b32 \t%r21|%p3, %r18, 1, 31, -1;",
                      "shfl.sync.bfly.b32 \t%r21|%p3, %r18, 0, 31, -1;")
        self.refused("fa5090_4lane_softmax", fa_args(), fa_spec(), "Bend did not derive", text=text)

    def test_online_softmax_rescale_proves(self):
        self.proves("fa5090_online_softmax", online_args(), online_spec())

    def test_online_softmax_without_rescale_is_refused(self):
        self.refused("fa5090_online_softmax", online_args(), online_spec(rescale=False),
                     "Bend did not derive row_sum_0")


class ScacchiWarpSum(Timed):
    def test_warp_sum_f32_proves(self):
        self.assertEqual(self.proves("warp_sum_f32", sum_args(), sum_spec()).claims, 32)

    def test_warp_sum_f64_split_halves_prove(self):
        self.assertIn("mov.b64 {%r1,%r2}, %rd1", entry_text("warp_sum_f64"))
        self.assertEqual(self.proves("warp_sum_f64", sum_args(8), sum_spec()).claims, 32)

    def test_dropped_butterfly_step_is_refused(self):
        self.refused("warp_sum_bad_drop", sum_args(), sum_spec(), "Bend did not derive out_0")

    def test_wrong_delta_is_refused(self):
        # 16 -> 8: lanes 16 apart never meet (xor 3 for the last step would still be a correct
        # sum: after 16, 8, 4, 2 each lane holds its parity class, and xor 3 flips parity)
        text = mutate("warp_sum_f32", ", 16, 31, -1;", ", 8, 31, -1;")
        self.refused("warp_sum_f32", sum_args(), sum_spec(), "Bend did not derive out_0", text=text)

    def test_divergent_lane_at_shfl_is_refused(self):
        self.refused("warp_sum_bad_divergent", sum_args(), sum_spec(),
                     r"divergent warp: lanes 16-31 returned while lanes 0-15 wait at .*shfl\.sync")

    def test_partial_membermask_is_refused(self):
        self.refused("warp_sum_bad_mask", sum_args(), sum_spec(), r"partial or non-uniform member mask \['0xffff'\]")

    def test_swapped_f64_halves_are_refused(self):
        text = mutate("warp_sum_f64", "mov.b64 %rd6, {%r11,%r12};", "mov.b64 %rd6, {%r12,%r11};")
        self.refused("warp_sum_f64", sum_args(8), sum_spec(), "halves joined in the wrong order", text=text)

    def test_mismatched_f64_halves_are_refused(self):
        # the high half crosses by xor 8, the low half by xor 4: halves of two lanes' values
        text = mutate("warp_sum_f64", "shfl.sync.bfly.b32 \t%r8|%p3, %r6, 8, 31, -1;",
                      "shfl.sync.bfly.b32 \t%r8|%p3, %r6, 4, 31, -1;")
        self.refused("warp_sum_f64", sum_args(8), sum_spec(), "halves of two different values", text=text)


class ScacchiProductScan(Timed):
    def test_warp_prod_proves(self):
        self.assertEqual(self.proves("warp_prod_f32", sum_args(), sum_spec(lambda i: product())).claims, 32)

    def test_suffix_scan_and_broadcast_prove(self):
        self.proves("warp_suffix_sum", suffix_args(), suffix_spec())

    def test_wrong_scan_spec_is_refused(self):
        # an inclusive prefix sum is not what __shfl_down_sync computes
        spec = suffix_spec()
        spec.real["suffix"] = ((32,), lambda i: Sum("k", i[0] + 1, Read("x", (IVar("k"),))))
        self.refused("warp_suffix_sum", suffix_args(), spec, "Bend did not derive suffix_0")

    def test_broadcast_from_the_wrong_lane_is_refused(self):
        text = mutate("warp_suffix_sum", "shfl.sync.idx.b32 \t%r20|%p11, %r19, 0, 31, -1;",
                      "shfl.sync.idx.b32 \t%r20|%p11, %r19, 1, 31, -1;")
        self.refused("warp_suffix_sum", suffix_args(), suffix_spec(), "Bend did not derive total_", text=text)


class ScacchiBallot(Timed):
    def test_ballot_compaction_proves(self):
        args, spec = ballot_case()
        v = self.proves("ballot_compact", args, spec)
        self.assertEqual(v.int_stores, 26 + 1)

    def test_another_mask_proves(self):
        args, spec = ballot_case(illegal=tuple(range(1, 32, 2)))
        self.proves("ballot_compact", args, spec, label="ballot_compact (odd lanes illegal)")

    def test_wrong_compaction_spec_is_refused(self):
        args, spec = ballot_case()
        spec.ints["idx"] = {(j,): a for j, a in enumerate(a for a in range(32) if a not in ILLEGAL[1:])}
        self.refused("ballot_compact", args, spec, "idx")

    def test_shared_race_without_warp_sync_is_refused(self):
        # inv[0] = 1 shifts every slot: lane j reads the slot lane j + 1 wrote
        text = mutate("ballot_compact", "bar.warp.sync \t-1;", "")
        args, spec = ballot_case()
        self.refused("ballot_compact", args, spec, r"shared race: byte 0 read by lanes \[0\] and written by lane 1", text=text)


class ScacchiBackupStage2(unittest.TestCase):
    def test_f64_warp_sum_discharges_tot_into_stage2(self):
        t0 = time.time()
        run, v = backup_stage2()
        TIMES["backup_kernel<9> f64 warp_sum -> stage 2"] = (time.time() - t0, v.claims, v.reason)
        self.assertTrue(v.proved, v.reason)
        self.assertEqual(run.counts["shfl.bfly"], 10)              # 5 rounds x 2 halves
        self.assertEqual(run.counts["bar.warp.sync"], 2)

    def test_wider_fragment_proves(self):
        t0 = time.time()
        vlist = [a for a in range(12) if a % 5 != 4][:9]
        run, v = backup_stage2(nv=9, A=12, vlist=vlist)
        TIMES["backup_kernel<9> stage 2, nv = 9, A = 12"] = (time.time() - t0, v.claims, v.reason)
        self.assertTrue(v.proved, v.reason)

    def test_wrong_stage2_specs_are_refused(self):
        for values in (stage2_values(5, swap=True), stage2_values(5, tiny=0.0)):
            _, v = backup_stage2(values=values)
            self.assertFalse(v.proved, v.reason)
            self.assertRegex(v.reason, "Bend did not derive")

    def test_swapped_halves_in_backup_are_refused(self):
        text = BACKUP.replace("mov.b64 %rd52, {%r1031,%r1032};", "mov.b64 %rd52, {%r1032,%r1031};")
        self.assertNotEqual(text, BACKUP)
        with self.assertRaisesRegex(WarpRefused, "wrong order"):
            backup_stage2(text=text)

    def test_dropped_backup_butterfly_step_is_refused(self):
        # delta 1 -> 0 on both halves: each lane adds its own 16-lane partial twice
        text = BACKUP.replace("%r1036|%p93, %r1034, 1, 31", "%r1036|%p93, %r1034, 0, 31") \
                     .replace("%r1035|%p94, %r1033, 1, 31", "%r1035|%p94, %r1033, 0, 31")
        self.assertNotEqual(text, BACKUP)
        _, v = backup_stage2(text=text)
        self.assertFalse(v.proved, v.reason)
        self.assertRegex(v.reason, "Bend did not derive")


def tearDownModule():
    if TIMES:
        print("\nwarp.py timings:")
        for k, (t, n, why) in TIMES.items():
            print(f"  {k:48s} {t:7.1f}s  {n:4d} Bend claims  {why[:70]}")


if __name__ == "__main__":
    unittest.main()
