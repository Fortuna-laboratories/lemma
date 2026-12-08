"""XOR-swizzled shared memory (the bank-conflict-free tiles of sm_120 tensor-core and
FlashAttention kernels: fa-5090, CUTLASS), proved through the PTX verifier on NVRTC's PTX.

* `xor.b32` of naturals is exact integer arithmetic, bit by bit (`ints.xor`: bit i of
  a ^ b is (a // 2^i + b // 2^i) % 2), certified from the instruction in Bend
  (`bitproof.Writer._xor`: f_xor_comm, f_xorbits<k>, f_xor_inv; schemas.py).
* A swizzled element `row * 2^k + (col ^ key(row))` is a GF(2)-linear layout of the thread
  bits: injective (each element stored at most once per block) when the layout has full
  rank and its fields do not overlap (`threads.bit_layout_injective`); a key reaching past
  the k bits of its column, or reading the column it swizzles, is refused.
* The thread that stored the element a swizzled load reads is solved through the layout's
  left inverse (`threads.invert`; a transposing read solves to `tx // 8 + 8 (tx % 8)`),
  then checked at every reader by vc as any other.

vc._invert needs a two-line hook to reach `threads.invert` (vc.py is not edited here):

    def _invert(e, f, block_vars, R):
        if threads.xor_shaped(e):
            return threads.invert(e, f, block_vars, R)
        ...

`HOOK` below installs exactly that for these tests.

Run `python test_swizzle.py` (NVRTC and Bend required; sequential).
"""
import itertools
import random
import unittest
from contextlib import contextmanager
from unittest.mock import patch

from lemma import core
from lemma.core import IVar, Read
import bitproof
import ints
import threads
import vc
from test_staging import compile_text, measure, reports, assert_proved

_INVERT = vc._invert


def _hooked_invert(e, f, block_vars, R):
    if threads.xor_shaped(e):
        return threads.invert(e, f, block_vars, R)
    return _INVERT(e, f, block_vars, R)


@contextmanager
def HOOK(symbolic_only=True):
    """The vc._invert hook; with `symbolic_only`, no thread-by-thread count of writers
    (ENUM_CAP 0), so each element stored at most once is shown by threads.injective."""
    with patch.object(vc, "_invert", _hooked_invert):
        if symbolic_only:
            with patch.object(vc, "ENUM_CAP", 0):
                yield
        else:
            yield


def value(p, env):
    tot = 0
    for mono, k in p.terms:
        v = k
        for at in mono:
            if at.kind == "var":
                v *= env[at.name]
            elif at.kind == "div":
                v *= value(at.arg, env) // at.c
            else:
                v *= value(at.arg, env) % at.c
        tot += v
    return tot


def brute_injective(e, axes, params=()):
    """Ground truth: distinct points of the box (params equal) give distinct elements."""
    seen = {}
    for pt in itertools.product(*[range(lo, hi + 1) for _, (lo, hi) in axes]):
        env = dict(zip([v for v, _ in axes], pt))
        key = (value(e, env), tuple(env[p] for p in params))
        if key in seen:
            return False
        seen[key] = env
    return True


# -- the layout, unit by unit ---------------------------------------------------------------

R2 = ints.Ranges({"tx": (0, 7), "ty": (0, 7)})
TX, TY = ints.var("tx"), ints.var("ty")
BOX2 = {"tx": (0, 7), "ty": (0, 7)}
R1 = ints.Ranges({"tx": (0, 63)})
T1 = ints.var("tx")
ROW1, COL1 = ints.div(T1, 8, R1), ints.mod(T1, 8, R1)


def swizzled(row, col, key, R, width=8):
    return row * ints.const(width) + ints.xor(col, key, R)


class LayoutTest(unittest.TestCase):
    def check(self, e, R, box, digit_vars, params=(), expect=None, size=None):
        ok, why = threads.injective([(e, [box])], digit_vars, params, R)
        truth = brute_injective(e, sorted(box.items()), params)
        if ok:
            self.assertTrue(truth, f"accepted a non-injective element {e}: {why}")
        if expect is not None:
            self.assertEqual(ok, expect, why)
        if size is not None:
            once, why2 = threads.exactly_once([(e, [box])], size, digit_vars, R)
            if once:
                self.assertTrue(truth)
            return ok, why, once, why2
        return ok, why

    def test_row_col_xor_row(self):
        e = swizzled(TY, TX, TY, R2)
        self.assertTrue(threads.xor_shaped(e))
        ok, why, once, why2 = self.check(e, R2, BOX2, ("tx", "ty"), expect=True, size=64)
        self.assertIn("GF(2) bit layout of rank 6", why)
        self.assertTrue(once, why2)
        # one-dimensional: row = tx // 8, col = tx % 8 (two digits of one variable)
        ok, why = self.check(swizzled(ROW1, COL1, ROW1, R1), R1, {"tx": (0, 63)}, ("tx",), expect=True)
        self.assertIn("GF(2)", why)

    def test_key_past_the_column_is_refused(self):
        # col ^ 8 (row % 2): the key's bit 3 lands on the row above (rows 1 and 2 collide)
        e = swizzled(TY, TX, ints.mod(TY, 2, R2) * ints.const(8), R2)
        self.check(e, R2, BOX2, ("tx", "ty"), expect=False)
        # col ^ (row + 1): row 7's key is 8, past the tile of 64
        e = swizzled(TY, TX, TY + ints.const(1), R2)
        _, _, once, why = self.check(e, R2, BOX2, ("tx", "ty"), size=64)
        self.assertFalse(once, why)
        self.assertLess(R2.of(e)[0], 64)
        self.assertGreaterEqual(R2.of(e)[1], 64)

    def test_a_key_of_the_column_itself_is_refused(self):
        # col ^ col and col ^ (col & 3) cancel bits of the column: no bijection
        for key in (TX, ints.mod(TX, 4, R2)):
            e = swizzled(TY, TX, key, R2)
            ok, why = self.check(e, R2, BOX2, ("tx", "ty"), expect=False)
            self.assertTrue("several threads store one element" in why or "do not determine" in why
                            or "does not number" in why, why)
        e = swizzled(ROW1, COL1, ints.mod(T1, 4, R1), R1)       # one variable: tx % 4 under tx % 8
        self.check(e, R1, {"tx": (0, 63)}, ("tx",), expect=False)
        # col ^ (col >> 1), the Gray code, reads the column too but is a bijection: the rank
        # decides, not the key's variables
        ok, why = self.check(swizzled(TY, TX, ints.div(TX, 2, R2), R2), R2, BOX2, ("tx", "ty"), expect=True)
        self.assertIn("GF(2)", why)

    def test_byte_level_swizzle(self):
        # fa-5090: addr ^ ((row & 7) << 4) on a row of 64 floats (256 bytes), element = addr / 4
        R = ints.Ranges({"tx": (0, 511)})
        t = ints.var("tx")
        row, col = ints.div(t, 64, R), ints.mod(t, 64, R)
        addr = ints.xor((row * ints.const(64) + col) * ints.const(4), ints.mod(row, 8, R) * ints.const(16), R)
        e = ints.div(addr, 4, R)
        ok, why, once, why2 = self.check(e, R, {"tx": (0, 511)}, ("tx",), expect=True, size=512)
        self.assertTrue(once, why2)
        self.assertIn("GF(2)", why)

    def test_the_block_index_is_an_offset(self):
        # shared memory: two threads compared only within one block; the key reads bx too
        R = ints.Ranges({"tx": (0, 7), "ty": (0, 7), "bx": (0, 5)})
        key = ints.xor(TY, ints.mod(ints.var("bx"), 8, R), R)
        e = swizzled(TY, TX, key, R)
        box = {"tx": (0, 7), "ty": (0, 7), "bx": (0, 5)}
        ok, why = threads.injective([(e, [box])], ("tx", "ty"), ("bx",), R)
        self.assertTrue(ok, why)
        for b in range(6):
            env_box = {"tx": (0, 7), "ty": (0, 7), "bx": (b, b)}
            self.assertTrue(brute_injective(e, sorted(env_box.items())))

    def test_overlapping_threads_of_one_site_are_refused(self):
        e = swizzled(TY, TX, TY, R2)
        ok, why = threads.injective([(e, [{"tx": (0, 7), "ty": (0, 4)}, {"tx": (0, 7), "ty": (3, 7)}])],
                                    ("tx", "ty"), (), R2)
        self.assertFalse(ok)
        self.assertIn("overlap", why)

    def test_random_layouts_are_sound(self):
        """Random xor swizzles of random digits (keys from any digits, the swizzled one
        included, of any width): every accepted element is injective by enumeration."""
        rng = random.Random(5)
        R = ints.Ranges({"tx": (0, 63), "ty": (0, 3)})
        t, y = ints.var("tx"), ints.var("ty")
        # the eight thread bits cut into fields (value, width) in a few ways
        cuts = [[(ints.mod(t, 8, R), 8), (ints.div(t, 8, R), 8), (y, 4)],
                [(ints.mod(t, 4, R), 4), (ints.mod(ints.div(t, 4, R), 4, R), 4), (ints.div(t, 16, R), 4), (y, 4)],
                [(ints.mod(t, 2, R), 2), (ints.mod(ints.div(t, 2, R), 8, R), 8), (ints.div(t, 16, R), 4),
                 (ints.mod(y, 2, R), 2), (ints.div(y, 2, R), 2)]]
        accepted = refused = missed = 0
        for _ in range(300):
            fields = list(rng.choice(cuts))
            rng.shuffle(fields)
            j = rng.randrange(len(fields))
            col, width = fields[j]
            key = ints.const(0)
            # the key: other fields, shifted; now and then the swizzled field itself, or a
            # shift that reaches past the column's width
            for d, _ in rng.sample(fields, rng.randrange(1, 3)):
                key = ints.xor(key, d * ints.const(rng.choice([1, 1, 1, 2])), R)
            fields[j] = (ints.xor(col, key, R), width)
            e, W = ints.const(rng.randrange(3)), 1
            for f, w in fields:
                e, W = e + f * ints.const(W), W * w * rng.choice([1, 1, 1, 2])
            box = {"tx": (0, 63), "ty": (0, 3)}
            ok, why = threads.injective([(e, [box])], ("tx", "ty"), (), R)
            if ok:
                accepted += 1
                self.assertTrue(brute_injective(e, sorted(box.items())), f"{e}: {why}")
                # the left inverse finds each thread from the element it stored
                sigma = threads.invert(e, e, ("tx", "ty"), R)
                for tv, yv in itertools.product(range(0, 64, 5), range(4)):
                    env = {"tx": tv, "ty": yv}
                    at = {v: value(s, env) for v, s in sigma.items()}
                    self.assertEqual({v: env[v] for v in at}, at, (e, sigma))
            else:
                refused += 1
                missed += brute_injective(e, sorted(box.items()))
        print(f"\n  {accepted} random swizzles accepted (each injective by enumeration), {refused} refused "
              f"({missed} of them injective: incomplete, never unsound)")
        self.assertGreater(accepted, 60)
        self.assertGreater(refused, 30)


class InvertTest(unittest.TestCase):
    def test_own_element_and_transpose_solve_plainly(self):
        e = swizzled(ROW1, COL1, ROW1, R1)
        self.assertEqual(threads.invert(e, e, ("tx",), R1), {"tx": T1})
        f = swizzled(COL1, ROW1, COL1, R1)                    # tile[col * 8 + (row ^ col)]
        sigma = threads.invert(e, f, ("tx",), R1)
        self.assertEqual(sigma, {"tx": ROW1 + COL1 * ints.const(8)})
        for v in range(64):
            w = value(sigma["tx"], {"tx": v})
            self.assertEqual(value(e, {"tx": w}), value(f, {"tx": v}))

    def test_a_non_layout_is_refused(self):
        e = swizzled(ROW1, COL1, COL1, R1)                    # col ^ col: no full rank
        with self.assertRaises(ints.Unknown):
            threads.invert(e, e, ("tx",), R1)


# -- end to end, on NVRTC's PTX (compute_120) -----------------------------------------------

K1 = """// lemma: launch swz grid 1 block 64
__global__ void swz(float* y, const float* x) {
    __shared__ float tile[TILE];
    int i = threadIdx.x, row = i / 8, col = i % 8;
    tile[row * 8 + (col ^ STORE_KEY)] = x[row * 8 + col];
    BARRIER
    y[row * 8 + col] = tile[READ];
}
"""


def k1(read="col * 8 + (row ^ col)", key="row", barrier="__syncthreads();", tile=64):
    return (K1.replace("READ", read).replace("STORE_KEY", key).replace("BARRIER", barrier)
            .replace("TILE", str(tile)))


def k1_spec(transpose=True):
    r, c = IVar("r"), IVar("c")
    y = core.Def("y", ("r", "c"), (8, 8), Read("x", (c, r) if transpose else (r, c)))
    return core.Program([core.Input("x", (8, 8))], [y], ["y"])


K2 = """// lemma: launch swz2 grid 1 block 512
__device__ __forceinline__ unsigned swizzle(unsigned addr, int row) { return addr ^ ((row & 7) << 4); }
__global__ void swz2(float* y, const float* x) {
    __shared__ float tile[8 * 64];
    int i = threadIdx.x;
    int row = i / 64, col = i % 64;
    *(float*)((char*)tile + swizzle((row * 64 + col) * 4, row)) = x[i];
    __syncthreads();
    int r = i % 8, c = i / 8;
    y[i] = *(float*)((char*)tile + swizzle((r * 64 + c) * 4, READ_KEY));
}
"""


def k2_spec():
    r, c = IVar("r"), IVar("c")
    y = core.Def("y", ("c", "r"), (64, 8), Read("x", (r, c)))
    return core.Program([core.Input("x", (8, 64))], [y], ["y"])


KB = """// lemma: launch swzb grid 2 block 64
__global__ void swzb(float* y, const float* x) {
    __shared__ float tile[64];
    int b = blockIdx.x, i = threadIdx.x, row = i / 8, col = i % 8;
    tile[row * 8 + (col ^ row ^ (b & 7))] = x[b * 64 + row * 8 + col];
    __syncthreads();
    y[b * 64 + row * 8 + col] = tile[col * 8 + (row ^ col ^ (b & 7))];
}
"""


def kb_spec():
    b, r, c = IVar("b"), IVar("r"), IVar("c")
    y = core.Def("y", ("b", "r", "c"), (2, 8, 8), Read("x", (b, c, r)))
    return core.Program([core.Input("x", (2, 8, 8))], [y], ["y"])


# fa-5090's form: the xor applied to the shared address itself (__cvta_generic_to_shared),
# not to the offset from the array. The array's address is opaque to the verifier (any
# value below 2^16, no alignment), so its low bits mix with the key's
KA = """// lemma: launch swza grid 1 block 64
__global__ void swza(float* y, const float* x) {
    __shared__ float tile[64];
    int i = threadIdx.x, row = i / 8, col = i % 8;
    unsigned base = (unsigned)__cvta_generic_to_shared(tile);
    unsigned a = (base + (row * 8 + col) * 4) ^ ((row & 7) << 2);
    asm volatile("st.shared.f32 [%0], %1;" :: "r"(a), "f"(x[i]));
    __syncthreads();
    float v;
    unsigned b = (base + (col * 8 + row) * 4) ^ ((col & 7) << 2);
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(b));
    y[i] = v;
}
"""


def xor_laws(rep):
    return [law for law in rep.bit_laws if "xor" in repr(law.term)]


class EndToEndTest(unittest.TestCase):
    def proved(self, source, spec):
        with HOOK():
            r = measure(source, spec)
            self.assertEqual((r.passed, r.cpu, r.claims, r.reason), (4, "pass", 1, ""))
            rep, = reports(source, spec)
        assert_proved(self, [rep])
        checks = [c for c in rep.int_checks if "GF(2) bit layout" in str(c[1])]
        self.assertTrue(checks, rep.int_checks)
        laws = xor_laws(rep)
        self.assertTrue(laws and all("f_xorbits" in law.source for law in laws), [law.term for law in laws])
        return rep

    def test_k1_element_swizzle(self):
        text, _ = compile_text(k1())
        self.assertIn("xor.b32", text)
        self.proved(k1(read="row * 8 + (col ^ row)"), k1_spec(transpose=False))
        rep = self.proved(k1(), k1_spec())
        # the transposing load solves its writer plainly
        self.assertTrue(any("by thread {'tx': 8*(tx % 8) + (tx // 8)}" in c[0] for c in rep.int_checks),
                        [c[0] for c in rep.int_checks])

    def test_k2_byte_offset_swizzle(self):
        self.proved(K2.replace("READ_KEY", "r"), k2_spec())

    def test_k1_across_ctas(self):
        # two blocks, each its own tile; the key reads the block index (an offset bit)
        self.proved(KB, kb_spec())

    def test_the_xor_of_a_shared_address_is_refused(self):
        text, _ = compile_text(KA)
        self.assertIn("xor.b32", text)
        with HOOK():
            r = measure(KA, k1_spec())
        self.assertEqual(r.claims, 0, r.reason)
        self.assertLess(r.passed, 4)
        print(f"\n  fa-5090's xor of the shared address: refused ({r.kind}: {r.reason[:160]})")

    def refused(self, source, spec, fragment, symbolic_only=True, ptx_text=None, symbols=None):
        with HOOK(symbolic_only):
            r = measure(source, spec, ptx_text=ptx_text, symbols=symbols)
        self.assertEqual(r.claims, 0, r.reason)
        self.assertLess(r.passed, 4)
        self.assertRegex(r.reason, fragment)
        return r

    def test_a_wrong_load_key_is_refused_by_bend(self):
        r = self.refused(k1(read="col * 8 + (row ^ ((col + 1) & 7))"), k1_spec(), "store_0: (bend rejected|Bend returned no)")
        self.assertEqual(r.cpu, "fail")
        r = self.refused(K2.replace("READ_KEY", "r + 1"), k2_spec(), "store_0: (bend rejected|Bend returned no)")
        self.assertEqual(r.cpu, "fail")

    def test_a_key_past_the_tile_width_is_refused(self):
        # into the next row: rows 1 and 2 store the same elements (a tile of 128 holds them all)
        self.refused(k1(key="((row & 1) << 3)", tile=128), k1_spec(),
                     "not shown to store each element at most once per block")
        self.refused(k1(key="((row & 1) << 3)", tile=128), k1_spec(), r"duplicate writers", symbolic_only=False)
        # past the tile: row 7's key is 8
        self.refused(k1(key="(row + 1)"), k1_spec(), r"a store of phase 0 outside \[0, 64\)")

    def test_a_missing_barrier_is_refused(self):
        self.refused(k1(barrier=""), k1_spec(), "is loaded and stored in phase 0")

    def test_a_key_of_the_column_itself_is_refused(self):
        # nvcc folds col ^ col to 0: the instruction is mutated in the PTX instead
        text, symbols = compile_text(k1())
        xors = [line for line in text.splitlines() if "xor.b32" in line]
        self.assertEqual(len(xors), 1)          # col ^ row and row ^ col: one value, computed once
        op, rest = xors[0].strip().rstrip(";").split(None, 1)
        dst, a, b = [x.strip() for x in rest.split(",")]
        mutated = text.replace(xors[0], xors[0].replace(f"{a}, {b}", f"{a}, {a}"))
        self.assertNotEqual(mutated, text)
        self.refused(k1(), k1_spec(), "not shown to store each element at most once per block",
                     ptx_text=mutated, symbols=symbols)
        self.refused(k1(), k1_spec(), "duplicate writers", symbolic_only=False, ptx_text=mutated, symbols=symbols)

    def test_a_tampered_xor_certificate_is_refused(self):
        law = bitproof.law

        def tampered_body(name, t, bounds):
            text, out, w = law(name, t, bounds)
            if "f_xorbits3(" in text:
                head, body = text.split("\n\ndef ", 1)
                self.assertIn("f_modlt(tx, 7n))", body)     # the key's bound, row = tx // 8 % 8
                text = head + "\n\ndef " + body.replace("f_modlt(tx, 7n))", "f_modlt(tx, 3n))")
            return text, out, w

        def tampered_premise(name, t, bounds):
            text, out, w = law(name, t, bounds)
            return text.replace("{Nat.is_lt(b, 8n) == True{} : Bool} -> {io(15n",
                                "{Nat.is_lt(b, 16n) == True{} : Bool} -> {io(15n"), out, w

        with patch.object(bitproof, "law", tampered_body):
            self.refused(k1(), k1_spec(), "Bend rejected the integer certificate")
        with patch.object(bitproof, "law", tampered_premise):
            self.refused(k1(), k1_spec(), "missing or mismatched bit certificate")


if __name__ == "__main__":
    unittest.main(verbosity=2)
