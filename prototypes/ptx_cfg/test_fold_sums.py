"""The unrolled-sum fold: a 1,024-term tree becomes `sum[k:1024]` only when its terms are
exactly the sum's instances. Each negative differs from a positive only in its defect."""
import unittest
from unittest.mock import patch

import numpy as np

from lemma import core
from lemma.core import Add, Const, IBin, IConst, IVar, Mul, Read, Sum
import fold_sums
import vc

TX = IVar("tx")


def square(j, row=IConst(0)):
    """x[row, j] * x[row, j]; j an int, or an index expression."""
    at = IConst(j) if isinstance(j, int) else j
    return Mul(Read("x", (row, at)), Read("x", (row, at)))


def unrolled(term, n=1024, lanes=32):
    """nvcc's shape: lanes partial sums, each a right-nested chain started at 0.0, added
    left to right onto 0.0. term(j) is the j-th term; None leaves it out."""
    per = n // lanes
    total = Const(0.0)
    for c in range(lanes):
        lane = Const(0.0)
        for r in range(per):
            t = term(c * per + r)
            if t is not None:
                lane = Add(t, lane)
        total = Add(total, lane)
    return total


def evaluate(e, x):
    d = core.Def("y", ("tx",), (4,), e)
    return core.evaluate(d, {"x": x, "w": x.reshape(-1)})


def folds_to(test, e, n, body_at):
    """e folds to one sum of n terms whose k-th term is body_at(k), and keeps its value."""
    got, lengths = fold_sums.fold(e)
    test.assertEqual(lengths, [n])
    test.assertIsInstance(got, Sum)
    test.assertEqual(got.size, n)
    for k in (0, 1, n // 2, n - 1):
        test.assertEqual(fold_sums.close(core.subst(got.body, {got.var: IConst(k)})), body_at(k))
    x = np.random.default_rng(0).standard_normal((24, 2048)).astype(np.float32)
    np.testing.assert_allclose(evaluate(got, x), evaluate(e, x), rtol=1e-4)
    return got


def unchanged(test, e):
    got, lengths = fold_sums.fold(e)
    test.assertIs(got, e)
    test.assertEqual(lengths, [])


class FoldTest(unittest.TestCase):
    def test_lanes_of_partial_sums_fold_to_one_sum(self):
        folds_to(self, unrolled(square), 1024, square)

    def test_896_terms_in_28_lanes(self):
        folds_to(self, unrolled(square, 896, 28), 896, square)

    def test_closed_index_arithmetic_is_read_as_its_value(self):
        # logits-1b1b: some terms read x[20639 // 896, 20639 % 896], others x[23, 864]
        def term(j):
            flat = IConst(23 * 896 + j)
            if j % 2:
                return square(IBin("%", flat, IConst(896)), IBin("//", flat, IConst(896)))
            return square(j, IConst(23))
        folds_to(self, unrolled(term, 896, 28), 896, lambda k: square(k, IConst(23)))

    def test_a_thread_variable_stays_in_the_body(self):
        # each term reads w[tx * 1024 + j]
        def term(j):
            return Mul(Read("w", (IBin("+", IBin("*", TX, IConst(1024)), IConst(j)),)), Read("x", (IConst(0), IConst(j))))
        got = folds_to(self, unrolled(term), 1024, term)
        self.assertIn("tx", fold_sums._names(got.body))

    def test_a_stride_folds_faithfully(self):
        # x[0, 2k]: a true sum, though not the spec's; the claim is refused downstream
        folds_to(self, unrolled(lambda j: square(2 * j)), 1024, lambda k: square(2 * k))

    def test_a_reversed_lane_order_is_still_the_same_sum(self):
        folds_to(self, unrolled(lambda j: square(1023 - j)), 1024, square)

    def test_a_sum_inside_another_expression_is_folded_there(self):
        e = Mul(Read("x", (IConst(0), TX)), core.Fn("sqrt", Add(Mul(unrolled(square), Const(0.5)), Const(1e-6))))
        got, lengths = fold_sums.fold(e)
        self.assertEqual(lengths, [1024])
        self.assertLess(vc._terms(got, {}), 30)

    def test_the_new_variable_is_fresh(self):
        e = Add(unrolled(square), Sum("_u0", 4, Read("x", (IConst(0), IVar("_u0")))))
        got, _ = fold_sums.fold(e, taken={"_u1"})
        self.assertNotIn(got.a.var, {"_u0", "_u1"})
        self.assertEqual(got.b, e.b)

    # --- negatives: the tree is returned as it was ---------------------------------------

    def test_a_missing_term_is_refused(self):
        unchanged(self, unrolled(lambda j: None if j == 500 else square(j)))

    def test_a_missing_last_term_folds_to_a_shorter_sum(self):
        # 0 .. 1022 is a true sum of 1,023 terms, not the spec's 1,024: refused downstream
        folds_to(self, unrolled(lambda j: None if j == 1023 else square(j)), 1023, square)

    def test_a_duplicated_term_is_refused(self):
        unchanged(self, unrolled(lambda j: square(499 if j == 500 else j)))

    def test_an_extra_term_is_refused(self):
        e = unrolled(square)
        unchanged(self, Add(e, square(7)))

    def test_an_extra_constant_is_kept(self):
        got, lengths = fold_sums.fold(Add(unrolled(square), Const(1e-6)))
        self.assertEqual(lengths, [1024])
        self.assertIsInstance(got.a, Sum)
        self.assertEqual(got.b, Const(1e-6))

    def test_a_bias_is_kept(self):
        # decode's projection: bias[tx] + 896 products, all in one tree
        bias = Read("w", (TX,))
        e = Add(bias, unrolled(lambda j: Mul(Read("x", (IConst(0), IConst(j))), Read("w", (IConst(j),))), 896, 28))
        got, lengths = fold_sums.fold(e)
        self.assertEqual(lengths, [896])
        self.assertEqual(got.b, bias)
        x = np.random.default_rng(1).standard_normal((24, 2048)).astype(np.float32)
        np.testing.assert_allclose(evaluate(got, x), evaluate(e, x), rtol=1e-4)

    def test_a_mutated_coefficient_is_refused(self):
        def term(j):
            return Mul(square(j), Const(0.5000001 if j == 500 else 0.5))
        unchanged(self, unrolled(term))

    def test_a_mutated_last_coefficient_is_kept_apart(self):
        # 0 .. 1022 is a true sum; the changed term is added to it, as it is
        def term(j):
            return Mul(square(j), Const(0.5000001 if j == 1023 else 0.5))
        got, lengths = fold_sums.fold(unrolled(term))
        self.assertEqual(lengths, [1023])
        self.assertEqual(got.b, term(1023))

    def test_a_wrong_index_in_one_term_is_refused(self):
        def term(j):
            a = Read("x", (IConst(0), IConst(j)))
            return Mul(a, Read("x", (IConst(0), IConst(j + 1 if j == 500 else j))))
        unchanged(self, unrolled(term))

    def test_a_wrong_stride_in_one_term_is_refused(self):
        unchanged(self, unrolled(lambda j: square(2 * j if j == 500 else j)))

    def test_a_different_tensor_in_one_term_is_refused(self):
        def term(j):
            return Mul(Read("w" if j == 500 else "x", (IConst(0), IConst(j))), Read("x", (IConst(0), IConst(j))))
        unchanged(self, unrolled(term))

    def test_a_short_tree_is_left_alone(self):
        unchanged(self, unrolled(square, 8, 1))

    # --- the trusted check alone ---------------------------------------------------------

    def test_check_refuses_every_near_miss(self):
        terms = [fold_sums.close(square(j)) for j in range(1024)]
        k = IVar("k")
        good = square(k)
        self.assertTrue(fold_sums.check(terms, "k", 1024, good))
        self.assertFalse(fold_sums.check(terms, "k", 1023, good))
        self.assertFalse(fold_sums.check(terms + [terms[3]], "k", 1025, good))
        self.assertFalse(fold_sums.check(terms, "k", 1024, square(IBin("+", k, IConst(1)))))
        self.assertFalse(fold_sums.check(terms, "k", 1024, square(IBin("*", k, IConst(2)))))
        self.assertFalse(fold_sums.check(terms, "k", 1024, Mul(good, Const(1.0))))
        swapped = terms[:]
        swapped[9] = fold_sums.close(square(9, IConst(1)))
        self.assertFalse(fold_sums.check(swapped, "k", 1024, good))
        # the sum's variable bound again inside the body would capture it
        self.assertFalse(fold_sums.check(terms, "k", 1024, Mul(good, Sum("k", 1, Const(1.0)))))


# --- the whole pipeline on NVRTC's PTX ----------------------------------------------------

# 32 lanes each add 32 squares, then every lane reads the 32 partial sums: nvcc unrolls
# both loops into one tree of 1,024 squares, which is past the flat gate's budget.
SQUARES = """// lemma: launch squares grid 1 block 32
__global__ void squares(float* y, const float* x) {
    __shared__ float s[32];
    int i = threadIdx.x;
    float a = 0.0f;
    for (int r = 0; r < 32; r++) a += x[READ] * x[READ];
    s[i] = a;
    __syncthreads();
    float t = 0.0f;
    for (int c = 0; c < LANES; c++) t += TERM;
    EXTRA
    y[i] = x[i] * t;
}
"""


def squares(read="i * 32 + r", lanes="32", term="s[c]", extra=""):
    return SQUARES.replace("READ", read).replace("LANES", lanes).replace("TERM", term).replace("EXTRA", extra)


def squares_spec():
    i, j = IVar("i"), IVar("j")
    y = core.Def("y", ("i",), (32,), Mul(Read("x", (i,)), Sum("j", 1024, Mul(Read("x", (j,)), Read("x", (j,))))))
    return core.Program([core.Input("x", (2048,))], [y], ["y"])


def compiled(source):
    import test_parity
    return test_parity.compiled(source, squares_spec())


class PipelineTest(unittest.TestCase):
    def test_an_unrolled_sum_of_1024_squares_proves(self):
        r = compiled(squares())
        self.assertEqual((r.passed, r.cpu), (4, "pass"), r.reason)

    def test_without_the_fold_it_is_past_the_budget(self):
        with patch.object(fold_sums, "fold", lambda e, taken=(): (e, [])):
            r = compiled(squares())
        self.assertEqual(r.passed, 3)
        self.assertIn("beyond the flat gate's budget", r.reason)

    def test_a_wrong_stride_is_refused_by_bend(self):
        r = compiled(squares(read="(i * 32 + r) * 2"))
        self.assertEqual(r.passed, 3)
        self.assertRegex(r.reason, "store_0: (bend rejected|Bend returned no derived claim)")

    def test_a_missing_lane_is_refused_by_bend(self):
        r = compiled(squares(lanes="31"))
        self.assertEqual(r.passed, 3)
        self.assertRegex(r.reason, "store_0: (bend rejected|Bend returned no derived claim)")

    def test_a_duplicated_lane_is_not_folded(self):
        r = compiled(squares(extra="t += s[5];"))
        self.assertEqual(r.passed, 3)
        self.assertIn("beyond the flat gate's budget", r.reason)

    def test_a_mutated_coefficient_is_not_folded(self):
        r = compiled(squares(term="s[c] * (c == 7 ? 3.0f : 1.0f)"))
        self.assertEqual(r.passed, 3)
        self.assertIn("beyond the flat gate's budget", r.reason)


if __name__ == "__main__":
    unittest.main()
