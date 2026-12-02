# Lemmas for row-loop derivations: an abelian group, and equal histories.
# Not trusted: each is checked by Bend like any other proof.
import Base
import ./Loop.bend as L

def zero_add(~V: Data, ~add: V -> V -> V, ~neg: V -> V, ~zero: V,
             ~add_assoc: @x: V -> @y: V -> @z: V -> {add(add(x, y), z) == add(x, add(y, z)) : V},
             ~add_comm: @x: V -> @y: V -> {add(x, y) == add(y, x) : V},
             ~add_zero: @x: V -> {add(x, zero) == x : V},
             ~add_neg: @x: V -> {add(x, neg(x)) == zero : V},
             +x: V) -> {add(zero, x) == x : V}:
  Equal.trans(V, add(zero, x), add(x, zero), x, add_comm(zero, x), add_zero(x))

def neg_self(~V: Data, ~add: V -> V -> V, ~neg: V -> V, ~zero: V,
             ~add_assoc: @x: V -> @y: V -> @z: V -> {add(add(x, y), z) == add(x, add(y, z)) : V},
             ~add_comm: @x: V -> @y: V -> {add(x, y) == add(y, x) : V},
             ~add_zero: @x: V -> {add(x, zero) == x : V},
             ~add_neg: @x: V -> {add(x, neg(x)) == zero : V},
             +x: V) -> {add(neg(x), x) == zero : V}:
  Equal.trans(V, add(neg(x), x), add(x, neg(x)), zero, add_comm(neg(x), x), add_neg(x))

# a + (b + c) = b + (a + c)
def swap(~V: Data, ~add: V -> V -> V, ~neg: V -> V, ~zero: V,
         ~add_assoc: @x: V -> @y: V -> @z: V -> {add(add(x, y), z) == add(x, add(y, z)) : V},
         ~add_comm: @x: V -> @y: V -> {add(x, y) == add(y, x) : V},
         ~add_zero: @x: V -> {add(x, zero) == x : V},
         ~add_neg: @x: V -> {add(x, neg(x)) == zero : V},
         +a: V, +b: V, +c: V) -> {add(a, add(b, c)) == add(b, add(a, c)) : V}:
  Equal.trans(V, add(a, add(b, c)), add(add(a, b), c), add(b, add(a, c)),
    Equal.sym(V, add(add(a, b), c), add(a, add(b, c)), add_assoc(a, b, c)),
    Equal.trans(V, add(add(a, b), c), add(add(b, a), c), add(b, add(a, c)),
      Equal.cong(V, V, u => add(u, c), add(a, b), add(b, a), add_comm(a, b)),
      add_assoc(b, a, c)))

# a + (-a + c) = c
def cancel(~V: Data, ~add: V -> V -> V, ~neg: V -> V, ~zero: V,
           ~add_assoc: @x: V -> @y: V -> @z: V -> {add(add(x, y), z) == add(x, add(y, z)) : V},
           ~add_comm: @x: V -> @y: V -> {add(x, y) == add(y, x) : V},
           ~add_zero: @x: V -> {add(x, zero) == x : V},
           ~add_neg: @x: V -> {add(x, neg(x)) == zero : V},
           +a: V, +c: V) -> {add(a, add(neg(a), c)) == c : V}:
  Equal.trans(V, add(a, add(neg(a), c)), add(add(a, neg(a)), c), c,
    Equal.sym(V, add(add(a, neg(a)), c), add(a, add(neg(a), c)), add_assoc(a, neg(a), c)),
    Equal.trans(V, add(add(a, neg(a)), c), add(zero, c), c,
      Equal.cong(V, V, u => add(u, c), add(a, neg(a)), zero, add_neg(a)),
      zero_add(~V, ~add, ~neg, ~zero, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, c)))

# -a + (a + c) = c
def uncancel(~V: Data, ~add: V -> V -> V, ~neg: V -> V, ~zero: V,
             ~add_assoc: @x: V -> @y: V -> @z: V -> {add(add(x, y), z) == add(x, add(y, z)) : V},
             ~add_comm: @x: V -> @y: V -> {add(x, y) == add(y, x) : V},
             ~add_zero: @x: V -> {add(x, zero) == x : V},
             ~add_neg: @x: V -> {add(x, neg(x)) == zero : V},
             +a: V, +c: V) -> {add(neg(a), add(a, c)) == c : V}:
  Equal.trans(V, add(neg(a), add(a, c)), add(add(neg(a), a), c), c,
    Equal.sym(V, add(add(neg(a), a), c), add(neg(a), add(a, c)), add_assoc(neg(a), a, c)),
    Equal.trans(V, add(add(neg(a), a), c), add(zero, c), c,
      Equal.cong(V, V, u => add(u, c), add(neg(a), a), zero,
                 neg_self(~V, ~add, ~neg, ~zero, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, a)),
      zero_add(~V, ~add, ~neg, ~zero, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, c)))

def neg_zero(~V: Data, ~add: V -> V -> V, ~neg: V -> V, ~zero: V,
             ~add_assoc: @x: V -> @y: V -> @z: V -> {add(add(x, y), z) == add(x, add(y, z)) : V},
             ~add_comm: @x: V -> @y: V -> {add(x, y) == add(y, x) : V},
             ~add_zero: @x: V -> {add(x, zero) == x : V},
             ~add_neg: @x: V -> {add(x, neg(x)) == zero : V}) -> {neg(zero) == zero : V}:
  Equal.trans(V, neg(zero), add(neg(zero), zero), zero,
    Equal.sym(V, add(neg(zero), zero), neg(zero), add_zero(neg(zero))),
    neg_self(~V, ~add, ~neg, ~zero, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, zero))

def neg_neg(~V: Data, ~add: V -> V -> V, ~neg: V -> V, ~zero: V,
            ~add_assoc: @x: V -> @y: V -> @z: V -> {add(add(x, y), z) == add(x, add(y, z)) : V},
            ~add_comm: @x: V -> @y: V -> {add(x, y) == add(y, x) : V},
            ~add_zero: @x: V -> {add(x, zero) == x : V},
            ~add_neg: @x: V -> {add(x, neg(x)) == zero : V},
            +x: V) -> {neg(neg(x)) == x : V}:
  +nn = neg(neg(x))
  Equal.trans(V, nn, add(nn, zero), x,
    Equal.sym(V, add(nn, zero), nn, add_zero(nn)),
    Equal.trans(V, add(nn, zero), add(nn, add(neg(x), x)), x,
      Equal.cong(V, V, u => add(nn, u), zero, add(neg(x), x),
        Equal.sym(V, add(neg(x), x), zero,
                  neg_self(~V, ~add, ~neg, ~zero, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, x))),
      uncancel(~V, ~add, ~neg, ~zero, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, neg(x), x)))

# An inverse is unique: x + y = 0 gives y = -x.
def inverse(~V: Data, ~add: V -> V -> V, ~neg: V -> V, ~zero: V,
            ~add_assoc: @x: V -> @y: V -> @z: V -> {add(add(x, y), z) == add(x, add(y, z)) : V},
            ~add_comm: @x: V -> @y: V -> {add(x, y) == add(y, x) : V},
            ~add_zero: @x: V -> {add(x, zero) == x : V},
            ~add_neg: @x: V -> {add(x, neg(x)) == zero : V},
            +x: V, +y: V, e: {add(x, y) == zero : V}) -> {y == neg(x) : V}:
  # y = -x + (x + y) = -x + 0 = -x
  Equal.trans(V, y, add(neg(x), add(x, y)), neg(x),
    Equal.sym(V, add(neg(x), add(x, y)), y,
              uncancel(~V, ~add, ~neg, ~zero, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, x, y)),
    Equal.trans(V, add(neg(x), add(x, y)), add(neg(x), zero), neg(x),
      Equal.cong(V, V, u => add(neg(x), u), add(x, y), zero, e),
      add_zero(neg(x))))

def neg_add(~V: Data, ~add: V -> V -> V, ~neg: V -> V, ~zero: V,
            ~add_assoc: @x: V -> @y: V -> @z: V -> {add(add(x, y), z) == add(x, add(y, z)) : V},
            ~add_comm: @x: V -> @y: V -> {add(x, y) == add(y, x) : V},
            ~add_zero: @x: V -> {add(x, zero) == x : V},
            ~add_neg: @x: V -> {add(x, neg(x)) == zero : V},
            +a: V, +b: V) -> {neg(add(a, b)) == add(neg(a), neg(b)) : V}:
  +y = add(neg(a), neg(b))
  # (a + b) + (-a + -b) = a + (b + (-a + -b)) = a + (-a + (b + -b)) = a + (-a + 0) = 0
  sum = Equal.trans(V, add(add(a, b), y), add(a, add(b, y)), zero,
    add_assoc(a, b, y),
    Equal.trans(V, add(a, add(b, y)), add(a, add(neg(a), add(b, neg(b)))), zero,
      Equal.cong(V, V, u => add(a, u), add(b, y), add(neg(a), add(b, neg(b))),
                 swap(~V, ~add, ~neg, ~zero, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, b, neg(a), neg(b))),
      Equal.trans(V, add(a, add(neg(a), add(b, neg(b)))), add(b, neg(b)), zero,
        cancel(~V, ~add, ~neg, ~zero, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, a, add(b, neg(b))),
        add_neg(b))))
  Equal.sym(V, y, neg(add(a, b)),
            inverse(~V, ~add, ~neg, ~zero, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, add(a, b), y, sum))

# Equal histories stay equal when equal rows are appended.
def snoc(~V: Data, +h: L.Hist<V>, +k: L.Hist<V>, +x: V, +y: V,
         hk: {h == k : L.Hist<V>}, xy: {x == y : V}) -> {L.Snoc{h, x} == L.Snoc{k, y} : L.Hist<V>}:
  Equal.trans(L.Hist<V>, L.Snoc{h, x}, L.Snoc{k, x}, L.Snoc{k, y},
    Equal.cong(L.Hist<V>, L.Hist<V>, u => L.Snoc{u, x}, h, k, hk),
    Equal.cong(V, L.Hist<V>, u => L.Snoc{k, u}, x, y, xy))
