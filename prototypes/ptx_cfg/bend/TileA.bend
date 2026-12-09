# The element of A a lane loads first, as nvcc computes it:
#   ((tx & 15) | (by << 12)) + ((tx << 4) & 16128)  ==  4096 by + tx % 16 + 256 (tx / 16)
# Constants above 64 are opaque (Bend counts in unary); what is true of them is stated
# as facts, which Python checks on the numbers, as Lemma's sz_ facts are.
import Base
import ./NatLt.bend as Lt
import ./Tile.bend as T

law a_element:
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~W: Nat
  for ~n4096: Nat
  for ~n65536: Nat
  for ~n69648: Nat
  # the bit instructions (true of every natural number)
  for ~f_wrap: @x: Nat -> {Nat.is_lt(x, W) == True{} : Bool} -> {io(7n, x, 0n) == x : Nat}
  for ~f_shl: @a: Nat -> @k: Nat -> {io(4n, a, k) == Nat.mul(a, Nat.pow(2n, k)) : Nat}
  for ~f_shl12: @a: Nat -> {io(4n, a, 12n) == Nat.mul(a, n4096) : Nat}
  for ~f_field: @x: Nat -> @i: Nat -> @j: Nat -> {io(2n, x, Nat.mul(Nat.sub(Nat.pow(2n, j), 1n), Nat.pow(2n, i))) == Nat.mul(io(1n, io(0n, x, Nat.pow(2n, i)), Nat.pow(2n, j)), Nat.pow(2n, i)) : Nat}
  for ~f_low: @x: Nat -> @k: Nat -> {io(2n, x, Nat.sub(Nat.pow(2n, k), 1n)) == io(1n, x, Nat.pow(2n, k)) : Nat}
  for ~f_or12: @a: Nat -> @b: Nat -> {Nat.is_lt(b, n4096) == True{} : Bool} -> {io(3n, b, Nat.mul(a, n4096)) == Nat.add(Nat.mul(a, n4096), b) : Nat}
  for ~f_cancel: @a: Nat -> @b: Nat -> @k: Nat -> {io(0n, Nat.mul(a, 1n+k), Nat.mul(1n+b, 1n+k)) == io(0n, a, 1n+b) : Nat}
  for ~f_lo: @r: Nat -> @b: Nat -> {Nat.is_lt(r, b) == True{} : Bool} -> {io(1n, r, b) == r : Nat}
  for ~f_divlt: @a: Nat -> @b: Nat -> @c: Nat -> {Nat.is_lt(a, Nat.mul(c, b)) == True{} : Bool} -> {Nat.is_lt(io(0n, a, b), c) == True{} : Bool}
  for ~f_modlt: @a: Nat -> @b: Nat -> {Nat.is_lt(io(1n, a, 1n+b), 1n+b) == True{} : Bool}
  # the constants (checked by Python)
  for ~c1: {Nat.mul(16n, n4096) == n65536 : Nat}
  for ~c2: {Nat.add(Nat.add(n65536, 16n), 4096n) == n69648 : Nat}
  for ~c3: {Nat.is_lt(n69648, W) == True{} : Bool}
  for ~c4: {Nat.is_lt(16n, n4096) == True{} : Bool}
  for ~c5: {Nat.is_lt(4096n, W) == True{} : Bool}
  for ~c6: {Nat.is_lt(n65536, W) == True{} : Bool}
  for +tx: Nat
  for +by: Nat
  for +h: {Nat.is_lt(tx, 256n) == True{} : Bool}
  for +hb: {Nat.is_lt(by, 16n) == True{} : Bool}
  {io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n)
   == Nat.add(Nat.add(Nat.mul(by, n4096), io(1n, tx, 16n)), Nat.mul(io(0n, tx, 16n), 256n)) : Nat}

def a_element(io, W, n4096, n65536, n69648, f_wrap, f_shl, f_shl12, f_field, f_low, f_or12, f_cancel, f_lo, f_divlt, f_modlt,
              c1, c2, c3, c4, c5, c6, tx, by, h, hb):
  +hi = Nat.mul(by, n4096)
  +lo = io(1n, tx, 16n)
  +row = Nat.mul(io(0n, tx, 16n), 256n)
  +shifted = io(7n, io(4n, by, 12n), 0n)
  # by < 16 gives by * 4096 < 16 * 4096 = 65536
  +hi_small = Lt.lt_eq(hi, Nat.mul(16n, n4096), n65536, Lt.lt_mul_pos(by, 16n, n4096, hb, Lt.lt_trans(0n, 16n, n4096, {==}, c4)), c1)
  +hi_fits = Lt.lt_trans(hi, n65536, W, hi_small, c6)
  +p_hi = Equal.trans(Nat, shifted, io(7n, hi, 0n), hi,
            Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, by, 12n), hi, f_shl12(by)),
            f_wrap(hi, hi_fits))
  +lo_small = f_modlt(tx, 15n)
  +p_or = Equal.trans(Nat, io(3n, io(2n, tx, 15n), shifted), io(3n, lo, shifted), Nat.add(hi, lo),
            Equal.cong(Nat, Nat, v => io(3n, v, shifted), io(2n, tx, 15n), lo, f_low(tx, 4n)),
            Equal.trans(Nat, io(3n, lo, shifted), io(3n, lo, hi), Nat.add(hi, lo),
              Equal.cong(Nat, Nat, v => io(3n, lo, v), shifted, hi, p_hi),
              f_or12(by, lo, Lt.lt_trans(lo, 16n, n4096, lo_small, c4))))
  +p_row = T.row_offset(~io, ~W, ~f_wrap, ~f_shl, ~f_field, ~f_cancel, ~f_lo, ~f_divlt, ~c5, tx, h)
  +sum = Nat.add(Nat.add(hi, lo), row)
  +sum_small = Lt.lt_trans(sum, n69648, W,
                 Lt.lt_eq(sum, Nat.add(Nat.add(n65536, 16n), 4096n), n69648,
                   Lt.lt_add(Nat.add(hi, lo), row, Nat.add(n65536, 16n), 4096n,
                     Lt.lt_add(hi, lo, n65536, 16n, hi_small, lo_small),
                     Lt.lt_mul(io(0n, tx, 16n), 16n, 255n, f_divlt(tx, 16n, 16n, h))), c2),
                 c3)
  Equal.trans(Nat, io(7n, Nat.add(io(3n, io(2n, tx, 15n), shifted), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n),
    io(7n, sum, 0n), sum,
    Equal.cong(Nat, Nat, v => io(7n, v, 0n),
      Nat.add(io(3n, io(2n, tx, 15n), shifted), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), sum,
      Equal.trans(Nat, Nat.add(io(3n, io(2n, tx, 15n), shifted), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)),
        Nat.add(Nat.add(hi, lo), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), sum,
        Equal.cong(Nat, Nat, v => Nat.add(v, io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)),
          io(3n, io(2n, tx, 15n), shifted), Nat.add(hi, lo), p_or),
        Equal.cong(Nat, Nat, v => Nat.add(Nat.add(hi, lo), v), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n), row, p_row))),
    f_wrap(sum, sum_small))
