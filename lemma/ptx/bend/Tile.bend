# nvcc's index arithmetic in the tiled product, proved from facts about the
# bit instructions. io(code, a, b) is Lemma's opaque index operator: 0 is //,
# 1 is %, and here 2 is and, 4 is shl, 7 is the 32-bit wrap of a register.
import Base
import ./NatLt.bend as Lt

# (tx << 4) & 16128 is 256 * (tx / 16), for every lane tx < 256.
law row_offset:
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~W: Nat
  for ~f_wrap: @x: Nat -> {Nat.is_lt(x, W) == True{} : Bool} -> {io(7n, x, 0n) == x : Nat}
  for ~f_shl: @a: Nat -> @k: Nat -> {io(4n, a, k) == Nat.mul(a, Nat.pow(2n, k)) : Nat}
  for ~f_field: @x: Nat -> @i: Nat -> @j: Nat -> {io(2n, x, Nat.mul(Nat.sub(Nat.pow(2n, j), 1n), Nat.pow(2n, i))) == Nat.mul(io(1n, io(0n, x, Nat.pow(2n, i)), Nat.pow(2n, j)), Nat.pow(2n, i)) : Nat}
  for ~f_cancel: @a: Nat -> @b: Nat -> @k: Nat -> {io(0n, Nat.mul(a, 1n+k), Nat.mul(1n+b, 1n+k)) == io(0n, a, 1n+b) : Nat}
  for ~f_lo: @r: Nat -> @b: Nat -> {Nat.is_lt(r, b) == True{} : Bool} -> {io(1n, r, b) == r : Nat}
  for ~f_divlt: @a: Nat -> @b: Nat -> @c: Nat -> {Nat.is_lt(a, Nat.mul(c, b)) == True{} : Bool} -> {Nat.is_lt(io(0n, a, b), c) == True{} : Bool}
  for ~c5: {Nat.is_lt(4096n, W) == True{} : Bool}
  for +tx: Nat
  for +h: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n) == Nat.mul(io(0n, tx, 16n), 256n) : Nat}

def row_offset(io, W, f_wrap, f_shl, f_field, f_cancel, f_lo, f_divlt, c5, tx, h):
  +x = Nat.mul(tx, 16n)
  +q = io(0n, tx, 16n)
  +fits = Lt.lt_trans(x, 4096n, W, Lt.lt_mul(tx, 256n, 15n, h), c5)
  +small = Lt.lt_trans(q, 16n, 64n, f_divlt(tx, 16n, 16n, h), {==})
  Equal.trans(Nat, io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n), io(2n, x, 16128n), Nat.mul(q, 256n),
    Equal.cong(Nat, Nat, v => io(2n, v, 16128n), io(7n, io(4n, tx, 4n), 0n), x,
      Equal.trans(Nat, io(7n, io(4n, tx, 4n), 0n), io(7n, x, 0n), x,
        Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, tx, 4n), x, f_shl(tx, 4n)),
        f_wrap(x, fits))),
    Equal.trans(Nat, io(2n, x, 16128n), Nat.mul(io(1n, io(0n, x, 256n), 64n), 256n), Nat.mul(q, 256n),
      f_field(x, 8n, 6n),
      Equal.cong(Nat, Nat, v => Nat.mul(v, 256n), io(1n, io(0n, x, 256n), 64n), q,
        Equal.trans(Nat, io(1n, io(0n, x, 256n), 64n), io(1n, q, 64n), q,
          Equal.cong(Nat, Nat, v => io(1n, v, 64n), io(0n, x, 256n), q, f_cancel(tx, 15n, 15n)),
          f_lo(q, 64n, small)))))

