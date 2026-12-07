# Unsigned high half of i * M, followed by logical right shift by five.
# The launch verifier instantiates this signature at every executed high-multiply/shift
# pair. The U32 constant checks use W = 2^16 and M = (-7281 mod W).
import Base
import ./Magic.bend as Mg

law stem_div36:
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~floor: @x: Nat -> @d: Nat -> @q: Nat -> {Nat.is_le(Nat.mul(q, d), x) == True{} : Bool} -> {Nat.is_lt(x, Nat.mul(1n+q, d)) == True{} : Bool} -> {io(0n, x, d) == q : Nat}
  for ~qr: @x: Nat -> @b: Nat -> {Nat.add(Nat.mul(io(0n, x, 1n+b), 1n+b), io(1n, x, 1n+b)) == x : Nat}
  for ~modlt: @x: Nat -> @b: Nat -> {Nat.is_lt(io(1n, x, 1n+b), 1n+b) == True{} : Bool}
  for ~divdiv: @x: Nat -> @b: Nat -> @c: Nat -> {io(0n, io(0n, x, b), c) == io(0n, x, Nat.mul(b, c)) : Nat}
  for +W: Nat
  for +M: Nat
  for +hm: {Nat.mul(M, 36n) == Nat.add(Nat.mul(W, 32n), 28n) : Nat}
  for +he: {Nat.is_le(Nat.mul(W, 28n), Nat.mul(W, 32n)) == True{} : Bool}
  for +hs: {Nat.is_lt(0n, Nat.mul(W, 32n)) == True{} : Bool}
  for +i: Nat
  for +hi: {Nat.is_lt(i, W) == True{} : Bool}
  {io(0n, io(0n, Nat.mul(i, M), W), 32n) == io(0n, i, 36n) : Nat}

def stem_div36(io, floor, qr, modlt, divdiv, W, M, hm, he, hs, i, hi):
  +x = Nat.mul(i, M)
  +s = Nat.mul(W, 32n)
  Equal.trans(Nat, io(0n, io(0n, x, W), 32n), io(0n, x, s), io(0n, i, 36n),
    divdiv(x, W, 32n),
    Mg.magic(~io, ~floor, ~qr, ~modlt, M, 35n, s, 28n, W, hm, he, hs, i, hi))
