import Base
import ../../../lemma/bend/Lemmas.bend as Lem
import ./NatLt.bend as Lt
import ./NatLe.bend as Le

law row_offset:
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~N2147483647: Nat
  for ~N4294967295: Nat
  for ~f_wrap: @x: Nat -> {Nat.is_lt(x, N4294967295) == True{} : Bool} -> {io(7n, x, 0n) == x : Nat}
  for ~f_sext: @x: Nat -> {Nat.is_lt(x, N2147483647) == True{} : Bool} -> {io(8n, x, 0n) == x : Nat}
  for ~f_shl: @a: Nat -> @k: Nat -> {io(4n, a, k) == Nat.mul(a, Nat.pow(2n, k)) : Nat}
  for ~f_shr: @a: Nat -> @k: Nat -> {io(5n, a, k) == io(0n, a, Nat.pow(2n, k)) : Nat}
  for ~f_low: @x: Nat -> @k: Nat -> {io(2n, x, Nat.sub(Nat.pow(2n, k), 1n)) == io(1n, x, Nat.pow(2n, k)) : Nat}
  for ~f_field: @x: Nat -> @i: Nat -> @j: Nat -> {io(2n, x, Nat.mul(Nat.sub(Nat.pow(2n, j), 1n), Nat.pow(2n, i))) == Nat.mul(io(1n, io(0n, x, Nat.pow(2n, i)), Nat.pow(2n, j)), Nat.pow(2n, i)) : Nat}
  for ~f_modlt: @a: Nat -> @b: Nat -> {Nat.is_lt(io(1n, a, 1n+b), 1n+b) == True{} : Bool}
  for ~f_divlt: @a: Nat -> @b: Nat -> @c: Nat -> {Nat.is_lt(a, Nat.mul(c, b)) == True{} : Bool} -> {Nat.is_lt(io(0n, a, b), c) == True{} : Bool}
  for ~c_mul_256_16: {Nat.mul(256n, 16n) == 4096n : Nat}
  for ~c_lt_4096_4294967295: {Nat.is_lt(4096n, N4294967295) == True{} : Bool}
  for ~f_field8_6: @x: Nat -> {io(2n, x, 16128n) == Nat.mul(io(1n, io(0n, x, 256n), 64n), 256n) : Nat}
  for ~c_le_4096_4096: {Nat.is_le(4096n, 4096n) == True{} : Bool}
  for ~c_mul_16_256: {Nat.mul(16n, 256n) == 4096n : Nat}
  for ~f_lo: @r: Nat -> @b: Nat -> {Nat.is_lt(r, b) == True{} : Bool} -> {io(1n, r, b) == r : Nat}
  for +tx: Nat
  for +h_tx: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n) == Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n) : Nat}

def row_offset(io, N2147483647, N4294967295, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, c_mul_256_16, c_lt_4096_4294967295, f_field8_6, c_le_4096_4096, c_mul_16_256, f_lo, tx, h_tx):
  Equal.trans(Nat, io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n), io(2n, Nat.mul(tx, 16n), 16128n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Equal.cong(Nat, Nat, v => io(2n, v, 16128n), io(7n, io(4n, tx, 4n), 0n), Nat.mul(tx, 16n), Equal.trans(Nat, io(7n, io(4n, tx, 4n), 0n), io(7n, Nat.mul(tx, 16n), 0n), Nat.mul(tx, 16n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, tx, 4n), Nat.mul(tx, 16n), f_shl(tx, 4n)), f_wrap(Nat.mul(tx, 16n), Lt.lt_trans(Nat.mul(tx, 16n), 4096n, N4294967295, Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), c_lt_4096_4294967295)))), Equal.trans(Nat, io(2n, Nat.mul(tx, 16n), 16128n), Nat.mul(io(1n, io(0n, Nat.mul(tx, 16n), 256n), 64n), 256n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), f_field8_6(Nat.mul(tx, 16n)), Equal.cong(Nat, Nat, v => Nat.mul(v, 256n), io(1n, io(0n, Nat.mul(tx, 16n), 256n), 64n), io(0n, Nat.mul(tx, 16n), 256n), f_lo(io(0n, Nat.mul(tx, 16n), 256n), 64n, Lt.lt_trans(io(0n, Nat.mul(tx, 16n), 256n), 16n, 64n, f_divlt(Nat.mul(tx, 16n), 256n, 16n, Le.lt_le_trans(Nat.mul(tx, 16n), 4096n, Nat.mul(16n, 256n), Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), Le.le_eq(4096n, 4096n, Nat.mul(16n, 256n), c_le_4096_4096, Equal.sym(Nat, Nat.mul(16n, 256n), 4096n, c_mul_16_256)))), {==})))))

law a_element:
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~N65536: Nat
  for ~N65552: Nat
  for ~N69648: Nat
  for ~N2147483647: Nat
  for ~N4294967295: Nat
  for ~f_wrap: @x: Nat -> {Nat.is_lt(x, N4294967295) == True{} : Bool} -> {io(7n, x, 0n) == x : Nat}
  for ~f_sext: @x: Nat -> {Nat.is_lt(x, N2147483647) == True{} : Bool} -> {io(8n, x, 0n) == x : Nat}
  for ~f_shl: @a: Nat -> @k: Nat -> {io(4n, a, k) == Nat.mul(a, Nat.pow(2n, k)) : Nat}
  for ~f_shr: @a: Nat -> @k: Nat -> {io(5n, a, k) == io(0n, a, Nat.pow(2n, k)) : Nat}
  for ~f_low: @x: Nat -> @k: Nat -> {io(2n, x, Nat.sub(Nat.pow(2n, k), 1n)) == io(1n, x, Nat.pow(2n, k)) : Nat}
  for ~f_field: @x: Nat -> @i: Nat -> @j: Nat -> {io(2n, x, Nat.mul(Nat.sub(Nat.pow(2n, j), 1n), Nat.pow(2n, i))) == Nat.mul(io(1n, io(0n, x, Nat.pow(2n, i)), Nat.pow(2n, j)), Nat.pow(2n, i)) : Nat}
  for ~f_modlt: @a: Nat -> @b: Nat -> {Nat.is_lt(io(1n, a, 1n+b), 1n+b) == True{} : Bool}
  for ~f_divlt: @a: Nat -> @b: Nat -> @c: Nat -> {Nat.is_lt(a, Nat.mul(c, b)) == True{} : Bool} -> {Nat.is_lt(io(0n, a, b), c) == True{} : Bool}
  for ~f_shl12: @a: Nat -> {io(4n, a, 12n) == Nat.mul(a, 4096n) : Nat}
  for ~c_mul_16_4096: {Nat.mul(16n, 4096n) == N65536 : Nat}
  for ~c_lt_65536_4294967295: {Nat.is_lt(N65536, N4294967295) == True{} : Bool}
  for ~c_lt_16_4096: {Nat.is_lt(16n, 4096n) == True{} : Bool}
  for ~f_or12: @a: Nat -> @b: Nat -> {Nat.is_lt(b, 4096n) == True{} : Bool} -> {io(3n, b, Nat.mul(a, 4096n)) == Nat.add(Nat.mul(a, 4096n), b) : Nat}
  for ~c_mul_256_16: {Nat.mul(256n, 16n) == 4096n : Nat}
  for ~c_lt_4096_4294967295: {Nat.is_lt(4096n, N4294967295) == True{} : Bool}
  for ~f_field8_6: @x: Nat -> {io(2n, x, 16128n) == Nat.mul(io(1n, io(0n, x, 256n), 64n), 256n) : Nat}
  for ~c_le_4096_4096: {Nat.is_le(4096n, 4096n) == True{} : Bool}
  for ~c_mul_16_256: {Nat.mul(16n, 256n) == 4096n : Nat}
  for ~f_lo: @r: Nat -> @b: Nat -> {Nat.is_lt(r, b) == True{} : Bool} -> {io(1n, r, b) == r : Nat}
  for ~c_add_65536_16: {Nat.add(N65536, 16n) == N65552 : Nat}
  for ~c_add_65552_4096: {Nat.add(N65552, 4096n) == N69648 : Nat}
  for ~c_lt_69648_4294967295: {Nat.is_lt(N69648, N4294967295) == True{} : Bool}
  for +by: Nat
  for +h_by: {Nat.is_lt(by, 16n) == True{} : Bool}
  for +tx: Nat
  for +h_tx: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n) == Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)) : Nat}

def a_element(io, N65536, N65552, N69648, N2147483647, N4294967295, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, f_shl12, c_mul_16_4096, c_lt_65536_4294967295, c_lt_16_4096, f_or12, c_mul_256_16, c_lt_4096_4294967295, f_field8_6, c_le_4096_4096, c_mul_16_256, f_lo, c_add_65536_16, c_add_65552_4096, c_lt_69648_4294967295, by, h_by, tx, h_tx):
  Equal.trans(Nat, io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), io(7n, Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), 0n), Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.cong(Nat, Nat, v => io(7n, v, 0n), Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.trans(Nat, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.cong(Nat, Nat, v => Nat.add(v, io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Equal.trans(Nat, io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(3n, io(1n, tx, 16n), Nat.mul(by, 4096n)), Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Equal.trans(Nat, io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(3n, io(1n, tx, 16n), io(7n, io(4n, by, 12n), 0n)), io(3n, io(1n, tx, 16n), Nat.mul(by, 4096n)), Equal.cong(Nat, Nat, v => io(3n, v, io(7n, io(4n, by, 12n), 0n)), io(2n, tx, 15n), io(1n, tx, 16n), f_low(tx, 4n)), Equal.cong(Nat, Nat, v => io(3n, io(1n, tx, 16n), v), io(7n, io(4n, by, 12n), 0n), Nat.mul(by, 4096n), Equal.trans(Nat, io(7n, io(4n, by, 12n), 0n), io(7n, Nat.mul(by, 4096n), 0n), Nat.mul(by, 4096n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, by, 12n), Nat.mul(by, 4096n), f_shl12(by)), f_wrap(Nat.mul(by, 4096n), Lt.lt_trans(Nat.mul(by, 4096n), N65536, N4294967295, Lt.lt_eq(Nat.mul(by, 4096n), Nat.mul(16n, 4096n), N65536, Lt.lt_mul(by, 16n, 4095n, h_by), c_mul_16_4096), c_lt_65536_4294967295))))), f_or12(by, io(1n, tx, 16n), Lt.lt_trans(io(1n, tx, 16n), 16n, 4096n, f_modlt(tx, 15n), c_lt_16_4096)))), Equal.cong(Nat, Nat, v => Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), v), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Equal.trans(Nat, io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n), io(2n, Nat.mul(tx, 16n), 16128n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Equal.cong(Nat, Nat, v => io(2n, v, 16128n), io(7n, io(4n, tx, 4n), 0n), Nat.mul(tx, 16n), Equal.trans(Nat, io(7n, io(4n, tx, 4n), 0n), io(7n, Nat.mul(tx, 16n), 0n), Nat.mul(tx, 16n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, tx, 4n), Nat.mul(tx, 16n), f_shl(tx, 4n)), f_wrap(Nat.mul(tx, 16n), Lt.lt_trans(Nat.mul(tx, 16n), 4096n, N4294967295, Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), c_lt_4096_4294967295)))), Equal.trans(Nat, io(2n, Nat.mul(tx, 16n), 16128n), Nat.mul(io(1n, io(0n, Nat.mul(tx, 16n), 256n), 64n), 256n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), f_field8_6(Nat.mul(tx, 16n)), Equal.cong(Nat, Nat, v => Nat.mul(v, 256n), io(1n, io(0n, Nat.mul(tx, 16n), 256n), 64n), io(0n, Nat.mul(tx, 16n), 256n), f_lo(io(0n, Nat.mul(tx, 16n), 256n), 64n, Lt.lt_trans(io(0n, Nat.mul(tx, 16n), 256n), 16n, 64n, f_divlt(Nat.mul(tx, 16n), 256n, 16n, Le.lt_le_trans(Nat.mul(tx, 16n), 4096n, Nat.mul(16n, 256n), Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), Le.le_eq(4096n, 4096n, Nat.mul(16n, 256n), c_le_4096_4096, Equal.sym(Nat, Nat.mul(16n, 256n), 4096n, c_mul_16_256)))), {==})))))))), f_wrap(Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Lt.lt_trans(Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), N69648, N4294967295, Lt.lt_eq(Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.add(N65552, 4096n), N69648, Lt.lt_add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), N65552, 4096n, Lt.lt_eq(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.add(N65536, 16n), N65552, Lt.lt_add(Nat.mul(by, 4096n), io(1n, tx, 16n), N65536, 16n, Lt.lt_eq(Nat.mul(by, 4096n), Nat.mul(16n, 4096n), N65536, Lt.lt_mul(by, 16n, 4095n, h_by), c_mul_16_4096), f_modlt(tx, 15n)), c_add_65536_16), Lt.lt_eq(Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Nat.mul(16n, 256n), 4096n, Lt.lt_mul(io(0n, Nat.mul(tx, 16n), 256n), 16n, 255n, f_divlt(Nat.mul(tx, 16n), 256n, 16n, Le.lt_le_trans(Nat.mul(tx, 16n), 4096n, Nat.mul(16n, 256n), Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), Le.le_eq(4096n, 4096n, Nat.mul(16n, 256n), c_le_4096_4096, Equal.sym(Nat, Nat.mul(16n, 256n), 4096n, c_mul_16_256))))), c_mul_16_256)), c_add_65552_4096), c_lt_69648_4294967295)))
