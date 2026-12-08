import Base
import ./NatLt.bend as Lt
import ./NatLe.bend as Le

law t0:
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
  for +tx: Nat
  for +h_tx: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {io(2n, tx, 15n) == io(1n, tx, 16n) : Nat}

def t0(io, N2147483647, N4294967295, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, tx, h_tx):
  f_low(tx, 4n)

law t1:
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~N65536: Nat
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
  for +by: Nat
  for +h_by: {Nat.is_lt(by, 16n) == True{} : Bool}
  {io(7n, io(4n, by, 12n), 0n) == Nat.mul(by, 4096n) : Nat}

def t1(io, N65536, N2147483647, N4294967295, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, f_shl12, c_mul_16_4096, c_lt_65536_4294967295, by, h_by):
  Equal.trans(Nat, io(7n, io(4n, by, 12n), 0n), io(7n, Nat.mul(by, 4096n), 0n), Nat.mul(by, 4096n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, by, 12n), Nat.mul(by, 4096n), f_shl12(by)), f_wrap(Nat.mul(by, 4096n), Lt.lt_trans(Nat.mul(by, 4096n), N65536, N4294967295, Lt.lt_eq(Nat.mul(by, 4096n), Nat.mul(16n, 4096n), N65536, Lt.lt_mul(by, 16n, 4095n, h_by), c_mul_16_4096), c_lt_65536_4294967295)))

law t2:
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
  for +tx: Nat
  for +h_tx: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {io(7n, io(4n, tx, 4n), 0n) == Nat.mul(tx, 16n) : Nat}

def t2(io, N2147483647, N4294967295, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, c_mul_256_16, c_lt_4096_4294967295, tx, h_tx):
  Equal.trans(Nat, io(7n, io(4n, tx, 4n), 0n), io(7n, Nat.mul(tx, 16n), 0n), Nat.mul(tx, 16n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, tx, 4n), Nat.mul(tx, 16n), f_shl(tx, 4n)), f_wrap(Nat.mul(tx, 16n), Lt.lt_trans(Nat.mul(tx, 16n), 4096n, N4294967295, Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), c_lt_4096_4294967295)))

law t3:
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

def t3(io, N2147483647, N4294967295, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, c_mul_256_16, c_lt_4096_4294967295, f_field8_6, c_le_4096_4096, c_mul_16_256, f_lo, tx, h_tx):
  Equal.trans(Nat, io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n), io(2n, Nat.mul(tx, 16n), 16128n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Equal.cong(Nat, Nat, v => io(2n, v, 16128n), io(7n, io(4n, tx, 4n), 0n), Nat.mul(tx, 16n), Equal.trans(Nat, io(7n, io(4n, tx, 4n), 0n), io(7n, Nat.mul(tx, 16n), 0n), Nat.mul(tx, 16n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, tx, 4n), Nat.mul(tx, 16n), f_shl(tx, 4n)), f_wrap(Nat.mul(tx, 16n), Lt.lt_trans(Nat.mul(tx, 16n), 4096n, N4294967295, Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), c_lt_4096_4294967295)))), Equal.trans(Nat, io(2n, Nat.mul(tx, 16n), 16128n), Nat.mul(io(1n, io(0n, Nat.mul(tx, 16n), 256n), 64n), 256n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), f_field8_6(Nat.mul(tx, 16n)), Equal.cong(Nat, Nat, v => Nat.mul(v, 256n), io(1n, io(0n, Nat.mul(tx, 16n), 256n), 64n), io(0n, Nat.mul(tx, 16n), 256n), f_lo(io(0n, Nat.mul(tx, 16n), 256n), 64n, Lt.lt_trans(io(0n, Nat.mul(tx, 16n), 256n), 16n, 64n, f_divlt(Nat.mul(tx, 16n), 256n, 16n, Le.lt_le_trans(Nat.mul(tx, 16n), 4096n, Nat.mul(16n, 256n), Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), Le.le_eq(4096n, 4096n, Nat.mul(16n, 256n), c_le_4096_4096, Equal.sym(Nat, Nat.mul(16n, 256n), 4096n, c_mul_16_256)))), {==})))))

law t4:
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~N65536: Nat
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
  for +by: Nat
  for +h_by: {Nat.is_lt(by, 16n) == True{} : Bool}
  for +tx: Nat
  for +h_tx: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)) == Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)) : Nat}

def t4(io, N65536, N2147483647, N4294967295, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, f_shl12, c_mul_16_4096, c_lt_65536_4294967295, c_lt_16_4096, f_or12, by, h_by, tx, h_tx):
  Equal.trans(Nat, io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(3n, io(1n, tx, 16n), Nat.mul(by, 4096n)), Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Equal.trans(Nat, io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(3n, io(1n, tx, 16n), io(7n, io(4n, by, 12n), 0n)), io(3n, io(1n, tx, 16n), Nat.mul(by, 4096n)), Equal.cong(Nat, Nat, v => io(3n, v, io(7n, io(4n, by, 12n), 0n)), io(2n, tx, 15n), io(1n, tx, 16n), f_low(tx, 4n)), Equal.cong(Nat, Nat, v => io(3n, io(1n, tx, 16n), v), io(7n, io(4n, by, 12n), 0n), Nat.mul(by, 4096n), Equal.trans(Nat, io(7n, io(4n, by, 12n), 0n), io(7n, Nat.mul(by, 4096n), 0n), Nat.mul(by, 4096n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, by, 12n), Nat.mul(by, 4096n), f_shl12(by)), f_wrap(Nat.mul(by, 4096n), Lt.lt_trans(Nat.mul(by, 4096n), N65536, N4294967295, Lt.lt_eq(Nat.mul(by, 4096n), Nat.mul(16n, 4096n), N65536, Lt.lt_mul(by, 16n, 4095n, h_by), c_mul_16_4096), c_lt_65536_4294967295))))), f_or12(by, io(1n, tx, 16n), Lt.lt_trans(io(1n, tx, 16n), 16n, 4096n, f_modlt(tx, 15n), c_lt_16_4096)))

law t5:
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

def t5(io, N65536, N65552, N69648, N2147483647, N4294967295, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, f_shl12, c_mul_16_4096, c_lt_65536_4294967295, c_lt_16_4096, f_or12, c_mul_256_16, c_lt_4096_4294967295, f_field8_6, c_le_4096_4096, c_mul_16_256, f_lo, c_add_65536_16, c_add_65552_4096, c_lt_69648_4294967295, by, h_by, tx, h_tx):
  Equal.trans(Nat, io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), io(7n, Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), 0n), Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.cong(Nat, Nat, v => io(7n, v, 0n), Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.trans(Nat, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.cong(Nat, Nat, v => Nat.add(v, io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Equal.trans(Nat, io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(3n, io(1n, tx, 16n), Nat.mul(by, 4096n)), Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Equal.trans(Nat, io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(3n, io(1n, tx, 16n), io(7n, io(4n, by, 12n), 0n)), io(3n, io(1n, tx, 16n), Nat.mul(by, 4096n)), Equal.cong(Nat, Nat, v => io(3n, v, io(7n, io(4n, by, 12n), 0n)), io(2n, tx, 15n), io(1n, tx, 16n), f_low(tx, 4n)), Equal.cong(Nat, Nat, v => io(3n, io(1n, tx, 16n), v), io(7n, io(4n, by, 12n), 0n), Nat.mul(by, 4096n), Equal.trans(Nat, io(7n, io(4n, by, 12n), 0n), io(7n, Nat.mul(by, 4096n), 0n), Nat.mul(by, 4096n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, by, 12n), Nat.mul(by, 4096n), f_shl12(by)), f_wrap(Nat.mul(by, 4096n), Lt.lt_trans(Nat.mul(by, 4096n), N65536, N4294967295, Lt.lt_eq(Nat.mul(by, 4096n), Nat.mul(16n, 4096n), N65536, Lt.lt_mul(by, 16n, 4095n, h_by), c_mul_16_4096), c_lt_65536_4294967295))))), f_or12(by, io(1n, tx, 16n), Lt.lt_trans(io(1n, tx, 16n), 16n, 4096n, f_modlt(tx, 15n), c_lt_16_4096)))), Equal.cong(Nat, Nat, v => Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), v), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Equal.trans(Nat, io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n), io(2n, Nat.mul(tx, 16n), 16128n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Equal.cong(Nat, Nat, v => io(2n, v, 16128n), io(7n, io(4n, tx, 4n), 0n), Nat.mul(tx, 16n), Equal.trans(Nat, io(7n, io(4n, tx, 4n), 0n), io(7n, Nat.mul(tx, 16n), 0n), Nat.mul(tx, 16n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, tx, 4n), Nat.mul(tx, 16n), f_shl(tx, 4n)), f_wrap(Nat.mul(tx, 16n), Lt.lt_trans(Nat.mul(tx, 16n), 4096n, N4294967295, Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), c_lt_4096_4294967295)))), Equal.trans(Nat, io(2n, Nat.mul(tx, 16n), 16128n), Nat.mul(io(1n, io(0n, Nat.mul(tx, 16n), 256n), 64n), 256n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), f_field8_6(Nat.mul(tx, 16n)), Equal.cong(Nat, Nat, v => Nat.mul(v, 256n), io(1n, io(0n, Nat.mul(tx, 16n), 256n), 64n), io(0n, Nat.mul(tx, 16n), 256n), f_lo(io(0n, Nat.mul(tx, 16n), 256n), 64n, Lt.lt_trans(io(0n, Nat.mul(tx, 16n), 256n), 16n, 64n, f_divlt(Nat.mul(tx, 16n), 256n, 16n, Le.lt_le_trans(Nat.mul(tx, 16n), 4096n, Nat.mul(16n, 256n), Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), Le.le_eq(4096n, 4096n, Nat.mul(16n, 256n), c_le_4096_4096, Equal.sym(Nat, Nat.mul(16n, 256n), 4096n, c_mul_16_256)))), {==})))))))), f_wrap(Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Lt.lt_trans(Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), N69648, N4294967295, Lt.lt_eq(Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.add(N65552, 4096n), N69648, Lt.lt_add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), N65552, 4096n, Lt.lt_eq(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.add(N65536, 16n), N65552, Lt.lt_add(Nat.mul(by, 4096n), io(1n, tx, 16n), N65536, 16n, Lt.lt_eq(Nat.mul(by, 4096n), Nat.mul(16n, 4096n), N65536, Lt.lt_mul(by, 16n, 4095n, h_by), c_mul_16_4096), f_modlt(tx, 15n)), c_add_65536_16), Lt.lt_eq(Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Nat.mul(16n, 256n), 4096n, Lt.lt_mul(io(0n, Nat.mul(tx, 16n), 256n), 16n, 255n, f_divlt(Nat.mul(tx, 16n), 256n, 16n, Le.lt_le_trans(Nat.mul(tx, 16n), 4096n, Nat.mul(16n, 256n), Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), Le.le_eq(4096n, 4096n, Nat.mul(16n, 256n), c_le_4096_4096, Equal.sym(Nat, Nat.mul(16n, 256n), 4096n, c_mul_16_256))))), c_mul_16_256)), c_add_65552_4096), c_lt_69648_4294967295)))

law t6:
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
  for ~c_lt_1024_4294967295: {Nat.is_lt(1024n, N4294967295) == True{} : Bool}
  for +tx: Nat
  for +h_tx: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {io(7n, io(4n, tx, 2n), 0n) == Nat.mul(tx, 4n) : Nat}

def t6(io, N2147483647, N4294967295, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, c_lt_1024_4294967295, tx, h_tx):
  Equal.trans(Nat, io(7n, io(4n, tx, 2n), 0n), io(7n, Nat.mul(tx, 4n), 0n), Nat.mul(tx, 4n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, tx, 2n), Nat.mul(tx, 4n), f_shl(tx, 2n)), f_wrap(Nat.mul(tx, 4n), Lt.lt_trans(Nat.mul(tx, 4n), 1024n, N4294967295, Lt.lt_mul(tx, 256n, 3n, h_tx), c_lt_1024_4294967295)))

law t7:
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~N65537: Nat
  for ~N66561: Nat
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
  for ~c_lt_1024_4294967295: {Nat.is_lt(1024n, N4294967295) == True{} : Bool}
  for ~c_add_65537_1024: {Nat.add(N65537, 1024n) == N66561 : Nat}
  for ~c_lt_66561_4294967295: {Nat.is_lt(N66561, N4294967295) == True{} : Bool}
  for +s_ZZ2mmE1a: Nat
  for +h_s_ZZ2mmE1a: {Nat.is_lt(s_ZZ2mmE1a, N65537) == True{} : Bool}
  for +tx: Nat
  for +h_tx: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {io(7n, Nat.add(s_ZZ2mmE1a, io(7n, io(4n, tx, 2n), 0n)), 0n) == Nat.add(s_ZZ2mmE1a, Nat.mul(tx, 4n)) : Nat}

def t7(io, N65537, N66561, N2147483647, N4294967295, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, c_lt_1024_4294967295, c_add_65537_1024, c_lt_66561_4294967295, s_ZZ2mmE1a, h_s_ZZ2mmE1a, tx, h_tx):
  Equal.trans(Nat, io(7n, Nat.add(s_ZZ2mmE1a, io(7n, io(4n, tx, 2n), 0n)), 0n), io(7n, Nat.add(s_ZZ2mmE1a, Nat.mul(tx, 4n)), 0n), Nat.add(s_ZZ2mmE1a, Nat.mul(tx, 4n)), Equal.cong(Nat, Nat, v => io(7n, v, 0n), Nat.add(s_ZZ2mmE1a, io(7n, io(4n, tx, 2n), 0n)), Nat.add(s_ZZ2mmE1a, Nat.mul(tx, 4n)), Equal.cong(Nat, Nat, v => Nat.add(s_ZZ2mmE1a, v), io(7n, io(4n, tx, 2n), 0n), Nat.mul(tx, 4n), Equal.trans(Nat, io(7n, io(4n, tx, 2n), 0n), io(7n, Nat.mul(tx, 4n), 0n), Nat.mul(tx, 4n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, tx, 2n), Nat.mul(tx, 4n), f_shl(tx, 2n)), f_wrap(Nat.mul(tx, 4n), Lt.lt_trans(Nat.mul(tx, 4n), 1024n, N4294967295, Lt.lt_mul(tx, 256n, 3n, h_tx), c_lt_1024_4294967295))))), f_wrap(Nat.add(s_ZZ2mmE1a, Nat.mul(tx, 4n)), Lt.lt_trans(Nat.add(s_ZZ2mmE1a, Nat.mul(tx, 4n)), N66561, N4294967295, Lt.lt_eq(Nat.add(s_ZZ2mmE1a, Nat.mul(tx, 4n)), Nat.add(N65537, 1024n), N66561, Lt.lt_add(s_ZZ2mmE1a, Nat.mul(tx, 4n), N65537, 1024n, h_s_ZZ2mmE1a, Lt.lt_mul(tx, 256n, 3n, h_tx)), c_add_65537_1024), c_lt_66561_4294967295)))

law t8:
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
  for ~c_lt_256_4294967295: {Nat.is_lt(256n, N4294967295) == True{} : Bool}
  for +bx: Nat
  for +h_bx: {Nat.is_lt(bx, 16n) == True{} : Bool}
  {io(7n, io(4n, bx, 4n), 0n) == Nat.mul(bx, 16n) : Nat}

def t8(io, N2147483647, N4294967295, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, c_lt_256_4294967295, bx, h_bx):
  Equal.trans(Nat, io(7n, io(4n, bx, 4n), 0n), io(7n, Nat.mul(bx, 16n), 0n), Nat.mul(bx, 16n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, bx, 4n), Nat.mul(bx, 16n), f_shl(bx, 4n)), f_wrap(Nat.mul(bx, 16n), Lt.lt_trans(Nat.mul(bx, 16n), 256n, N4294967295, Lt.lt_mul(bx, 16n, 15n, h_bx), c_lt_256_4294967295)))

law t9:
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
  for ~c_lt_256_4294967295: {Nat.is_lt(256n, N4294967295) == True{} : Bool}
  for ~f_or4: @a: Nat -> @b: Nat -> {Nat.is_lt(b, 16n) == True{} : Bool} -> {io(3n, b, Nat.mul(a, 16n)) == Nat.add(Nat.mul(a, 16n), b) : Nat}
  for +bx: Nat
  for +h_bx: {Nat.is_lt(bx, 16n) == True{} : Bool}
  for +tx: Nat
  for +h_tx: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)) == Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)) : Nat}

def t9(io, N2147483647, N4294967295, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, c_lt_256_4294967295, f_or4, bx, h_bx, tx, h_tx):
  Equal.trans(Nat, io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(3n, io(1n, tx, 16n), Nat.mul(bx, 16n)), Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Equal.trans(Nat, io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(3n, io(1n, tx, 16n), io(7n, io(4n, bx, 4n), 0n)), io(3n, io(1n, tx, 16n), Nat.mul(bx, 16n)), Equal.cong(Nat, Nat, v => io(3n, v, io(7n, io(4n, bx, 4n), 0n)), io(2n, tx, 15n), io(1n, tx, 16n), f_low(tx, 4n)), Equal.cong(Nat, Nat, v => io(3n, io(1n, tx, 16n), v), io(7n, io(4n, bx, 4n), 0n), Nat.mul(bx, 16n), Equal.trans(Nat, io(7n, io(4n, bx, 4n), 0n), io(7n, Nat.mul(bx, 16n), 0n), Nat.mul(bx, 16n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, bx, 4n), Nat.mul(bx, 16n), f_shl(bx, 4n)), f_wrap(Nat.mul(bx, 16n), Lt.lt_trans(Nat.mul(bx, 16n), 256n, N4294967295, Lt.lt_mul(bx, 16n, 15n, h_bx), c_lt_256_4294967295))))), f_or4(bx, io(1n, tx, 16n), f_modlt(tx, 15n)))

law t10:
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
  for ~c_lt_256_4294967295: {Nat.is_lt(256n, N4294967295) == True{} : Bool}
  for ~f_or4: @a: Nat -> @b: Nat -> {Nat.is_lt(b, 16n) == True{} : Bool} -> {io(3n, b, Nat.mul(a, 16n)) == Nat.add(Nat.mul(a, 16n), b) : Nat}
  for ~c_mul_256_16: {Nat.mul(256n, 16n) == 4096n : Nat}
  for ~c_lt_4096_4294967295: {Nat.is_lt(4096n, N4294967295) == True{} : Bool}
  for ~f_field8_6: @x: Nat -> {io(2n, x, 16128n) == Nat.mul(io(1n, io(0n, x, 256n), 64n), 256n) : Nat}
  for ~c_le_4096_4096: {Nat.is_le(4096n, 4096n) == True{} : Bool}
  for ~c_mul_16_256: {Nat.mul(16n, 256n) == 4096n : Nat}
  for ~f_lo: @r: Nat -> @b: Nat -> {Nat.is_lt(r, b) == True{} : Bool} -> {io(1n, r, b) == r : Nat}
  for ~c_add_272_4096: {Nat.add(272n, 4096n) == 4368n : Nat}
  for ~c_lt_4368_4294967295: {Nat.is_lt(4368n, N4294967295) == True{} : Bool}
  for +bx: Nat
  for +h_bx: {Nat.is_lt(bx, 16n) == True{} : Bool}
  for +tx: Nat
  for +h_tx: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n) == Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)) : Nat}

def t10(io, N2147483647, N4294967295, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, c_lt_256_4294967295, f_or4, c_mul_256_16, c_lt_4096_4294967295, f_field8_6, c_le_4096_4096, c_mul_16_256, f_lo, c_add_272_4096, c_lt_4368_4294967295, bx, h_bx, tx, h_tx):
  Equal.trans(Nat, io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), io(7n, Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), 0n), Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.cong(Nat, Nat, v => io(7n, v, 0n), Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.trans(Nat, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.cong(Nat, Nat, v => Nat.add(v, io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Equal.trans(Nat, io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(3n, io(1n, tx, 16n), Nat.mul(bx, 16n)), Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Equal.trans(Nat, io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(3n, io(1n, tx, 16n), io(7n, io(4n, bx, 4n), 0n)), io(3n, io(1n, tx, 16n), Nat.mul(bx, 16n)), Equal.cong(Nat, Nat, v => io(3n, v, io(7n, io(4n, bx, 4n), 0n)), io(2n, tx, 15n), io(1n, tx, 16n), f_low(tx, 4n)), Equal.cong(Nat, Nat, v => io(3n, io(1n, tx, 16n), v), io(7n, io(4n, bx, 4n), 0n), Nat.mul(bx, 16n), Equal.trans(Nat, io(7n, io(4n, bx, 4n), 0n), io(7n, Nat.mul(bx, 16n), 0n), Nat.mul(bx, 16n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, bx, 4n), Nat.mul(bx, 16n), f_shl(bx, 4n)), f_wrap(Nat.mul(bx, 16n), Lt.lt_trans(Nat.mul(bx, 16n), 256n, N4294967295, Lt.lt_mul(bx, 16n, 15n, h_bx), c_lt_256_4294967295))))), f_or4(bx, io(1n, tx, 16n), f_modlt(tx, 15n)))), Equal.cong(Nat, Nat, v => Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), v), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Equal.trans(Nat, io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n), io(2n, Nat.mul(tx, 16n), 16128n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Equal.cong(Nat, Nat, v => io(2n, v, 16128n), io(7n, io(4n, tx, 4n), 0n), Nat.mul(tx, 16n), Equal.trans(Nat, io(7n, io(4n, tx, 4n), 0n), io(7n, Nat.mul(tx, 16n), 0n), Nat.mul(tx, 16n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, tx, 4n), Nat.mul(tx, 16n), f_shl(tx, 4n)), f_wrap(Nat.mul(tx, 16n), Lt.lt_trans(Nat.mul(tx, 16n), 4096n, N4294967295, Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), c_lt_4096_4294967295)))), Equal.trans(Nat, io(2n, Nat.mul(tx, 16n), 16128n), Nat.mul(io(1n, io(0n, Nat.mul(tx, 16n), 256n), 64n), 256n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), f_field8_6(Nat.mul(tx, 16n)), Equal.cong(Nat, Nat, v => Nat.mul(v, 256n), io(1n, io(0n, Nat.mul(tx, 16n), 256n), 64n), io(0n, Nat.mul(tx, 16n), 256n), f_lo(io(0n, Nat.mul(tx, 16n), 256n), 64n, Lt.lt_trans(io(0n, Nat.mul(tx, 16n), 256n), 16n, 64n, f_divlt(Nat.mul(tx, 16n), 256n, 16n, Le.lt_le_trans(Nat.mul(tx, 16n), 4096n, Nat.mul(16n, 256n), Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), Le.le_eq(4096n, 4096n, Nat.mul(16n, 256n), c_le_4096_4096, Equal.sym(Nat, Nat.mul(16n, 256n), 4096n, c_mul_16_256)))), {==})))))))), f_wrap(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Lt.lt_trans(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), 4368n, N4294967295, Lt.lt_eq(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.add(272n, 4096n), 4368n, Lt.lt_add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), 272n, 4096n, Lt.lt_add(Nat.mul(bx, 16n), io(1n, tx, 16n), 256n, 16n, Lt.lt_mul(bx, 16n, 15n, h_bx), f_modlt(tx, 15n)), Lt.lt_eq(Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Nat.mul(16n, 256n), 4096n, Lt.lt_mul(io(0n, Nat.mul(tx, 16n), 256n), 16n, 255n, f_divlt(Nat.mul(tx, 16n), 256n, 16n, Le.lt_le_trans(Nat.mul(tx, 16n), 4096n, Nat.mul(16n, 256n), Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), Le.le_eq(4096n, 4096n, Nat.mul(16n, 256n), c_le_4096_4096, Equal.sym(Nat, Nat.mul(16n, 256n), 4096n, c_mul_16_256))))), c_mul_16_256)), c_add_272_4096), c_lt_4368_4294967295)))

law t11:
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~N65537: Nat
  for ~N66561: Nat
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
  for ~c_lt_1024_4294967295: {Nat.is_lt(1024n, N4294967295) == True{} : Bool}
  for ~c_add_65537_1024: {Nat.add(N65537, 1024n) == N66561 : Nat}
  for ~c_lt_66561_4294967295: {Nat.is_lt(N66561, N4294967295) == True{} : Bool}
  for +s_ZZ2mmE1b: Nat
  for +h_s_ZZ2mmE1b: {Nat.is_lt(s_ZZ2mmE1b, N65537) == True{} : Bool}
  for +tx: Nat
  for +h_tx: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {io(7n, Nat.add(s_ZZ2mmE1b, io(7n, io(4n, tx, 2n), 0n)), 0n) == Nat.add(s_ZZ2mmE1b, Nat.mul(tx, 4n)) : Nat}

def t11(io, N65537, N66561, N2147483647, N4294967295, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, c_lt_1024_4294967295, c_add_65537_1024, c_lt_66561_4294967295, s_ZZ2mmE1b, h_s_ZZ2mmE1b, tx, h_tx):
  Equal.trans(Nat, io(7n, Nat.add(s_ZZ2mmE1b, io(7n, io(4n, tx, 2n), 0n)), 0n), io(7n, Nat.add(s_ZZ2mmE1b, Nat.mul(tx, 4n)), 0n), Nat.add(s_ZZ2mmE1b, Nat.mul(tx, 4n)), Equal.cong(Nat, Nat, v => io(7n, v, 0n), Nat.add(s_ZZ2mmE1b, io(7n, io(4n, tx, 2n), 0n)), Nat.add(s_ZZ2mmE1b, Nat.mul(tx, 4n)), Equal.cong(Nat, Nat, v => Nat.add(s_ZZ2mmE1b, v), io(7n, io(4n, tx, 2n), 0n), Nat.mul(tx, 4n), Equal.trans(Nat, io(7n, io(4n, tx, 2n), 0n), io(7n, Nat.mul(tx, 4n), 0n), Nat.mul(tx, 4n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, tx, 2n), Nat.mul(tx, 4n), f_shl(tx, 2n)), f_wrap(Nat.mul(tx, 4n), Lt.lt_trans(Nat.mul(tx, 4n), 1024n, N4294967295, Lt.lt_mul(tx, 256n, 3n, h_tx), c_lt_1024_4294967295))))), f_wrap(Nat.add(s_ZZ2mmE1b, Nat.mul(tx, 4n)), Lt.lt_trans(Nat.add(s_ZZ2mmE1b, Nat.mul(tx, 4n)), N66561, N4294967295, Lt.lt_eq(Nat.add(s_ZZ2mmE1b, Nat.mul(tx, 4n)), Nat.add(N65537, 1024n), N66561, Lt.lt_add(s_ZZ2mmE1b, Nat.mul(tx, 4n), N65537, 1024n, h_s_ZZ2mmE1b, Lt.lt_mul(tx, 256n, 3n, h_tx)), c_add_65537_1024), c_lt_66561_4294967295)))

law t12:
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
  for ~c_lt_1024_4294967295: {Nat.is_lt(1024n, N4294967295) == True{} : Bool}
  for ~f_field6_6: @x: Nat -> {io(2n, x, 4032n) == Nat.mul(io(1n, io(0n, x, 64n), 64n), 64n) : Nat}
  for ~f_lo: @r: Nat -> @b: Nat -> {Nat.is_lt(r, b) == True{} : Bool} -> {io(1n, r, b) == r : Nat}
  for +tx: Nat
  for +h_tx: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {io(2n, io(7n, io(4n, tx, 2n), 0n), 4032n) == Nat.mul(io(0n, Nat.mul(tx, 4n), 64n), 64n) : Nat}

def t12(io, N2147483647, N4294967295, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, c_lt_1024_4294967295, f_field6_6, f_lo, tx, h_tx):
  Equal.trans(Nat, io(2n, io(7n, io(4n, tx, 2n), 0n), 4032n), io(2n, Nat.mul(tx, 4n), 4032n), Nat.mul(io(0n, Nat.mul(tx, 4n), 64n), 64n), Equal.cong(Nat, Nat, v => io(2n, v, 4032n), io(7n, io(4n, tx, 2n), 0n), Nat.mul(tx, 4n), Equal.trans(Nat, io(7n, io(4n, tx, 2n), 0n), io(7n, Nat.mul(tx, 4n), 0n), Nat.mul(tx, 4n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, tx, 2n), Nat.mul(tx, 4n), f_shl(tx, 2n)), f_wrap(Nat.mul(tx, 4n), Lt.lt_trans(Nat.mul(tx, 4n), 1024n, N4294967295, Lt.lt_mul(tx, 256n, 3n, h_tx), c_lt_1024_4294967295)))), Equal.trans(Nat, io(2n, Nat.mul(tx, 4n), 4032n), Nat.mul(io(1n, io(0n, Nat.mul(tx, 4n), 64n), 64n), 64n), Nat.mul(io(0n, Nat.mul(tx, 4n), 64n), 64n), f_field6_6(Nat.mul(tx, 4n)), Equal.cong(Nat, Nat, v => Nat.mul(v, 64n), io(1n, io(0n, Nat.mul(tx, 4n), 64n), 64n), io(0n, Nat.mul(tx, 4n), 64n), f_lo(io(0n, Nat.mul(tx, 4n), 64n), 64n, Lt.lt_trans(io(0n, Nat.mul(tx, 4n), 64n), 16n, 64n, f_divlt(Nat.mul(tx, 4n), 64n, 16n, Le.lt_le_trans(Nat.mul(tx, 4n), 1024n, Nat.mul(16n, 64n), Lt.lt_mul(tx, 256n, 3n, h_tx), {==})), {==})))))

law t13:
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~N65537: Nat
  for ~N66561: Nat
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
  for ~c_lt_1024_4294967295: {Nat.is_lt(1024n, N4294967295) == True{} : Bool}
  for ~f_field6_6: @x: Nat -> {io(2n, x, 4032n) == Nat.mul(io(1n, io(0n, x, 64n), 64n), 64n) : Nat}
  for ~f_lo: @r: Nat -> @b: Nat -> {Nat.is_lt(r, b) == True{} : Bool} -> {io(1n, r, b) == r : Nat}
  for ~c_add_65537_1024: {Nat.add(N65537, 1024n) == N66561 : Nat}
  for ~c_lt_66561_4294967295: {Nat.is_lt(N66561, N4294967295) == True{} : Bool}
  for +s_ZZ2mmE1a: Nat
  for +h_s_ZZ2mmE1a: {Nat.is_lt(s_ZZ2mmE1a, N65537) == True{} : Bool}
  for +tx: Nat
  for +h_tx: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {io(7n, Nat.add(s_ZZ2mmE1a, io(2n, io(7n, io(4n, tx, 2n), 0n), 4032n)), 0n) == Nat.add(s_ZZ2mmE1a, Nat.mul(io(0n, Nat.mul(tx, 4n), 64n), 64n)) : Nat}

def t13(io, N65537, N66561, N2147483647, N4294967295, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, c_lt_1024_4294967295, f_field6_6, f_lo, c_add_65537_1024, c_lt_66561_4294967295, s_ZZ2mmE1a, h_s_ZZ2mmE1a, tx, h_tx):
  Equal.trans(Nat, io(7n, Nat.add(s_ZZ2mmE1a, io(2n, io(7n, io(4n, tx, 2n), 0n), 4032n)), 0n), io(7n, Nat.add(s_ZZ2mmE1a, Nat.mul(io(0n, Nat.mul(tx, 4n), 64n), 64n)), 0n), Nat.add(s_ZZ2mmE1a, Nat.mul(io(0n, Nat.mul(tx, 4n), 64n), 64n)), Equal.cong(Nat, Nat, v => io(7n, v, 0n), Nat.add(s_ZZ2mmE1a, io(2n, io(7n, io(4n, tx, 2n), 0n), 4032n)), Nat.add(s_ZZ2mmE1a, Nat.mul(io(0n, Nat.mul(tx, 4n), 64n), 64n)), Equal.cong(Nat, Nat, v => Nat.add(s_ZZ2mmE1a, v), io(2n, io(7n, io(4n, tx, 2n), 0n), 4032n), Nat.mul(io(0n, Nat.mul(tx, 4n), 64n), 64n), Equal.trans(Nat, io(2n, io(7n, io(4n, tx, 2n), 0n), 4032n), io(2n, Nat.mul(tx, 4n), 4032n), Nat.mul(io(0n, Nat.mul(tx, 4n), 64n), 64n), Equal.cong(Nat, Nat, v => io(2n, v, 4032n), io(7n, io(4n, tx, 2n), 0n), Nat.mul(tx, 4n), Equal.trans(Nat, io(7n, io(4n, tx, 2n), 0n), io(7n, Nat.mul(tx, 4n), 0n), Nat.mul(tx, 4n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, tx, 2n), Nat.mul(tx, 4n), f_shl(tx, 2n)), f_wrap(Nat.mul(tx, 4n), Lt.lt_trans(Nat.mul(tx, 4n), 1024n, N4294967295, Lt.lt_mul(tx, 256n, 3n, h_tx), c_lt_1024_4294967295)))), Equal.trans(Nat, io(2n, Nat.mul(tx, 4n), 4032n), Nat.mul(io(1n, io(0n, Nat.mul(tx, 4n), 64n), 64n), 64n), Nat.mul(io(0n, Nat.mul(tx, 4n), 64n), 64n), f_field6_6(Nat.mul(tx, 4n)), Equal.cong(Nat, Nat, v => Nat.mul(v, 64n), io(1n, io(0n, Nat.mul(tx, 4n), 64n), 64n), io(0n, Nat.mul(tx, 4n), 64n), f_lo(io(0n, Nat.mul(tx, 4n), 64n), 64n, Lt.lt_trans(io(0n, Nat.mul(tx, 4n), 64n), 16n, 64n, f_divlt(Nat.mul(tx, 4n), 64n, 16n, Le.lt_le_trans(Nat.mul(tx, 4n), 1024n, Nat.mul(16n, 64n), Lt.lt_mul(tx, 256n, 3n, h_tx), {==})), {==}))))))), f_wrap(Nat.add(s_ZZ2mmE1a, Nat.mul(io(0n, Nat.mul(tx, 4n), 64n), 64n)), Lt.lt_trans(Nat.add(s_ZZ2mmE1a, Nat.mul(io(0n, Nat.mul(tx, 4n), 64n), 64n)), N66561, N4294967295, Lt.lt_eq(Nat.add(s_ZZ2mmE1a, Nat.mul(io(0n, Nat.mul(tx, 4n), 64n), 64n)), Nat.add(N65537, 1024n), N66561, Lt.lt_add(s_ZZ2mmE1a, Nat.mul(io(0n, Nat.mul(tx, 4n), 64n), 64n), N65537, 1024n, h_s_ZZ2mmE1a, Lt.lt_mul(io(0n, Nat.mul(tx, 4n), 64n), 16n, 63n, f_divlt(Nat.mul(tx, 4n), 64n, 16n, Le.lt_le_trans(Nat.mul(tx, 4n), 1024n, Nat.mul(16n, 64n), Lt.lt_mul(tx, 256n, 3n, h_tx), {==})))), c_add_65537_1024), c_lt_66561_4294967295)))

law t14:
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
  for ~c_lt_1024_4294967295: {Nat.is_lt(1024n, N4294967295) == True{} : Bool}
  for +tx: Nat
  for +h_tx: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {io(2n, io(7n, io(4n, tx, 2n), 0n), 60n) == Nat.mul(io(1n, io(0n, Nat.mul(tx, 4n), 4n), 16n), 4n) : Nat}

def t14(io, N2147483647, N4294967295, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, c_lt_1024_4294967295, tx, h_tx):
  Equal.trans(Nat, io(2n, io(7n, io(4n, tx, 2n), 0n), 60n), io(2n, Nat.mul(tx, 4n), 60n), Nat.mul(io(1n, io(0n, Nat.mul(tx, 4n), 4n), 16n), 4n), Equal.cong(Nat, Nat, v => io(2n, v, 60n), io(7n, io(4n, tx, 2n), 0n), Nat.mul(tx, 4n), Equal.trans(Nat, io(7n, io(4n, tx, 2n), 0n), io(7n, Nat.mul(tx, 4n), 0n), Nat.mul(tx, 4n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, tx, 2n), Nat.mul(tx, 4n), f_shl(tx, 2n)), f_wrap(Nat.mul(tx, 4n), Lt.lt_trans(Nat.mul(tx, 4n), 1024n, N4294967295, Lt.lt_mul(tx, 256n, 3n, h_tx), c_lt_1024_4294967295)))), f_field(Nat.mul(tx, 4n), 2n, 4n))

law t15:
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~N65537: Nat
  for ~N65601: Nat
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
  for ~c_lt_1024_4294967295: {Nat.is_lt(1024n, N4294967295) == True{} : Bool}
  for ~c_add_65537_64: {Nat.add(N65537, 64n) == N65601 : Nat}
  for ~c_lt_65601_4294967295: {Nat.is_lt(N65601, N4294967295) == True{} : Bool}
  for +s_ZZ2mmE1b: Nat
  for +h_s_ZZ2mmE1b: {Nat.is_lt(s_ZZ2mmE1b, N65537) == True{} : Bool}
  for +tx: Nat
  for +h_tx: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {io(7n, Nat.add(s_ZZ2mmE1b, io(2n, io(7n, io(4n, tx, 2n), 0n), 60n)), 0n) == Nat.add(s_ZZ2mmE1b, Nat.mul(io(1n, io(0n, Nat.mul(tx, 4n), 4n), 16n), 4n)) : Nat}

def t15(io, N65537, N65601, N2147483647, N4294967295, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, c_lt_1024_4294967295, c_add_65537_64, c_lt_65601_4294967295, s_ZZ2mmE1b, h_s_ZZ2mmE1b, tx, h_tx):
  Equal.trans(Nat, io(7n, Nat.add(s_ZZ2mmE1b, io(2n, io(7n, io(4n, tx, 2n), 0n), 60n)), 0n), io(7n, Nat.add(s_ZZ2mmE1b, Nat.mul(io(1n, io(0n, Nat.mul(tx, 4n), 4n), 16n), 4n)), 0n), Nat.add(s_ZZ2mmE1b, Nat.mul(io(1n, io(0n, Nat.mul(tx, 4n), 4n), 16n), 4n)), Equal.cong(Nat, Nat, v => io(7n, v, 0n), Nat.add(s_ZZ2mmE1b, io(2n, io(7n, io(4n, tx, 2n), 0n), 60n)), Nat.add(s_ZZ2mmE1b, Nat.mul(io(1n, io(0n, Nat.mul(tx, 4n), 4n), 16n), 4n)), Equal.cong(Nat, Nat, v => Nat.add(s_ZZ2mmE1b, v), io(2n, io(7n, io(4n, tx, 2n), 0n), 60n), Nat.mul(io(1n, io(0n, Nat.mul(tx, 4n), 4n), 16n), 4n), Equal.trans(Nat, io(2n, io(7n, io(4n, tx, 2n), 0n), 60n), io(2n, Nat.mul(tx, 4n), 60n), Nat.mul(io(1n, io(0n, Nat.mul(tx, 4n), 4n), 16n), 4n), Equal.cong(Nat, Nat, v => io(2n, v, 60n), io(7n, io(4n, tx, 2n), 0n), Nat.mul(tx, 4n), Equal.trans(Nat, io(7n, io(4n, tx, 2n), 0n), io(7n, Nat.mul(tx, 4n), 0n), Nat.mul(tx, 4n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, tx, 2n), Nat.mul(tx, 4n), f_shl(tx, 2n)), f_wrap(Nat.mul(tx, 4n), Lt.lt_trans(Nat.mul(tx, 4n), 1024n, N4294967295, Lt.lt_mul(tx, 256n, 3n, h_tx), c_lt_1024_4294967295)))), f_field(Nat.mul(tx, 4n), 2n, 4n)))), f_wrap(Nat.add(s_ZZ2mmE1b, Nat.mul(io(1n, io(0n, Nat.mul(tx, 4n), 4n), 16n), 4n)), Lt.lt_trans(Nat.add(s_ZZ2mmE1b, Nat.mul(io(1n, io(0n, Nat.mul(tx, 4n), 4n), 16n), 4n)), N65601, N4294967295, Lt.lt_eq(Nat.add(s_ZZ2mmE1b, Nat.mul(io(1n, io(0n, Nat.mul(tx, 4n), 4n), 16n), 4n)), Nat.add(N65537, 64n), N65601, Lt.lt_add(s_ZZ2mmE1b, Nat.mul(io(1n, io(0n, Nat.mul(tx, 4n), 4n), 16n), 4n), N65537, 64n, h_s_ZZ2mmE1b, Lt.lt_mul(io(1n, io(0n, Nat.mul(tx, 4n), 4n), 16n), 16n, 3n, f_modlt(io(0n, Nat.mul(tx, 4n), 4n), 15n))), c_add_65537_64), c_lt_65601_4294967295)))

law t16:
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
  {Nat.mul(io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), 4n) == Nat.mul(Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), 4n) : Nat}

def t16(io, N65536, N65552, N69648, N2147483647, N4294967295, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, f_shl12, c_mul_16_4096, c_lt_65536_4294967295, c_lt_16_4096, f_or12, c_mul_256_16, c_lt_4096_4294967295, f_field8_6, c_le_4096_4096, c_mul_16_256, f_lo, c_add_65536_16, c_add_65552_4096, c_lt_69648_4294967295, by, h_by, tx, h_tx):
  Equal.cong(Nat, Nat, v => Nat.mul(v, 4n), io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.trans(Nat, io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), io(7n, Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), 0n), Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.cong(Nat, Nat, v => io(7n, v, 0n), Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.trans(Nat, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.cong(Nat, Nat, v => Nat.add(v, io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Equal.trans(Nat, io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(3n, io(1n, tx, 16n), Nat.mul(by, 4096n)), Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Equal.trans(Nat, io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(3n, io(1n, tx, 16n), io(7n, io(4n, by, 12n), 0n)), io(3n, io(1n, tx, 16n), Nat.mul(by, 4096n)), Equal.cong(Nat, Nat, v => io(3n, v, io(7n, io(4n, by, 12n), 0n)), io(2n, tx, 15n), io(1n, tx, 16n), f_low(tx, 4n)), Equal.cong(Nat, Nat, v => io(3n, io(1n, tx, 16n), v), io(7n, io(4n, by, 12n), 0n), Nat.mul(by, 4096n), Equal.trans(Nat, io(7n, io(4n, by, 12n), 0n), io(7n, Nat.mul(by, 4096n), 0n), Nat.mul(by, 4096n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, by, 12n), Nat.mul(by, 4096n), f_shl12(by)), f_wrap(Nat.mul(by, 4096n), Lt.lt_trans(Nat.mul(by, 4096n), N65536, N4294967295, Lt.lt_eq(Nat.mul(by, 4096n), Nat.mul(16n, 4096n), N65536, Lt.lt_mul(by, 16n, 4095n, h_by), c_mul_16_4096), c_lt_65536_4294967295))))), f_or12(by, io(1n, tx, 16n), Lt.lt_trans(io(1n, tx, 16n), 16n, 4096n, f_modlt(tx, 15n), c_lt_16_4096)))), Equal.cong(Nat, Nat, v => Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), v), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Equal.trans(Nat, io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n), io(2n, Nat.mul(tx, 16n), 16128n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Equal.cong(Nat, Nat, v => io(2n, v, 16128n), io(7n, io(4n, tx, 4n), 0n), Nat.mul(tx, 16n), Equal.trans(Nat, io(7n, io(4n, tx, 4n), 0n), io(7n, Nat.mul(tx, 16n), 0n), Nat.mul(tx, 16n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, tx, 4n), Nat.mul(tx, 16n), f_shl(tx, 4n)), f_wrap(Nat.mul(tx, 16n), Lt.lt_trans(Nat.mul(tx, 16n), 4096n, N4294967295, Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), c_lt_4096_4294967295)))), Equal.trans(Nat, io(2n, Nat.mul(tx, 16n), 16128n), Nat.mul(io(1n, io(0n, Nat.mul(tx, 16n), 256n), 64n), 256n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), f_field8_6(Nat.mul(tx, 16n)), Equal.cong(Nat, Nat, v => Nat.mul(v, 256n), io(1n, io(0n, Nat.mul(tx, 16n), 256n), 64n), io(0n, Nat.mul(tx, 16n), 256n), f_lo(io(0n, Nat.mul(tx, 16n), 256n), 64n, Lt.lt_trans(io(0n, Nat.mul(tx, 16n), 256n), 16n, 64n, f_divlt(Nat.mul(tx, 16n), 256n, 16n, Le.lt_le_trans(Nat.mul(tx, 16n), 4096n, Nat.mul(16n, 256n), Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), Le.le_eq(4096n, 4096n, Nat.mul(16n, 256n), c_le_4096_4096, Equal.sym(Nat, Nat.mul(16n, 256n), 4096n, c_mul_16_256)))), {==})))))))), f_wrap(Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Lt.lt_trans(Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), N69648, N4294967295, Lt.lt_eq(Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.add(N65552, 4096n), N69648, Lt.lt_add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), N65552, 4096n, Lt.lt_eq(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.add(N65536, 16n), N65552, Lt.lt_add(Nat.mul(by, 4096n), io(1n, tx, 16n), N65536, 16n, Lt.lt_eq(Nat.mul(by, 4096n), Nat.mul(16n, 4096n), N65536, Lt.lt_mul(by, 16n, 4095n, h_by), c_mul_16_4096), f_modlt(tx, 15n)), c_add_65536_16), Lt.lt_eq(Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Nat.mul(16n, 256n), 4096n, Lt.lt_mul(io(0n, Nat.mul(tx, 16n), 256n), 16n, 255n, f_divlt(Nat.mul(tx, 16n), 256n, 16n, Le.lt_le_trans(Nat.mul(tx, 16n), 4096n, Nat.mul(16n, 256n), Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), Le.le_eq(4096n, 4096n, Nat.mul(16n, 256n), c_le_4096_4096, Equal.sym(Nat, Nat.mul(16n, 256n), 4096n, c_mul_16_256))))), c_mul_16_256)), c_add_65552_4096), c_lt_69648_4294967295))))

law t17:
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~N65536: Nat
  for ~N65552: Nat
  for ~N69648: Nat
  for ~N2147483647: Nat
  for ~N4294967295: Nat
  for ~N17592186044417: Nat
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
  for +pA: Nat
  for +h_pA: {Nat.is_lt(pA, N17592186044417) == True{} : Bool}
  for +tx: Nat
  for +h_tx: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {Nat.add(pA, Nat.mul(io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), 4n)) == Nat.add(pA, Nat.mul(Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), 4n)) : Nat}

def t17(io, N65536, N65552, N69648, N2147483647, N4294967295, N17592186044417, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, f_shl12, c_mul_16_4096, c_lt_65536_4294967295, c_lt_16_4096, f_or12, c_mul_256_16, c_lt_4096_4294967295, f_field8_6, c_le_4096_4096, c_mul_16_256, f_lo, c_add_65536_16, c_add_65552_4096, c_lt_69648_4294967295, by, h_by, pA, h_pA, tx, h_tx):
  Equal.cong(Nat, Nat, v => Nat.add(pA, v), Nat.mul(io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), 4n), Nat.mul(Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), 4n), Equal.cong(Nat, Nat, v => Nat.mul(v, 4n), io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.trans(Nat, io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), io(7n, Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), 0n), Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.cong(Nat, Nat, v => io(7n, v, 0n), Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.trans(Nat, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.cong(Nat, Nat, v => Nat.add(v, io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Equal.trans(Nat, io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(3n, io(1n, tx, 16n), Nat.mul(by, 4096n)), Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Equal.trans(Nat, io(3n, io(2n, tx, 15n), io(7n, io(4n, by, 12n), 0n)), io(3n, io(1n, tx, 16n), io(7n, io(4n, by, 12n), 0n)), io(3n, io(1n, tx, 16n), Nat.mul(by, 4096n)), Equal.cong(Nat, Nat, v => io(3n, v, io(7n, io(4n, by, 12n), 0n)), io(2n, tx, 15n), io(1n, tx, 16n), f_low(tx, 4n)), Equal.cong(Nat, Nat, v => io(3n, io(1n, tx, 16n), v), io(7n, io(4n, by, 12n), 0n), Nat.mul(by, 4096n), Equal.trans(Nat, io(7n, io(4n, by, 12n), 0n), io(7n, Nat.mul(by, 4096n), 0n), Nat.mul(by, 4096n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, by, 12n), Nat.mul(by, 4096n), f_shl12(by)), f_wrap(Nat.mul(by, 4096n), Lt.lt_trans(Nat.mul(by, 4096n), N65536, N4294967295, Lt.lt_eq(Nat.mul(by, 4096n), Nat.mul(16n, 4096n), N65536, Lt.lt_mul(by, 16n, 4095n, h_by), c_mul_16_4096), c_lt_65536_4294967295))))), f_or12(by, io(1n, tx, 16n), Lt.lt_trans(io(1n, tx, 16n), 16n, 4096n, f_modlt(tx, 15n), c_lt_16_4096)))), Equal.cong(Nat, Nat, v => Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), v), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Equal.trans(Nat, io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n), io(2n, Nat.mul(tx, 16n), 16128n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Equal.cong(Nat, Nat, v => io(2n, v, 16128n), io(7n, io(4n, tx, 4n), 0n), Nat.mul(tx, 16n), Equal.trans(Nat, io(7n, io(4n, tx, 4n), 0n), io(7n, Nat.mul(tx, 16n), 0n), Nat.mul(tx, 16n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, tx, 4n), Nat.mul(tx, 16n), f_shl(tx, 4n)), f_wrap(Nat.mul(tx, 16n), Lt.lt_trans(Nat.mul(tx, 16n), 4096n, N4294967295, Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), c_lt_4096_4294967295)))), Equal.trans(Nat, io(2n, Nat.mul(tx, 16n), 16128n), Nat.mul(io(1n, io(0n, Nat.mul(tx, 16n), 256n), 64n), 256n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), f_field8_6(Nat.mul(tx, 16n)), Equal.cong(Nat, Nat, v => Nat.mul(v, 256n), io(1n, io(0n, Nat.mul(tx, 16n), 256n), 64n), io(0n, Nat.mul(tx, 16n), 256n), f_lo(io(0n, Nat.mul(tx, 16n), 256n), 64n, Lt.lt_trans(io(0n, Nat.mul(tx, 16n), 256n), 16n, 64n, f_divlt(Nat.mul(tx, 16n), 256n, 16n, Le.lt_le_trans(Nat.mul(tx, 16n), 4096n, Nat.mul(16n, 256n), Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), Le.le_eq(4096n, 4096n, Nat.mul(16n, 256n), c_le_4096_4096, Equal.sym(Nat, Nat.mul(16n, 256n), 4096n, c_mul_16_256)))), {==})))))))), f_wrap(Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Lt.lt_trans(Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), N69648, N4294967295, Lt.lt_eq(Nat.add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.add(N65552, 4096n), N69648, Lt.lt_add(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), N65552, 4096n, Lt.lt_eq(Nat.add(Nat.mul(by, 4096n), io(1n, tx, 16n)), Nat.add(N65536, 16n), N65552, Lt.lt_add(Nat.mul(by, 4096n), io(1n, tx, 16n), N65536, 16n, Lt.lt_eq(Nat.mul(by, 4096n), Nat.mul(16n, 4096n), N65536, Lt.lt_mul(by, 16n, 4095n, h_by), c_mul_16_4096), f_modlt(tx, 15n)), c_add_65536_16), Lt.lt_eq(Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Nat.mul(16n, 256n), 4096n, Lt.lt_mul(io(0n, Nat.mul(tx, 16n), 256n), 16n, 255n, f_divlt(Nat.mul(tx, 16n), 256n, 16n, Le.lt_le_trans(Nat.mul(tx, 16n), 4096n, Nat.mul(16n, 256n), Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), Le.le_eq(4096n, 4096n, Nat.mul(16n, 256n), c_le_4096_4096, Equal.sym(Nat, Nat.mul(16n, 256n), 4096n, c_mul_16_256))))), c_mul_16_256)), c_add_65552_4096), c_lt_69648_4294967295)))))

law t18:
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~N65536: Nat
  for ~N69904: Nat
  for ~N74001: Nat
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
  for ~c_mul_16_256: {Nat.mul(16n, 256n) == 4096n : Nat}
  for ~c_add_16_4096: {Nat.add(16n, 4096n) == 4112n : Nat}
  for ~c_add_4112_256: {Nat.add(4112n, 256n) == 4368n : Nat}
  for ~c_mul_16_4096: {Nat.mul(16n, 4096n) == N65536 : Nat}
  for ~c_add_4368_65536: {Nat.add(4368n, N65536) == N69904 : Nat}
  for ~c_lt_4096_4097: {Nat.is_lt(4096n, 4097n) == True{} : Bool}
  for ~c_add_69904_4097: {Nat.add(N69904, 4097n) == N74001 : Nat}
  for ~c_lt_74001_4294967295: {Nat.is_lt(N74001, N4294967295) == True{} : Bool}
  for +bx: Nat
  for +h_bx: {Nat.is_lt(bx, 16n) == True{} : Bool}
  for +m: Nat
  for +h_m: {Nat.is_lt(m, 16n) == True{} : Bool}
  for +tx: Nat
  for +h_tx: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {io(7n, Nat.add(Nat.add(Nat.add(Nat.add(io(1n, tx, 16n), Nat.mul(io(0n, tx, 16n), 256n)), Nat.mul(bx, 16n)), Nat.mul(m, 4096n)), 4096n), 0n) == Nat.add(Nat.add(Nat.add(Nat.add(io(1n, tx, 16n), Nat.mul(io(0n, tx, 16n), 256n)), Nat.mul(bx, 16n)), Nat.mul(m, 4096n)), 4096n) : Nat}

def t18(io, N65536, N69904, N74001, N2147483647, N4294967295, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, c_mul_16_256, c_add_16_4096, c_add_4112_256, c_mul_16_4096, c_add_4368_65536, c_lt_4096_4097, c_add_69904_4097, c_lt_74001_4294967295, bx, h_bx, m, h_m, tx, h_tx):
  f_wrap(Nat.add(Nat.add(Nat.add(Nat.add(io(1n, tx, 16n), Nat.mul(io(0n, tx, 16n), 256n)), Nat.mul(bx, 16n)), Nat.mul(m, 4096n)), 4096n), Lt.lt_trans(Nat.add(Nat.add(Nat.add(Nat.add(io(1n, tx, 16n), Nat.mul(io(0n, tx, 16n), 256n)), Nat.mul(bx, 16n)), Nat.mul(m, 4096n)), 4096n), N74001, N4294967295, Lt.lt_eq(Nat.add(Nat.add(Nat.add(Nat.add(io(1n, tx, 16n), Nat.mul(io(0n, tx, 16n), 256n)), Nat.mul(bx, 16n)), Nat.mul(m, 4096n)), 4096n), Nat.add(N69904, 4097n), N74001, Lt.lt_add(Nat.add(Nat.add(Nat.add(io(1n, tx, 16n), Nat.mul(io(0n, tx, 16n), 256n)), Nat.mul(bx, 16n)), Nat.mul(m, 4096n)), 4096n, N69904, 4097n, Lt.lt_eq(Nat.add(Nat.add(Nat.add(io(1n, tx, 16n), Nat.mul(io(0n, tx, 16n), 256n)), Nat.mul(bx, 16n)), Nat.mul(m, 4096n)), Nat.add(4368n, N65536), N69904, Lt.lt_add(Nat.add(Nat.add(io(1n, tx, 16n), Nat.mul(io(0n, tx, 16n), 256n)), Nat.mul(bx, 16n)), Nat.mul(m, 4096n), 4368n, N65536, Lt.lt_eq(Nat.add(Nat.add(io(1n, tx, 16n), Nat.mul(io(0n, tx, 16n), 256n)), Nat.mul(bx, 16n)), Nat.add(4112n, 256n), 4368n, Lt.lt_add(Nat.add(io(1n, tx, 16n), Nat.mul(io(0n, tx, 16n), 256n)), Nat.mul(bx, 16n), 4112n, 256n, Lt.lt_eq(Nat.add(io(1n, tx, 16n), Nat.mul(io(0n, tx, 16n), 256n)), Nat.add(16n, 4096n), 4112n, Lt.lt_add(io(1n, tx, 16n), Nat.mul(io(0n, tx, 16n), 256n), 16n, 4096n, f_modlt(tx, 15n), Lt.lt_eq(Nat.mul(io(0n, tx, 16n), 256n), Nat.mul(16n, 256n), 4096n, Lt.lt_mul(io(0n, tx, 16n), 16n, 255n, f_divlt(tx, 16n, 16n, Le.lt_le_trans(tx, 256n, Nat.mul(16n, 16n), h_tx, {==}))), c_mul_16_256)), c_add_16_4096), Lt.lt_mul(bx, 16n, 15n, h_bx)), c_add_4112_256), Lt.lt_eq(Nat.mul(m, 4096n), Nat.mul(16n, 4096n), N65536, Lt.lt_mul(m, 16n, 4095n, h_m), c_mul_16_4096)), c_add_4368_65536), c_lt_4096_4097), c_add_69904_4097), c_lt_74001_4294967295))

law t19:
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~N65536: Nat
  for ~N69904: Nat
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
  for ~c_lt_256_4294967295: {Nat.is_lt(256n, N4294967295) == True{} : Bool}
  for ~f_or4: @a: Nat -> @b: Nat -> {Nat.is_lt(b, 16n) == True{} : Bool} -> {io(3n, b, Nat.mul(a, 16n)) == Nat.add(Nat.mul(a, 16n), b) : Nat}
  for ~c_mul_256_16: {Nat.mul(256n, 16n) == 4096n : Nat}
  for ~c_lt_4096_4294967295: {Nat.is_lt(4096n, N4294967295) == True{} : Bool}
  for ~f_field8_6: @x: Nat -> {io(2n, x, 16128n) == Nat.mul(io(1n, io(0n, x, 256n), 64n), 256n) : Nat}
  for ~c_le_4096_4096: {Nat.is_le(4096n, 4096n) == True{} : Bool}
  for ~c_mul_16_256: {Nat.mul(16n, 256n) == 4096n : Nat}
  for ~f_lo: @r: Nat -> @b: Nat -> {Nat.is_lt(r, b) == True{} : Bool} -> {io(1n, r, b) == r : Nat}
  for ~c_add_272_4096: {Nat.add(272n, 4096n) == 4368n : Nat}
  for ~c_lt_4368_4294967295: {Nat.is_lt(4368n, N4294967295) == True{} : Bool}
  for ~f_shl12: @a: Nat -> {io(4n, a, 12n) == Nat.mul(a, 4096n) : Nat}
  for ~c_mul_16_4096: {Nat.mul(16n, 4096n) == N65536 : Nat}
  for ~c_lt_65536_4294967295: {Nat.is_lt(N65536, N4294967295) == True{} : Bool}
  for ~c_add_4368_65536: {Nat.add(4368n, N65536) == N69904 : Nat}
  for ~c_lt_69904_4294967295: {Nat.is_lt(N69904, N4294967295) == True{} : Bool}
  for +bx: Nat
  for +h_bx: {Nat.is_lt(bx, 16n) == True{} : Bool}
  for +by: Nat
  for +h_by: {Nat.is_lt(by, 16n) == True{} : Bool}
  for +tx: Nat
  for +h_tx: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {io(7n, Nat.add(io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), io(7n, io(4n, by, 12n), 0n)), 0n) == Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)) : Nat}

def t19(io, N65536, N69904, N2147483647, N4294967295, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, c_lt_256_4294967295, f_or4, c_mul_256_16, c_lt_4096_4294967295, f_field8_6, c_le_4096_4096, c_mul_16_256, f_lo, c_add_272_4096, c_lt_4368_4294967295, f_shl12, c_mul_16_4096, c_lt_65536_4294967295, c_add_4368_65536, c_lt_69904_4294967295, bx, h_bx, by, h_by, tx, h_tx):
  Equal.trans(Nat, io(7n, Nat.add(io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), io(7n, io(4n, by, 12n), 0n)), 0n), io(7n, Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), 0n), Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), Equal.cong(Nat, Nat, v => io(7n, v, 0n), Nat.add(io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), io(7n, io(4n, by, 12n), 0n)), Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), Equal.trans(Nat, Nat.add(io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), io(7n, io(4n, by, 12n), 0n)), Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), io(7n, io(4n, by, 12n), 0n)), Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), Equal.cong(Nat, Nat, v => Nat.add(v, io(7n, io(4n, by, 12n), 0n)), io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.trans(Nat, io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), io(7n, Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), 0n), Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.cong(Nat, Nat, v => io(7n, v, 0n), Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.trans(Nat, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.cong(Nat, Nat, v => Nat.add(v, io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Equal.trans(Nat, io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(3n, io(1n, tx, 16n), Nat.mul(bx, 16n)), Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Equal.trans(Nat, io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(3n, io(1n, tx, 16n), io(7n, io(4n, bx, 4n), 0n)), io(3n, io(1n, tx, 16n), Nat.mul(bx, 16n)), Equal.cong(Nat, Nat, v => io(3n, v, io(7n, io(4n, bx, 4n), 0n)), io(2n, tx, 15n), io(1n, tx, 16n), f_low(tx, 4n)), Equal.cong(Nat, Nat, v => io(3n, io(1n, tx, 16n), v), io(7n, io(4n, bx, 4n), 0n), Nat.mul(bx, 16n), Equal.trans(Nat, io(7n, io(4n, bx, 4n), 0n), io(7n, Nat.mul(bx, 16n), 0n), Nat.mul(bx, 16n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, bx, 4n), Nat.mul(bx, 16n), f_shl(bx, 4n)), f_wrap(Nat.mul(bx, 16n), Lt.lt_trans(Nat.mul(bx, 16n), 256n, N4294967295, Lt.lt_mul(bx, 16n, 15n, h_bx), c_lt_256_4294967295))))), f_or4(bx, io(1n, tx, 16n), f_modlt(tx, 15n)))), Equal.cong(Nat, Nat, v => Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), v), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Equal.trans(Nat, io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n), io(2n, Nat.mul(tx, 16n), 16128n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Equal.cong(Nat, Nat, v => io(2n, v, 16128n), io(7n, io(4n, tx, 4n), 0n), Nat.mul(tx, 16n), Equal.trans(Nat, io(7n, io(4n, tx, 4n), 0n), io(7n, Nat.mul(tx, 16n), 0n), Nat.mul(tx, 16n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, tx, 4n), Nat.mul(tx, 16n), f_shl(tx, 4n)), f_wrap(Nat.mul(tx, 16n), Lt.lt_trans(Nat.mul(tx, 16n), 4096n, N4294967295, Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), c_lt_4096_4294967295)))), Equal.trans(Nat, io(2n, Nat.mul(tx, 16n), 16128n), Nat.mul(io(1n, io(0n, Nat.mul(tx, 16n), 256n), 64n), 256n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), f_field8_6(Nat.mul(tx, 16n)), Equal.cong(Nat, Nat, v => Nat.mul(v, 256n), io(1n, io(0n, Nat.mul(tx, 16n), 256n), 64n), io(0n, Nat.mul(tx, 16n), 256n), f_lo(io(0n, Nat.mul(tx, 16n), 256n), 64n, Lt.lt_trans(io(0n, Nat.mul(tx, 16n), 256n), 16n, 64n, f_divlt(Nat.mul(tx, 16n), 256n, 16n, Le.lt_le_trans(Nat.mul(tx, 16n), 4096n, Nat.mul(16n, 256n), Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), Le.le_eq(4096n, 4096n, Nat.mul(16n, 256n), c_le_4096_4096, Equal.sym(Nat, Nat.mul(16n, 256n), 4096n, c_mul_16_256)))), {==})))))))), f_wrap(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Lt.lt_trans(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), 4368n, N4294967295, Lt.lt_eq(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.add(272n, 4096n), 4368n, Lt.lt_add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), 272n, 4096n, Lt.lt_add(Nat.mul(bx, 16n), io(1n, tx, 16n), 256n, 16n, Lt.lt_mul(bx, 16n, 15n, h_bx), f_modlt(tx, 15n)), Lt.lt_eq(Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Nat.mul(16n, 256n), 4096n, Lt.lt_mul(io(0n, Nat.mul(tx, 16n), 256n), 16n, 255n, f_divlt(Nat.mul(tx, 16n), 256n, 16n, Le.lt_le_trans(Nat.mul(tx, 16n), 4096n, Nat.mul(16n, 256n), Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), Le.le_eq(4096n, 4096n, Nat.mul(16n, 256n), c_le_4096_4096, Equal.sym(Nat, Nat.mul(16n, 256n), 4096n, c_mul_16_256))))), c_mul_16_256)), c_add_272_4096), c_lt_4368_4294967295)))), Equal.cong(Nat, Nat, v => Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), v), io(7n, io(4n, by, 12n), 0n), Nat.mul(by, 4096n), Equal.trans(Nat, io(7n, io(4n, by, 12n), 0n), io(7n, Nat.mul(by, 4096n), 0n), Nat.mul(by, 4096n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, by, 12n), Nat.mul(by, 4096n), f_shl12(by)), f_wrap(Nat.mul(by, 4096n), Lt.lt_trans(Nat.mul(by, 4096n), N65536, N4294967295, Lt.lt_eq(Nat.mul(by, 4096n), Nat.mul(16n, 4096n), N65536, Lt.lt_mul(by, 16n, 4095n, h_by), c_mul_16_4096), c_lt_65536_4294967295)))))), f_wrap(Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), Lt.lt_trans(Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), N69904, N4294967295, Lt.lt_eq(Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), Nat.add(4368n, N65536), N69904, Lt.lt_add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n), 4368n, N65536, Lt.lt_eq(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.add(272n, 4096n), 4368n, Lt.lt_add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), 272n, 4096n, Lt.lt_add(Nat.mul(bx, 16n), io(1n, tx, 16n), 256n, 16n, Lt.lt_mul(bx, 16n, 15n, h_bx), f_modlt(tx, 15n)), Lt.lt_eq(Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Nat.mul(16n, 256n), 4096n, Lt.lt_mul(io(0n, Nat.mul(tx, 16n), 256n), 16n, 255n, f_divlt(Nat.mul(tx, 16n), 256n, 16n, Le.lt_le_trans(Nat.mul(tx, 16n), 4096n, Nat.mul(16n, 256n), Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), Le.le_eq(4096n, 4096n, Nat.mul(16n, 256n), c_le_4096_4096, Equal.sym(Nat, Nat.mul(16n, 256n), 4096n, c_mul_16_256))))), c_mul_16_256)), c_add_272_4096), Lt.lt_eq(Nat.mul(by, 4096n), Nat.mul(16n, 4096n), N65536, Lt.lt_mul(by, 16n, 4095n, h_by), c_mul_16_4096)), c_add_4368_65536), c_lt_69904_4294967295)))

law t20:
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~N65536: Nat
  for ~N69904: Nat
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
  for ~c_lt_256_4294967295: {Nat.is_lt(256n, N4294967295) == True{} : Bool}
  for ~f_or4: @a: Nat -> @b: Nat -> {Nat.is_lt(b, 16n) == True{} : Bool} -> {io(3n, b, Nat.mul(a, 16n)) == Nat.add(Nat.mul(a, 16n), b) : Nat}
  for ~c_mul_256_16: {Nat.mul(256n, 16n) == 4096n : Nat}
  for ~c_lt_4096_4294967295: {Nat.is_lt(4096n, N4294967295) == True{} : Bool}
  for ~f_field8_6: @x: Nat -> {io(2n, x, 16128n) == Nat.mul(io(1n, io(0n, x, 256n), 64n), 256n) : Nat}
  for ~c_le_4096_4096: {Nat.is_le(4096n, 4096n) == True{} : Bool}
  for ~c_mul_16_256: {Nat.mul(16n, 256n) == 4096n : Nat}
  for ~f_lo: @r: Nat -> @b: Nat -> {Nat.is_lt(r, b) == True{} : Bool} -> {io(1n, r, b) == r : Nat}
  for ~c_add_272_4096: {Nat.add(272n, 4096n) == 4368n : Nat}
  for ~c_lt_4368_4294967295: {Nat.is_lt(4368n, N4294967295) == True{} : Bool}
  for ~f_shl12: @a: Nat -> {io(4n, a, 12n) == Nat.mul(a, 4096n) : Nat}
  for ~c_mul_16_4096: {Nat.mul(16n, 4096n) == N65536 : Nat}
  for ~c_lt_65536_4294967295: {Nat.is_lt(N65536, N4294967295) == True{} : Bool}
  for ~c_add_4368_65536: {Nat.add(4368n, N65536) == N69904 : Nat}
  for ~c_lt_69904_4294967295: {Nat.is_lt(N69904, N4294967295) == True{} : Bool}
  for +bx: Nat
  for +h_bx: {Nat.is_lt(bx, 16n) == True{} : Bool}
  for +by: Nat
  for +h_by: {Nat.is_lt(by, 16n) == True{} : Bool}
  for +tx: Nat
  for +h_tx: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {Nat.mul(io(7n, Nat.add(io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), io(7n, io(4n, by, 12n), 0n)), 0n), 4n) == Nat.mul(Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), 4n) : Nat}

def t20(io, N65536, N69904, N2147483647, N4294967295, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, c_lt_256_4294967295, f_or4, c_mul_256_16, c_lt_4096_4294967295, f_field8_6, c_le_4096_4096, c_mul_16_256, f_lo, c_add_272_4096, c_lt_4368_4294967295, f_shl12, c_mul_16_4096, c_lt_65536_4294967295, c_add_4368_65536, c_lt_69904_4294967295, bx, h_bx, by, h_by, tx, h_tx):
  Equal.cong(Nat, Nat, v => Nat.mul(v, 4n), io(7n, Nat.add(io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), io(7n, io(4n, by, 12n), 0n)), 0n), Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), Equal.trans(Nat, io(7n, Nat.add(io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), io(7n, io(4n, by, 12n), 0n)), 0n), io(7n, Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), 0n), Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), Equal.cong(Nat, Nat, v => io(7n, v, 0n), Nat.add(io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), io(7n, io(4n, by, 12n), 0n)), Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), Equal.trans(Nat, Nat.add(io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), io(7n, io(4n, by, 12n), 0n)), Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), io(7n, io(4n, by, 12n), 0n)), Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), Equal.cong(Nat, Nat, v => Nat.add(v, io(7n, io(4n, by, 12n), 0n)), io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.trans(Nat, io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), io(7n, Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), 0n), Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.cong(Nat, Nat, v => io(7n, v, 0n), Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.trans(Nat, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.cong(Nat, Nat, v => Nat.add(v, io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Equal.trans(Nat, io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(3n, io(1n, tx, 16n), Nat.mul(bx, 16n)), Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Equal.trans(Nat, io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(3n, io(1n, tx, 16n), io(7n, io(4n, bx, 4n), 0n)), io(3n, io(1n, tx, 16n), Nat.mul(bx, 16n)), Equal.cong(Nat, Nat, v => io(3n, v, io(7n, io(4n, bx, 4n), 0n)), io(2n, tx, 15n), io(1n, tx, 16n), f_low(tx, 4n)), Equal.cong(Nat, Nat, v => io(3n, io(1n, tx, 16n), v), io(7n, io(4n, bx, 4n), 0n), Nat.mul(bx, 16n), Equal.trans(Nat, io(7n, io(4n, bx, 4n), 0n), io(7n, Nat.mul(bx, 16n), 0n), Nat.mul(bx, 16n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, bx, 4n), Nat.mul(bx, 16n), f_shl(bx, 4n)), f_wrap(Nat.mul(bx, 16n), Lt.lt_trans(Nat.mul(bx, 16n), 256n, N4294967295, Lt.lt_mul(bx, 16n, 15n, h_bx), c_lt_256_4294967295))))), f_or4(bx, io(1n, tx, 16n), f_modlt(tx, 15n)))), Equal.cong(Nat, Nat, v => Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), v), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Equal.trans(Nat, io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n), io(2n, Nat.mul(tx, 16n), 16128n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Equal.cong(Nat, Nat, v => io(2n, v, 16128n), io(7n, io(4n, tx, 4n), 0n), Nat.mul(tx, 16n), Equal.trans(Nat, io(7n, io(4n, tx, 4n), 0n), io(7n, Nat.mul(tx, 16n), 0n), Nat.mul(tx, 16n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, tx, 4n), Nat.mul(tx, 16n), f_shl(tx, 4n)), f_wrap(Nat.mul(tx, 16n), Lt.lt_trans(Nat.mul(tx, 16n), 4096n, N4294967295, Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), c_lt_4096_4294967295)))), Equal.trans(Nat, io(2n, Nat.mul(tx, 16n), 16128n), Nat.mul(io(1n, io(0n, Nat.mul(tx, 16n), 256n), 64n), 256n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), f_field8_6(Nat.mul(tx, 16n)), Equal.cong(Nat, Nat, v => Nat.mul(v, 256n), io(1n, io(0n, Nat.mul(tx, 16n), 256n), 64n), io(0n, Nat.mul(tx, 16n), 256n), f_lo(io(0n, Nat.mul(tx, 16n), 256n), 64n, Lt.lt_trans(io(0n, Nat.mul(tx, 16n), 256n), 16n, 64n, f_divlt(Nat.mul(tx, 16n), 256n, 16n, Le.lt_le_trans(Nat.mul(tx, 16n), 4096n, Nat.mul(16n, 256n), Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), Le.le_eq(4096n, 4096n, Nat.mul(16n, 256n), c_le_4096_4096, Equal.sym(Nat, Nat.mul(16n, 256n), 4096n, c_mul_16_256)))), {==})))))))), f_wrap(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Lt.lt_trans(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), 4368n, N4294967295, Lt.lt_eq(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.add(272n, 4096n), 4368n, Lt.lt_add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), 272n, 4096n, Lt.lt_add(Nat.mul(bx, 16n), io(1n, tx, 16n), 256n, 16n, Lt.lt_mul(bx, 16n, 15n, h_bx), f_modlt(tx, 15n)), Lt.lt_eq(Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Nat.mul(16n, 256n), 4096n, Lt.lt_mul(io(0n, Nat.mul(tx, 16n), 256n), 16n, 255n, f_divlt(Nat.mul(tx, 16n), 256n, 16n, Le.lt_le_trans(Nat.mul(tx, 16n), 4096n, Nat.mul(16n, 256n), Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), Le.le_eq(4096n, 4096n, Nat.mul(16n, 256n), c_le_4096_4096, Equal.sym(Nat, Nat.mul(16n, 256n), 4096n, c_mul_16_256))))), c_mul_16_256)), c_add_272_4096), c_lt_4368_4294967295)))), Equal.cong(Nat, Nat, v => Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), v), io(7n, io(4n, by, 12n), 0n), Nat.mul(by, 4096n), Equal.trans(Nat, io(7n, io(4n, by, 12n), 0n), io(7n, Nat.mul(by, 4096n), 0n), Nat.mul(by, 4096n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, by, 12n), Nat.mul(by, 4096n), f_shl12(by)), f_wrap(Nat.mul(by, 4096n), Lt.lt_trans(Nat.mul(by, 4096n), N65536, N4294967295, Lt.lt_eq(Nat.mul(by, 4096n), Nat.mul(16n, 4096n), N65536, Lt.lt_mul(by, 16n, 4095n, h_by), c_mul_16_4096), c_lt_65536_4294967295)))))), f_wrap(Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), Lt.lt_trans(Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), N69904, N4294967295, Lt.lt_eq(Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), Nat.add(4368n, N65536), N69904, Lt.lt_add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n), 4368n, N65536, Lt.lt_eq(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.add(272n, 4096n), 4368n, Lt.lt_add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), 272n, 4096n, Lt.lt_add(Nat.mul(bx, 16n), io(1n, tx, 16n), 256n, 16n, Lt.lt_mul(bx, 16n, 15n, h_bx), f_modlt(tx, 15n)), Lt.lt_eq(Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Nat.mul(16n, 256n), 4096n, Lt.lt_mul(io(0n, Nat.mul(tx, 16n), 256n), 16n, 255n, f_divlt(Nat.mul(tx, 16n), 256n, 16n, Le.lt_le_trans(Nat.mul(tx, 16n), 4096n, Nat.mul(16n, 256n), Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), Le.le_eq(4096n, 4096n, Nat.mul(16n, 256n), c_le_4096_4096, Equal.sym(Nat, Nat.mul(16n, 256n), 4096n, c_mul_16_256))))), c_mul_16_256)), c_add_272_4096), Lt.lt_eq(Nat.mul(by, 4096n), Nat.mul(16n, 4096n), N65536, Lt.lt_mul(by, 16n, 4095n, h_by), c_mul_16_4096)), c_add_4368_65536), c_lt_69904_4294967295))))

law t21:
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~N65536: Nat
  for ~N69904: Nat
  for ~N2147483647: Nat
  for ~N4294967295: Nat
  for ~N17592186044417: Nat
  for ~f_wrap: @x: Nat -> {Nat.is_lt(x, N4294967295) == True{} : Bool} -> {io(7n, x, 0n) == x : Nat}
  for ~f_sext: @x: Nat -> {Nat.is_lt(x, N2147483647) == True{} : Bool} -> {io(8n, x, 0n) == x : Nat}
  for ~f_shl: @a: Nat -> @k: Nat -> {io(4n, a, k) == Nat.mul(a, Nat.pow(2n, k)) : Nat}
  for ~f_shr: @a: Nat -> @k: Nat -> {io(5n, a, k) == io(0n, a, Nat.pow(2n, k)) : Nat}
  for ~f_low: @x: Nat -> @k: Nat -> {io(2n, x, Nat.sub(Nat.pow(2n, k), 1n)) == io(1n, x, Nat.pow(2n, k)) : Nat}
  for ~f_field: @x: Nat -> @i: Nat -> @j: Nat -> {io(2n, x, Nat.mul(Nat.sub(Nat.pow(2n, j), 1n), Nat.pow(2n, i))) == Nat.mul(io(1n, io(0n, x, Nat.pow(2n, i)), Nat.pow(2n, j)), Nat.pow(2n, i)) : Nat}
  for ~f_modlt: @a: Nat -> @b: Nat -> {Nat.is_lt(io(1n, a, 1n+b), 1n+b) == True{} : Bool}
  for ~f_divlt: @a: Nat -> @b: Nat -> @c: Nat -> {Nat.is_lt(a, Nat.mul(c, b)) == True{} : Bool} -> {Nat.is_lt(io(0n, a, b), c) == True{} : Bool}
  for ~c_lt_256_4294967295: {Nat.is_lt(256n, N4294967295) == True{} : Bool}
  for ~f_or4: @a: Nat -> @b: Nat -> {Nat.is_lt(b, 16n) == True{} : Bool} -> {io(3n, b, Nat.mul(a, 16n)) == Nat.add(Nat.mul(a, 16n), b) : Nat}
  for ~c_mul_256_16: {Nat.mul(256n, 16n) == 4096n : Nat}
  for ~c_lt_4096_4294967295: {Nat.is_lt(4096n, N4294967295) == True{} : Bool}
  for ~f_field8_6: @x: Nat -> {io(2n, x, 16128n) == Nat.mul(io(1n, io(0n, x, 256n), 64n), 256n) : Nat}
  for ~c_le_4096_4096: {Nat.is_le(4096n, 4096n) == True{} : Bool}
  for ~c_mul_16_256: {Nat.mul(16n, 256n) == 4096n : Nat}
  for ~f_lo: @r: Nat -> @b: Nat -> {Nat.is_lt(r, b) == True{} : Bool} -> {io(1n, r, b) == r : Nat}
  for ~c_add_272_4096: {Nat.add(272n, 4096n) == 4368n : Nat}
  for ~c_lt_4368_4294967295: {Nat.is_lt(4368n, N4294967295) == True{} : Bool}
  for ~f_shl12: @a: Nat -> {io(4n, a, 12n) == Nat.mul(a, 4096n) : Nat}
  for ~c_mul_16_4096: {Nat.mul(16n, 4096n) == N65536 : Nat}
  for ~c_lt_65536_4294967295: {Nat.is_lt(N65536, N4294967295) == True{} : Bool}
  for ~c_add_4368_65536: {Nat.add(4368n, N65536) == N69904 : Nat}
  for ~c_lt_69904_4294967295: {Nat.is_lt(N69904, N4294967295) == True{} : Bool}
  for +bx: Nat
  for +h_bx: {Nat.is_lt(bx, 16n) == True{} : Bool}
  for +by: Nat
  for +h_by: {Nat.is_lt(by, 16n) == True{} : Bool}
  for +pC: Nat
  for +h_pC: {Nat.is_lt(pC, N17592186044417) == True{} : Bool}
  for +tx: Nat
  for +h_tx: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {Nat.add(pC, Nat.mul(io(7n, Nat.add(io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), io(7n, io(4n, by, 12n), 0n)), 0n), 4n)) == Nat.add(pC, Nat.mul(Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), 4n)) : Nat}

def t21(io, N65536, N69904, N2147483647, N4294967295, N17592186044417, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, c_lt_256_4294967295, f_or4, c_mul_256_16, c_lt_4096_4294967295, f_field8_6, c_le_4096_4096, c_mul_16_256, f_lo, c_add_272_4096, c_lt_4368_4294967295, f_shl12, c_mul_16_4096, c_lt_65536_4294967295, c_add_4368_65536, c_lt_69904_4294967295, bx, h_bx, by, h_by, pC, h_pC, tx, h_tx):
  Equal.cong(Nat, Nat, v => Nat.add(pC, v), Nat.mul(io(7n, Nat.add(io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), io(7n, io(4n, by, 12n), 0n)), 0n), 4n), Nat.mul(Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), 4n), Equal.cong(Nat, Nat, v => Nat.mul(v, 4n), io(7n, Nat.add(io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), io(7n, io(4n, by, 12n), 0n)), 0n), Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), Equal.trans(Nat, io(7n, Nat.add(io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), io(7n, io(4n, by, 12n), 0n)), 0n), io(7n, Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), 0n), Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), Equal.cong(Nat, Nat, v => io(7n, v, 0n), Nat.add(io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), io(7n, io(4n, by, 12n), 0n)), Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), Equal.trans(Nat, Nat.add(io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), io(7n, io(4n, by, 12n), 0n)), Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), io(7n, io(4n, by, 12n), 0n)), Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), Equal.cong(Nat, Nat, v => Nat.add(v, io(7n, io(4n, by, 12n), 0n)), io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.trans(Nat, io(7n, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), 0n), io(7n, Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), 0n), Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.cong(Nat, Nat, v => io(7n, v, 0n), Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.trans(Nat, Nat.add(io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Equal.cong(Nat, Nat, v => Nat.add(v, io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n)), io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Equal.trans(Nat, io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(3n, io(1n, tx, 16n), Nat.mul(bx, 16n)), Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Equal.trans(Nat, io(3n, io(2n, tx, 15n), io(7n, io(4n, bx, 4n), 0n)), io(3n, io(1n, tx, 16n), io(7n, io(4n, bx, 4n), 0n)), io(3n, io(1n, tx, 16n), Nat.mul(bx, 16n)), Equal.cong(Nat, Nat, v => io(3n, v, io(7n, io(4n, bx, 4n), 0n)), io(2n, tx, 15n), io(1n, tx, 16n), f_low(tx, 4n)), Equal.cong(Nat, Nat, v => io(3n, io(1n, tx, 16n), v), io(7n, io(4n, bx, 4n), 0n), Nat.mul(bx, 16n), Equal.trans(Nat, io(7n, io(4n, bx, 4n), 0n), io(7n, Nat.mul(bx, 16n), 0n), Nat.mul(bx, 16n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, bx, 4n), Nat.mul(bx, 16n), f_shl(bx, 4n)), f_wrap(Nat.mul(bx, 16n), Lt.lt_trans(Nat.mul(bx, 16n), 256n, N4294967295, Lt.lt_mul(bx, 16n, 15n, h_bx), c_lt_256_4294967295))))), f_or4(bx, io(1n, tx, 16n), f_modlt(tx, 15n)))), Equal.cong(Nat, Nat, v => Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), v), io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Equal.trans(Nat, io(2n, io(7n, io(4n, tx, 4n), 0n), 16128n), io(2n, Nat.mul(tx, 16n), 16128n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Equal.cong(Nat, Nat, v => io(2n, v, 16128n), io(7n, io(4n, tx, 4n), 0n), Nat.mul(tx, 16n), Equal.trans(Nat, io(7n, io(4n, tx, 4n), 0n), io(7n, Nat.mul(tx, 16n), 0n), Nat.mul(tx, 16n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, tx, 4n), Nat.mul(tx, 16n), f_shl(tx, 4n)), f_wrap(Nat.mul(tx, 16n), Lt.lt_trans(Nat.mul(tx, 16n), 4096n, N4294967295, Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), c_lt_4096_4294967295)))), Equal.trans(Nat, io(2n, Nat.mul(tx, 16n), 16128n), Nat.mul(io(1n, io(0n, Nat.mul(tx, 16n), 256n), 64n), 256n), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), f_field8_6(Nat.mul(tx, 16n)), Equal.cong(Nat, Nat, v => Nat.mul(v, 256n), io(1n, io(0n, Nat.mul(tx, 16n), 256n), 64n), io(0n, Nat.mul(tx, 16n), 256n), f_lo(io(0n, Nat.mul(tx, 16n), 256n), 64n, Lt.lt_trans(io(0n, Nat.mul(tx, 16n), 256n), 16n, 64n, f_divlt(Nat.mul(tx, 16n), 256n, 16n, Le.lt_le_trans(Nat.mul(tx, 16n), 4096n, Nat.mul(16n, 256n), Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), Le.le_eq(4096n, 4096n, Nat.mul(16n, 256n), c_le_4096_4096, Equal.sym(Nat, Nat.mul(16n, 256n), 4096n, c_mul_16_256)))), {==})))))))), f_wrap(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Lt.lt_trans(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), 4368n, N4294967295, Lt.lt_eq(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.add(272n, 4096n), 4368n, Lt.lt_add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), 272n, 4096n, Lt.lt_add(Nat.mul(bx, 16n), io(1n, tx, 16n), 256n, 16n, Lt.lt_mul(bx, 16n, 15n, h_bx), f_modlt(tx, 15n)), Lt.lt_eq(Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Nat.mul(16n, 256n), 4096n, Lt.lt_mul(io(0n, Nat.mul(tx, 16n), 256n), 16n, 255n, f_divlt(Nat.mul(tx, 16n), 256n, 16n, Le.lt_le_trans(Nat.mul(tx, 16n), 4096n, Nat.mul(16n, 256n), Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), Le.le_eq(4096n, 4096n, Nat.mul(16n, 256n), c_le_4096_4096, Equal.sym(Nat, Nat.mul(16n, 256n), 4096n, c_mul_16_256))))), c_mul_16_256)), c_add_272_4096), c_lt_4368_4294967295)))), Equal.cong(Nat, Nat, v => Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), v), io(7n, io(4n, by, 12n), 0n), Nat.mul(by, 4096n), Equal.trans(Nat, io(7n, io(4n, by, 12n), 0n), io(7n, Nat.mul(by, 4096n), 0n), Nat.mul(by, 4096n), Equal.cong(Nat, Nat, v => io(7n, v, 0n), io(4n, by, 12n), Nat.mul(by, 4096n), f_shl12(by)), f_wrap(Nat.mul(by, 4096n), Lt.lt_trans(Nat.mul(by, 4096n), N65536, N4294967295, Lt.lt_eq(Nat.mul(by, 4096n), Nat.mul(16n, 4096n), N65536, Lt.lt_mul(by, 16n, 4095n, h_by), c_mul_16_4096), c_lt_65536_4294967295)))))), f_wrap(Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), Lt.lt_trans(Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), N69904, N4294967295, Lt.lt_eq(Nat.add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n)), Nat.add(4368n, N65536), N69904, Lt.lt_add(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.mul(by, 4096n), 4368n, N65536, Lt.lt_eq(Nat.add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n)), Nat.add(272n, 4096n), 4368n, Lt.lt_add(Nat.add(Nat.mul(bx, 16n), io(1n, tx, 16n)), Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), 272n, 4096n, Lt.lt_add(Nat.mul(bx, 16n), io(1n, tx, 16n), 256n, 16n, Lt.lt_mul(bx, 16n, 15n, h_bx), f_modlt(tx, 15n)), Lt.lt_eq(Nat.mul(io(0n, Nat.mul(tx, 16n), 256n), 256n), Nat.mul(16n, 256n), 4096n, Lt.lt_mul(io(0n, Nat.mul(tx, 16n), 256n), 16n, 255n, f_divlt(Nat.mul(tx, 16n), 256n, 16n, Le.lt_le_trans(Nat.mul(tx, 16n), 4096n, Nat.mul(16n, 256n), Lt.lt_eq(Nat.mul(tx, 16n), Nat.mul(256n, 16n), 4096n, Lt.lt_mul(tx, 256n, 15n, h_tx), c_mul_256_16), Le.le_eq(4096n, 4096n, Nat.mul(16n, 256n), c_le_4096_4096, Equal.sym(Nat, Nat.mul(16n, 256n), 4096n, c_mul_16_256))))), c_mul_16_256)), c_add_272_4096), Lt.lt_eq(Nat.mul(by, 4096n), Nat.mul(16n, 4096n), N65536, Lt.lt_mul(by, 16n, 4095n, h_by), c_mul_16_4096)), c_add_4368_65536), c_lt_69904_4294967295)))))
