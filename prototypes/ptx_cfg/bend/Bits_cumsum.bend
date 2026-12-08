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
  for ~c_lt_1024_4096: {Nat.is_lt(1024n, 4096n) == True{} : Bool}
  for ~f_or12: @a: Nat -> @b: Nat -> {Nat.is_lt(b, 4096n) == True{} : Bool} -> {io(3n, b, Nat.mul(a, 4096n)) == Nat.add(Nat.mul(a, 4096n), b) : Nat}
  for ~c_mul_1_4096: {Nat.mul(1n, 4096n) == 4096n : Nat}
  for +tx: Nat
  for +h_tx: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {io(3n, Nat.mul(tx, 4n), 4096n) == Nat.add(Nat.mul(1n, 4096n), Nat.mul(tx, 4n)) : Nat}

def t0(io, N2147483647, N4294967295, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, c_lt_1024_4096, f_or12, c_mul_1_4096, tx, h_tx):
  Equal.trans(Nat, io(3n, Nat.mul(tx, 4n), 4096n), io(3n, Nat.mul(tx, 4n), Nat.mul(1n, 4096n)), Nat.add(Nat.mul(1n, 4096n), Nat.mul(tx, 4n)), Equal.cong(Nat, Nat, v => io(3n, Nat.mul(tx, 4n), v), 4096n, Nat.mul(1n, 4096n), Equal.sym(Nat, Nat.mul(1n, 4096n), 4096n, c_mul_1_4096)), f_or12(1n, Nat.mul(tx, 4n), Lt.lt_trans(Nat.mul(tx, 4n), 1024n, 4096n, Lt.lt_mul(tx, 256n, 3n, h_tx), c_lt_1024_4096)))

law t1:
  for ~io: Nat -> Nat -> Nat -> Nat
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
  for ~c_lt_1024_4096: {Nat.is_lt(1024n, 4096n) == True{} : Bool}
  for ~f_or12: @a: Nat -> @b: Nat -> {Nat.is_lt(b, 4096n) == True{} : Bool} -> {io(3n, b, Nat.mul(a, 4096n)) == Nat.add(Nat.mul(a, 4096n), b) : Nat}
  for ~c_mul_1_4096: {Nat.mul(1n, 4096n) == 4096n : Nat}
  for +px: Nat
  for +h_px: {Nat.is_lt(px, N17592186044417) == True{} : Bool}
  for +tx: Nat
  for +h_tx: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {Nat.add(px, io(3n, Nat.mul(tx, 4n), 4096n)) == Nat.add(px, Nat.add(Nat.mul(1n, 4096n), Nat.mul(tx, 4n))) : Nat}

def t1(io, N2147483647, N4294967295, N17592186044417, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, c_lt_1024_4096, f_or12, c_mul_1_4096, px, h_px, tx, h_tx):
  Equal.cong(Nat, Nat, v => Nat.add(px, v), io(3n, Nat.mul(tx, 4n), 4096n), Nat.add(Nat.mul(1n, 4096n), Nat.mul(tx, 4n)), Equal.trans(Nat, io(3n, Nat.mul(tx, 4n), 4096n), io(3n, Nat.mul(tx, 4n), Nat.mul(1n, 4096n)), Nat.add(Nat.mul(1n, 4096n), Nat.mul(tx, 4n)), Equal.cong(Nat, Nat, v => io(3n, Nat.mul(tx, 4n), v), 4096n, Nat.mul(1n, 4096n), Equal.sym(Nat, Nat.mul(1n, 4096n), 4096n, c_mul_1_4096)), f_or12(1n, Nat.mul(tx, 4n), Lt.lt_trans(Nat.mul(tx, 4n), 1024n, 4096n, Lt.lt_mul(tx, 256n, 3n, h_tx), c_lt_1024_4096))))

law t2:
  for ~io: Nat -> Nat -> Nat -> Nat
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
  for ~c_lt_1024_4096: {Nat.is_lt(1024n, 4096n) == True{} : Bool}
  for ~f_or12: @a: Nat -> @b: Nat -> {Nat.is_lt(b, 4096n) == True{} : Bool} -> {io(3n, b, Nat.mul(a, 4096n)) == Nat.add(Nat.mul(a, 4096n), b) : Nat}
  for ~c_mul_1_4096: {Nat.mul(1n, 4096n) == 4096n : Nat}
  for +pret: Nat
  for +h_pret: {Nat.is_lt(pret, N17592186044417) == True{} : Bool}
  for +tx: Nat
  for +h_tx: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {Nat.add(pret, io(3n, Nat.mul(tx, 4n), 4096n)) == Nat.add(pret, Nat.add(Nat.mul(1n, 4096n), Nat.mul(tx, 4n))) : Nat}

def t2(io, N2147483647, N4294967295, N17592186044417, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, c_lt_1024_4096, f_or12, c_mul_1_4096, pret, h_pret, tx, h_tx):
  Equal.cong(Nat, Nat, v => Nat.add(pret, v), io(3n, Nat.mul(tx, 4n), 4096n), Nat.add(Nat.mul(1n, 4096n), Nat.mul(tx, 4n)), Equal.trans(Nat, io(3n, Nat.mul(tx, 4n), 4096n), io(3n, Nat.mul(tx, 4n), Nat.mul(1n, 4096n)), Nat.add(Nat.mul(1n, 4096n), Nat.mul(tx, 4n)), Equal.cong(Nat, Nat, v => io(3n, Nat.mul(tx, 4n), v), 4096n, Nat.mul(1n, 4096n), Equal.sym(Nat, Nat.mul(1n, 4096n), 4096n, c_mul_1_4096)), f_or12(1n, Nat.mul(tx, 4n), Lt.lt_trans(Nat.mul(tx, 4n), 1024n, 4096n, Lt.lt_mul(tx, 256n, 3n, h_tx), c_lt_1024_4096))))
