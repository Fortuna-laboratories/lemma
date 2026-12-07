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
  for ~f_or12: @a: Nat -> @b: Nat -> {Nat.is_lt(b, 4096n) == True{} : Bool} -> {io(3n, b, Nat.mul(a, 4096n)) == Nat.add(Nat.mul(a, 4096n), b) : Nat}
  for +tx: Nat
  for +h_tx: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {io(3n, Nat.mul(tx, 4n), 4096n) == Nat.add(Nat.mul(1n, 4096n), Nat.mul(tx, 4n)) : Nat}

def t0(io, N2147483647, N4294967295, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, f_or12, tx, h_tx):
  f_or12(1n, Nat.mul(tx, 4n), Lt.lt_trans(Nat.mul(tx, 4n), 1024n, 4096n, Lt.lt_mul(tx, 256n, 3n, h_tx), {==}))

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
  for ~f_or12: @a: Nat -> @b: Nat -> {Nat.is_lt(b, 4096n) == True{} : Bool} -> {io(3n, b, Nat.mul(a, 4096n)) == Nat.add(Nat.mul(a, 4096n), b) : Nat}
  for +px: Nat
  for +h_px: {Nat.is_lt(px, N17592186044417) == True{} : Bool}
  for +tx: Nat
  for +h_tx: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {Nat.add(px, io(3n, Nat.mul(tx, 4n), 4096n)) == Nat.add(px, Nat.add(Nat.mul(1n, 4096n), Nat.mul(tx, 4n))) : Nat}

def t1(io, N2147483647, N4294967295, N17592186044417, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, f_or12, px, h_px, tx, h_tx):
  Equal.cong(Nat, Nat, v => Nat.add(px, v), io(3n, Nat.mul(tx, 4n), 4096n), Nat.add(Nat.mul(1n, 4096n), Nat.mul(tx, 4n)), f_or12(1n, Nat.mul(tx, 4n), Lt.lt_trans(Nat.mul(tx, 4n), 1024n, 4096n, Lt.lt_mul(tx, 256n, 3n, h_tx), {==})))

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
  for ~f_or12: @a: Nat -> @b: Nat -> {Nat.is_lt(b, 4096n) == True{} : Bool} -> {io(3n, b, Nat.mul(a, 4096n)) == Nat.add(Nat.mul(a, 4096n), b) : Nat}
  for +pret: Nat
  for +h_pret: {Nat.is_lt(pret, N17592186044417) == True{} : Bool}
  for +tx: Nat
  for +h_tx: {Nat.is_lt(tx, 256n) == True{} : Bool}
  {Nat.add(pret, io(3n, Nat.mul(tx, 4n), 4096n)) == Nat.add(pret, Nat.add(Nat.mul(1n, 4096n), Nat.mul(tx, 4n))) : Nat}

def t2(io, N2147483647, N4294967295, N17592186044417, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, f_or12, pret, h_pret, tx, h_tx):
  Equal.cong(Nat, Nat, v => Nat.add(pret, v), io(3n, Nat.mul(tx, 4n), 4096n), Nat.add(Nat.mul(1n, 4096n), Nat.mul(tx, 4n)), f_or12(1n, Nat.mul(tx, 4n), Lt.lt_trans(Nat.mul(tx, 4n), 1024n, 4096n, Lt.lt_mul(tx, 256n, 3n, h_tx), {==})))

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
  for ~c_lt_1009_4294967295: {Nat.is_lt(1009n, N4294967295) == True{} : Bool}
  for +m: Nat
  for +h_m: {Nat.is_lt(m, 125n) == True{} : Bool}
  {io(7n, Nat.add(Nat.mul(m, 8n), 8n), 0n) == Nat.add(Nat.mul(m, 8n), 8n) : Nat}

def t3(io, N2147483647, N4294967295, f_wrap, f_sext, f_shl, f_shr, f_low, f_field, f_modlt, f_divlt, c_lt_1009_4294967295, m, h_m):
  f_wrap(Nat.add(Nat.mul(m, 8n), 8n), Lt.lt_trans(Nat.add(Nat.mul(m, 8n), 8n), 1009n, N4294967295, Lt.lt_add(Nat.mul(m, 8n), 8n, 1000n, 9n, Lt.lt_mul(m, 125n, 7n, h_m), {==}), c_lt_1009_4294967295))
