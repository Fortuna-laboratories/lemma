# Natural-number ring lemmas, proved once (untrusted).
import Base
import ../../../lemma/bend/Lemmas.bend as Lem

law mul_zero_r:
  for +a: Nat
  {Nat.mul(a, 0n) == 0n : Nat}

def mul_zero_r(a):
  match a:
    case 0n:
      {==}
    case 1n+p:
      mul_zero_r(p)

law mul_succ_r:
  for +a: Nat
  for +b: Nat
  {Nat.mul(a, 1n+b) == Nat.add(a, Nat.mul(a, b)) : Nat}

def mul_succ_r(a, b):
  match a:
    case 0n:
      {==}
    case 1n+p:
      # (1+b) + p (1+b)  ==  1 + (p + (b + p b))
      %Equal.sym(Nat, Nat.mul(p, 1n+b), Nat.add(p, Nat.mul(p, b)), mul_succ_r(p, b)) : {1n+Nat.add(b, _) == 1n+Nat.add(p, Nat.add(b, Nat.mul(p, b))) : Nat}
      %Lem.add_assoc_nat(b, p, Nat.mul(p, b)) : {1n+_ == 1n+Nat.add(p, Nat.add(b, Nat.mul(p, b))) : Nat}
      %Lem.add_comm(p, b) : {1n+Nat.add(_, Nat.mul(p, b)) == 1n+Nat.add(p, Nat.add(b, Nat.mul(p, b))) : Nat}
      %Equal.sym(Nat, Nat.add(Nat.add(p, b), Nat.mul(p, b)), Nat.add(p, Nat.add(b, Nat.mul(p, b))), Lem.add_assoc_nat(p, b, Nat.mul(p, b))) : {1n+_ == 1n+Nat.add(p, Nat.add(b, Nat.mul(p, b))) : Nat}
      {==}

law mul_comm:
  for +a: Nat
  for +b: Nat
  {Nat.mul(a, b) == Nat.mul(b, a) : Nat}

def mul_comm(a, b):
  match a:
    case 0n:
      Equal.sym(Nat, Nat.mul(b, 0n), 0n, mul_zero_r(b))
    case 1n+p:
      # b + p b == b (1 + p) == b + b p
      %Equal.sym(Nat, Nat.mul(p, b), Nat.mul(b, p), mul_comm(p, b)) : {Nat.add(b, _) == Nat.mul(b, 1n+p) : Nat}
      Equal.sym(Nat, Nat.mul(b, 1n+p), Nat.add(b, Nat.mul(b, p)), mul_succ_r(b, p))

law add_mul:
  for +a: Nat
  for +b: Nat
  for +c: Nat
  {Nat.mul(Nat.add(a, b), c) == Nat.add(Nat.mul(a, c), Nat.mul(b, c)) : Nat}

def add_mul(a, b, c):
  match a:
    case 0n:
      {==}
    case 1n+p:
      %Equal.sym(Nat, Nat.mul(Nat.add(p, b), c), Nat.add(Nat.mul(p, c), Nat.mul(b, c)), add_mul(p, b, c)) : {Nat.add(c, _) == Nat.add(Nat.add(c, Nat.mul(p, c)), Nat.mul(b, c)) : Nat}
      Equal.sym(Nat, Nat.add(Nat.add(c, Nat.mul(p, c)), Nat.mul(b, c)), Nat.add(c, Nat.add(Nat.mul(p, c), Nat.mul(b, c))),
        Lem.add_assoc_nat(c, Nat.mul(p, c), Nat.mul(b, c)))

law mul_add:
  for +a: Nat
  for +b: Nat
  for +c: Nat
  {Nat.mul(a, Nat.add(b, c)) == Nat.add(Nat.mul(a, b), Nat.mul(a, c)) : Nat}

def mul_add(a, b, c):
  %mul_comm(Nat.add(b, c), a) : {_ == Nat.add(Nat.mul(a, b), Nat.mul(a, c)) : Nat}
  %mul_comm(b, a) : {Nat.mul(Nat.add(b, c), a) == Nat.add(_, Nat.mul(a, c)) : Nat}
  %mul_comm(c, a) : {Nat.mul(Nat.add(b, c), a) == Nat.add(Nat.mul(b, a), _) : Nat}
  add_mul(b, c, a)

law mul_assoc:
  for +a: Nat
  for +b: Nat
  for +c: Nat
  {Nat.mul(Nat.mul(a, b), c) == Nat.mul(a, Nat.mul(b, c)) : Nat}

def mul_assoc(a, b, c):
  match a:
    case 0n:
      {==}
    case 1n+p:
      %mul_assoc(p, b, c) : {Nat.mul(Nat.add(b, Nat.mul(p, b)), c) == Nat.add(Nat.mul(b, c), _) : Nat}
      add_mul(b, Nat.mul(p, b), c)

# For generated certificates, which import this file and not Lemmas.bend: the sums of
# bitproof.py's linear forms (a sum of atom * constant terms, then a constant).
law add_assoc:
  for +a: Nat
  for +b: Nat
  for +c: Nat
  {Nat.add(Nat.add(a, b), c) == Nat.add(a, Nat.add(b, c)) : Nat}

def add_assoc(a, b, c):
  Lem.add_assoc_nat(a, b, c)

law add_comm:
  for +a: Nat
  for +b: Nat
  {Nat.add(a, b) == Nat.add(b, a) : Nat}

def add_comm(a, b):
  Lem.add_comm(a, b)

# An atom as a linear form: a == a 1 + 0.
law lin_atom:
  for +a: Nat
  {a == Nat.add(Nat.mul(a, 1n), 0n) : Nat}

def lin_atom(a):
  Equal.sym(Nat, Nat.add(Nat.mul(a, 1n), 0n), a,
    Equal.trans(Nat, Nat.add(Nat.mul(a, 1n), 0n), Nat.mul(a, 1n), a,
      Lem.add_zero_r(Nat.mul(a, 1n)),
      Equal.trans(Nat, Nat.mul(a, 1n), Nat.add(a, Nat.mul(a, 0n)), a,
        mul_succ_r(a, 0n),
        Equal.trans(Nat, Nat.add(a, Nat.mul(a, 0n)), Nat.add(a, 0n), a,
          Equal.cong(Nat, Nat, v => Nat.add(a, v), Nat.mul(a, 0n), 0n, mul_zero_r(a)),
          Lem.add_zero_r(a)))))

# x + (m + r) == m + (x + r)
law add_left_comm:
  for +x: Nat
  for +m: Nat
  for +r: Nat
  {Nat.add(x, Nat.add(m, r)) == Nat.add(m, Nat.add(x, r)) : Nat}

def add_left_comm(x, m, r):
  Equal.trans(Nat, Nat.add(x, Nat.add(m, r)), Nat.add(Nat.add(x, m), r), Nat.add(m, Nat.add(x, r)),
    Equal.sym(Nat, Nat.add(Nat.add(x, m), r), Nat.add(x, Nat.add(m, r)), Lem.add_assoc_nat(x, m, r)),
    Equal.trans(Nat, Nat.add(Nat.add(x, m), r), Nat.add(Nat.add(m, x), r), Nat.add(m, Nat.add(x, r)),
      Equal.cong(Nat, Nat, v => Nat.add(v, r), Nat.add(x, m), Nat.add(m, x), Lem.add_comm(x, m)),
      Lem.add_assoc_nat(m, x, r)))

# (a + b) + (c + d) == (a + c) + (b + d)
law add_swap4:
  for +a: Nat
  for +b: Nat
  for +c: Nat
  for +d: Nat
  {Nat.add(Nat.add(a, b), Nat.add(c, d)) == Nat.add(Nat.add(a, c), Nat.add(b, d)) : Nat}

def add_swap4(a, b, c, d):
  Equal.trans(Nat, Nat.add(Nat.add(a, b), Nat.add(c, d)), Nat.add(a, Nat.add(b, Nat.add(c, d))), Nat.add(Nat.add(a, c), Nat.add(b, d)),
    Lem.add_assoc_nat(a, b, Nat.add(c, d)),
    Equal.trans(Nat, Nat.add(a, Nat.add(b, Nat.add(c, d))), Nat.add(a, Nat.add(c, Nat.add(b, d))), Nat.add(Nat.add(a, c), Nat.add(b, d)),
      Equal.cong(Nat, Nat, v => Nat.add(a, v), Nat.add(b, Nat.add(c, d)), Nat.add(c, Nat.add(b, d)), add_left_comm(b, c, d)),
      Equal.sym(Nat, Nat.add(Nat.add(a, c), Nat.add(b, d)), Nat.add(a, Nat.add(c, Nat.add(b, d))), Lem.add_assoc_nat(a, c, Nat.add(b, d)))))
