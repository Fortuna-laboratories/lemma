# Order lemmas with <= (untrusted, proved once).
import Base
import ./NatLt.bend as Lt

law le_zero:
  for +c: Nat
  {Nat.is_le(0n, c) == True{} : Bool}

def le_zero(c):
  match c:
    case 0n:
      {==}
    case 1n+p:
      {==}

law le_refl:
  for +a: Nat
  {Nat.is_le(a, a) == True{} : Bool}

def le_refl(a):
  match a:
    case 0n:
      {==}
    case 1n+p:
      le_refl(p)

law le_trans:
  for +a: Nat
  for +b: Nat
  for +c: Nat
  for h1: {Nat.is_le(a, b) == True{} : Bool}
  for h2: {Nat.is_le(b, c) == True{} : Bool}
  {Nat.is_le(a, c) == True{} : Bool}

def le_trans(a, b, c, h1, h2):
  match a b c:
    case 0n b c:
      le_zero(c)
    case 1n+p 0n c:
      Empty.absurd({Nat.is_le(1n+p, c) == True{} : Bool}, Lt.ft_clash(h1))
    case 1n+p 1n+q 0n:
      Empty.absurd({Nat.is_le(1n+p, 0n) == True{} : Bool}, Lt.ft_clash(h2))
    case 1n+p 1n+q 1n+r:
      le_trans(p, q, r, h1, h2)

law lt_le_trans:
  for +a: Nat
  for +b: Nat
  for +c: Nat
  for h1: {Nat.is_lt(a, b) == True{} : Bool}
  for h2: {Nat.is_le(b, c) == True{} : Bool}
  {Nat.is_lt(a, c) == True{} : Bool}

def lt_le_trans(a, b, c, h1, h2):
  match a b c:
    case a 0n c:
      Empty.absurd({Nat.is_lt(a, c) == True{} : Bool}, Lt.ft_clash(Lt.lt_zero_false(a, h1)))
    case 0n 1n+q 0n:
      Empty.absurd({Nat.is_lt(0n, 0n) == True{} : Bool}, Lt.ft_clash(h2))
    case 0n 1n+q 1n+r:
      {==}
    case 1n+p 1n+q 0n:
      Empty.absurd({Nat.is_lt(1n+p, 0n) == True{} : Bool}, Lt.ft_clash(h2))
    case 1n+p 1n+q 1n+r:
      lt_le_trans(p, q, r, h1, h2)

law le_add_r:
  for +a: Nat
  for +b: Nat
  {Nat.is_le(a, Nat.add(a, b)) == True{} : Bool}

def le_add_r(a, b):
  match a:
    case 0n:
      le_zero(b)
    case 1n+p:
      le_add_r(p, b)

law le_add_both:
  for +m: Nat
  for +x: Nat
  for +y: Nat
  for h: {Nat.is_le(x, y) == True{} : Bool}
  {Nat.is_le(Nat.add(m, x), Nat.add(m, y)) == True{} : Bool}

def le_add_both(m, x, y, h):
  match m:
    case 0n:
      h
    case 1n+p:
      le_add_both(p, x, y, h)

law le_succ:
  for +a: Nat
  {Nat.is_le(a, 1n+a) == True{} : Bool}

def le_succ(a):
  match a:
    case 0n:
      {==}
    case 1n+p:
      le_succ(p)

law le_add_l:
  for +a: Nat
  for +b: Nat
  {Nat.is_le(b, Nat.add(a, b)) == True{} : Bool}

def le_add_l(a, b):
  match a:
    case 0n:
      le_refl(b)
    case 1n+p:
      le_trans(b, Nat.add(p, b), 1n+Nat.add(p, b), le_add_l(p, b), le_succ(Nat.add(p, b)))

law le_add:
  for +a: Nat
  for +b: Nat
  for +A: Nat
  for +B: Nat
  for h1: {Nat.is_le(a, A) == True{} : Bool}
  for h2: {Nat.is_le(b, B) == True{} : Bool}
  {Nat.is_le(Nat.add(a, b), Nat.add(A, B)) == True{} : Bool}

def le_add(a, b, A, B, h1, h2):
  match a A:
    case 0n A:
      le_trans(b, B, Nat.add(A, B), h2, le_add_l(A, B))
    case 1n+p 0n:
      Empty.absurd({Nat.is_le(Nat.add(1n+p, b), Nat.add(0n, B)) == True{} : Bool}, Lt.ft_clash(h1))
    case 1n+p 1n+q:
      le_add(p, b, q, B, h1, h2)

law le_mul:
  for +a: Nat
  for +b: Nat
  for +k: Nat
  for h: {Nat.is_le(a, b) == True{} : Bool}
  {Nat.is_le(Nat.mul(a, k), Nat.mul(b, k)) == True{} : Bool}

def le_mul(a, b, k, h):
  match a b:
    case 0n b:
      le_zero(Nat.mul(b, k))
    case 1n+p 0n:
      Empty.absurd({Nat.is_le(Nat.mul(1n+p, k), 0n) == True{} : Bool}, Lt.ft_clash(h))
    case 1n+p 1n+q:
      le_add_both(k, Nat.mul(p, k), Nat.mul(q, k), le_mul(p, q, k, h))

law lt_succ_le:
  for +a: Nat
  for +b: Nat
  for h: {Nat.is_lt(a, 1n+b) == True{} : Bool}
  {Nat.is_le(a, b) == True{} : Bool}

def lt_succ_le(a, b, h):
  match a b:
    case 0n b:
      le_zero(b)
    case 1n+p 0n:
      Empty.absurd({Nat.is_le(1n+p, 0n) == True{} : Bool}, Lt.ft_clash(Lt.lt_zero_false(p, h)))
    case 1n+p 1n+q:
      lt_succ_le(p, q, h)

law add_cancel_le:
  for +m: Nat
  for +x: Nat
  for +y: Nat
  for h: {Nat.is_le(Nat.add(m, x), Nat.add(m, y)) == True{} : Bool}
  {Nat.is_le(x, y) == True{} : Bool}

def add_cancel_le(m, x, y, h):
  match m:
    case 0n:
      h
    case 1n+p:
      add_cancel_le(p, x, y, h)

law add_cancel_lt:
  for +m: Nat
  for +x: Nat
  for +y: Nat
  for h: {Nat.is_lt(Nat.add(m, x), Nat.add(m, y)) == True{} : Bool}
  {Nat.is_lt(x, y) == True{} : Bool}

def add_cancel_lt(m, x, y, h):
  match m:
    case 0n:
      h
    case 1n+p:
      add_cancel_lt(p, x, y, h)

# x (k + 1) <= y (k + 1) gives x <= y.

law le_cancel:
  for +x: Nat
  for +y: Nat
  for +k: Nat
  for h: {Nat.is_le(Nat.mul(x, 1n+k), Nat.mul(y, 1n+k)) == True{} : Bool}
  {Nat.is_le(x, y) == True{} : Bool}

def le_cancel(x, y, k, h):
  match x y:
    case 0n y:
      le_zero(y)
    case 1n+p 0n:
      Empty.absurd({Nat.is_le(1n+p, 0n) == True{} : Bool}, Lt.ft_clash(h))
    case 1n+p 1n+q:
      le_cancel(p, q, k, add_cancel_le(1n+k, Nat.mul(p, 1n+k), Nat.mul(q, 1n+k), h))

# x (k + 1) < y (k + 1) gives x < y.

law lt_cancel:
  for +x: Nat
  for +y: Nat
  for +k: Nat
  for h: {Nat.is_lt(Nat.mul(x, 1n+k), Nat.mul(y, 1n+k)) == True{} : Bool}
  {Nat.is_lt(x, y) == True{} : Bool}

def lt_cancel(x, y, k, h):
  match x y:
    case 0n 0n:
      Empty.absurd({Nat.is_lt(0n, 0n) == True{} : Bool}, Lt.ft_clash(h))
    case 0n 1n+q:
      {==}
    case 1n+p 0n:
      Empty.absurd({Nat.is_lt(1n+p, 0n) == True{} : Bool}, Lt.ft_clash(h))
    case 1n+p 1n+q:
      lt_cancel(p, q, k, add_cancel_lt(1n+k, Nat.mul(p, 1n+k), Nat.mul(q, 1n+k), h))

law le_eq:
  for +a: Nat
  for +b: Nat
  for +c: Nat
  for h: {Nat.is_le(a, b) == True{} : Bool}
  for e: {b == c : Nat}
  {Nat.is_le(a, c) == True{} : Bool}

def le_eq(a, b, c, h, e):
  %e : {Nat.is_le(a, _) == True{} : Bool}
  h

law eq_le:
  for +a: Nat
  for +b: Nat
  for +c: Nat
  for e: {a == b : Nat}
  for h: {Nat.is_le(b, c) == True{} : Bool}
  {Nat.is_le(a, c) == True{} : Bool}

def eq_le(a, b, c, e, h):
  %Equal.sym(Nat, a, b, e) : {Nat.is_le(_, c) == True{} : Bool}
  h

law eq_lt:
  for +a: Nat
  for +b: Nat
  for +c: Nat
  for e: {a == b : Nat}
  for h: {Nat.is_lt(b, c) == True{} : Bool}
  {Nat.is_lt(a, c) == True{} : Bool}

def eq_lt(a, b, c, e, h):
  %Equal.sym(Nat, a, b, e) : {Nat.is_lt(_, c) == True{} : Bool}
  h

# a <= b and b < c give a < c.
law le_lt_trans:
  for +a: Nat
  for +b: Nat
  for +c: Nat
  for h1: {Nat.is_le(a, b) == True{} : Bool}
  for h2: {Nat.is_lt(b, c) == True{} : Bool}
  {Nat.is_lt(a, c) == True{} : Bool}

def le_lt_trans(a, b, c, h1, h2):
  match a b c:
    case 0n 0n 0n:
      h2
    case 0n 0n 1n+r:
      {==}
    case 0n 1n+q 0n:
      h2
    case 0n 1n+q 1n+r:
      {==}
    case 1n+p 0n 0n:
      Empty.absurd({Nat.is_lt(1n+p, 0n) == True{} : Bool}, Lt.ft_clash(h1))
    case 1n+p 0n 1n+r:
      Empty.absurd({Nat.is_lt(1n+p, 1n+r) == True{} : Bool}, Lt.ft_clash(h1))
    case 1n+p 1n+q 0n:
      h2
    case 1n+p 1n+q 1n+r:
      le_lt_trans(p, q, r, h1, h2)
