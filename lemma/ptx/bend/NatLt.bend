# Order lemmas over the naturals, proved once (untrusted: Bend checks them).
import Base

def ft_disc(b: Bool) -> Data:
  match b:
    case False{}:
      Unit
    case True{}:
      Empty

def ft_clash(h: {False{} == True{} : Bool}) -> Empty:
  %h : ft_disc(_)
  Unit{}

law lt_succ_r:
  for +a: Nat
  for +b: Nat
  for h: {Nat.is_lt(a, b) == True{} : Bool}
  {Nat.is_lt(a, 1n+b) == True{} : Bool}

def lt_succ_r(a, b, h):
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+q:
      {==}
    case 1n+p 0n:
      Empty.absurd({Nat.is_lt(1n+p, 1n) == True{} : Bool}, ft_clash(h))
    case 1n+p 1n+q:
      lt_succ_r(p, q, h)

law lt_trans:
  for +a: Nat
  for +b: Nat
  for +c: Nat
  for h1: {Nat.is_lt(a, b) == True{} : Bool}
  for h2: {Nat.is_lt(b, c) == True{} : Bool}
  {Nat.is_lt(a, c) == True{} : Bool}

def lt_trans(a, b, c, h1, h2):
  match a b c:
    case 0n 0n 0n:
      h1
    case 0n 0n 1n+r:
      {==}
    case 0n 1n+q 0n:
      h2
    case 0n 1n+q 1n+r:
      {==}
    case 1n+p 0n 0n:
      h1
    case 1n+p 0n 1n+r:
      Empty.absurd({Nat.is_lt(1n+p, 1n+r) == True{} : Bool}, ft_clash(h1))
    case 1n+p 1n+q 0n:
      h2
    case 1n+p 1n+q 1n+r:
      lt_trans(p, q, r, h1, h2)

law lt_add_l:
  for +a: Nat
  for +b: Nat
  for +c: Nat
  for h: {Nat.is_lt(b, c) == True{} : Bool}
  {Nat.is_lt(b, Nat.add(a, c)) == True{} : Bool}

def lt_add_l(a, b, c, h):
  match a:
    case 0n:
      h
    case 1n+p:
      lt_succ_r(b, Nat.add(p, c), lt_add_l(p, b, c, h))

law lt_add_both:
  for +m: Nat
  for +x: Nat
  for +y: Nat
  for h: {Nat.is_lt(x, y) == True{} : Bool}
  {Nat.is_lt(Nat.add(m, x), Nat.add(m, y)) == True{} : Bool}

def lt_add_both(m, x, y, h):
  match m:
    case 0n:
      h
    case 1n+p:
      lt_add_both(p, x, y, h)

# a < A and b < B give a + b < A + B.
law lt_add:
  for +a: Nat
  for +b: Nat
  for +A: Nat
  for +B: Nat
  for h1: {Nat.is_lt(a, A) == True{} : Bool}
  for h2: {Nat.is_lt(b, B) == True{} : Bool}
  {Nat.is_lt(Nat.add(a, b), Nat.add(A, B)) == True{} : Bool}

def lt_add(a, b, A, B, h1, h2):
  match a A:
    case 0n 0n:
      Empty.absurd({Nat.is_lt(b, B) == True{} : Bool}, ft_clash(h1))
    case 0n 1n+q:
      lt_add_l(1n+q, b, B, h2)
    case 1n+p 0n:
      Empty.absurd({Nat.is_lt(Nat.add(1n+p, b), B) == True{} : Bool}, ft_clash(h1))
    case 1n+p 1n+q:
      lt_add(p, b, q, B, h1, h2)

# a < A gives a (k + 1) < A (k + 1).
law lt_mul:
  for +a: Nat
  for +A: Nat
  for +k: Nat
  for h: {Nat.is_lt(a, A) == True{} : Bool}
  {Nat.is_lt(Nat.mul(a, 1n+k), Nat.mul(A, 1n+k)) == True{} : Bool}

def lt_mul(a, A, k, h):
  match a A:
    case 0n 0n:
      Empty.absurd({Nat.is_lt(0n, 0n) == True{} : Bool}, ft_clash(h))
    case 0n 1n+q:
      {==}
    case 1n+p 0n:
      Empty.absurd({Nat.is_lt(Nat.mul(1n+p, 1n+k), 0n) == True{} : Bool}, ft_clash(h))
    case 1n+p 1n+q:
      lt_add_both(1n+k, Nat.mul(p, 1n+k), Nat.mul(q, 1n+k), lt_mul(p, q, k, h))

# a < A and 0 < k give a k < A k.
law lt_mul_pos:
  for +a: Nat
  for +A: Nat
  for +k: Nat
  for h: {Nat.is_lt(a, A) == True{} : Bool}
  for pos: {Nat.is_lt(0n, k) == True{} : Bool}
  {Nat.is_lt(Nat.mul(a, k), Nat.mul(A, k)) == True{} : Bool}

def lt_mul_pos(a, A, k, h, pos):
  match k:
    case 0n:
      Empty.absurd({Nat.is_lt(Nat.mul(a, 0n), Nat.mul(A, 0n)) == True{} : Bool}, ft_clash(pos))
    case 1n+q:
      lt_mul(a, A, q, h)

# A bound may be replaced by an equal one.
law lt_eq:
  for +a: Nat
  for +b: Nat
  for +c: Nat
  for h: {Nat.is_lt(a, b) == True{} : Bool}
  for e: {b == c : Nat}
  {Nat.is_lt(a, c) == True{} : Bool}

def lt_eq(a, b, c, h, e):
  %e : {Nat.is_lt(a, _) == True{} : Bool}
  h

law lt_zero_false:
  for +a: Nat
  for h: {Nat.is_lt(a, 0n) == True{} : Bool}
  {False{} == True{} : Bool}

def lt_zero_false(a, h):
  match a:
    case 0n:
      h
    case 1n+p:
      h
