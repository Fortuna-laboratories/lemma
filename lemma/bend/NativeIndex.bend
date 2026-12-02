# Interval bounds for the integer address expressions recovered from CUDA.
import Base
import ./SequenceOrder.bend as O

def plus(+a: Nat, +maxa: Nat, +b: Nat, +maxb: Nat, pa: O.Le(a, maxa), pb: O.Le(b, maxb)) ->
    O.Le(Nat.add(a,b), Nat.add(maxa,maxb)):
  match a maxa:
    case 0n _: O.weaken_by(maxa, b, maxb, pb)
    case 1n+p 0n: O.absurd(O.Le(1n+Nat.add(p,b), maxb), pa)
    case 1n+p 1n+q: plus(p, q, b, maxb, pa, pb)

def times(+a: Nat, +maxa: Nat, +b: Nat, +maxb: Nat, pa: O.Le(a, maxa), +pb: O.Le(b, maxb)) ->
    O.Le(Nat.mul(a,b), Nat.mul(maxa,maxb)):
  match a maxa:
    case 0n _: O.zero_le(Nat.mul(maxa,maxb))
    case 1n+p 0n: O.absurd(O.Le(Nat.mul(1n+p,b), 0n), pa)
    case 1n+p 1n+q:
      plus(b, maxb, Nat.mul(p,b), Nat.mul(q,maxb), pb, times(p, q, b, maxb, pa, pb))

def quotient(n: Nat, m: Nat, d: Nat, r: Nat) -> Nat:
  Pair.fst(Nat, Nat, Nat.divmod.go(n, m, d, r))

def quotient_grows(+n: Nat, +m: Nat, +d: Nat, +r: Nat) -> O.Le(d, quotient(n,m,d,r)):
  match n m:
    case 0n _: O.refl(d)
    case 1n+p 0n:
      O.trans(d, 1n+d, quotient(p,r,1n+d,0n), O.weaken(d,d,O.refl(d)), quotient_grows(p,r,1n+d,0n))
    case 1n+p 1n+q: quotient_grows(p,q,d,1n+r)

def quotient_le(+a: Nat, +b: Nat, +m: Nat, +d: Nat, +r: Nat, bound: O.Le(a,b)) ->
    O.Le(quotient(a,m,d,r), quotient(b,m,d,r)):
  match a b m:
    case 0n _ _: quotient_grows(b,m,d,r)
    case 1n+p 0n _: O.absurd(O.Le(quotient(1n+p,m,d,r), d), bound)
    case 1n+p 1n+q 0n: quotient_le(p,q,r,1n+d,0n,bound)
    case 1n+p 1n+q 1n+k: quotient_le(p,q,k,d,1n+r,bound)

def divide(+a: Nat, +b: Nat, +k: Nat, bound: O.Le(a,b)) -> O.Le(Nat.div(a,1n+k), Nat.div(b,1n+k)):
  quotient_le(a,b,k,0n,0n,bound)

def remainder(n: Nat, m: Nat, d: Nat, r: Nat) -> Nat:
  Pair.snd(Nat, Nat, Nat.divmod.go(n, m, d, r))

def remainder_bound(+n: Nat, +m: Nat, +d: Nat, +r: Nat) ->
    O.Le(remainder(n,m,d,r), Nat.add(m,r)):
  match n m:
    case 0n _: O.weaken_by(m, r, r, O.refl(r))
    case 1n+p 0n:
      %O.plus_zero(r) : O.Le(remainder(p,r,1n+d,0n), _)
      remainder_bound(p,r,1n+d,0n)
    case 1n+p 1n+q:
      %O.plus_succ(q,r) : O.Le(remainder(p,q,d,1n+r), _)
      remainder_bound(p,q,d,1n+r)

def modulo(+n: Nat, +k: Nat) -> O.Le(Nat.mod(n,1n+k), k):
  %O.plus_zero(k) : O.Le(Nat.mod(n,1n+k), _)
  remainder_bound(n,k,0n,0n)

def before_wrap(+n: Nat, +m: Nat, +d: Nat, +r: Nat, p: O.Le(n,m)) ->
    {remainder(n,m,d,r) == Nat.add(n,r) : Nat}:
  match n m:
    case 0n _: {==}
    case 1n+i 0n: O.absurd({remainder(1n+i,0n,d,r) == Nat.add(1n+i,r) : Nat}, p)
    case 1n+i 1n+j:
      Equal.trans(Nat, remainder(i,j,d,1n+r), Nat.add(i,1n+r), 1n+Nat.add(i,r),
                  before_wrap(i,j,d,1n+r,p), O.plus_succ(i,r))

def modulo_small(+n: Nat, +high: Nat, +k: Nat, +p: O.Le(n,high), q: O.Le(high,k)) ->
    O.Le(Nat.mod(n,1n+k), high):
  eq = Equal.trans(Nat, Nat.mod(n,1n+k), Nat.add(n,0n), n, before_wrap(n,k,0n,0n,O.trans(n,high,k,p,q)), O.plus_zero(n))
  %Equal.sym(Nat,Nat.mod(n,1n+k),n,eq) : O.Le(_,high)
  p
