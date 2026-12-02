# Algebra of a finite row interval. Every equality is over real addition
# (or any commutative additive group with the supplied laws).
import Base
import ./Prelude.bend as P
import ./SequenceOrder.bend as O

def interval(~R: Data, ~add: R -> R -> R, ~zero: R, ~row: @+i: Nat -> R,
             +start: Nat, +count: Nat) -> R:
  match count:
    case 0n: zero
    case 1n+p: add(interval(~R, ~add, ~zero, ~row, start, p), row(Nat.add(p, start)))

law join:
  for ~R: Data
  for ~add: R -> R -> R
  for ~zero: R
  for ~row: @+i: Nat -> R
  for ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x,y),z) == add(x,add(y,z)) : R}
  for unit: @x: R -> {add(x,zero) == x : R}
  for +start: Nat
  for +count: Nat
  {add(P.sum(~R,~add,~zero,~row,start), interval(~R,~add,~zero,~row,start,count)) ==
   P.sum(~R,~add,~zero,~row,Nat.add(count,start)) : R}

def join(R,add,zero,row,assoc,unit,start,count):
  match count:
    case 0n: unit(P.sum(~R,~add,~zero,~row,start))
    case 1n+p:
      +a = P.sum(~R,~add,~zero,~row,start)
      +b = interval(~R,~add,~zero,~row,start,p)
      +x = row(Nat.add(p,start))
      +ab = P.sum(~R,~add,~zero,~row,Nat.add(p,start))
      Equal.trans(R, add(a,add(b,x)), add(add(a,b),x), add(ab,x),
                  Equal.sym(R, add(add(a,b),x), add(a,add(b,x)), assoc(a,b,x)),
                  Equal.cong(R,R, v => add(v,x), add(a,b), ab, join(~R,~add,~zero,~row,~assoc,unit,start,p)))

def undo(~R: Data, ~add: R -> R -> R, ~neg: R -> R, ~zero: R,
         assoc: @x: R -> @y: R -> @z: R -> {add(add(x,y),z) == add(x,add(y,z)) : R},
         left_unit: @x: R -> {add(zero,x) == x : R},
         left_inv: @x: R -> {add(neg(x),x) == zero : R}, +x: R, +y: R) ->
    {add(neg(x),add(x,y)) == y : R}:
  grouped = Equal.sym(R, add(add(neg(x),x),y), add(neg(x),add(x,y)), assoc(neg(x),x,y))
  cancel = Equal.cong(R,R, v => add(v,y), add(neg(x),x), zero, left_inv(x))
  Equal.trans(R, add(neg(x),add(x,y)), add(add(neg(x),x),y), y, grouped,
              Equal.trans(R, add(add(neg(x),x),y), add(zero,y), y, cancel, left_unit(y)))

def difference(~R: Data, ~add: R -> R -> R, ~neg: R -> R, ~zero: R, ~row: @+i: Nat -> R,
               ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x,y),z) == add(x,add(y,z)) : R},
               unit: @x: R -> {add(x,zero) == x : R},
               left_unit: @x: R -> {add(zero,x) == x : R},
               left_inv: @x: R -> {add(neg(x),x) == zero : R},
               +start: Nat, +count: Nat) ->
    {add(neg(P.sum(~R,~add,~zero,~row,start)), P.sum(~R,~add,~zero,~row,Nat.add(count,start))) ==
     interval(~R,~add,~zero,~row,start,count) : R}:
  +a = P.sum(~R,~add,~zero,~row,start)
  +b = interval(~R,~add,~zero,~row,start,count)
  +whole = P.sum(~R,~add,~zero,~row,Nat.add(count,start))
  j = join(~R,~add,~zero,~row,~assoc,unit,start,count)
  expand = Equal.cong(R,R, v => add(neg(a),v), whole, add(a,b), Equal.sym(R, add(a,b), whole, j))
  Equal.trans(R, add(neg(a),whole), add(neg(a),add(a,b)), b, expand,
              undo(~R,~add,~neg,~zero,assoc,left_unit,left_inv,a,b))

def empty_count(+lo: Nat, +hi: Nat, h: O.Le(hi,lo)) -> {Nat.sub(hi,lo) == 0n : Nat}:
  match lo hi:
    case _ 0n: {==}
    case 0n 1n+p: O.absurd({Nat.sub(1n+p,0n) == 0n : Nat},h)
    case 1n+p 1n+q: empty_count(p,q,h)

def restore(+lo: Nat, +hi: Nat, h: O.Le(lo,hi)) -> {Nat.add(Nat.sub(hi,lo),lo) == hi : Nat}:
  match lo hi:
    case 0n 0n: {==}
    case 0n 1n+q: O.plus_zero(1n+q)
    case 1n+p 0n: O.absurd({Nat.add(Nat.sub(0n,1n+p),1n+p) == 0n : Nat},h)
    case 1n+p 1n+q:
      +k = Nat.sub(q,p)
      e = Equal.cong(Nat,Nat,i => 1n+i,Nat.add(k,p),q,restore(p,q,h))
      Equal.trans(Nat,Nat.add(k,1n+p),1n+Nat.add(k,p),1n+q,O.plus_succ(k,p),e)

def empty_slice(~R: Data, ~add: R -> R -> R, ~z: R, ~row: @+i: Nat -> R,
                +lo: Nat, +hi: Nat, h: O.Le(hi,lo)) ->
    {interval(~R,~add,~z,~row,lo,Nat.sub(hi,lo)) == z : R}:
  Equal.cong(Nat,R,k => interval(~R,~add,~z,~row,lo,k),Nat.sub(hi,lo),0n,empty_count(lo,hi,h))

def slice_prefixes(~R: Data, ~add: R -> R -> R, ~neg: R -> R, ~z: R, ~row: @+i: Nat -> R,
                   ~assoc: @x: R -> @y: R -> @w: R -> {add(add(x,y),w) == add(x,add(y,w)) : R},
                   unit: @x:R -> {add(x,z) == x : R}, left_unit: @x:R -> {add(z,x) == x : R},
                   left_inv: @x:R -> {add(neg(x),x) == z : R},
                   +lo: Nat, +hi: Nat, h: O.Le(lo,hi)) ->
    {interval(~R,~add,~z,~row,lo,Nat.sub(hi,lo)) ==
     add(neg(P.sum(~R,~add,~z,~row,lo)),P.sum(~R,~add,~z,~row,hi)) : R}:
  +k = Nat.sub(hi,lo)
  +end = Nat.add(k,lo)
  +a = P.sum(~R,~add,~z,~row,lo)
  +b = P.sum(~R,~add,~z,~row,end)
  +c = P.sum(~R,~add,~z,~row,hi)
  +v = interval(~R,~add,~z,~row,lo,k)
  d = difference(~R,~add,~neg,~z,~row,~assoc,unit,left_unit,left_inv,lo,k)
  end_eq = Equal.cong(Nat,R,j => add(neg(a),P.sum(~R,~add,~z,~row,j)),end,hi,restore(lo,hi,h))
  Equal.trans(R,v,add(neg(a),b),add(neg(a),c),Equal.sym(R,add(neg(a),b),v,d),end_eq)
