# A state can contain a guard, a program counter and a recursive call stack.
# One left transition is allowed to match a state-dependent finite number of
# right transitions. Fuel counts actual small steps on each side.
import Base

def run(~S: Data, ~step: S -> S, count: Nat, state: S) -> S:
  match count:
    case 0n: state
    case 1n+p: run(~S, ~step, p, step(state))

def split(~S: Data, ~step: S -> S, +prefix: Nat, +suffix: Nat, +state: S) ->
    {run(~S, ~step, Nat.add(prefix,suffix), state) ==
     run(~S, ~step, suffix, run(~S, ~step, prefix, state)) : S}:
  match prefix:
    case 0n: {==}
    case 1n+p: split(~S, ~step, p, suffix, step(state))

def fuel(~A: Data, ~B: Data, ~left: A -> A, ~right: B -> B, ~cost: A -> B -> Nat,
         n: Nat, +a: A, +b: B) -> Nat:
  match n:
    case 0n: 0n
    case 1n+p:
      +k = cost(a,b)
      Nat.add(k, fuel(~A, ~B, ~left, ~right, ~cost, p, left(a), run(~B, ~right, k, b)))

law progress:
  for ~A: Data
  for ~B: Data
  for ~left: A -> A
  for ~right: B -> B
  for ~cost: A -> B -> Nat
  for ~rel: A -> B -> Type
  for ~advance: @+a: A -> @+b: B -> rel(a,b) ->
      rel(left(a), run(~B, ~right, cost(a,b), b))
  for +n: Nat
  for +a: A
  for +b: B
  for h: rel(a,b)
  rel(run(~A, ~left, n, a),
      run(~B, ~right, fuel(~A, ~B, ~left, ~right, ~cost, n, a, b), b))

def progress(A,B,left,right,cost,rel,advance,n,a,b,h):
  match n:
    case 0n: h
    case 1n+p:
      +k = cost(a,b)
      +next = run(~B, ~right, k, b)
      +rest = fuel(~A, ~B, ~left, ~right, ~cost, p, left(a), next)
      %Equal.sym(B, run(~B, ~right, Nat.add(k,rest), b), run(~B, ~right, rest, next),
                 split(~B, ~right, k, rest, b)) : rel(run(~A, ~left, p, left(a)), _)
      progress(~A, ~B, ~left, ~right, ~cost, ~rel, ~advance, p, left(a), next, advance(a,b,h))

# A finite run to a source return supplies a finite fuel witness for the
# candidate and the same output. Candidate steps at or after return can be
# modelled by a self-loop. The exit proof may spend extra steps draining it.
law returns:
  for ~A: Data
  for ~B: Data
  for ~O: Data
  for ~left: A -> A
  for ~right: B -> B
  for ~cost: A -> B -> Nat
  for ~rel: A -> B -> Type
  for ~advance: @+a: A -> @+b: B -> rel(a,b) ->
      rel(left(a), run(~B, ~right, cost(a,b), b))
  for ~outA: A -> Maybe<&2,O>
  for ~outB: B -> Maybe<&2,O>
  for ~tail: A -> B -> Nat
  for finish: @+a: A -> @+b: B -> @+o: O -> rel(a,b) -> {outA(a) == Some{o} : Maybe<&2,O>} ->
      {outB(run(~B, ~right, tail(a,b), b)) == Some{o} : Maybe<&2,O>}
  for +n: Nat
  for +a: A
  for +b: B
  for +o: O
  for h: rel(a,b)
  for returned: {outA(run(~A, ~left, n, a)) == Some{o} : Maybe<&2,O>}
  Exists(Nat, k => {outB(run(~B, ~right, k, b)) == Some{o} : Maybe<&2,O>})

def returns(A,B,O,left,right,cost,rel,advance,outA,outB,tail,finish,n,a,b,o,h,returned):
  +k = fuel(~A, ~B, ~left, ~right, ~cost, n, a, b)
  +endA = run(~A, ~left, n, a)
  +endB = run(~B, ~right, k, b)
  end_rel = progress(~A, ~B, ~left, ~right, ~cost, ~rel, ~advance, n, a, b, h)
  +extra = tail(endA,endB)
  aligned = finish(endA,endB,o,end_rel,returned)
  (Nat.add(k,extra), Equal.trans(Maybe<&2,O>, outB(run(~B, ~right, Nat.add(k,extra), b)),
      outB(run(~B, ~right, extra, endB)), Some{o},
      Equal.cong(B, Maybe<&2,O>, s => outB(s), run(~B, ~right, Nat.add(k,extra), b),
                 run(~B, ~right, extra, endB), split(~B, ~right, k, extra, b)), aligned))

# A backend may specialize a guarded step into fixed-size groups followed by
# a tail. Terminal states retain their result when stepped again.
def groups(~S: Data, ~step: S -> S, blocks: Nat, +width: Nat, state: S) -> S:
  match blocks:
    case 0n: state
    case 1n+p: groups(~S,~step,p,width,run(~S,~step,width,state))

def grouped(~S: Data, ~step: S -> S, +blocks: Nat, +width: Nat, +state: S) ->
    {run(~S,~step,Nat.mul(blocks,width),state) == groups(~S,~step,blocks,width,state) : S}:
  match blocks:
    case 0n: {==}
    case 1n+p:
      +next = run(~S,~step,width,state)
      +rest = Nat.mul(p,width)
      Equal.trans(S,run(~S,~step,Nat.add(width,rest),state),run(~S,~step,rest,next),
                  groups(~S,~step,p,width,next),split(~S,~step,width,rest,state),
                  grouped(~S,~step,p,width,next))

law guarded_unroll:
  for ~S: Data
  for ~step: S -> S
  for +blocks: Nat
  for +width: Nat
  for +tail: Nat
  for +state: S
  {run(~S,~step,Nat.add(Nat.mul(blocks,width),tail),state) ==
   run(~S,~step,tail,groups(~S,~step,blocks,width,state)) : S}

def guarded_unroll(S,step,blocks,width,tail,state):
  +n = Nat.mul(blocks,width)
  +a = run(~S,~step,n,state)
  +b = groups(~S,~step,blocks,width,state)
  Equal.trans(S,run(~S,~step,Nat.add(n,tail),state),run(~S,~step,tail,a),run(~S,~step,tail,b),
              split(~S,~step,n,tail,state),
              Equal.cong(S,S,s => run(~S,~step,tail,s),a,b,grouped(~S,~step,blocks,width,state)))
