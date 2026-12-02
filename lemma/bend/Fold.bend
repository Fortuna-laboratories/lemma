# A counted loop applies its body to the current state and index.
import Base

def run(~S: Data, ~step: @+i: Nat -> S -> S, count: Nat, +start: Nat, state: S) -> S:
  match count:
    case 0n: state
    case 1n+p: run(~S, ~step, p, 1n+start, step(start, state))

# Advance an index by exactly k successors. Recursing on k also works when the
# index is symbolic and the peel count is the small constant in a certificate.
def shift(k: Nat, i: Nat) -> Nat:
  match k:
    case 0n: i
    case 1n+p: shift(p, 1n+i)

law split:
  for ~S: Data
  for ~step: @+i: Nat -> S -> S
  for +peel: Nat
  for +rest: Nat
  for +start: Nat
  for +state: S
  {run(~S, ~step, Nat.add(peel, rest), start, state) ==
   run(~S, ~step, rest, shift(peel, start), run(~S, ~step, peel, start, state)) : S}

def split(S, step, peel, rest, start, state):
  match peel:
    case 0n: {==}
    case 1n+p: split(~S, ~step, p, rest, 1n+start, step(start, state))

# A relation may depend on the synchronization index and on different state
# types. Its proof can describe cached or otherwise private intermediate data.
law simulate:
  for ~A: Data
  for ~B: Data
  for ~left: @+i: Nat -> A -> A
  for ~right: @+i: Nat -> B -> B
  for ~inv: @+i: Nat -> A -> B -> Type
  for ~preserve: @+i: Nat -> @+a: A -> @+b: B -> inv(i,a,b) ->
      inv(1n+i, left(i,a), right(i,b))
  for +count: Nat
  for +i: Nat
  for +a: A
  for +b: B
  for h: inv(i,a,b)
  inv(shift(count,i), run(~A, ~left, count, i, a), run(~B, ~right, count, i, b))

def simulate(A, B, left, right, inv, preserve, count, i, a, b, h):
  match count:
    case 0n: h
    case 1n+p:
      simulate(~A, ~B, ~left, ~right, ~inv, ~preserve, p, 1n+i,
               left(i,a), right(i,b), preserve(i,a,b,h))

law same_observation:
  for ~A: Data
  for ~B: Data
  for ~O: Data
  for ~left: @+i: Nat -> A -> A
  for ~right: @+i: Nat -> B -> B
  for ~inv: @+i: Nat -> A -> B -> Type
  for ~preserve: @+i: Nat -> @+a: A -> @+b: B -> inv(i,a,b) ->
      inv(1n+i, left(i,a), right(i,b))
  for ~obsA: A -> O
  for ~obsB: B -> O
  for ~exit_ok: @+i: Nat -> @+a: A -> @+b: B -> inv(i,a,b) -> {obsA(a) == obsB(b) : O}
  for +count: Nat
  for +i: Nat
  for +a: A
  for +b: B
  for h: inv(i,a,b)
  {obsA(run(~A, ~left, count, i, a)) == obsB(run(~B, ~right, count, i, b)) : O}

def same_observation(A, B, O, left, right, inv, preserve, obsA, obsB, exit_ok, count, i, a, b, h):
  exit_ok(shift(count,i), run(~A, ~left, count, i, a), run(~B, ~right, count, i, b),
          simulate(~A, ~B, ~left, ~right, ~inv, ~preserve, count, i, a, b, h))

# Natural trip count for a unit-stride range with signed affine stop.
# Subtracting a negative offset from N saturates only after all endpoint
# arithmetic has been combined. This gives max(0, stop-start).
def pred(i: Nat) -> Nat:
  match i:
    case 0n: 0n
    case 1n+p: p

def drop(k: Nat, i: Nat) -> Nat:
  match k:
    case 0n: i
    case 1n+p: drop(p, pred(i))

def trips(+start: Nat, +plus: Nat, +minus: Nat, n: Nat) -> Nat:
  drop(start, drop(minus, Nat.add(plus, n)))

# Signed affine range syntax. Integer p-m is represented without saturating
# intermediate subtractions. Only a final range length is clipped to zero.
type Signed is Data:
  Diff{positive: Nat, negative: Nat}

type Endpoint is Data:
  Length{}
  Literal{value: Signed}
  Plus{a: Endpoint, b: Endpoint, right_first: Bool}
  Minus{a: Endpoint, b: Endpoint}

def plus(a: Signed, b: Signed) -> Signed:
  match a b:
    case Diff{p,m} Diff{q,k}: Diff{Nat.add(p,q), Nat.add(m,k)}

def minus(a: Signed, b: Signed) -> Signed:
  match a b:
    case Diff{p,m} Diff{q,k}: Diff{Nat.add(k,p), Nat.add(q,m)}

def add_in_order(flag: Bool, a: Signed, b: Signed) -> Signed:
  match flag:
    case False{}: plus(a,b)
    case True{}: plus(b,a)

def endpoint(e: Endpoint, +n: Nat) -> Signed:
  match e:
    case Length{}: Diff{n,0n}
    case Literal{x}: x
    case Plus{a,b,flag}: add_in_order(flag,endpoint(a,n),endpoint(b,n))
    case Minus{a,b}: minus(endpoint(a,n),endpoint(b,n))

def clipped(s: Signed) -> Nat:
  match s:
    case Diff{p,m}: drop(m,p)

def range_count(lo: Endpoint, hi: Endpoint, +n: Nat) -> Nat:
  clipped(minus(endpoint(hi,n),endpoint(lo,n)))
