# A witness prefix records initiation and every preservation obligation.
# Symbols represent normalized tensor expressions. Their tags and argument
# trees in the generated problem are shared across both sides.
import Base

type Term is Data:
  Empty{}
  Op{tag: Nat, args: Term}
  Time{t: Nat}
  Size{size: Nat}
  Pair{left: Term, right: Term}

def pair_eq(+a: Term, +b: Term, +c: Term, +d: Term,
            ab: {a == b : Term}, cd: {c == d : Term}) ->
    {Pair{a, c} == Pair{b, d} : Term}:
  left = Equal.cong(Term, Term, x => Pair{x, c}, a, b, ab)
  right = Equal.cong(Term, Term, x => Pair{b, x}, c, d, cd)
  Equal.trans(Term, Pair{a, c}, Pair{b, c}, Pair{b, d}, left, right)

# An entry, each aligned transition, and an exit may have different numbers
# of obligations. Each vector records one side of all the equalities for that
# phase. The symbolic executor constructs these vectors from the product.
def cutpoints(~advance: @+size: Nat -> @+t: Nat -> Term, +entry: Term,
              +size: Nat, +cuts: Nat) -> Term:
  match cuts:
    case 0n: entry
    case 1n+p: Pair{cutpoints(~advance, entry, size, p), advance(size, p)}

def cutpoints_eq(~f: @+size: Nat -> @+t: Nat -> Term, ~g: @+size: Nat -> @+t: Nat -> Term,
                 ~step: @+size: Nat -> @+t: Nat -> {f(size, t) == g(size, t) : Term},
                 +a: Term, +b: Term, +base: {a == b : Term}, +size: Nat, +cuts: Nat) ->
    {cutpoints(~f, a, size, cuts) == cutpoints(~g, b, size, cuts) : Term}:
  match cuts:
    case 0n: base
    case 1n+p:
      before = cutpoints_eq(~f, ~g, ~step, a, b, base, size, p)
      pair_eq(cutpoints(~f, a, size, p), cutpoints(~g, b, size, p),
              f(size, p), g(size, p), before, step(size, p))

def product_trace(~advance: @+size: Nat -> @+t: Nat -> Term,
                  ~observe: @+size: Nat -> @+t: Nat -> Term,
                  +entry: Term, +size: Nat, +cuts: Nat) -> Term:
  Pair{cutpoints(~advance, entry, size, cuts), observe(size, cuts)}

def product_eq(~f: @+size: Nat -> @+t: Nat -> Term, ~g: @+size: Nat -> @+t: Nat -> Term,
               ~step: @+size: Nat -> @+t: Nat -> {f(size, t) == g(size, t) : Term},
               ~x: @+size: Nat -> @+t: Nat -> Term, ~y: @+size: Nat -> @+t: Nat -> Term,
               ~exit_ok: @+size: Nat -> @+t: Nat -> {x(size, t) == y(size, t) : Term},
               +a: Term, +b: Term, +base: {a == b : Term}, +size: Nat, +cuts: Nat) ->
    {product_trace(~f, ~x, a, size, cuts) == product_trace(~g, ~y, b, size, cuts) : Term}:
  history = cutpoints_eq(~f, ~g, ~step, a, b, base, size, cuts)
  pair_eq(cutpoints(~f, a, size, cuts), cutpoints(~g, b, size, cuts),
          x(size, cuts), y(size, cuts), history, exit_ok(size, cuts))

# Entry points used by certificates from the append-only verifier.
def prefix(~row: @+t: Nat -> Term, +initial: Term, +n: Nat) -> Term:
  cutpoints(~(+size => +t => row(t)), initial, 0n, n)

def prefix_eq(~f: @+t: Nat -> Term, ~g: @+t: Nat -> Term,
              ~step: @+t: Nat -> {f(t) == g(t) : Term},
              +a: Term, +b: Term, +base: {a == b : Term}, +n: Nat) ->
    {prefix(~f, a, n) == prefix(~g, b, n) : Term}:
  cutpoints_eq(~(+size => +t => f(t)), ~(+size => +t => g(t)),
               ~(+size => +t => step(t)), a, b, base, 0n, n)

# Public histories of rows after a peeled prologue. initial interprets a prefix
# and row interprets one tensor expression. push can use any ordered history
# representation, including a list of concrete batched tensors.
def collect(~H: Data, ~V: Data, ~row: Term -> V, ~push: H -> V -> H,
            ~emit: @+size: Nat -> @+i: Nat -> Term, +size: Nat, +count: Nat, base: H) -> H:
  match count:
    case 0n: base
    case 1n+p: push(collect(~H,~V,~row,~push,~emit,size,p,base),row(emit(size,p)))

def collect_eq(~H: Data, ~V: Data, ~row: Term -> V, ~push: H -> V -> H,
               ~a: @+size: Nat -> @+i: Nat -> Term, ~b: @+size: Nat -> @+i: Nat -> Term,
               ~agree: @+size: Nat -> @+i: Nat -> {a(size,i) == b(size,i) : Term},
               +size: Nat, +count: Nat, +u: H, +v: H, initial: {u == v : H}) ->
    {collect(~H,~V,~row,~push,~a,size,count,u) == collect(~H,~V,~row,~push,~b,size,count,v) : H}:
  match count:
    case 0n: initial
    case 1n+i:
      +before = collect(~H,~V,~row,~push,~a,size,i,u)
      +after = collect(~H,~V,~row,~push,~b,size,i,v)
      +x = a(size,i)
      +y = b(size,i)
      prev = collect_eq(~H,~V,~row,~push,~a,~b,~agree,size,i,u,v,initial)
      lhs = Equal.cong(H,H,h => push(h,row(x)),before,after,prev)
      rhs = Equal.cong(Term,H,e => push(after,row(e)),x,y,agree(size,i))
      Equal.trans(H,push(before,row(x)),push(after,row(x)),push(after,row(y)),lhs,rhs)
