# A pure straight-line Python function. Bind extends the local environment for
# the remainder of the block. Local{0} is the latest preceding assignment.
import Base
import ./SourceKernel.bend as K
import ./PythonTensor.bend as PT

type Expr is Data:
  Matrix{id: Nat}
  Vector{id: Nat}
  Local{back: Nat}
  Plus{a: Expr, b: Expr}
  Times{a: Expr, b: Expr}
  Minus{x: Expr}

type Block is Data:
  Bind{value: Expr, rest: Block}
  Return{value: Expr}

def available(e: Expr, +depth: Nat) -> Bool:
  match e:
    case Matrix{id}: True{}
    case Vector{id}: True{}
    case Local{k}: Nat.is_lt(k,depth)
    case Plus{a,b}: Bool.and(available(a,depth),available(b,depth))
    case Times{a,b}: Bool.and(available(a,depth),available(b,depth))
    case Minus{x}: available(x,depth)

def scoped(b: Block, +depth: Nat) -> Bool:
  match b:
    case Return{e}: available(e,depth)
    case Bind{e,rest}: Bool.and(available(e,depth),scoped(rest,1n+depth))

# The Local scope check is exactly the test that runtime environment lookup
# succeeds. Both evaluators extend their stack by one at every Bind.
def local_exists(~R: Data, +env: +List<R>, +k: Nat) ->
    {Maybe.is_some(&2,R,List.get(&2,R,env,k)) == Nat.is_lt(k,List.length(&2,R,env)) : Bool}:
  match env k:
    case Nil{} 0n: {==}
    case Nil{} 1n+p: {==}
    case Con{a,rest} 0n: {==}
    case Con{a,rest} 1n+p: local_exists(~R,rest,p)

# A total lookup. Every certified block proves scoped(block,0), so an empty
# environment is unreachable for a Local node on its actual evaluation path.
def binding(env: +List<PT.Expr>, k: Nat) -> PT.Expr:
  match env k:
    case Nil{} _: PT.Matrix{0n}
    case Con{a,rest} 0n: a
    case Con{a,rest} 1n+p: binding(rest,p)

# Expansion substitutes *syntax* and feeds the result to the expression compiler.
def substitute(e: Expr, +env: +List<PT.Expr>) -> PT.Expr:
  match e:
    case Matrix{id}: PT.Matrix{id}
    case Vector{id}: PT.Vector{id}
    case Local{k}: binding(env,k)
    case Plus{a,b}: PT.Plus{substitute(a,env),substitute(b,env)}
    case Times{a,b}: PT.Times{substitute(a,env),substitute(b,env)}
    case Minus{x}: PT.Minus{substitute(x,env)}

def expand_from(b: Block, +env: +List<PT.Expr>) -> PT.Expr:
  match b:
    case Return{e}: substitute(e,env)
    case Bind{e,rest}: expand_from(rest,substitute(e,env) <> env)

def expand(b: Block) -> PT.Expr:
  expand_from(b,[])

# Operational semantics stores *values*. Each RHS sees the prior environment,
# including any older binding of the assignment target.
def eval(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R,
         ~t: Nat -> +List<Nat> -> R, e: Expr, +env: +List<R>, +row: Nat, +col: Nat) -> R:
  match e:
    case Matrix{id}: t(id,[row,col])
    case Vector{id}: t(id,[col])
    case Local{k}: Maybe.default(&2,R,List.get(&2,R,env,k),t(0n,[row,col]))
    case Plus{a,b}: add(eval(~R,~add,~mul,~neg,~t,a,env,row,col),eval(~R,~add,~mul,~neg,~t,b,env,row,col))
    case Times{a,b}: mul(eval(~R,~add,~mul,~neg,~t,a,env,row,col),eval(~R,~add,~mul,~neg,~t,b,env,row,col))
    case Minus{x}: neg(eval(~R,~add,~mul,~neg,~t,x,env,row,col))

def run(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R,
        ~t: Nat -> +List<Nat> -> R, b: Block, +env: +List<R>, +row: Nat, +col: Nat) -> R:
  match b:
    case Return{e}: eval(~R,~add,~mul,~neg,~t,e,env,row,col)
    case Bind{e,rest}: run(~R,~add,~mul,~neg,~t,rest,eval(~R,~add,~mul,~neg,~t,e,env,row,col) <> env,row,col)

def meaning(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R,
            ~t: Nat -> +List<Nat> -> R, b: Block, +row: Nat, +col: Nat) -> R:
  run(~R,~add,~mul,~neg,~t,b,[],row,col)

# Interpret the environment of source expressions in the arbitrary input model.
def values(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R,
           ~t: Nat -> +List<Nat> -> R, env: +List<PT.Expr>, +row: Nat, +col: Nat) -> +List<R>:
  match env:
    case Nil{}: []
    case Con{a,rest}: PT.denote(~R,~add,~mul,~neg,~t,a,row,col) <> values(~R,~add,~mul,~neg,~t,rest,row,col)

def lookup_ok(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R,
              ~t: Nat -> +List<Nat> -> R, +env: +List<PT.Expr>, +k: Nat, +row: Nat, +col: Nat) ->
    {PT.denote(~R,~add,~mul,~neg,~t,binding(env,k),row,col) ==
     Maybe.default(&2,R,List.get(&2,R,values(~R,~add,~mul,~neg,~t,env,row,col),k),t(0n,[row,col])) : R}:
  match env k:
    case Nil{} _: {==}
    case Con{a,rest} 0n: {==}
    case Con{a,rest} 1n+p: lookup_ok(~R,~add,~mul,~neg,~t,rest,p,row,col)

def substitute_ok(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R,
                  ~t: Nat -> +List<Nat> -> R, +e: Expr, +env: +List<PT.Expr>, +row: Nat, +col: Nat) ->
    {PT.denote(~R,~add,~mul,~neg,~t,substitute(e,env),row,col) ==
     eval(~R,~add,~mul,~neg,~t,e,values(~R,~add,~mul,~neg,~t,env,row,col),row,col) : R}:
  match e:
    case Matrix{id}: {==}
    case Vector{id}: {==}
    case Local{k}: lookup_ok(~R,~add,~mul,~neg,~t,env,k,row,col)
    case Plus{a,b}:
      +vs = values(~R,~add,~mul,~neg,~t,env,row,col)
      PT.cong2(~R,~add,PT.denote(~R,~add,~mul,~neg,~t,substitute(a,env),row,col),
               PT.denote(~R,~add,~mul,~neg,~t,substitute(b,env),row,col),
               eval(~R,~add,~mul,~neg,~t,a,vs,row,col),eval(~R,~add,~mul,~neg,~t,b,vs,row,col),
               substitute_ok(~R,~add,~mul,~neg,~t,a,env,row,col),substitute_ok(~R,~add,~mul,~neg,~t,b,env,row,col))
    case Times{a,b}:
      +vs = values(~R,~add,~mul,~neg,~t,env,row,col)
      PT.cong2(~R,~mul,PT.denote(~R,~add,~mul,~neg,~t,substitute(a,env),row,col),
               PT.denote(~R,~add,~mul,~neg,~t,substitute(b,env),row,col),
               eval(~R,~add,~mul,~neg,~t,a,vs,row,col),eval(~R,~add,~mul,~neg,~t,b,vs,row,col),
               substitute_ok(~R,~add,~mul,~neg,~t,a,env,row,col),substitute_ok(~R,~add,~mul,~neg,~t,b,env,row,col))
    case Minus{x}:
      +vs = values(~R,~add,~mul,~neg,~t,env,row,col)
      Equal.cong(R,R,neg,PT.denote(~R,~add,~mul,~neg,~t,substitute(x,env),row,col),
                 eval(~R,~add,~mul,~neg,~t,x,vs,row,col),substitute_ok(~R,~add,~mul,~neg,~t,x,env,row,col))

def expand_ok(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R,
              ~t: Nat -> +List<Nat> -> R, +b: Block, +env: +List<PT.Expr>, +row: Nat, +col: Nat) ->
    {PT.denote(~R,~add,~mul,~neg,~t,expand_from(b,env),row,col) ==
     run(~R,~add,~mul,~neg,~t,b,values(~R,~add,~mul,~neg,~t,env,row,col),row,col) : R}:
  match b:
    case Return{e}: substitute_ok(~R,~add,~mul,~neg,~t,e,env,row,col)
    case Bind{e,rest}:
      +rhs = substitute(e,env)
      +vs = values(~R,~add,~mul,~neg,~t,env,row,col)
      %substitute_ok(~R,~add,~mul,~neg,~t,e,env,row,col) :
        {PT.denote(~R,~add,~mul,~neg,~t,expand_from(rest,rhs <> env),row,col) ==
         run(~R,~add,~mul,~neg,~t,rest,_ <> vs,row,col) : R}
      expand_ok(~R,~add,~mul,~neg,~t,rest,rhs <> env,row,col)

def sound(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R,
          ~t: Nat -> +List<Nat> -> R, +b: Block, +row: Nat, +col: Nat) ->
    {PT.denote(~R,~add,~mul,~neg,~t,expand(b),row,col) == meaning(~R,~add,~mul,~neg,~t,b,row,col) : R}:
  expand_ok(~R,~add,~mul,~neg,~t,b,[],row,col)

# The end-to-end entry point, composing local binding elimination and tensor
# lowering. PythonKernelBridge embeds this result into the general flat IR.
def compile(b: Block, rows: Nat, cols: Nat) -> K.Defs:
  PT.compile(expand(b),Nat.is_eq(rows,1n),Nat.is_eq(cols,1n))

def compile_sound(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R,
                  ~t: Nat -> +List<Nat> -> R,
                  +b: Block, +rows: Nat, +cols: Nat, +row: Nat, +col: Nat,
                  hr: {Nat.is_lt(row,rows) == True{} : Bool}, hc: {Nat.is_lt(col,cols) == True{} : Bool}) ->
    {K.value(~R,~add,~mul,~neg,~t,compile(b,rows,cols),[row,col]) ==
     meaning(~R,~add,~mul,~neg,~t,b,row,col) : R}:
  Equal.trans(R,
    K.value(~R,~add,~mul,~neg,~t,compile(b,rows,cols),[row,col]),
    PT.denote(~R,~add,~mul,~neg,~t,expand(b),row,col),
    meaning(~R,~add,~mul,~neg,~t,b,row,col),
    PT.sound(~R,~add,~mul,~neg,~t,expand(b),rows,cols,row,col,hr,hc),
    sound(~R,~add,~mul,~neg,~t,b,row,col))
