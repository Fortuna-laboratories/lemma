# A pure Python return expression over real tensors. Matrix inputs have shape
# [rows, cols], vector inputs [cols]. Broadcasting evaluates a vector at its
# column in every row. Input IDs refer to the guarded Python argument bindings.
import Base
import ./SourceKernel.bend as K

type Expr is Data:
  Matrix{id: Nat}
  Vector{id: Nat}
  Plus{a: Expr, b: Expr}
  Times{a: Expr, b: Expr}
  Minus{x: Expr}

def is_matrix(e: Expr) -> Bool:
  match e:
    case Matrix{id}: True{}
    case Vector{id}: False{}
    case Plus{a,b}: Bool.or(is_matrix(a), is_matrix(b))
    case Times{a,b}: Bool.or(is_matrix(a), is_matrix(b))
    case Minus{x}: is_matrix(x)

def shape(e: Expr, +rows: Nat, +cols: Nat) -> +List<Nat>:
  Bool.pick(+List<Nat>, is_matrix(e), [rows,cols], [cols])

# Source semantics, independent of the IR, its index expressions and its evaluator.
def denote(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R,
           ~t: Nat -> +List<Nat> -> R, e: Expr, +row: Nat, +col: Nat) -> R:
  match e:
    case Matrix{id}: t(id, [row,col])
    case Vector{id}: t(id, [col])
    case Plus{a,b}: add(denote(~R,~add,~mul,~neg,~t,a,row,col), denote(~R,~add,~mul,~neg,~t,b,row,col))
    case Times{a,b}: mul(denote(~R,~add,~mul,~neg,~t,a,row,col), denote(~R,~add,~mul,~neg,~t,b,row,col))
    case Minus{x}: neg(denote(~R,~add,~mul,~neg,~t,x,row,col))

# Singleton dimensions use the canonical IR index zero.
def axis(unit: Bool, k: Nat) -> K.IExp:
  Bool.pick(K.IExp, unit, K.IZero{}, K.IVar{k})

def lower(e: Expr, +ru: Bool, +cu: Bool) -> K.Exp:
  match e:
    case Matrix{id}: K.Input{id, K.ICons{axis(ru,0n), K.ICons{axis(cu,1n), K.INil{}}}}
    case Vector{id}: K.Input{id, K.ICons{axis(cu,1n), K.INil{}}}
    case Plus{a,b}: K.Add{lower(a,ru,cu), lower(b,ru,cu)}
    case Times{a,b}: K.Mul{lower(a,ru,cu), lower(b,ru,cu)}
    case Minus{x}: K.Neg{lower(x,ru,cu)}

def compile(e: Expr, ru: Bool, cu: Bool) -> K.Defs:
  K.One{lower(e,ru,cu)}

# On a valid coordinate, a singleton axis always selects that coordinate.
def below_one(+i: Nat, h: {Nat.is_lt(i,1n) == True{} : Bool}) -> {0n == i : Nat}:
  match i:
    case 0n: {==}
    case 1n: Empty.absurd({0n == 1n : Nat}, %Equal.sym(Bool,False{},True{},h) : Bool.pick(Type,_,Unit,Empty); Unit{})
    case 2n+k: Empty.absurd({0n == 2n+k : Nat}, %Equal.sym(Bool,False{},True{},h) : Bool.pick(Type,_,Unit,Empty); Unit{})

def axis_ok(+extent: Nat, +k: Nat, +at: +List<Nat>,
            h: {Nat.is_lt(K.get(at,k),extent) == True{} : Bool}) ->
    {K.index(axis(Nat.is_eq(extent,1n),k),at) == K.get(at,k) : Nat}:
  match extent:
    case 0n: {==}
    case 1n: below_one(K.get(at,k),h)
    case 2n+p: {==}

def cong2(~R: Data, ~op: R -> R -> R, +a: R, +b: R, +c: R, +d: R,
          h: {a == c : R}, k: {b == d : R}) -> {op(a,b) == op(c,d) : R}:
  %k : {op(a,b) == op(c,_) : R}
  Equal.cong(R,R,x => op(x,b),a,c,h)

# A compiler theorem over all expressions, interpretations of real arithmetic,
# tensor contents, dimensions and valid matrix output coordinates.
def sound(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R,
          ~t: Nat -> +List<Nat> -> R,
          +e: Expr, +rows: Nat, +cols: Nat, +row: Nat, +col: Nat,
          +hr: {Nat.is_lt(row,rows) == True{} : Bool}, +hc: {Nat.is_lt(col,cols) == True{} : Bool}) ->
    {K.value(~R,~add,~mul,~neg,~t,compile(e,Nat.is_eq(rows,1n),Nat.is_eq(cols,1n)),[row,col]) ==
     denote(~R,~add,~mul,~neg,~t,e,row,col) : R}:
  match e:
    case Matrix{id}:
      +r = K.index(axis(Nat.is_eq(rows,1n),0n),[row,col])
      +s = K.index(axis(Nat.is_eq(cols,1n),1n),[row,col])
      %axis_ok(cols,1n,[row,col],hc) : {t(id,[r,s]) == t(id,[row,_]) : R}
      Equal.cong(Nat,R,x => t(id,[x,s]),r,row,axis_ok(rows,0n,[row,col],hr))
    case Vector{id}:
      s = K.index(axis(Nat.is_eq(cols,1n),1n),[row,col])
      Equal.cong(Nat,R,x => t(id,[x]),s,col,axis_ok(cols,1n,[row,col],hc))
    case Plus{a,b}:
      +va = K.value(~R,~add,~mul,~neg,~t,compile(a,Nat.is_eq(rows,1n),Nat.is_eq(cols,1n)),[row,col])
      +sa = denote(~R,~add,~mul,~neg,~t,a,row,col)
      +vb = K.value(~R,~add,~mul,~neg,~t,compile(b,Nat.is_eq(rows,1n),Nat.is_eq(cols,1n)),[row,col])
      +sb = denote(~R,~add,~mul,~neg,~t,b,row,col)
      cong2(~R,~add,va,vb,sa,sb,
            sound(~R,~add,~mul,~neg,~t,a,rows,cols,row,col,hr,hc),
            sound(~R,~add,~mul,~neg,~t,b,rows,cols,row,col,hr,hc))
    case Times{a,b}:
      +va = K.value(~R,~add,~mul,~neg,~t,compile(a,Nat.is_eq(rows,1n),Nat.is_eq(cols,1n)),[row,col])
      +sa = denote(~R,~add,~mul,~neg,~t,a,row,col)
      +vb = K.value(~R,~add,~mul,~neg,~t,compile(b,Nat.is_eq(rows,1n),Nat.is_eq(cols,1n)),[row,col])
      +sb = denote(~R,~add,~mul,~neg,~t,b,row,col)
      cong2(~R,~mul,va,vb,sa,sb,
            sound(~R,~add,~mul,~neg,~t,a,rows,cols,row,col,hr,hc),
            sound(~R,~add,~mul,~neg,~t,b,rows,cols,row,col,hr,hc))
    case Minus{x}:
      +vx = K.value(~R,~add,~mul,~neg,~t,compile(x,Nat.is_eq(rows,1n),Nat.is_eq(cols,1n)),[row,col])
      +sx = denote(~R,~add,~mul,~neg,~t,x,row,col)
      Equal.cong(R,R,neg,vx,sx,sound(~R,~add,~mul,~neg,~t,x,rows,cols,row,col,hr,hc))

# The shape assumptions on the external tensor table. Each referenced input ID
# must have its declared rank and exact dimensions, including in subexpressions.
def Typed(~dims: Nat -> +List<Nat>, e: Expr, +rows: Nat, +cols: Nat) -> Type:
  match e:
    case Matrix{id}: {dims(id) == [rows,cols] : +List<Nat>}
    case Vector{id}: {dims(id) == [cols] : +List<Nat>}
    case Plus{a,b}: Typed(~dims,a,rows,cols) & Typed(~dims,b,rows,cols)
    case Times{a,b}: Typed(~dims,a,rows,cols) & Typed(~dims,b,rows,cols)
    case Minus{x}: Typed(~dims,x,rows,cols)

# Exact rank and a strict bound on every coordinate.
def Fits(shape: +List<Nat>, at: +List<Nat>) -> Type:
  match shape at:
    case Nil{} Nil{}: Unit
    case Con{n,ns} Con{i,js}: {Nat.is_lt(i,n) == True{} : Bool} & Fits(ns,js)
    case Nil{} Con{i,js}: Empty
    case Con{n,ns} Nil{}: Empty

# Check every target read independently of lower().
def Safe(~dims: Nat -> +List<Nat>, e: K.Exp, +at: +List<Nat>) -> Type:
  match e:
    case K.Input{id, pos}: Fits(dims(id),K.indices(pos,at))
    case K.Add{a,b}: Safe(~dims,a,at) & Safe(~dims,b,at)
    case K.Mul{a,b}: Safe(~dims,a,at) & Safe(~dims,b,at)
    case K.Neg{x}: Safe(~dims,x,at)

def safe(~dims: Nat -> +List<Nat>, +e: Expr, +rows: Nat, +cols: Nat, +row: Nat, +col: Nat, typed: Typed(~dims,e,rows,cols),
         +hr: {Nat.is_lt(row,rows) == True{} : Bool}, +hc: {Nat.is_lt(col,cols) == True{} : Bool}) ->
    Safe(~dims,lower(e,Nat.is_eq(rows,1n),Nat.is_eq(cols,1n)),[row,col]):
  match e:
    case Matrix{id}:
      +r = K.index(axis(Nat.is_eq(rows,1n),0n),[row,col])
      +s = K.index(axis(Nat.is_eq(cols,1n),1n),[row,col])
      %Equal.sym(+List<Nat>,dims(id),[rows,cols],typed) : Fits(_,[r,s])
      %Equal.sym(Nat,r,row,axis_ok(rows,0n,[row,col],hr)) : Fits([rows,cols],[_,s])
      %Equal.sym(Nat,s,col,axis_ok(cols,1n,[row,col],hc)) : Fits([rows,cols],[row,_])
      (hr,(hc,Unit{}))
    case Vector{id}:
      +s = K.index(axis(Nat.is_eq(cols,1n),1n),[row,col])
      %Equal.sym(+List<Nat>,dims(id),[cols],typed) : Fits(_,[s])
      %Equal.sym(Nat,s,col,axis_ok(cols,1n,[row,col],hc)) : Fits([cols],[_])
      (hc,Unit{})
    case Plus{a,b}:
      (ha,hb) = typed
      (safe(~dims,a,rows,cols,row,col,ha,hr,hc), safe(~dims,b,rows,cols,row,col,hb,hr,hc))
    case Times{a,b}:
      (ha,hb) = typed
      (safe(~dims,a,rows,cols,row,col,ha,hr,hc), safe(~dims,b,rows,cols,row,col,hb,hr,hc))
    case Minus{x}: safe(~dims,x,rows,cols,row,col,typed,hr,hc)

# Look up a tensor's declared shape in the captured argument table.
def input_shape(shapes: +List<+List<Nat>>, k: Nat) -> +List<Nat>:
  match shapes k:
    case Nil{} _: []
    case Con{s,ss} 0n: s
    case Con{s,ss} 1n+p: input_shape(ss,p)
