# The dense subset of flat IR. Each read has a de Bruijn position for each
# coordinate. Dot reduces the products of its two reads under one new binder.
# This first-order form allows Bend's independent kernel to check the lowering
# of each tensor operation, including the complete reduction.
import Base
import ./DenseSyntax.bend as S
import ./DenseLayout.bend as L

type Access is Data:
  At{ref: S.Ref, positions: +List<Nat>}

type Instruction is Data:
  Add{a: Access, b: Access}
  Mul{a: Access, b: Access}
  Neg{a: Access}
  ReLU{a: Access}
  Dot{sid: Nat, a: Access, b: Access}
  Total{sid: Nat, a: Access}
  Gather{r: S.Ref, pos: +List<L.Expr>}

def get(xs: +List<Nat>, i: Nat) -> Nat:
  match xs i:
    case Nil{} _: 0n
    case Con{x,rest} 0n: x
    case Con{x,rest} 1n+j: get(rest,j)

def column(vector: Bool) -> Nat:
  match vector:
    case True{}: 0n
    case False{}: 1n

def fetch(+v: Bool, a: S.Operand) -> Access:
  match a:
    case S.Matrix{r}: At{r,[0n,1n]}
    case S.Vector{r}: At{r,[column(v)]}

def sum_positions(rows: Bool) -> +List<Nat>:
  match rows:
    case True{}: [0n,1n]
    case False{}: [1n,0n]

def lower(+v: Bool, op: S.Op) -> Instruction:
  match op:
    case S.Plus{a,b}: Add{fetch(v,a),fetch(v,b)}
    case S.Times{a,b}: Mul{fetch(v,a),fetch(v,b)}
    case S.Minus{a}: Neg{fetch(v,a)}
    case S.Relu{a}: ReLU{fetch(v,a)}
    case S.Matmul{s,a,b}: Dot{s,At{a,[1n,0n]},At{b,[0n,2n]}}
    case S.Sum0{s,r}: Total{s,At{r,sum_positions(True{})}}
    case S.Sum1{s,r}: Total{s,At{r,sum_positions(False{})}}
    case S.Flatten{r,tail}: Gather{r,L.Row{} <> L.lower(tail,True{})}

def sum_coords(rows: Bool, +k: Nat, +out: Nat) -> +List<Nat>:
  match rows:
    case True{}: [k,out]
    case False{}: [out,k]

def load(~R: Data, ~t: Nat -> +List<Nat> -> R, ~locals: Nat -> +List<Nat> -> R,
         r: S.Ref, +pos: +List<Nat>) -> R:
  match r:
    case S.Arg{id}: t(id,pos)
    case S.Var{k}: locals(k,pos)

def operand(~R: Data, ~t: Nat -> +List<Nat> -> R, ~locals: Nat -> +List<Nat> -> R,
            +v: Bool, a: S.Operand, +at: +List<Nat>) -> R:
  match a:
    case S.Matrix{r}: load(~R,~t,~locals,r,[get(at,0n),get(at,1n)])
    case S.Vector{r}: load(~R,~t,~locals,r,[get(at,column(v))])

# Source matrix multiplication at [row,col].
def dot(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~c: Nat -> R,
        ~t: Nat -> +List<Nat> -> R, ~locals: Nat -> +List<Nat> -> R,
        +count: Nat, +a: S.Ref, +b: S.Ref, +row: Nat, +col: Nat) -> R:
  match count:
    case 0n: c(0n)
    case 1n+k: add(dot(~R,~add,~mul,~c,~t,~locals,k,a,b,row,col),
                    mul(load(~R,~t,~locals,a,[row,k]),load(~R,~t,~locals,b,[k,col])))

def axis_sum(~R: Data, ~add: R -> R -> R, ~c: Nat -> R, ~t: Nat -> +List<Nat> -> R, ~locals: Nat -> +List<Nat> -> R,
             +count: Nat, +r: S.Ref, +rows: Bool, +out: Nat) -> R:
  match count:
    case 0n: c(0n)
    case 1n+k: add(axis_sum(~R,~add,~c,~t,~locals,k,r,rows,out),load(~R,~t,~locals,r,sum_coords(rows,k,out)))

def run(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R, ~c: Nat -> R,
        ~t: Nat -> +List<Nat> -> R, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat, ~locals: Nat -> +List<Nat> -> R,
        +v: Bool, op: S.Op, +at: +List<Nat>) -> R:
  match op:
    case S.Plus{a,b}: add(operand(~R,~t,~locals,v,a,at),operand(~R,~t,~locals,v,b,at))
    case S.Times{a,b}: mul(operand(~R,~t,~locals,v,a,at),operand(~R,~t,~locals,v,b,at))
    case S.Minus{a}: neg(operand(~R,~t,~locals,v,a,at))
    case S.Relu{a}: fn(4n,operand(~R,~t,~locals,v,a,at))
    case S.Matmul{s,a,b}: dot(~R,~add,~mul,~c,~t,~locals,n(s),a,b,get(at,0n),get(at,1n))
    case S.Sum0{s,r}: axis_sum(~R,~add,~c,~t,~locals,n(s),r,True{},get(at,0n))
    case S.Sum1{s,r}: axis_sum(~R,~add,~c,~t,~locals,n(s),r,False{},get(at,0n))
    case S.Flatten{r,tail}: load(~R,~t,~locals,r,get(at,0n) <> L.decode(~io,~n,tail,True{},get(at,1n)))

def project(pos: +List<Nat>, +at: +List<Nat>) -> +List<Nat>:
  match pos:
    case Nil{}: []
    case Con{i,js}: get(at,i) <> project(js,at)

def read(~R: Data, ~t: Nat -> +List<Nat> -> R, ~locals: Nat -> +List<Nat> -> R,
         a: Access, +at: +List<Nat>) -> R:
  match a:
    case At{r,pos}: load(~R,~t,~locals,r,project(pos,at))

# The target reduction binds its index at position zero.
def reduce(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~c: Nat -> R,
           ~t: Nat -> +List<Nat> -> R, ~locals: Nat -> +List<Nat> -> R,
           +count: Nat, +a: Access, +b: Access, +at: +List<Nat>) -> R:
  match count:
    case 0n: c(0n)
    case 1n+k: add(reduce(~R,~add,~mul,~c,~t,~locals,k,a,b,at),
                    mul(read(~R,~t,~locals,a,k <> at),read(~R,~t,~locals,b,k <> at)))

def total(~R: Data, ~add: R -> R -> R, ~c: Nat -> R, ~t: Nat -> +List<Nat> -> R,
          ~locals: Nat -> +List<Nat> -> R, +count: Nat, +a: Access, +at: +List<Nat>) -> R:
  match count:
    case 0n: c(0n)
    case 1n+k: add(total(~R,~add,~c,~t,~locals,k,a,at),read(~R,~t,~locals,a,k <> at))

def eval(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R, ~c: Nat -> R,
         ~t: Nat -> +List<Nat> -> R, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat, ~locals: Nat -> +List<Nat> -> R,
         inst: Instruction, +at: +List<Nat>) -> R:
  match inst:
    case Add{a,b}: add(read(~R,~t,~locals,a,at),read(~R,~t,~locals,b,at))
    case Mul{a,b}: mul(read(~R,~t,~locals,a,at),read(~R,~t,~locals,b,at))
    case Neg{a}: neg(read(~R,~t,~locals,a,at))
    case ReLU{a}: fn(4n,read(~R,~t,~locals,a,at))
    case Dot{s,a,b}: reduce(~R,~add,~mul,~c,~t,~locals,n(s),a,b,at)
    case Total{s,a}: total(~R,~add,~c,~t,~locals,n(s),a,at)
    case Gather{r,pos}: load(~R,~t,~locals,r,L.indices(~io,~n,pos,get(at,0n),get(at,1n)))

def fetch_ok(~R: Data, ~t: Nat -> +List<Nat> -> R, ~locals: Nat -> +List<Nat> -> R,
             +v: Bool, +a: S.Operand, +at: +List<Nat>) ->
    {read(~R,~t,~locals,fetch(v,a),at) == operand(~R,~t,~locals,v,a,at) : R}:
  match a:
    case S.Matrix{r}: {==}
    case S.Vector{r}: {==}

def cong2(~R: Data, ~f: R -> R -> R, +a: R, +b: R, +x: R, +y: R,
          ha: {a == x : R}, hb: {b == y : R}) -> {f(a,b) == f(x,y) : R}:
  Equal.trans(R,f(a,b),f(x,b),f(x,y),
              Equal.cong(R,R,z => f(z,b),a,x,ha),
              Equal.cong(R,R,z => f(x,z),b,y,hb))

def dot_ok(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~c: Nat -> R,
           ~t: Nat -> +List<Nat> -> R, ~locals: Nat -> +List<Nat> -> R,
           +count: Nat, +a: S.Ref, +b: S.Ref, +at: +List<Nat>) ->
    {reduce(~R,~add,~mul,~c,~t,~locals,count,At{a,[1n,0n]},At{b,[0n,2n]},at)
     == dot(~R,~add,~mul,~c,~t,~locals,count,a,b,get(at,0n),get(at,1n)) : R}:
  match count:
    case 0n: {==}
    case 1n+k:
      +term = mul(load(~R,~t,~locals,a,[get(at,0n),k]), load(~R,~t,~locals,b,[k,get(at,1n)]))
      Equal.cong(R,R,x => add(x,term),
        reduce(~R,~add,~mul,~c,~t,~locals,k,At{a,[1n,0n]},At{b,[0n,2n]},at),
        dot(~R,~add,~mul,~c,~t,~locals,k,a,b,get(at,0n),get(at,1n)),
        dot_ok(~R,~add,~mul,~c,~t,~locals,k,a,b,at))

def sum_position_ok(+rows: Bool, +k: Nat, +at: +List<Nat>) ->
    {project(sum_positions(rows),k <> at) == sum_coords(rows,k,get(at,0n)) : +List<Nat>}:
  match rows:
    case True{}: {==}
    case False{}: {==}

def total_ok(~R: Data, ~add: R -> R -> R, ~c: Nat -> R, ~t: Nat -> +List<Nat> -> R,
             ~locals: Nat -> +List<Nat> -> R, +count: Nat, +r: S.Ref, +rows: Bool, +at: +List<Nat>) ->
    {total(~R,~add,~c,~t,~locals,count,At{r,sum_positions(rows)},at)
     == axis_sum(~R,~add,~c,~t,~locals,count,r,rows,get(at,0n)) : R}:
  match count:
    case 0n: {==}
    case 1n+k:
      +left = project(sum_positions(rows),k <> at)
      +right = sum_coords(rows,k,get(at,0n))
      cong2(~R,~add,
        total(~R,~add,~c,~t,~locals,k,At{r,sum_positions(rows)},at),load(~R,~t,~locals,r,left),
        axis_sum(~R,~add,~c,~t,~locals,k,r,rows,get(at,0n)),load(~R,~t,~locals,r,right),
        total_ok(~R,~add,~c,~t,~locals,k,r,rows,at),
        Equal.cong(+List<Nat>,R,x => load(~R,~t,~locals,r,x),left,right,sum_position_ok(rows,k,at)))

def lower_sound(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R, ~c: Nat -> R,
                ~t: Nat -> +List<Nat> -> R, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat, ~locals: Nat -> +List<Nat> -> R,
                +v: Bool, +op: S.Op, +at: +List<Nat>) ->
    {eval(~R,~add,~mul,~neg,~fn,~c,~t,~io,~n,~locals,lower(v,op),at)
    == run(~R,~add,~mul,~neg,~fn,~c,~t,~io,~n,~locals,v,op,at) : R}:
  match op:
    case S.Plus{a,b}:
      cong2(~R,~add,read(~R,~t,~locals,fetch(v,a),at),read(~R,~t,~locals,fetch(v,b),at),
            operand(~R,~t,~locals,v,a,at),operand(~R,~t,~locals,v,b,at),
            fetch_ok(~R,~t,~locals,v,a,at),fetch_ok(~R,~t,~locals,v,b,at))
    case S.Times{a,b}:
      cong2(~R,~mul,read(~R,~t,~locals,fetch(v,a),at),read(~R,~t,~locals,fetch(v,b),at),
            operand(~R,~t,~locals,v,a,at),operand(~R,~t,~locals,v,b,at),
            fetch_ok(~R,~t,~locals,v,a,at),fetch_ok(~R,~t,~locals,v,b,at))
    case S.Minus{a}:
      Equal.cong(R,R,neg,read(~R,~t,~locals,fetch(v,a),at),operand(~R,~t,~locals,v,a,at),
                 fetch_ok(~R,~t,~locals,v,a,at))
    case S.Relu{a}:
      Equal.cong(R,R,x => fn(4n,x),read(~R,~t,~locals,fetch(v,a),at),operand(~R,~t,~locals,v,a,at),
                 fetch_ok(~R,~t,~locals,v,a,at))
    case S.Matmul{s,a,b}: dot_ok(~R,~add,~mul,~c,~t,~locals,n(s),a,b,at)
    case S.Sum0{s,r}: total_ok(~R,~add,~c,~t,~locals,n(s),r,True{},at)
    case S.Sum1{s,r}: total_ok(~R,~add,~c,~t,~locals,n(s),r,False{},at)
    case S.Flatten{r,tail}:
      +i = get(at,0n)
      +j = get(at,1n)
      Equal.cong(+List<Nat>,R,x => load(~R,~t,~locals,r,i <> x),L.indices(~io,~n,L.lower(tail,True{}),i,j),
                 L.decode(~io,~n,tail,True{},j),L.sound(~io,~n,tail,True{},i,j))
