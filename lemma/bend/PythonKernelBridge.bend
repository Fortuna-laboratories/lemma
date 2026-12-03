# The certified pointwise compiler targets SourceKernel. This embedding is the
# handoff to the general flat kernel used to check a candidate. It preserves
# every input ID, index, operand and its order. Its preservation theorem covers
# the whole pointwise IR, independently of how any source function compiled.
import Base
import ./SourceKernel.bend as S
import ./Kernel.bend as K
import ./PythonTensor.bend as PT
import ./PythonBlock.bend as PB

def index(i: S.IExp) -> K.IExp:
  match i:
    case S.IVar{k}: K.IVar{k}
    case S.IZero{}: K.IZero{}

def indices(xs: S.IList) -> K.IList:
  match xs:
    case S.INil{}: K.INil{}
    case S.ICons{x,rest}: K.ICons{index(x),indices(rest)}

def expr(e: S.Exp) -> K.Exp:
  match e:
    case S.Input{id,pos}: K.Input{id,indices(pos)}
    case S.Add{a,b}: K.Add{expr(a),expr(b)}
    case S.Mul{a,b}: K.Mul{expr(a),expr(b)}
    case S.Neg{x}: K.Neg{expr(x)}

def embed(program: S.Defs) -> K.Defs:
  match program:
    case S.One{e}: K.Def{expr(e),K.End{}}

def get_ok(+at: +List<Nat>, +k: Nat) -> {K.get(at,k) == S.get(at,k) : Nat}:
  match at k:
    case Nil{} _: {==}
    case Con{h,t} 0n: {==}
    case Con{h,t} 1n+p: get_ok(t,p)

def index_ok(~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
             +e: S.IExp, +at: +List<Nat>) -> {K.index(~ix,~io,~n,index(e),at) == S.index(e,at) : Nat}:
  match e:
    case S.IZero{}: {==}
    case S.IVar{k}: get_ok(at,k)

def indices_ok(~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
               +xs: S.IList, +at: +List<Nat>) ->
    {K.indices(~ix,~io,~n,indices(xs),at) == S.indices(xs,at) : +List<Nat>}:
  match xs:
    case S.INil{}: {==}
    case S.ICons{h,rest}:
      +k = K.index(~ix,~io,~n,index(h),at)
      +ks = K.indices(~ix,~io,~n,indices(rest),at)
      %indices_ok(~ix,~io,~n,rest,at) : {k <> ks == S.index(h,at) <> _ : +List<Nat>}
      Equal.cong(Nat,+List<Nat>,x => x <> ks,k,S.index(h,at),index_ok(~ix,~io,~n,h,at))

# The ordinary flat evaluator agrees on this fragment for *any* local tensor
# environment. Pointwise expressions only read their explicit inputs.
def eval_ok(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R, ~c: Nat -> R,
            ~t: Nat -> +List<Nat> -> R, ~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
            ~look: Nat -> +List<Nat> -> R, +e: S.Exp, +at: +List<Nat>) ->
    {K.eval(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~look,expr(e),at) == S.eval(~R,~add,~mul,~neg,~t,e,at) : R}:
  match e:
    case S.Input{id,pos}:
      Equal.cong(+List<Nat>,R,x => t(id,x),K.indices(~ix,~io,~n,indices(pos),at),S.indices(pos,at),indices_ok(~ix,~io,~n,pos,at))
    case S.Add{a,b}:
      PT.cong2(~R,~add,
        K.eval(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~look,expr(a),at),
        K.eval(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~look,expr(b),at),
        S.eval(~R,~add,~mul,~neg,~t,a,at),S.eval(~R,~add,~mul,~neg,~t,b,at),
        eval_ok(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~look,a,at),
        eval_ok(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~look,b,at))
    case S.Mul{a,b}:
      PT.cong2(~R,~mul,
        K.eval(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~look,expr(a),at),
        K.eval(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~look,expr(b),at),
        S.eval(~R,~add,~mul,~neg,~t,a,at),S.eval(~R,~add,~mul,~neg,~t,b,at),
        eval_ok(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~look,a,at),
        eval_ok(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~look,b,at))
    case S.Neg{x}:
      Equal.cong(R,R,neg,K.eval(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~look,expr(x),at),S.eval(~R,~add,~mul,~neg,~t,x,at),
                 eval_ok(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~look,x,at))

def value_ok(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R, ~c: Nat -> R,
             ~t: Nat -> +List<Nat> -> R, ~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
             +program: S.Defs, +at: +List<Nat>) ->
    {K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,embed(program),0n,at) == S.value(~R,~add,~mul,~neg,~t,program,at) : R}:
  match program:
    case S.One{e}: eval_ok(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~(+j => +a => c(0n)),e,at)

def compile_sound(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R, ~c: Nat -> R,
                  ~t: Nat -> +List<Nat> -> R, ~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
                  +b: PB.Block, +rows: Nat, +cols: Nat, +row: Nat, +col: Nat,
                  hr: {Nat.is_lt(row,rows) == True{} : Bool}, hc: {Nat.is_lt(col,cols) == True{} : Bool}) ->
    {K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,embed(PB.compile(b,rows,cols)),0n,[row,col]) ==
     PB.meaning(~R,~add,~mul,~neg,~t,b,row,col) : R}:
  +program = PB.compile(b,rows,cols)
  Equal.trans(R,
    K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,embed(program),0n,[row,col]),
    S.value(~R,~add,~mul,~neg,~t,program,[row,col]),
    PB.meaning(~R,~add,~mul,~neg,~t,b,row,col),
    value_ok(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,program,[row,col]),
    PB.compile_sound(~R,~add,~mul,~neg,~t,b,rows,cols,row,col,hr,hc))
