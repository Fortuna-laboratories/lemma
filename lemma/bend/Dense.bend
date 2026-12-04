# A straight-line tensor program in assignment order, with newest bindings first.
# A local refers to a tensor by its distance from the current assignment.
# Source semantics uses tensor coordinates. Only the compiler uses IR binders.
import Base
import ./Kernel.bend as K
import ./Prelude.bend as P
import ./DenseSyntax.bend as S
import ./DenseLayout.bend as L
import ./DenseInstruction.bend as I

def meaning(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R, ~c: Nat -> R,
            ~t: Nat -> +List<Nat> -> R, ~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
            +block: S.Block, back: Nat, +at: +List<Nat>) -> R:
  match block back:
    case S.Empty{} _: c(0n)
    case S.Line{v,op,rest} 0n:
      I.run(~R,~add,~mul,~neg,~fn,~c,~t,~io,~n,
          ~(+j => +p => meaning(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,rest,j,p)),v,op,at)
    case S.Line{v,op,rest} 1n+j: meaning(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,rest,j,at)


# Embed only the instructions emitted by the dense compiler into general flat IR.
def positions(pos: +List<Nat>) -> K.IList:
  match pos:
    case Nil{}: K.INil{}
    case Con{i,js}: K.ICons{K.IVar{i},positions(js)}

def read(+r: S.Ref, +pos: +List<Nat>) -> K.Exp:
  match r:
    case S.Arg{id}: K.Input{id,positions(pos)}
    case S.Var{k}: K.Local{k,positions(pos)}

def embed_read(a: I.Access) -> K.Exp:
  match a:
    case I.At{r,pos}: read(r,pos)

def coord(e: L.Expr) -> K.IExp:
  match e:
    case L.Row{}: K.IVar{0n}
    case L.Col{}: K.IVar{1n}
    case L.UnitIndex{}: K.IZero{}
    case L.Quot{sid}: K.IOp{0n,K.IVar{1n},K.ISize{sid}}
    case L.Mod{q,sid}: K.IOp{1n,coord(q),K.ISize{sid}}

def coords(pos: +List<L.Expr>) -> K.IList:
  match pos:
    case Nil{}: K.INil{}
    case Con{e,rest}: K.ICons{coord(e),coords(rest)}

def gather(r: S.Ref, +pos: +List<L.Expr>) -> K.Exp:
  match r:
    case S.Arg{id}: K.Input{id,coords(pos)}
    case S.Var{id}: K.Local{id,coords(pos)}

def embed(inst: I.Instruction) -> K.Exp:
  match inst:
    case I.Add{a,b}: K.Add{embed_read(a),embed_read(b)}
    case I.Mul{a,b}: K.Mul{embed_read(a),embed_read(b)}
    case I.Neg{a}: K.Neg{embed_read(a)}
    case I.ReLU{a}: K.Fn{4n,embed_read(a)}
    case I.Dot{s,a,b}: K.Sum{K.ISize{s},K.Const{0n},K.Mul{embed_read(a),embed_read(b)}}
    case I.Total{s,a}: K.Sum{K.ISize{s},K.Const{0n},embed_read(a)}
    case I.Gather{r,pos}: gather(r,pos)

def lower(+v: Bool, op: S.Op) -> K.Exp:
  embed(I.lower(v,op))

def compile(block: S.Block) -> K.Defs:
  match block:
    case S.Empty{}: K.End{}
    case S.Line{v,op,rest}: K.Def{lower(v,op),compile(rest)}

def get_ok(+at: +List<Nat>, +j: Nat) -> {K.get(at,j) == I.get(at,j) : Nat}:
  match at j:
    case Nil{} _: {==}
    case Con{h,t} 0n: {==}
    case Con{h,t} 1n+p: get_ok(t,p)

def project_ok(~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
               +pos: +List<Nat>, +at: +List<Nat>) ->
    {K.indices(~ix,~io,~n,positions(pos),at) == I.project(pos,at) : +List<Nat>}:
  match pos:
    case Nil{}: {==}
    case Con{i,js}:
      +k = K.get(at,i)
      +ks = K.indices(~ix,~io,~n,positions(js),at)
      %project_ok(~ix,~io,~n,js,at) : {k <> ks == I.get(at,i) <> _ : +List<Nat>}
      Equal.cong(Nat,+List<Nat>,x => x <> ks,k,I.get(at,i),get_ok(at,i))

def read_at_ok(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R, ~c: Nat -> R,
               ~t: Nat -> +List<Nat> -> R, ~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
               ~locals: Nat -> +List<Nat> -> R, +r: S.Ref, +pos: +List<Nat>, +at: +List<Nat>) ->
    {K.eval(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,read(r,pos),at)
     == I.load(~R,~t,~locals,r,I.project(pos,at)) : R}:
  match r:
    case S.Arg{id}: Equal.cong(+List<Nat>,R,x => t(id,x),K.indices(~ix,~io,~n,positions(pos),at),
                               I.project(pos,at),project_ok(~ix,~io,~n,pos,at))
    case S.Var{id}: Equal.cong(+List<Nat>,R,x => locals(id,x),K.indices(~ix,~io,~n,positions(pos),at),
                               I.project(pos,at),project_ok(~ix,~io,~n,pos,at))

def read_ok(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R, ~c: Nat -> R,
            ~t: Nat -> +List<Nat> -> R, ~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
            ~locals: Nat -> +List<Nat> -> R, +a: I.Access, +at: +List<Nat>) ->
    {K.eval(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,embed_read(a),at)
     == I.read(~R,~t,~locals,a,at) : R}:
  match a:
    case I.At{r,pos}: read_at_ok(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,r,pos,at)

def flat_sum(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R, ~c: Nat -> R,
             ~t: Nat -> +List<Nat> -> R, ~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
             ~locals: Nat -> +List<Nat> -> R, count: Nat, +a: I.Access, +b: I.Access, +at: +List<Nat>) -> R:
  P.sum(~R,~add,~(c(0n)),
        ~(+k => K.eval(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,K.Mul{embed_read(a),embed_read(b)},k <> at)), count)

def reduce_ok(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R, ~c: Nat -> R,
              ~t: Nat -> +List<Nat> -> R, ~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
              ~locals: Nat -> +List<Nat> -> R, +count: Nat, +a: I.Access, +b: I.Access, +at: +List<Nat>) ->
    {flat_sum(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,count,a,b,at)
     == I.reduce(~R,~add,~mul,~c,~t,~locals,count,a,b,at) : R}:
  match count:
    case 0n: {==}
    case 1n+k:
      +env: +List<Nat> = k <> at
      +x = K.eval(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,embed_read(a),env)
      +y = K.eval(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,embed_read(b),env)
      +u = I.read(~R,~t,~locals,a,env)
      +v = I.read(~R,~t,~locals,b,env)
      I.cong2(~R,~add,flat_sum(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,k,a,b,at),mul(x,y),
        I.reduce(~R,~add,~mul,~c,~t,~locals,k,a,b,at),mul(u,v),
        reduce_ok(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,k,a,b,at),
        I.cong2(~R,~mul,x,y,u,v,
          read_ok(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,a,env),
          read_ok(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,b,env)))

def flat_total(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R, ~c: Nat -> R,
               ~t: Nat -> +List<Nat> -> R, ~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
               ~locals: Nat -> +List<Nat> -> R, count: Nat, +a: I.Access, +at: +List<Nat>) -> R:
  P.sum(~R,~add,~(c(0n)),
        ~(+k => K.eval(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,embed_read(a),k <> at)), count)

def total_ok(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R, ~c: Nat -> R,
             ~t: Nat -> +List<Nat> -> R, ~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
             ~locals: Nat -> +List<Nat> -> R, +count: Nat, +a: I.Access, +at: +List<Nat>) ->
    {flat_total(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,count,a,at)
     == I.total(~R,~add,~c,~t,~locals,count,a,at) : R}:
  match count:
    case 0n: {==}
    case 1n+k:
      +env: +List<Nat> = k <> at
      I.cong2(~R,~add,flat_total(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,k,a,at),
        K.eval(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,embed_read(a),env),
        I.total(~R,~add,~c,~t,~locals,k,a,at),I.read(~R,~t,~locals,a,env),
        total_ok(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,k,a,at),
        read_ok(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,a,env))

def coord_ok(~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
             +e: L.Expr, +at: +List<Nat>) ->
    {K.index(~ix,~io,~n,coord(e),at) == L.eval(~io,~n,e,I.get(at,0n),I.get(at,1n)) : Nat}:
  match e:
    case L.Row{}: get_ok(at,0n)
    case L.Col{}: get_ok(at,1n)
    case L.UnitIndex{}: {==}
    case L.Quot{s}: Equal.cong(Nat,Nat,x => io(0n,x,n(s)),K.get(at,1n),I.get(at,1n),get_ok(at,1n))
    case L.Mod{q,s}: Equal.cong(Nat,Nat,x => io(1n,x,n(s)),K.index(~ix,~io,~n,coord(q),at),
                         L.eval(~io,~n,q,I.get(at,0n),I.get(at,1n)),coord_ok(~ix,~io,~n,q,at))

def coords_ok(~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
              +pos: +List<L.Expr>, +at: +List<Nat>) ->
    {K.indices(~ix,~io,~n,coords(pos),at) == L.indices(~io,~n,pos,I.get(at,0n),I.get(at,1n)) : +List<Nat>}:
  match pos:
    case Nil{}: {==}
    case Con{e,rest}:
      +k = K.index(~ix,~io,~n,coord(e),at)
      +ks = K.indices(~ix,~io,~n,coords(rest),at)
      +v = L.eval(~io,~n,e,I.get(at,0n),I.get(at,1n))
      %coords_ok(~ix,~io,~n,rest,at) : {k <> ks == v <> _ : +List<Nat>}
      Equal.cong(Nat,+List<Nat>,x => x <> ks,k,v,coord_ok(~ix,~io,~n,e,at))

def gather_ok(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R, ~c: Nat -> R,
              ~t: Nat -> +List<Nat> -> R, ~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
              ~locals: Nat -> +List<Nat> -> R, +r: S.Ref, +pos: +List<L.Expr>, +at: +List<Nat>) ->
    {K.eval(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,gather(r,pos),at)
     == I.load(~R,~t,~locals,r,L.indices(~io,~n,pos,I.get(at,0n),I.get(at,1n))) : R}:
  match r:
    case S.Arg{id}: Equal.cong(+List<Nat>,R,x => t(id,x),K.indices(~ix,~io,~n,coords(pos),at),
                          L.indices(~io,~n,pos,I.get(at,0n),I.get(at,1n)),coords_ok(~ix,~io,~n,pos,at))
    case S.Var{id}: Equal.cong(+List<Nat>,R,x => locals(id,x),K.indices(~ix,~io,~n,coords(pos),at),
                          L.indices(~io,~n,pos,I.get(at,0n),I.get(at,1n)),coords_ok(~ix,~io,~n,pos,at))

def embed_ok(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R, ~c: Nat -> R,
             ~t: Nat -> +List<Nat> -> R, ~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
             ~locals: Nat -> +List<Nat> -> R, +inst: I.Instruction, +at: +List<Nat>) ->
    {K.eval(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,embed(inst),at)
     == I.eval(~R,~add,~mul,~neg,~fn,~c,~t,~io,~n,~locals,inst,at) : R}:
  match inst:
    case I.Add{a,b}:
      I.cong2(~R,~add,
        K.eval(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,embed_read(a),at),
        K.eval(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,embed_read(b),at),
        I.read(~R,~t,~locals,a,at),I.read(~R,~t,~locals,b,at),
        read_ok(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,a,at),
        read_ok(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,b,at))
    case I.Mul{a,b}:
      I.cong2(~R,~mul,
        K.eval(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,embed_read(a),at),
        K.eval(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,embed_read(b),at),
        I.read(~R,~t,~locals,a,at),I.read(~R,~t,~locals,b,at),
        read_ok(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,a,at),
        read_ok(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,b,at))
    case I.Neg{a}:
      Equal.cong(R,R,neg,K.eval(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,embed_read(a),at),
                 I.read(~R,~t,~locals,a,at),read_ok(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,a,at))
    case I.ReLU{a}:
      Equal.cong(R,R,x => fn(4n,x),K.eval(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,embed_read(a),at),
                 I.read(~R,~t,~locals,a,at),read_ok(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,a,at))
    case I.Dot{s,a,b}: reduce_ok(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,n(s),a,b,at)
    case I.Total{s,a}: total_ok(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,n(s),a,at)
    case I.Gather{r,pos}: gather_ok(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,r,pos,at)

def step_ok(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R, ~c: Nat -> R,
            ~t: Nat -> +List<Nat> -> R, ~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
            ~locals: Nat -> +List<Nat> -> R, +v: Bool, +op: S.Op, +at: +List<Nat>) ->
    {K.eval(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,lower(v,op),at)
     == I.run(~R,~add,~mul,~neg,~fn,~c,~t,~io,~n,~locals,v,op,at) : R}:
  Equal.trans(R,K.eval(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,lower(v,op),at),
    I.eval(~R,~add,~mul,~neg,~fn,~c,~t,~io,~n,~locals,I.lower(v,op),at),
    I.run(~R,~add,~mul,~neg,~fn,~c,~t,~io,~n,~locals,v,op,at),
    embed_ok(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~locals,I.lower(v,op),at),
    I.lower_sound(~R,~add,~mul,~neg,~fn,~c,~t,~io,~n,~locals,v,op,at))

# Compiling the whole assignment stack preserves every intermediate and output.
def compile_sound(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R, ~c: Nat -> R,
                  ~t: Nat -> +List<Nat> -> R, ~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
                  +block: S.Block, +back: Nat, +at: +List<Nat>) ->
    {K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,compile(block),back,at)
    == meaning(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,block,back,at) : R}:
  match block back:
    case S.Empty{} _: {==}
    case S.Line{v,op,rest} 1n+j: compile_sound(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,rest,j,at)
    case S.Line{v,op,rest} 0n:
      Equal.trans(R,K.eval(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~(+j => +p => K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,compile(rest),j,p)),lower(v,op),at),
        K.eval(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~(+j => +p => meaning(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,rest,j,p)),lower(v,op),at),
        I.run(~R,~add,~mul,~neg,~fn,~c,~t,~io,~n,~(+j => +p => meaning(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,rest,j,p)),v,op,at),
        K.ext(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~(+j => +p => K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,compile(rest),j,p)),~(+j => +p => meaning(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,rest,j,p)),
              ~(+j => +p => compile_sound(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,rest,j,p)),lower(v,op),at),
        step_ok(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~(+j => +p => meaning(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,rest,j,p)),v,op,at))
