# Composition of physical grid-coordinate lowering and vector IR lowering.
import Base
import ./Kernel.bend as K
import ./CudaPointwise.bend as C
import ./CudaSyntax.bend as S
import ./CudaLower.bend as D
import ./CudaLowerSound.bend as B
import ./CudaGrid.bend as G
import ./CudaGridBody.bend as H
import ./CudaGridBodySound.bend as V
import ./CudaReadSafety.bend as Safe

def thread(~R: Data, ~observe: K.Defs -> R, r: Maybe<&2,K.Defs>, +addr: Nat, +lane: Nat, +v: R) -> Type:
  match r:
    case None{}: Unit
    case Some{defs}: {addr == lane : Nat} & {observe(defs) == v : R}

def lower_ok(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R,
             ~fn: Nat -> R -> R, ~c: Nat -> R, ~t: Nat -> +List<Nat> -> R,
             ~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
             +r: Maybe<&2,C.Expr>, +out: Bool, +addr: Nat, +lane: Nat, +v: R,
             store: B.stored(~R,~(+e => C.denote(~R,~add,~mul,~neg,~t,e,lane)),r,out,addr,lane,v)) ->
    thread(~R,~(+ds => K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,ds,0n,[lane])),
           Maybe.map(&2,C.Expr,K.Defs,e => C.compile(e),r),addr,lane,v):
  match r:
    case None{}: Unit{}
    case Some{e}:
      (target, val) = store
      (output, index) = target
      (index,Equal.trans(R,K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,C.compile(e),0n,[lane]),
                         C.denote(~R,~add,~mul,~neg,~t,e,lane),v,
                         C.sound(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,e,lane),val))

def logical(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R,
            ~fn: Nat -> R -> R, ~c: Nat -> R, ~t: Nat -> +List<Nat> -> R,
            ~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
            ~other: Nat -> Nat -> R, +body: S.Body, +params: +List<D.Binding>, +defs: K.Defs,
            accepted: {D.ir(body,params) == Some{defs} : Maybe<&2,K.Defs>}, +lane: Nat) ->
    {S.address(body,lane) == lane : Nat} &
    {K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,defs,0n,[lane]) ==
     S.result(~R,~add,~mul,~neg,~(+p => +i => B.source_input(~R,~t,~other,params,p,i)),body,lane) : R}:
  +v = S.result(~R,~add,~mul,~neg,~(+p => +i => B.source_input(~R,~t,~other,params,p,i)),body,lane)
  %accepted : thread(~R,~(+ds => K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,ds,0n,[lane])),_,S.address(body,lane),lane,v)
  lower_ok(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,D.compile(body,params),D.is_output(D.binding(params,S.dest(body))),
           S.address(body,lane),lane,v,B.sound(~R,~add,~mul,~neg,~t,~other,body,params,lane))

def physical(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~input: Nat -> Nat -> R,
             +raw: H.Body, +single: Bool, +body: S.Body, accepted: {H.lower(raw,single) == Some{body} : Maybe<&2,S.Body>},
             +b: Nat, +width: Nat, +t: Nat, guard: G.first(single,b)) ->
    V.stored(~R,~add,~mul,~neg,~input,Some{body},H.dest(raw),H.address(raw,b,width,t),
             H.result(~R,~add,~mul,~neg,~input,raw,b,width,t),G.flat(b,width,t)):
  %accepted : V.stored(~R,~add,~mul,~neg,~input,_,H.dest(raw),H.address(raw,b,width,t),
                        H.result(~R,~add,~mul,~neg,~input,raw,b,width,t),G.flat(b,width,t))
  V.sound(~R,~add,~mul,~neg,~input,raw,single,b,width,t,guard)

def join(~R: Data, +p: Nat, +q: Nat, +raw: Nat, +addr: Nat, +lane: Nat, +ir: R, +value: R, +cuda: R,
         body: (({p == q : Nat} & {addr == raw : Nat}) & {value == cuda : R}),
         result: ({addr == lane : Nat} & {ir == value : R})) -> {raw == lane : Nat} & {ir == cuda : R}:
  (target, val) = body
  (dest, address) = target
  (own, equal) = result
  (Equal.trans(Nat,raw,addr,lane,Equal.sym(Nat,addr,raw,address),own), Equal.trans(R,ir,value,cuda,equal,val))

# A launched thread writes to its unique flat index, with exactly the IR
# value there. The hypotheses are the actual two successful compiler runs.
def sound(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R,
          ~fn: Nat -> R -> R, ~c: Nat -> R, ~t: Nat -> +List<Nat> -> R,
          ~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
          ~other: Nat -> Nat -> R, +raw: H.Body, +single: Bool, +body: S.Body,
          lowered: {H.lower(raw,single) == Some{body} : Maybe<&2,S.Body>}, +params: +List<D.Binding>, +defs: K.Defs,
          compiled: {D.ir(body,params) == Some{defs} : Maybe<&2,K.Defs>},
          +b: Nat, +width: Nat, +tidx: Nat, guard: G.first(single,b)) ->
    {H.address(raw,b,width,tidx) == G.flat(b,width,tidx) : Nat} &
    {K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,defs,0n,[G.flat(b,width,tidx)]) ==
     H.result(~R,~add,~mul,~neg,~(+p => +i => B.source_input(~R,~t,~other,params,p,i)),raw,b,width,tidx) : R}:
  +lane = G.flat(b,width,tidx)
  store = physical(~R,~add,~mul,~neg,~(+p => +i => B.source_input(~R,~t,~other,params,p,i)),
                   raw,single,body,lowered,b,width,tidx,guard)
  same = logical(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~other,body,params,defs,compiled,lane)
  join(~R,S.dest(body),H.dest(raw),H.address(raw,b,width,tidx),S.address(body,lane),lane,
       K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,defs,0n,[lane]),
       S.result(~R,~add,~mul,~neg,~(+p => +i => B.source_input(~R,~t,~other,params,p,i)),body,lane),
       H.result(~R,~add,~mul,~neg,~(+p => +i => B.source_input(~R,~t,~other,params,p,i)),raw,b,width,tidx),store,same)

# Fold conjunction over all reads in the physical syntax. A successful check
# certifies that every subexpression accesses an input vector at its lane.
def reads(~params: +List<D.Binding>, ~b: Nat, ~width: Nat, ~t: Nat, raw: H.Body) -> Bool:
  H.result(~Bool,~Bool.and,~Bool.and,~(x => x),
    ~(+s => +j => B.source_input(~Bool,~(+id => +indices => Safe.vector_cell(~(G.flat(b,width,t)),id,indices)),
                                 ~(+s => +j => False{}),params,s,j)),raw,b,width,t)

def safety_transfer(+p: Nat, +q: Nat, +i: Nat, +j: Nat, +checked: Bool, +raw: Bool,
                    body: (({p == q : Nat} & {i == j : Nat}) & {checked == raw : Bool}),
                    safe: {checked == True{} : Bool}) -> {raw == True{} : Bool}:
  (target, value) = body
  Equal.trans(Bool,raw,checked,True{},Equal.sym(Bool,checked,raw,value),safe)

def reads_safe(~params: +List<D.Binding>, ~b: Nat, ~width: Nat, ~t: Nat,
               +raw: H.Body, +single: Bool, +body: S.Body, lowered: {H.lower(raw,single) == Some{body} : Maybe<&2,S.Body>},
               +defs: K.Defs, compiled: {D.ir(body,params) == Some{defs} : Maybe<&2,K.Defs>}, guard: G.first(single,b)) ->
    {reads(~params,~b,~width,~t,raw) == True{} : Bool}:
  same = physical(~Bool,~Bool.and,~Bool.and,~(x => x),
    ~(+s => +j => B.source_input(~Bool,~(+id => +indices => Safe.vector_cell(~(G.flat(b,width,t)),id,indices)),
                                 ~(+s => +j => False{}),params,s,j)),
    raw,single,body,lowered,b,width,t,guard)
  safety_transfer(S.dest(body),H.dest(raw),S.address(body,G.flat(b,width,t)),H.address(raw,b,width,t),
                  Safe.all_reads(~(G.flat(b,width,t)),~params,body),reads(~params,~b,~width,~t,raw),same,
                  Safe.sound(~(G.flat(b,width,t)),~params,body,defs,compiled))
