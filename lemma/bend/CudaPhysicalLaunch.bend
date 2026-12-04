# A schedule of physical CUDA threads, most recent store first. The source
# writes to the address computed from its block ID, block width and thread ID.
import Base
import ./Prelude.bend as P
import ./Kernel.bend as K
import ./CudaSyntax.bend as S
import ./CudaGrid.bend as G
import ./CudaGridBody.bend as H
import ./CudaGridKernel.bend as J
import ./CudaGridCoverage.bend as Grid
import ./CudaLower.bend as D
import ./CudaLowerSound.bend as B
import ./CudaLaunch.bend as L
import ./CudaPointwise.bend as C

type Coord is Data:
  Thread{block: Nat, thread: Nat}

def flatten(order: +List<Coord>, +width: Nat) -> +List<Nat>:
  match order:
    case Nil{}: []
    case Con{Thread{+b,+t},rest}: G.flat(b,width,t) <> flatten(rest,width)

def valid(order: +List<Coord>, +blocks: Nat, +width: Nat) -> Type:
  match order:
    case Nil{}: Unit
    case Con{Thread{+b,+t},rest}:
      ({Nat.is_lt(b,blocks) == True{} : Bool} & {Nat.is_lt(t,width) == True{} : Bool}) & valid(rest,blocks,width)

def output(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~input: Nat -> Nat -> R,
           ~initial: Nat -> R, +raw: H.Body, order: +List<Coord>, +width: Nat, +at: Nat) -> R:
  match order:
    case Nil{}: initial(at)
    case Con{Thread{+b,+t},rest}:
      P.sel(~R,Nat.is_eq(H.address(raw,b,width,t),at),H.result(~R,~add,~mul,~neg,~input,raw,b,width,t),
            output(~R,~add,~mul,~neg,~input,~initial,raw,rest,width,at))

def same_store(~R: Data, +lane: Nat, +address: Nat, +at: Nat, +v: R, +rhs: R, +left: R, +right: R,
               store: ({address == lane : Nat} & {v == rhs : R}), before: {left == right : R}) ->
    {P.sel(~R,Nat.is_eq(lane,at),v,left) == P.sel(~R,Nat.is_eq(address,at),rhs,right) : R}:
  (same_addr, same_value) = store
  %Equal.sym(Nat,address,lane,same_addr) :
    {P.sel(~R,Nat.is_eq(lane,at),v,left) == P.sel(~R,Nat.is_eq(_,at),rhs,right) : R}
  C.cong2(~R,~(+x => +y => P.sel(~R,Nat.is_eq(lane,at),x,y)),v,left,rhs,right,same_value,before)

def stores_ok(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~input: Nat -> Nat -> R,
              ~initial: Nat -> R, ~value: Nat -> R, ~raw: H.Body, ~blocks: Nat, ~width: Nat,
              ~one: @+b: Nat -> @+t: Nat -> {Nat.is_lt(b,blocks) == True{} : Bool} ->
                    ({H.address(raw,b,width,t) == G.flat(b,width,t) : Nat} &
                     {value(G.flat(b,width,t)) == H.result(~R,~add,~mul,~neg,~input,raw,b,width,t) : R}),
              +order: +List<Coord>, issued: valid(order,blocks,width), +at: Nat) ->
    {L.output(~R,~value,~initial,flatten(order,width),at) ==
     output(~R,~add,~mul,~neg,~input,~initial,raw,order,width,at) : R}:
  match order:
    case Nil{}: {==}
    case Con{Thread{+b,+t},rest}:
      (bounds, prior) = issued
      (in_grid, in_block) = bounds
      same_store(~R,G.flat(b,width,t),H.address(raw,b,width,t),at,value(G.flat(b,width,t)),
        H.result(~R,~add,~mul,~neg,~input,raw,b,width,t),L.output(~R,~value,~initial,flatten(rest,width),at),
        output(~R,~add,~mul,~neg,~input,~initial,raw,rest,width,at),one(b,t,in_grid),
        stores_ok(~R,~add,~mul,~neg,~input,~initial,~value,~raw,~blocks,~width,~one,rest,prior,at))

def complete_output(~R: Data, ~value: Nat -> R, ~initial: Nat -> R, +order: +List<Nat>, +at: Nat,
                    seen: {L.contains(order,at) == True{} : Bool}) -> {value(at) == L.output(~R,~value,~initial,order,at) : R}:
  +raw = L.output(~R,~value,~initial,order,at)
  +stored = P.sel(~R,L.contains(order,at),value(at),initial(at))
  selected = Equal.cong(Bool,R,hit => P.sel(~R,hit,value(at),initial(at)),L.contains(order,at),True{},seen)
  Equal.sym(R,raw,value(at),Equal.trans(R,raw,stored,value(at),L.stores(~R,~value,~initial,order,at),selected))

# A partial schedule already determines every cell whose owner has run.
def observed(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R,
          ~fn: Nat -> R -> R, ~c: Nat -> R, ~t: Nat -> +List<Nat> -> R,
          ~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
          ~other: Nat -> Nat -> R, ~initial: Nat -> R, +blocks: Nat, +width: Nat, +raw: H.Body, +body: S.Body,
          lowered: {H.lower(raw,Nat.is_eq(blocks,1n)) == Some{body} : Maybe<&2,S.Body>},
          +params: +List<D.Binding>, +defs: K.Defs, compiled: {D.ir(body,params) == Some{defs} : Maybe<&2,K.Defs>},
          +order: +List<Coord>, issued: valid(order,blocks,width),
          +at: Nat, seen: {L.contains(flatten(order,width),at) == True{} : Bool}) ->
    {K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,defs,0n,[at]) ==
     output(~R,~add,~mul,~neg,~(+p => +i => B.source_input(~R,~t,~other,params,p,i)),~initial,raw,order,width,at) : R}:
  +ir = K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,defs,0n,[at])
  +lanes = L.output(~R,~(+i => K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,defs,0n,[i])),~initial,flatten(order,width),at)
  +cuda = output(~R,~add,~mul,~neg,~(+p => +i => B.source_input(~R,~t,~other,params,p,i)),~initial,raw,order,width,at)
  Equal.trans(R,ir,lanes,cuda,
    complete_output(~R,~(+i => K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,defs,0n,[i])),~initial,flatten(order,width),at,seen),
    stores_ok(~R,~add,~mul,~neg,~(+p => +i => B.source_input(~R,~t,~other,params,p,i)),~initial,
              ~(+i => K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,defs,0n,[i])),~raw,~blocks,~width,
              ~(+b => +thread => hb => J.sound(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~other,
                raw,Nat.is_eq(blocks,1n),body,lowered,params,defs,compiled,b,width,thread,Grid.physical_block(blocks,b,hb))),
              order,issued,at))

# Each physical coordinate is in the launched grid. Completeness says its
# flattened indices cover the output. The theorem permits arbitrary order
# and even duplicate issues because each store writes the same value again.
def sound(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R,
          ~fn: Nat -> R -> R, ~c: Nat -> R, ~t: Nat -> +List<Nat> -> R,
          ~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
          ~other: Nat -> Nat -> R, ~initial: Nat -> R, +blocks: Nat, +width: Nat, +raw: H.Body, +body: S.Body,
          lowered: {H.lower(raw,Nat.is_eq(blocks,1n)) == Some{body} : Maybe<&2,S.Body>},
          +params: +List<D.Binding>, +defs: K.Defs, compiled: {D.ir(body,params) == Some{defs} : Maybe<&2,K.Defs>},
          +order: +List<Coord>, issued: valid(order,blocks,width),
          complete: @+i: Nat -> {L.contains(flatten(order,width),i) == Nat.is_lt(i,Nat.mul(blocks,width)) : Bool},
          +at: Nat, inside: {Nat.is_lt(at,Nat.mul(blocks,width)) == True{} : Bool}) ->
    {K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,defs,0n,[at]) ==
     output(~R,~add,~mul,~neg,~(+p => +i => B.source_input(~R,~t,~other,params,p,i)),~initial,raw,order,width,at) : R}:
  seen = Equal.trans(Bool,L.contains(flatten(order,width),at),Nat.is_lt(at,Nat.mul(blocks,width)),True{},complete(at),inside)
  observed(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,~other,~initial,blocks,width,raw,body,
           lowered,params,defs,compiled,order,issued,at,seen)
