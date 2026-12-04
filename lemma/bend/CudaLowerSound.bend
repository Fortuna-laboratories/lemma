# Successful recognition of a clang body preserves the addressed memory and
# the stored value. Rejected trees carry no claim.
import Base
import ./CudaSyntax.bend as S
import ./CudaLower.bend as L
import ./CudaPointwise.bend as C

def if_true(~P: Data, flag: Bool) -> Data:
  match flag:
    case True{}: P
    case False{}: Unit

def frame(alias: Maybe<&2,Nat>, lane: Nat) -> S.Locals:
  match alias:
    case None{}: S.EmptyFrame{}
    case Some{key}: S.Bound{key,lane}

def lookup_ok(+hit: Bool, +lane: Nat) ->
    if_true(~{Bool.pick(Nat,hit,lane,0n) == lane : Nat}, hit):
  match hit:
    case True{}: {==}
    case False{}: Unit{}

def lane_ok(+i: S.Index, +alias: Maybe<&2,Nat>, +lane: Nat) ->
    if_true(~{S.index_value(i,lane,frame(alias,lane)) == lane : Nat}, L.is_lane(i,alias)):
  match i:
    case S.Lane{}: {==}
    case S.Var{id}:
      match alias:
        case None{}: Unit{}
        case Some{key}: lookup_ok(Nat.is_eq(key,id),lane)
    case S.Cast{x}: lane_ok(x,alias,lane)
    case S.Number{n}: Unit{}

def value_ok(~R: Data, ~eval: C.Expr -> R, r: Maybe<&2,C.Expr>, +v: R) -> Data:
  match r:
    case None{}: Unit
    case Some{e}: {eval(e) == v : R}

def binary_ok(~R: Data, ~eval: C.Expr -> R, ~make: C.Expr -> C.Expr -> C.Expr, ~op: R -> R -> R,
              ~rule: @+a: C.Expr -> @+b: C.Expr -> {eval(make(a,b)) == op(eval(a),eval(b)) : R},
              +l: Maybe<&2,C.Expr>, +r: Maybe<&2,C.Expr>, +x: R, +y: R,
              left: value_ok(~R,~eval,l,x), right: value_ok(~R,~eval,r,y)) ->
    value_ok(~R,~eval,L.binary(~make,l,r),op(x,y)):
  match l r:
    case None{} _: Unit{}
    case Some{a} None{}: Unit{}
    case Some{a} Some{b}:
      same = C.cong2(~R,~op,eval(a),eval(b),x,y,left,right)
      Equal.trans(R,eval(make(a,b)),op(eval(a),eval(b)),op(x,y),rule(a,b),same)

def neg_ok(~R: Data, ~eval: C.Expr -> R, ~neg: R -> R,
           ~rule: @+a: C.Expr -> {eval(C.Negative{a}) == neg(eval(a)) : R},
           +r: Maybe<&2,C.Expr>, +x: R, p: value_ok(~R,~eval,r,x)) ->
    value_ok(~R,~eval,Maybe.map(&2,C.Expr,C.Expr,a => C.Negative{a},r),neg(x)):
  match r:
    case None{}: Unit{}
    case Some{a}: Equal.trans(R,eval(C.Negative{a}),neg(eval(a)),neg(x),rule(a),
                              Equal.cong(R,R,neg,eval(a),x,p))

# Only an immutable input binding denotes an IR tensor. An illegal read
# could observe an arbitrary, unrelated value; soundness quantifies over it.
def read_binding(~R: Data, ~t: Nat -> +List<Nat> -> R, b: Maybe<&2,L.Binding>, +at: Nat, other: R) -> R:
  match b:
    case Some{L.Input{id}}: t(id,[at])
    case _: other

def source_input(~R: Data, ~t: Nat -> +List<Nat> -> R, ~other: Nat -> Nat -> R,
                 params: +List<L.Binding>, +slot: Nat, +at: Nat) -> R:
  read_binding(~R,~t,L.binding(params,slot),at,other(slot,at))

def read_ok(~R: Data, ~eval: C.Expr -> R, ~t: Nat -> +List<Nat> -> R, ~lane: Nat,
            ~rule: @+id: Nat -> {eval(C.Load{id}) == t(id,[lane]) : R},
            +b: Maybe<&2,L.Binding>, +hit: Bool, +addr: Nat, +other: R, ok: if_true(~{addr == lane : Nat},hit)) ->
    value_ok(~R,~eval,L.load(b,hit),read_binding(~R,~t,b,addr,other)):
  match b hit:
    case None{} _: Unit{}
    case Some{L.Output{}} _: Unit{}
    case Some{L.Input{id}} False{}: Unit{}
    case Some{L.Input{id}} True{}:
      %Equal.sym(Nat,addr,lane,ok) : {eval(C.Load{id}) == t(id,[_]) : R}
      rule(id)

def expr_ok(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~t: Nat -> +List<Nat> -> R, ~other: Nat -> Nat -> R,
            +e: S.Expr, +params: +List<L.Binding>, +alias: Maybe<&2,Nat>, +lane: Nat) ->
    value_ok(~R,~(+c => C.denote(~R,~add,~mul,~neg,~t,c,lane)),L.expr(e,params,alias),
             S.evaluate(~R,~add,~mul,~neg,~(+slot => +i => source_input(~R,~t,~other,params,slot,i)),
                        e,lane,frame(alias,lane))):
  match e:
    case S.Read{slot,i}:
      read_ok(~R,~(+c => C.denote(~R,~add,~mul,~neg,~t,c,lane)),~t,~lane,~(+id => {==}),
              L.binding(params,slot),L.is_lane(i,alias),S.index_value(i,lane,frame(alias,lane)),
              other(slot,S.index_value(i,lane,frame(alias,lane))),lane_ok(i,alias,lane))
    case S.Plus{a,b}:
      binary_ok(~R,~(+c => C.denote(~R,~add,~mul,~neg,~t,c,lane)),~(x => y => C.Plus{x,y}),~add,~(+x => +y => {==}),
                L.expr(a,params,alias),L.expr(b,params,alias),
                S.evaluate(~R,~add,~mul,~neg,~(+s => +j => source_input(~R,~t,~other,params,s,j)),a,lane,frame(alias,lane)),
                S.evaluate(~R,~add,~mul,~neg,~(+s => +j => source_input(~R,~t,~other,params,s,j)),b,lane,frame(alias,lane)),
                expr_ok(~R,~add,~mul,~neg,~t,~other,a,params,alias,lane),expr_ok(~R,~add,~mul,~neg,~t,~other,b,params,alias,lane))
    case S.Minus{a,b}:
      binary_ok(~R,~(+c => C.denote(~R,~add,~mul,~neg,~t,c,lane)),~(x => y => C.Minus{x,y}),~(+x => +y => add(x,neg(y))),~(+x => +y => {==}),
                L.expr(a,params,alias),L.expr(b,params,alias),
                S.evaluate(~R,~add,~mul,~neg,~(+s => +j => source_input(~R,~t,~other,params,s,j)),a,lane,frame(alias,lane)),
                S.evaluate(~R,~add,~mul,~neg,~(+s => +j => source_input(~R,~t,~other,params,s,j)),b,lane,frame(alias,lane)),
                expr_ok(~R,~add,~mul,~neg,~t,~other,a,params,alias,lane),expr_ok(~R,~add,~mul,~neg,~t,~other,b,params,alias,lane))
    case S.Times{a,b}:
      binary_ok(~R,~(+c => C.denote(~R,~add,~mul,~neg,~t,c,lane)),~(x => y => C.Times{x,y}),~mul,~(+x => +y => {==}),
                L.expr(a,params,alias),L.expr(b,params,alias),
                S.evaluate(~R,~add,~mul,~neg,~(+s => +j => source_input(~R,~t,~other,params,s,j)),a,lane,frame(alias,lane)),
                S.evaluate(~R,~add,~mul,~neg,~(+s => +j => source_input(~R,~t,~other,params,s,j)),b,lane,frame(alias,lane)),
                expr_ok(~R,~add,~mul,~neg,~t,~other,a,params,alias,lane),expr_ok(~R,~add,~mul,~neg,~t,~other,b,params,alias,lane))
    case S.Negative{a}:
      neg_ok(~R,~(+c => C.denote(~R,~add,~mul,~neg,~t,c,lane)),~neg,~(+x => {==}),L.expr(a,params,alias),
             S.evaluate(~R,~add,~mul,~neg,~(+s => +j => source_input(~R,~t,~other,params,s,j)),a,lane,frame(alias,lane)),
             expr_ok(~R,~add,~mul,~neg,~t,~other,a,params,alias,lane))

# In the success case, certify all three parts of a store: the writable
# parameter, the addressed cell, and the value assigned to it.
def stored(~R: Data, ~eval: C.Expr -> R, r: Maybe<&2,C.Expr>, +out: Bool, +addr: Nat, +lane: Nat, +v: R) -> Type:
  match r:
    case None{}: Unit
    case Some{c}: ({out == True{} : Bool} & {addr == lane : Nat}) & {eval(c) == v : R}

def checked_store(~R: Data, ~eval: C.Expr -> R,
                  +out: Bool, +hit: Bool, +r: Maybe<&2,C.Expr>, +addr: Nat, +lane: Nat, +v: R,
                  address: if_true(~{addr == lane : Nat},hit), value: value_ok(~R,~eval,r,v)) ->
    stored(~R,~eval,L.gate(out,L.gate(hit,r)),out,addr,lane,v):
  match out hit r:
    case False{} _ _: Unit{}
    case True{} False{} _: Unit{}
    case True{} True{} None{}: Unit{}
    case True{} True{} Some{c}: (({==}, address), value)

def store_ok(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~t: Nat -> +List<Nat> -> R, ~other: Nat -> Nat -> R,
             +p: Nat, +i: S.Index, +e: S.Expr, +params: +List<L.Binding>, +alias: Maybe<&2,Nat>, +lane: Nat) ->
    stored(~R,~(+c => C.denote(~R,~add,~mul,~neg,~t,c,lane)),L.store(p,i,e,params,alias),
           L.is_output(L.binding(params,p)),S.index_value(i,lane,frame(alias,lane)),lane,
           S.evaluate(~R,~add,~mul,~neg,~(+s => +j => source_input(~R,~t,~other,params,s,j)),e,lane,frame(alias,lane))):
  checked_store(~R,~(+c => C.denote(~R,~add,~mul,~neg,~t,c,lane)),L.is_output(L.binding(params,p)),
                L.is_lane(i,alias),L.expr(e,params,alias),S.index_value(i,lane,frame(alias,lane)),lane,
                S.evaluate(~R,~add,~mul,~neg,~(+s => +j => source_input(~R,~t,~other,params,s,j)),e,lane,frame(alias,lane)),
                lane_ok(i,alias,lane),expr_ok(~R,~add,~mul,~neg,~t,~other,e,params,alias,lane))

def init_ok(~R: Data, ~eval: C.Expr -> R, ~addr: Nat -> Nat, ~rhs: Nat -> R,
            +out: Bool, +hit: Bool, +r: Maybe<&2,C.Expr>, +x: Nat, +lane: Nat,
            init: if_true(~{x == lane : Nat},hit), p: stored(~R,~eval,r,out,addr(lane),lane,rhs(lane))) ->
    stored(~R,~eval,L.gate(hit,r),out,addr(x),lane,rhs(x)):
  match hit:
    case False{}: Unit{}
    case True{}:
      %Equal.sym(Nat,x,lane,init) : stored(~R,~eval,r,out,addr(_),lane,rhs(_))
      p

def sound(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~t: Nat -> +List<Nat> -> R, ~other: Nat -> Nat -> R,
          +body: S.Body, +params: +List<L.Binding>, +lane: Nat) ->
    stored(~R,~(+c => C.denote(~R,~add,~mul,~neg,~t,c,lane)),L.compile(body,params),
           L.is_output(L.binding(params,S.dest(body))), S.address(body,lane),lane,
           S.result(~R,~add,~mul,~neg,~(+s => +j => source_input(~R,~t,~other,params,s,j)),body,lane)):
  match body:
    case S.Direct{p,i,e}: store_ok(~R,~add,~mul,~neg,~t,~other,p,i,e,params,None{},lane)
    case S.Declare{k,x,p,i,e}:
      init_ok(~R,~(+c => C.denote(~R,~add,~mul,~neg,~t,c,lane)),~(+v => S.index_value(i,lane,S.Bound{k,v})),
              ~(+v => S.evaluate(~R,~add,~mul,~neg,~(+s => +j => source_input(~R,~t,~other,params,s,j)),e,lane,S.Bound{k,v})),
              L.is_output(L.binding(params,p)),L.is_lane(x,None{}),L.store(p,i,e,params,Some{k}),
              S.index_value(x,lane,S.EmptyFrame{}),lane,lane_ok(x,None{},lane),
              store_ok(~R,~add,~mul,~neg,~t,~other,p,i,e,params,Some{k},lane))
