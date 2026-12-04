# Changing coordinates preserves the full store issued by each physical thread.
import Base
import ./CudaGrid.bend as G
import ./CudaGridBody.bend as H
import ./CudaSyntax.bend as S

def valid(~R: Data, ~eval: S.Expr -> R, r: Maybe<&2,S.Expr>, +v: R) -> Data:
  match r:
    case None{}: Unit
    case Some{e}: {eval(e) == v : R}

def read_ok(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~input: Nat -> Nat -> R,
            +slot: Nat, +r: Maybe<&2,S.Index>, +lane: Nat, +frame: S.Locals, +v: Nat,
            ok: G.valid(r,lane,frame,v)) ->
    valid(~R,~(+e => S.evaluate(~R,~add,~mul,~neg,~input,e,lane,frame)),
          Maybe.map(&2,S.Index,S.Expr,i => S.Read{slot,i},r),input(slot,v)):
  match r:
    case None{}: Unit{}
    case Some{i}: Equal.cong(Nat,R,x => input(slot,x),S.index_value(i,lane,frame),v,ok)

def binary_ok(~R: Data, ~eval: S.Expr -> R, ~make: S.Expr -> S.Expr -> S.Expr, ~op: R -> R -> R,
              ~rule: @+a: S.Expr -> @+b: S.Expr -> {eval(make(a,b)) == op(eval(a),eval(b)) : R},
              +l: Maybe<&2,S.Expr>, +r: Maybe<&2,S.Expr>, +x: R, +y: R,
              left: valid(~R,~eval,l,x), right: valid(~R,~eval,r,y)) ->
    valid(~R,~eval,H.binary(~make,l,r),op(x,y)):
  match l r:
    case None{} _: Unit{}
    case Some{a} None{}: Unit{}
    case Some{a} Some{b}:
      %right : {eval(make(a,b)) == op(x,_) : R}
      %left : {eval(make(a,b)) == op(_,eval(b)) : R}
      rule(a,b)

def neg_ok(~R: Data, ~eval: S.Expr -> R, ~neg: R -> R,
           ~rule: @+a: S.Expr -> {eval(S.Negative{a}) == neg(eval(a)) : R},
           +r: Maybe<&2,S.Expr>, +v: R, ok: valid(~R,~eval,r,v)) ->
    valid(~R,~eval,Maybe.map(&2,S.Expr,S.Expr,x => S.Negative{x},r),neg(v)):
  match r:
    case None{}: Unit{}
    case Some{e}:
      %ok : {eval(S.Negative{e}) == neg(_) : R}
      rule(e)

def expr_ok(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~input: Nat -> Nat -> R,
            +e: H.Expr, +single: Bool, +block: Nat, +width: Nat, +thread: Nat, +frame: S.Locals,
            +guard: G.first(single,block)) ->
    valid(~R,~(+q => S.evaluate(~R,~add,~mul,~neg,~input,q,G.flat(block,width,thread),frame)),H.expr(e,single),
          H.evaluate(~R,~add,~mul,~neg,~input,e,block,width,thread,frame)):
  match e:
    case H.Read{p,i}:
      read_ok(~R,~add,~mul,~neg,~input,p,G.lower_index(i,single),G.flat(block,width,thread),frame,
              G.eval(i,block,width,thread,frame),G.sound(i,single,block,width,thread,frame,guard))
    case H.Plus{a,b}:
      binary_ok(~R,~(+q => S.evaluate(~R,~add,~mul,~neg,~input,q,G.flat(block,width,thread),frame)),
        ~(x => y => S.Plus{x,y}),~add,~(+x => +y => {==}),
        H.expr(a,single),H.expr(b,single),H.evaluate(~R,~add,~mul,~neg,~input,a,block,width,thread,frame),
        H.evaluate(~R,~add,~mul,~neg,~input,b,block,width,thread,frame),
        expr_ok(~R,~add,~mul,~neg,~input,a,single,block,width,thread,frame,guard),
        expr_ok(~R,~add,~mul,~neg,~input,b,single,block,width,thread,frame,guard))
    case H.Minus{a,b}:
      binary_ok(~R,~(+q => S.evaluate(~R,~add,~mul,~neg,~input,q,G.flat(block,width,thread),frame)),
        ~(x => y => S.Minus{x,y}),~(+x => +y => add(x,neg(y))),~(+x => +y => {==}),
        H.expr(a,single),H.expr(b,single),H.evaluate(~R,~add,~mul,~neg,~input,a,block,width,thread,frame),
        H.evaluate(~R,~add,~mul,~neg,~input,b,block,width,thread,frame),
        expr_ok(~R,~add,~mul,~neg,~input,a,single,block,width,thread,frame,guard),
        expr_ok(~R,~add,~mul,~neg,~input,b,single,block,width,thread,frame,guard))
    case H.Times{a,b}:
      binary_ok(~R,~(+q => S.evaluate(~R,~add,~mul,~neg,~input,q,G.flat(block,width,thread),frame)),
        ~(x => y => S.Times{x,y}),~mul,~(+x => +y => {==}),
        H.expr(a,single),H.expr(b,single),H.evaluate(~R,~add,~mul,~neg,~input,a,block,width,thread,frame),
        H.evaluate(~R,~add,~mul,~neg,~input,b,block,width,thread,frame),
        expr_ok(~R,~add,~mul,~neg,~input,a,single,block,width,thread,frame,guard),
        expr_ok(~R,~add,~mul,~neg,~input,b,single,block,width,thread,frame,guard))
    case H.Negative{a}:
      neg_ok(~R,~(+q => S.evaluate(~R,~add,~mul,~neg,~input,q,G.flat(block,width,thread),frame)),~neg,~(+q => {==}),
        H.expr(a,single),H.evaluate(~R,~add,~mul,~neg,~input,a,block,width,thread,frame),
        expr_ok(~R,~add,~mul,~neg,~input,a,single,block,width,thread,frame,guard))

def stored(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~input: Nat -> Nat -> R,
           r: Maybe<&2,S.Body>, +p: Nat, +addr: Nat, +v: R, +lane: Nat) -> Type:
  match r:
    case None{}: Unit
    case Some{b}:
      ({S.dest(b) == p : Nat} & {S.address(b,lane) == addr : Nat}) &
      {S.result(~R,~add,~mul,~neg,~input,b,lane) == v : R}

def direct_ok(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~input: Nat -> Nat -> R,
              +p: Nat, +i: Maybe<&2,S.Index>, +e: Maybe<&2,S.Expr>, +lane: Nat, +addr: Nat, +v: R,
              index: G.valid(i,lane,S.EmptyFrame{},addr),
              value: valid(~R,~(+q => S.evaluate(~R,~add,~mul,~neg,~input,q,lane,S.EmptyFrame{})),e,v)) ->
    stored(~R,~add,~mul,~neg,~input,H.direct(p,i,e),p,addr,v,lane):
  match i e:
    case None{} _: Unit{}
    case Some{x} None{}: Unit{}
    case Some{x} Some{y}: (({==},index),value)

def decl_ok(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~input: Nat -> Nat -> R,
            +k: Nat, +init: Maybe<&2,S.Index>, +p: Nat, +i: Maybe<&2,S.Index>, +e: Maybe<&2,S.Expr>,
            +lane: Nat, +initial: Nat, +addr: Nat, +v: R,
            init_ok: G.valid(init,lane,S.EmptyFrame{},initial),
            index: G.valid(i,lane,S.Bound{k,initial},addr),
            value: valid(~R,~(+q => S.evaluate(~R,~add,~mul,~neg,~input,q,lane,S.Bound{k,initial})),e,v)) ->
    stored(~R,~add,~mul,~neg,~input,H.declared(k,init,p,i,e),p,addr,v,lane):
  match init i e:
    case None{} _ _: Unit{}
    case Some{u} None{} _: Unit{}
    case Some{u} Some{x} None{}: Unit{}
    case Some{u} Some{x} Some{y}:
      +z = S.index_value(u,lane,S.EmptyFrame{})
      %Equal.sym(Nat,z,initial,init_ok) :
        ({p == p : Nat} & {S.index_value(x,lane,S.Bound{k,_}) == addr : Nat}) &
        {S.evaluate(~R,~add,~mul,~neg,~input,y,lane,S.Bound{k,_}) == v : R}
      (({==},index),value)

def sound(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~input: Nat -> Nat -> R,
          +body: H.Body, +single: Bool, +block: Nat, +width: Nat, +thread: Nat, +guard: G.first(single,block)) ->
    stored(~R,~add,~mul,~neg,~input,H.lower(body,single),H.dest(body),H.address(body,block,width,thread),
           H.result(~R,~add,~mul,~neg,~input,body,block,width,thread),G.flat(block,width,thread)):
  match body:
    case H.Direct{p,i,e}:
      +frame : S.Locals = S.EmptyFrame{}
      direct_ok(~R,~add,~mul,~neg,~input,p,G.lower_index(i,single),H.expr(e,single),G.flat(block,width,thread),
        G.eval(i,block,width,thread,frame),H.evaluate(~R,~add,~mul,~neg,~input,e,block,width,thread,frame),
        G.sound(i,single,block,width,thread,frame,guard),expr_ok(~R,~add,~mul,~neg,~input,e,single,block,width,thread,frame,guard))
    case H.Declare{k,u,p,i,e}:
      +init = G.eval(u,block,width,thread,S.EmptyFrame{})
      +frame : S.Locals = S.Bound{k,init}
      decl_ok(~R,~add,~mul,~neg,~input,k,G.lower_index(u,single),p,G.lower_index(i,single),H.expr(e,single),
        G.flat(block,width,thread),init,G.eval(i,block,width,thread,frame),H.evaluate(~R,~add,~mul,~neg,~input,e,block,width,thread,frame),
        G.sound(u,single,block,width,thread,S.EmptyFrame{},guard),G.sound(i,single,block,width,thread,frame,guard),
        expr_ok(~R,~add,~mul,~neg,~input,e,single,block,width,thread,frame,guard))
