# A read is safe exactly when it names a declared input and addresses this
# lane. Check every leaf of the raw syntax by interpreting every binary
# operator as conjunction and negation as identity. This observes reads
# even when ordinary floating-point arithmetic would discard their values.
import Base
import ./Kernel.bend as K
import ./CudaSyntax.bend as S
import ./CudaLower.bend as D
import ./CudaLowerSound.bend as B
import ./CudaPointwise.bend as C

def vector_cell(~lane: Nat, id: Nat, coords: +List<Nat>) -> Bool:
  match coords:
    case Con{i,Nil{}}: Nat.is_eq(i,lane)
    case _: False{}

def all_reads(~lane: Nat, ~params: +List<D.Binding>, body: S.Body) -> Bool:
  S.result(~Bool,~Bool.and,~Bool.and,~(x => x),
    ~(+s => +j => B.source_input(~Bool,~(+id => +indices => vector_cell(~lane,id,indices)),
                                 ~(+s => +j => False{}),params,s,j)),body,lane)

def reflexive(+i: Nat) -> {Nat.is_eq(i,i) == True{} : Bool}:
  match i:
    case 0n: {==}
    case 1n+p: reflexive(p)

def checked(~lane: Nat, e: C.Expr) -> Bool:
  C.denote(~Bool,~Bool.and,~Bool.and,~(x => x),~(+id => +indices => vector_cell(~lane,id,indices)),e,lane)

def both(+a: Bool, +b: Bool, x: {a == True{} : Bool}, y: {b == True{} : Bool}) ->
    {Bool.and(a,b) == True{} : Bool}:
  %Equal.sym(Bool,a,True{},x) : {Bool.and(_,b) == True{} : Bool}
  y

def all_checked(~lane: Nat, +e: C.Expr) -> {checked(~lane,e) == True{} : Bool}:
  match e:
    case C.Load{id}: reflexive(lane)
    case C.Plus{a,b}: both(checked(~lane,a),checked(~lane,b),all_checked(~lane,a),all_checked(~lane,b))
    case C.Minus{a,b}: both(checked(~lane,a),checked(~lane,b),all_checked(~lane,a),all_checked(~lane,b))
    case C.Times{a,b}: both(checked(~lane,a),checked(~lane,b),all_checked(~lane,a),all_checked(~lane,b))
    case C.Negative{a}: all_checked(~lane,a)

def on_success(r: Maybe<&2,K.Defs>, +safe: Bool) -> Type:
  match r:
    case None{}: Unit
    case Some{defs}: {safe == True{} : Bool}

def inferred(~lane: Nat, +r: Maybe<&2,C.Expr>, +out: Bool, +addr: Nat, +safe: Bool,
             p: B.stored(~Bool,~(e => checked(~lane,e)),r,out,addr,lane,safe)) ->
    on_success(Maybe.map(&2,C.Expr,K.Defs,e => C.compile(e),r),safe):
  match r:
    case None{}: Unit{}
    case Some{e}:
      (location,v) = p
      Equal.trans(Bool,safe,checked(~lane,e),True{},Equal.sym(Bool,checked(~lane,e),safe,v),all_checked(~lane,e))

def sound(~lane: Nat, ~params: +List<D.Binding>, +body: S.Body, +defs: K.Defs,
          accepted: {D.ir(body,params) == Some{defs} : Maybe<&2,K.Defs>}) ->
    {all_reads(~lane,~params,body) == True{} : Bool}:
  %accepted : on_success(_,all_reads(~lane,~params,body))
  inferred(~lane,D.compile(body,params),D.is_output(D.binding(params,S.dest(body))),S.address(body,lane),
    all_reads(~lane,~params,body),
    B.sound(~Bool,~Bool.and,~Bool.and,~(x => x),~(+id => +indices => vector_cell(~lane,id,indices)),
            ~(+s => +j => False{}),body,params,lane))
