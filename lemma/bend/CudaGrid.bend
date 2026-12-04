# Physical one-dimensional launch coordinates. The host checks that the
# total launch fits in a signed CUDA int, so all arithmetic accepted by
# lower_index is exact for every launched block and thread.
import Base
import ./CudaSyntax.bend as S

type Index is Data:
  Thread{}
  Block{}
  Dim{}
  Local{id: Nat}
  Number{n: Nat}
  Cast{x: Index}
  Add{a: Index, b: Index}
  Mul{a: Index, b: Index}

def flat(block: Nat, width: Nat, thread: Nat) -> Nat:
  Nat.add(Nat.mul(block,width),thread)

def eval(i: Index, +block: Nat, +width: Nat, +thread: Nat, +frame: S.Locals) -> Nat:
  match i:
    case Thread{}: thread
    case Block{}: block
    case Dim{}: width
    case Local{id}: S.lookup(frame,id)
    case Number{n}: n
    case Cast{x}: eval(x,block,width,thread,frame)
    case Add{a,b}: Nat.add(eval(a,block,width,thread,frame),eval(b,block,width,thread,frame))
    case Mul{a,b}: Nat.mul(eval(a,block,width,thread,frame),eval(b,block,width,thread,frame))

def thread_index(single: Bool) -> Maybe<&2,S.Index>:
  match single:
    case True{}: Some{S.Lane{}}
    case False{}: None{}

def global_index(a: Index, b: Index) -> Maybe<&2,S.Index>:
  match a b:
    case Mul{Block{},Dim{}} Thread{}: Some{S.Lane{}}
    case _ _: None{}

def lower_index(i: Index, +single: Bool) -> Maybe<&2,S.Index>:
  match i:
    case Thread{}: thread_index(single)
    case Local{id}: Some{S.Var{id}}
    case Number{n}: Some{S.Number{n}}
    case Cast{x}: Maybe.map(&2,S.Index,S.Index,j => S.Cast{j},lower_index(x,single))
    case Add{a,b}: global_index(a,b)
    case _: None{}

def first(single: Bool, +block: Nat) -> Data:
  match single:
    case True{}: {block == 0n : Nat}
    case False{}: Unit

def valid(result: Maybe<&2,S.Index>, +lane: Nat, +frame: S.Locals, +v: Nat) -> Data:
  match result:
    case None{}: Unit
    case Some{j}: {S.index_value(j,lane,frame) == v : Nat}

def cast_valid(+r: Maybe<&2,S.Index>, +lane: Nat, +frame: S.Locals, +v: Nat, ok: valid(r,lane,frame,v)) ->
    valid(Maybe.map(&2,S.Index,S.Index,j => S.Cast{j},r),lane,frame,v):
  match r:
    case None{}: Unit{}
    case Some{j}: ok

def thread_valid(+single: Bool, +block: Nat, +width: Nat, +thread: Nat, +frame: S.Locals,
                 guard: first(single,block)) ->
    valid(thread_index(single),flat(block,width,thread),frame,thread):
  match single:
    case False{}: Unit{}
    case True{}:
      %Equal.sym(Nat,block,0n,guard) : {flat(_,width,thread) == thread : Nat}
      {==}

def global_valid(+a: Index, +b: Index, +block: Nat, +width: Nat, +thread: Nat, +frame: S.Locals) ->
    valid(global_index(a,b),flat(block,width,thread),frame,
          Nat.add(eval(a,block,width,thread,frame),eval(b,block,width,thread,frame))):
  match a b:
    case Mul{Block{},Dim{}} Thread{}: {==}
    case Mul{Block{},Dim{}} Block{}: Unit{}
    case Mul{Block{},Dim{}} Dim{}: Unit{}
    case Mul{Block{},Dim{}} Local{id}: Unit{}
    case Mul{Block{},Dim{}} Number{n}: Unit{}
    case Mul{Block{},Dim{}} Cast{x}: Unit{}
    case Mul{Block{},Dim{}} Add{a,b}: Unit{}
    case Mul{Block{},Dim{}} Mul{u,v}: Unit{}
    case Mul{Block{},Thread{}} _: Unit{}
    case Mul{Block{},Block{}} _: Unit{}
    case Mul{Block{},Local{id}} _: Unit{}
    case Mul{Block{},Number{n}} _: Unit{}
    case Mul{Block{},Cast{x}} _: Unit{}
    case Mul{Block{},Add{a,b}} _: Unit{}
    case Mul{Block{},Mul{u,v}} _: Unit{}
    case Mul{Thread{},_} _: Unit{}
    case Mul{Dim{},_} _: Unit{}
    case Mul{Local{id},_} _: Unit{}
    case Mul{Number{n},_} _: Unit{}
    case Mul{Cast{x},_} _: Unit{}
    case Mul{Add{a,b},_} _: Unit{}
    case Mul{Mul{u,v},_} _: Unit{}
    case Thread{} _: Unit{}
    case Block{} _: Unit{}
    case Dim{} _: Unit{}
    case Local{id} _: Unit{}
    case Number{n} _: Unit{}
    case Cast{x} _: Unit{}
    case Add{a,b} _: Unit{}

def sound(+i: Index, +single: Bool, +block: Nat, +width: Nat, +thread: Nat, +frame: S.Locals,
          guard: first(single,block)) ->
    valid(lower_index(i,single),flat(block,width,thread),frame,eval(i,block,width,thread,frame)):
  match i:
    case Thread{}: thread_valid(single,block,width,thread,frame,guard)
    case Block{}: Unit{}
    case Dim{}: Unit{}
    case Local{id}: {==}
    case Number{n}: {==}
    case Cast{x}:
      cast_valid(lower_index(x,single),flat(block,width,thread),frame,eval(x,block,width,thread,frame),
                 sound(x,single,block,width,thread,frame,guard))
    case Add{a,b}: global_valid(a,b,block,width,thread,frame)
    case Mul{a,b}: Unit{}
