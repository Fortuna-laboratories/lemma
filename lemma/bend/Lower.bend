# Operational source semantics. A local holds an entire tensor or a history
# of tensors. Only the final observation chooses an element of each row.
import Base
import ./Prelude.bend as P
import ./Kernel.bend as K
import ./Loop.bend as L

# Sizes and index literals share Kernel's specialization table.
type Size is Data:
  SZero{}
  SLit{k: Nat}
  SSize{id: Nat}

def size(~n: Nat -> Nat, d: Size) -> Nat:
  match d:
    case SZero{}: 0n
    case SLit{k}: k
    case SSize{id}: n(id)

def drop_n(d: Nat, xs: +List<Nat>) -> +List<Nat>:
  match d xs:
    case 0n xs: xs
    case 1n+p Nil{}: []
    case 1n+p Con{x, rest}: drop_n(p, rest)

def mask_idx(mask: +List<Bool>, at: +List<Nat>) -> +List<Nat>:
  match mask at:
    case Con{keep, ms} Con{i, rest}: L.pick(~Nat, keep, i, 0n) <> mask_idx(ms, rest)
    case mask at: []

def insert_at(axis: Nat, pos: Nat, at: +List<Nat>) -> +List<Nat>:
  match axis at:
    case 0n at: pos <> at
    case 1n+p Con{i, rest}: i <> insert_at(p, pos, rest)
    case 1n+p Nil{}: [pos]

def replace_at(axis: Nat, pos: Nat, at: +List<Nat>) -> +List<Nat>:
  match axis at:
    case 0n Con{i, rest}: pos <> rest
    case 1n+p Con{i, rest}: i <> replace_at(p, pos, rest)
    case axis Nil{}: []

def shift_at(+axis: Nat, start: Nat, +at: +List<Nat>) -> +List<Nat>:
  replace_at(axis, Nat.add(K.get(at, axis), start), at)

def append_nat(xs: +List<Nat>, i: Nat) -> +List<Nat>:
  match xs:
    case Nil{}: [i]
    case Con{x, rest}: x <> append_nat(rest, i)

def last_idx(at: +List<Nat>) -> Nat:
  match at:
    case Nil{}: 0n
    case Con{i, Nil{}}: i
    case Con{i, Con{h, t}}: last_idx(h <> t)

def set_last(at: +List<Nat>, k: Nat) -> +List<Nat>:
  match at:
    case Nil{}: [k]
    case Con{i, Nil{}}: [k]
    case Con{i, Con{h, t}}: i <> set_last(h <> t, k)

def axis_at(keep: Bool, +axis: Nat, +k: Nat, +at: +List<Nat>) -> +List<Nat>:
  L.pick(~(+List<Nat>), keep, replace_at(axis, k, at), insert_at(axis, k, at))

def coord_op(code: Nat, a: Nat, b: Nat) -> Nat:
  match code:
    case 0n: Nat.div(a,b)
    case 1n+p: Nat.mod(a,b)

type Ten is Data:
  TConst{id: Nat}
  TInput{id: Nat}
  TAdd{a: Ten, b: Ten}
  TMul{a: Ten, b: Ten}
  TSub{a: Ten, b: Ten}
  TDiv{a: Ten, b: Ten}
  TMax{a: Ten, b: Ten}
  TNeg{a: Ten}
  TFn{code: Nat, a: Ten}
  TBroadcast{a: Ten, pad: Nat, mask: +List<Bool>}
  TView{a: Ten, axes: K.IList}
  TIdx{a: Ten, axis: Nat, pos: Nat}
  TSlice{a: Ten, axis: Nat, start: Nat}
  TSum{a: Ten, axis: Nat, size: Size, keepdim: Bool}
  TSumAll{a: Ten, dims: +List<Size>}
  TLinear{x: Ten, w: Ten, width: Size}

# Work for an element consists of the remaining reduction axes, the
# number of terms left on the current axis, and its coordinate or prefix.
# A recursive call descends into a tensor operand, the next axis, or the
# preceding term. All three are runtime Data.
def dims(v: Ten) -> +List<Size>:
  match v:
    case TSum{a, axis, d, keep}: [d]
    case TSumAll{a, ds}: ds
    case TLinear{x, w, d}: [d]
    case v: []

def first_size(~n: Nat -> Nat, ds: +List<Size>) -> Nat:
  match ds:
    case Nil{}: 0n
    case Con{d, rest}: size(~n, d)

def start_at(v: Ten, at: +List<Nat>) -> +List<Nat>:
  match v:
    case TSumAll{a, ds}: []
    case v: at

def walk(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R,
          ~c: Nat -> R, ~t: Nat -> +List<Nat> -> R, ~n: Nat -> Nat, +v: Ten, +ds: +List<Size>, +count: Nat, +at: +List<Nat>) -> R:
  match v:
    case TConst{id}: c(id)
    case TInput{id}: t(id, at)
    case TAdd{a, b}:
      x = walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, a, dims(a), first_size(~n, dims(a)), start_at(a, at))
      +y = walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, b, dims(b), first_size(~n, dims(b)), start_at(b, at))
      add(x, y)
    case TMul{a, b}:
      x = walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, a, dims(a), first_size(~n, dims(a)), start_at(a, at))
      +y = walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, b, dims(b), first_size(~n, dims(b)), start_at(b, at))
      mul(x, y)
    case TSub{a, b}:
      x = walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, a, dims(a), first_size(~n, dims(a)), start_at(a, at))
      +y = walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, b, dims(b), first_size(~n, dims(b)), start_at(b, at))
      add(x, neg(y))
    case TDiv{a, b}:
      x = walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, a, dims(a), first_size(~n, dims(a)), start_at(a, at))
      +y = walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, b, dims(b), first_size(~n, dims(b)), start_at(b, at))
      mul(x, fn(2n, y))
    case TMax{a, b}:
      x = walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, a, dims(a), first_size(~n, dims(a)), start_at(a, at))
      +y = walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, b, dims(b), first_size(~n, dims(b)), start_at(b, at))
      add(y, fn(4n, add(x, neg(y))))
    case TNeg{a}:
      neg(walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, a, dims(a), first_size(~n, dims(a)), start_at(a, at)))
    case TFn{code, a}:
      fn(code, walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, a, dims(a), first_size(~n, dims(a)), start_at(a, at)))
    case TBroadcast{a, pad, mask}:
      walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, a, dims(a), first_size(~n, dims(a)), start_at(a, mask_idx(mask, drop_n(pad, at))))
    case TView{a, axes}:
      coords = K.indices(~(+id => +i => +j => 0n), ~coord_op, ~n, axes, at)
      walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, a, dims(a), first_size(~n, dims(a)), start_at(a, coords))
    case TIdx{a, axis, pos}:
      walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, a, dims(a), first_size(~n, dims(a)), start_at(a, insert_at(axis, pos, at)))
    case TSlice{a, axis, start}:
      walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, a, dims(a), first_size(~n, dims(a)), start_at(a, shift_at(axis, start, at)))
    case TSum{a, axis, d, keep}:
      match count:
        case 0n: c(0n)
        case 1n+p:
          add(walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, v, ds, p, at),
              walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, a, dims(a), first_size(~n, dims(a)), start_at(a, axis_at(keep, axis, p, at))))
    case TSumAll{a, all}:
      match ds:
        case Nil{}: walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, a, dims(a), first_size(~n, dims(a)), start_at(a, at))
        case Con{d, tail}:
          match count:
            case 0n: c(0n)
            case 1n+p:
              add(walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, v, ds, p, at),
                  walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, v, tail, first_size(~n, tail), append_nat(at, p)))
    case TLinear{x, w, d}:
      match count:
        case 0n: c(0n)
        case 1n+p:
          a = walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, w, dims(w), first_size(~n, dims(w)), start_at(w, [last_idx(at), p]))
          b = walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, x, dims(x), first_size(~n, dims(x)), start_at(x, set_last(at, p)))
          add(walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, v, ds, p, at), mul(a, b))

def teval(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R,
          ~c: Nat -> R, ~t: Nat -> +List<Nat> -> R, ~n: Nat -> Nat, +v: Ten, +at: +List<Nat>) -> R:
  walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, v, dims(v), first_size(~n, dims(v)), start_at(v, at))

# Pointwise laws that expose the indexed folds to Kernel's sum calculus.
def sum_axis(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R,
          ~c: Nat -> R, ~t: Nat -> +List<Nat> -> R, ~n: Nat -> Nat, +a: Ten, +axis: Nat, +d: Size, +keep: Bool,
             +at: +List<Nat>, +m: Nat) ->
    {walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, TSum{a, axis, d, keep}, [d], m, at) ==
     P.sum(~R, ~add, ~(c(0n)), ~(+k => teval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, a, axis_at(keep, axis, k, at))), m) : R}:
  match m:
    case 0n: {==}
    case 1n+p:
      Equal.cong(R, R, z => add(z, teval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, a, axis_at(keep, axis, p, at))),
        walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, TSum{a, axis, d, keep}, [d], p, at),
        P.sum(~R, ~add, ~(c(0n)), ~(+k => teval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, a, axis_at(keep, axis, k, at))), p),
        sum_axis(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, a, axis, d, keep, at, p))

def dot_term(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R,
          ~c: Nat -> R, ~t: Nat -> +List<Nat> -> R, ~n: Nat -> Nat, x: Ten, w: Ten, +at: +List<Nat>, +k: Nat) -> R:
  mul(teval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, w, [last_idx(at), k]), teval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, x, set_last(at, k)))

def sum_linear(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R,
          ~c: Nat -> R, ~t: Nat -> +List<Nat> -> R, ~n: Nat -> Nat, +x: Ten, +w: Ten, +d: Size, +at: +List<Nat>, +m: Nat) ->
    {walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, TLinear{x, w, d}, [d], m, at) ==
     P.sum(~R, ~add, ~(c(0n)), ~(+k => dot_term(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, x, w, at, k)), m) : R}:
  match m:
    case 0n: {==}
    case 1n+p:
      Equal.cong(R, R, z => add(z, dot_term(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, x, w, at, p)),
        walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, TLinear{x, w, d}, [d], p, at),
        P.sum(~R, ~add, ~(c(0n)), ~(+k => dot_term(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, x, w, at, k)), p),
        sum_linear(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, x, w, d, at, p))

# Sum a prefix of one axis and recursively sum the remaining axes.
def grid(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R,
          ~c: Nat -> R, ~t: Nat -> +List<Nat> -> R, ~n: Nat -> Nat, +a: Ten, ds: +List<Size>, +m: Nat, +at: +List<Nat>) -> R:
  match ds:
    case Nil{}: teval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, a, at)
    case Con{d, +tail}:
      P.sum(~R, ~add, ~(c(0n)), ~(+k => grid(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, a, tail, first_size(~n, tail), append_nat(at, k))), m)

def sum_grid(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R,
          ~c: Nat -> R, ~t: Nat -> +List<Nat> -> R, ~n: Nat -> Nat, +a: Ten, +all: +List<Size>, +ds: +List<Size>,
             +m: Nat, +at: +List<Nat>) ->
    {walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, TSumAll{a, all}, ds, m, at) == grid(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, a, ds, m, at) : R}:
  match ds:
    case Nil{}: {==}
    case Con{d, tail}:
      match m:
        case 0n: {==}
        case 1n+p:
          +v = {TSumAll{a, all} : Ten}
          +left = walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, v, ds, p, at)
          +right = grid(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, a, ds, p, at)
          +x = walk(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, v, tail, first_size(~n, tail), append_nat(at, p))
          +y = grid(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, a, tail, first_size(~n, tail), append_nat(at, p))
          Equal.trans(R, add(left, x), add(right, x), add(right, y),
            Equal.cong(R, R, z => add(z, x), left, right, sum_grid(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, a, all, ds, p, at)),
            Equal.cong(R, R, z => add(right, z), x, y,
              sum_grid(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, a, all, tail, first_size(~n, tail), append_nat(at, p))))

type SIdx is Data:
  IConst{v: Size}
  ICounter{}
  IAddConst{c: Size}

def position(~n: Nat -> Nat, i: SIdx, j: Nat) -> Nat:
  match i:
    case IConst{v}: size(~n, v)
    case ICounter{}: j
    case IAddConst{c}: Nat.add(j, size(~n, c))

type SExp is Data:
  SGet{slot: Nat}
  SInput{id: Nat}
  SConst{id: Nat}
  SAdd{a: SExp, b: SExp}
  SMul{a: SExp, b: SExp}
  SSub{a: SExp, b: SExp}
  SDiv{a: SExp, b: SExp}
  SMax{a: SExp, b: SExp}
  SNeg{a: SExp}
  SFn{code: Nat, a: SExp}
  SBroadcast{a: SExp, pad: Nat, mask: +List<Bool>}
  SView{a: SExp, axes: K.IList}
  SIdxAt{a: SExp, axis: Nat, ix: SIdx}
  SSliceAt{a: SExp, axis: Nat, start: Size}
  SSum{a: SExp, axis: Nat, size: Size, keepdim: Bool}
  SSumAll{a: SExp, dims: +List<Size>}
  SLinear{x: SExp, w: SExp, width: Size}

def seval(~n: Nat -> Nat, e: SExp, +j: Nat, +s: L.State<Ten>) -> Ten:
  match e:
    case SGet{slot}: L.val(~Ten, ~(TConst{0n}), s, slot)
    case SInput{id}: TInput{id}
    case SConst{id}: TConst{id}
    case SAdd{a, b}: TAdd{seval(~n, a, j, s), seval(~n, b, j, s)}
    case SMul{a, b}: TMul{seval(~n, a, j, s), seval(~n, b, j, s)}
    case SSub{a, b}: TSub{seval(~n, a, j, s), seval(~n, b, j, s)}
    case SDiv{a, b}: TDiv{seval(~n, a, j, s), seval(~n, b, j, s)}
    case SMax{a, b}: TMax{seval(~n, a, j, s), seval(~n, b, j, s)}
    case SNeg{a}: TNeg{seval(~n, a, j, s)}
    case SFn{code, a}: TFn{code, seval(~n, a, j, s)}
    case SBroadcast{a, pad, mask}: TBroadcast{seval(~n, a, j, s), pad, mask}
    case SView{a, axes}: TView{seval(~n,a,j,s),axes}
    case SIdxAt{a, axis, ix}: TIdx{seval(~n, a, j, s), axis, position(~n, ix, j)}
    case SSliceAt{a, axis, start}: TSlice{seval(~n, a, j, s), axis, size(~n, start)}
    case SSum{a, axis, d, keep}: TSum{seval(~n, a, j, s), axis, d, keep}
    case SSumAll{a, ds}: TSumAll{seval(~n, a, j, s), ds}
    case SLinear{x, w, d}: TLinear{seval(~n, x, j, s), seval(~n, w, j, s), d}

type SBlock is Data:
  SStop{}
  SNew{slot: Nat, rest: SBlock}
  SLet{slot: Nat, e: SExp, rest: SBlock}
  SPush{slot: Nat, e: SExp, rest: SBlock}
  SLoop{count: Size, body: SBlock, rest: SBlock}

# Execute a block count times. A recursive call either descends into a
# sub-block or repeats the same block for a smaller remaining count.
def sloop(~n: Nat -> Nat, +b: SBlock, count: Nat, +j: Nat, +s: L.State<Ten>) -> L.State<Ten>:
  match b count:
    case b 0n: s
    case SStop{} 1n+p: s
    case SNew{slot, rest} 1n+p:
      sloop(~n, b, p, 1n+j, sloop(~n, rest, 1n, j, L.Rows{slot, L.Empty{}, s}))
    case SLet{slot, e, rest} 1n+p:
      sloop(~n, b, p, 1n+j, sloop(~n, rest, 1n, j, L.Val{slot, seval(~n, e, j, s), s}))
    case SPush{slot, e, rest} 1n+p:
      rows = {L.Snoc{L.rows(~Ten, s, slot), seval(~n, e, j, s)} : L.Hist<Ten>}
      sloop(~n, b, p, 1n+j, sloop(~n, rest, 1n, j, L.Rows{slot, rows, s}))
    case SLoop{d, body, rest} 1n+p:
      after = sloop(~n, body, size(~n, d), 0n, s)
      sloop(~n, b, p, 1n+j, sloop(~n, rest, 1n, j, after))

def sexec(~n: Nat -> Nat, b: SBlock, j: Nat, s: L.State<Ten>) -> L.State<Ten>:
  sloop(~n, b, 1n, j, s)

def hist_at(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R,
            ~c: Nat -> R, ~t: Nat -> +List<Nat> -> R, ~n: Nat -> Nat, h: L.Hist<Ten>, +at: +List<Nat>) -> L.Hist<R>:
  match h:
    case L.Empty{}: L.Empty{}
    case L.Snoc{before, last}:
      L.Snoc{hist_at(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, before, at), teval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, last, at)}

# Values of the structured sequence language. Its call frame is a list of
# values, with the most recent binding first. A prefix changes the live
# shape of a tensor while keeping its elements at the same coordinates.
type Val is Data:
  VNone{}
  VInt{k: Nat}
  VTen{shape: +List<Nat>, t: Ten}
  VSeq{xs: +List<Val>}
  VTup{xs: +List<Val>}

def number(v: Val) -> Nat:
  match v:
    case VInt{k}: k
    case v: 0n

def tensor(v: Val) -> Ten:
  match v:
    case VTen{sh, t}: t
    case v: TConst{0n}

def shape(v: Val) -> +List<Nat>:
  match v:
    case VTen{sh, t}: sh
    case v: []

def items(v: Val) -> +List<Val>:
  match v:
    case VSeq{xs}: xs
    case VTup{xs}: xs
    case v: []

def nth(xs: +List<Val>, k: Nat) -> Val:
  match xs k:
    case Nil{} k: VNone{}
    case Con{v, vs} 0n: v
    case Con{v, vs} 1n+p: nth(vs, p)

def length(xs: +List<Val>) -> Nat:
  match xs:
    case Nil{}: 0n
    case Con{v, vs}: 1n+length(vs)

def range(count: Nat, +start: Nat) -> +List<Val>:
  match count:
    case 0n: []
    case 1n+p: VInt{start} <> range(p, 1n+start)

def map_vals(~f: @+v: Val -> Val, xs: +List<Val>) -> +List<Val>:
  match xs:
    case Nil{}: []
    case Con{v, vs}: f(v) <> map_vals(~f, vs)

# A fresh list receives exactly one value per iteration, in source order.
def append_loop(~body: @+v: Val -> Val, xs: +List<Val>) -> +List<Val>:
  match xs:
    case Nil{}: []
    case Con{v, vs}: body(v) <> append_loop(~body, vs)

def zip_vals(xs: +List<Val>, ys: +List<Val>) -> +List<Val>:
  match xs ys:
    case Con{x, xt} Con{y, yt}: VTup{x <> items(y)} <> zip_vals(xt, yt)
    case xs ys: []

def drop_vals(k: Nat, xs: +List<Val>) -> +List<Val>:
  match k xs:
    case 0n xs: xs
    case 1n+p Con{v, vs}: drop_vals(p, vs)
    case 1n+p Nil{}: []

def take_vals(k: Nat, xs: +List<Val>) -> +List<Val>:
  match k xs:
    case 1n+p Con{v, vs}: v <> take_vals(p, vs)
    case k xs: []

def slice_vals(xs: +List<Val>, start: Nat, count: Nat) -> +List<Val>:
  take_vals(count, drop_vals(start, xs))

# A result dimension is fixed, or comes from an operand (including a prefix).
type Dims is Data:
  DNil{}
  DFixed{d: Size, ds: Dims}
  DAxis{right: Bool, axis: Nat, ds: Dims}

def result_shape(~n: Nat -> Nat, ds: Dims, +a: Val, +b: Val) -> +List<Nat>:
  match ds:
    case DNil{}: []
    case DFixed{d, rest}: size(~n, d) <> result_shape(~n, rest, a, b)
    case DAxis{right, axis, rest}:
      K.get(shape(L.pick(~Val, right, b, a)), axis) <> result_shape(~n, rest, a, b)

type Prim is Data:
  Plus{}
  Minus{}
  Axis{i: Nat}
  Len{}
  Range{}
  Pack{}
  Nth{}
  FromEnd{}
  Slice{}                         # b = (start, count)
  Singleton{}                     # one tuple per element, for variadic zip
  Zip{}
  Prefix{axis: Nat}
  TensorOp{ds: Dims, op: SExp}    # tensor operands in slots 0 and 1, index in b
  Reduce{maximum: Bool, swapped: Bool}

def combine(maximum: Bool, +swapped: Bool, +a: Ten, +b: Ten) -> Ten:
  +x = L.pick(~Ten, swapped, b, a)
  +y = L.pick(~Ten, swapped, a, b)
  L.pick(~Ten, maximum, TMax{x,y}, TAdd{x,y})

def fold_vals(+maximum: Bool, +swapped: Bool, xs: +List<Val>, acc: Ten) -> Ten:
  match xs:
    case Nil{}: acc
    case Con{x, rest}: fold_vals(maximum, swapped, rest, combine(maximum, swapped, acc, tensor(x)))

def apply(~n: Nat -> Nat, op: Prim, +a: Val, +b: Val) -> Val:
  match op:
    case Plus{}: VInt{Nat.add(number(a), number(b))}
    case Minus{}: VInt{Nat.sub(number(a), number(b))}
    case Axis{i}: VInt{K.get(shape(a), i)}
    case Len{}: VInt{length(items(a))}
    case Range{}: VSeq{range(number(b), number(a))}
    case Pack{}: VTup{a <> items(b)}
    case Nth{}: nth(items(a), number(b))
    case FromEnd{}: nth(items(a), Nat.sub(length(items(a)), number(b)))
    case Slice{}: VSeq{slice_vals(items(a), number(nth(items(b), 0n)), number(nth(items(b), 1n)))}
    case Singleton{}: VSeq{map_vals(~(+v => VTup{[v]}), items(a))}
    case Zip{}: VSeq{zip_vals(items(a), items(b))}
    case Prefix{axis}: VTen{replace_at(axis, number(b), shape(a)), tensor(a)}
    case TensorOp{ds, e}:
      VTen{result_shape(~n, ds, a, b), seval(~n, e, number(b), L.Val{0n, tensor(a), L.Val{1n, tensor(b), L.Init{}}})}
    case Reduce{maximum, swapped}:
      VTen{shape(a), fold_vals(maximum, swapped, items(b), tensor(a))}

type Code is Data:
  NoneVal{}
  EmptyTuple{}
  EmptySeq{}
  IntVal{d: Size}
  RealVal{id: Nat}
  InputVal{id: Nat, ds: Dims}
  Var{slot: Nat}
  Apply{op: Prim, a: Code, b: Code}
  Let{a: Code, body: Code}
  Map{xs: Code, body: Code}
  AppendFold{xs: Code, body: Code}
  CarryFold{xs: Code, initial: Code, body: Code}
  SCall{back: Nat, args: Code}
  Enter{back: Nat}

type Fns is Data:
  FEnd{}
  FDef{body: Code, rest: Fns}

# A comprehension or fold has one frame per item. Frame and More are
# separate constructors so running a frame and continuing along its tail
# are both structural recursive calls.
type Work is Data:
  Frame{env: +List<Val>}
  NoFrames{}
  MoreFrames{frame: Work, rest: Work}

type Mode is Data:
  Plain{}
  Carry{state: Val}

def frames(+env: +List<Val>, xs: +List<Val>) -> Work:
  match xs:
    case Nil{}: NoFrames{}
    case Con{x, vs}: MoreFrames{Frame{x <> env}, frames(env, vs)}

def jump(back: Nat, body: Code) -> Code:
  match back:
    case 0n: body
    case 1n+p: Enter{p}

def locals(mode: Mode, env: +List<Val>) -> +List<Val>:
  match mode:
    case Plain{}: env
    case Carry{state}: state <> env

def final_state(mode: Mode) -> Val:
  match mode:
    case Plain{}: VNone{}
    case Carry{state}: state

def updated(result: Val) -> Val:
  nth(items(result), 0n)

def emitted(result: Val) -> Val:
  nth(items(result), 1n)

def advance(mode: Mode, result: Val) -> Mode:
  match mode:
    case Plain{}: Plain{}
    case Carry{state}: Carry{updated(result)}

def output(mode: Mode, result: Val) -> Val:
  match mode:
    case Plain{}: result
    case Carry{state}: emitted(result)

def push(v: Val, +after: Val) -> Val:
  VTup{[updated(after), VSeq{v <> items(emitted(after))}]}

# A call descends the function stack, an operand descends the syntax, and
# the next iteration descends Work. An iterable is evaluated in its entry
# frame before the first iteration, including when its name is rebound.
def run_jobs(~n: Nat -> Nat, +fs: Fns, +e: Code, jobs: Work, +mode: Mode) -> Val:
  match fs e jobs:
    case fs e NoFrames{}: VTup{[final_state(mode), VSeq{[]}]}
    case fs e MoreFrames{frame, rest}:
      +v = run_jobs(~n, fs, e, frame, mode)
      push(output(mode, v), run_jobs(~n, fs, e, rest, advance(mode, v)))
    case fs NoneVal{} Frame{env}: VNone{}
    case fs EmptyTuple{} Frame{env}: VTup{[]}
    case fs EmptySeq{} Frame{env}: VSeq{[]}
    case fs IntVal{d} Frame{env}: VInt{size(~n, d)}
    case fs RealVal{id} Frame{env}: VTen{[], TConst{id}}
    case fs InputVal{id, ds} Frame{env}: VTen{result_shape(~n, ds, VNone{}, VNone{}), TInput{id}}
    case fs Var{slot} Frame{env}: nth(locals(mode, env), slot)
    case fs Apply{op, a, b} Frame{env}:
      +here = {Frame{locals(mode, env)} : Work}
      apply(~n, op, run_jobs(~n, fs, a, here, Plain{}), run_jobs(~n, fs, b, here, Plain{}))
    case fs Let{a, body} Frame{env}:
      +here = locals(mode, env)
      v = run_jobs(~n, fs, a, Frame{here}, Plain{})
      run_jobs(~n, fs, body, Frame{v <> here}, Plain{})
    case fs Map{xs, body} Frame{env}:
      +here = locals(mode, env)
      vs = items(run_jobs(~n, fs, xs, Frame{here}, Plain{}))
      VSeq{items(emitted(run_jobs(~n, fs, body, frames(here, vs), Plain{})))}
    case fs AppendFold{xs, body} Frame{env}:
      +here = locals(mode, env)
      vs = items(run_jobs(~n, fs, xs, Frame{here}, Plain{}))
      VSeq{items(emitted(run_jobs(~n, fs, body, frames(here, vs), Plain{})))}
    case fs CarryFold{xs, initial, body} Frame{env}:
      +here = locals(mode, env)
      vs = items(run_jobs(~n, fs, xs, Frame{here}, Plain{}))
      seed = run_jobs(~n, fs, initial, Frame{here}, Plain{})
      run_jobs(~n, fs, body, frames(here, vs), Carry{seed})
    case FDef{body, rest} SCall{back, args} Frame{env}:
      vs = items(run_jobs(~n, fs, args, Frame{locals(mode, env)}, Plain{}))
      run_jobs(~n, rest, jump(back, body), Frame{vs}, Plain{})
    case FDef{body, rest} Enter{back} Frame{env}:
      run_jobs(~n, rest, jump(back, body), Frame{locals(mode, env)}, Plain{})
    case FEnd{} SCall{back, args} Frame{env}: VNone{}
    case FEnd{} Enter{back} Frame{env}: VNone{}

def batch(~n: Nat -> Nat, fs: Fns, e: Code, work: Work) -> +List<Val>:
  items(emitted(run_jobs(~n, fs, e, work, Plain{})))

def execute(~n: Nat -> Nat, fs: Fns, e: Code, env: +List<Val>) -> Val:
  run_jobs(~n, fs, e, Frame{env}, Plain{})

def invoke(~n: Nat -> Nat, fs: Fns, back: Nat, args: +List<Val>) -> Val:
  execute(~n, fs, Enter{back}, args)

def observe(~R: Data, ~read: @+at: +List<Nat> -> @+v: Val -> R, +at: +List<Nat>, xs: +List<Val>, h: L.Hist<R>) -> L.Hist<R>:
  match xs:
    case Nil{}: h
    case Con{v, vs}: observe(~R, ~read, at, vs, L.Snoc{h, read(at,v)})

type SProg is Data:
  SProg{body: SBlock, out: Nat}
  Structured{fs: Fns, args: Code}

def srun(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R,
         ~c: Nat -> R, ~t: Nat -> +List<Nat> -> R, ~n: Nat -> Nat, prog: SProg, +at: +List<Nat>) -> L.Hist<R>:
  match prog:
    case SProg{body, out}:
      hist_at(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, L.rows(~Ten, sexec(~n, body, 0n, L.Init{}), out), at)
    case Structured{fs, args}:
      vals = execute(~n, FEnd{}, args, [])
      result = invoke(~n, fs, 0n, items(vals))
      observe(~R, ~(+a => +v => teval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, tensor(v), a)), at, items(result), L.Empty{})

def collect(~R: Data, ~f: @+i: Nat -> R, +count: Nat) -> L.Hist<R>:
  match count:
    case 0n: L.Empty{}
    case 1n+p: L.Snoc{collect(~R, ~f, p), f(p)}

# The final counter after count iterations starting at j.
def shift(count: Nat, j: Nat) -> Nat:
  K.shift(count, j)

law shift_succ:
  for +count: Nat
  for +j: Nat
  {shift(count, 1n+j) == 1n+shift(count, j) : Nat}

def shift_succ(count, j):
  match count:
    case 0n: {==}
    case 1n+p: shift_succ(p, 1n+j)

law shift_zero:
  for +count: Nat
  {shift(count, 0n) == count : Nat}

def shift_zero(count):
  match count:
    case 0n: {==}
    case 1n+p:
      Equal.trans(Nat, shift(p, 1n), 1n+shift(p, 0n), 1n+p, shift_succ(p, 0n),
                  Equal.cong(Nat, Nat, u => 1n+u, shift(p, 0n), p, shift_zero(p)))

def IsTrue(flag: Bool) -> Type:
  match flag:
    case True{}: Unit
    case False{}: Empty

def impossible(-T: Type, void: Empty) -> T:
  match void:

def absurd(-T: Type, wrong: {False{} == True{} : Bool}) -> T:
  no = Equal.sym(Bool, False{}, True{}, wrong)
  impossible(T, %no : IsTrue(_); Unit{})

law lt_one_zero:
  for +v: Nat
  for h: {Nat.is_lt(v, 1n) == True{} : Bool}
  {v == 0n : Nat}

def lt_one_zero(v, h):
  match v:
    case 0n: {==}
    case 1n+k:
      match k:
        case 0n: absurd({1n == 0n : Nat}, h)
        case 1n+p: absurd({2n+p == 0n : Nat}, h)

law lt_one_zero_n:
  for +m: Nat
  for +v: Nat
  for one: {m == 1n : Nat}
  for h: {Nat.is_lt(v, m) == True{} : Bool}
  {v == 0n : Nat}

def lt_one_zero_n(m, v, one, h):
  lt_one_zero(v, %one : {Nat.is_lt(v, _) == True{} : Bool}; h)

# Projecting a history built row by row also builds its scalar history row by row.
law loop_collect:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~fn: Nat -> R -> R
  for ~c: Nat -> R
  for ~t: Nat -> +List<Nat> -> R
  for ~n: Nat -> Nat
  for ~row: @+k: Nat -> Ten
  for +at: +List<Nat>
  for +count: Nat
  {hist_at(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, collect(~Ten, ~row, count), at) ==
   collect(~R, ~(+k => teval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, row(k), at)), count) : L.Hist<R>}

def loop_collect(R, add, mul, neg, fn, c, t, n, row, at, count):
  match count:
    case 0n: {==}
    case 1n+p:
      Equal.cong(L.Hist<R>, L.Hist<R>, h => L.Snoc{h, teval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, row(p), at)},
        hist_at(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, collect(~Ten, ~row, p), at),
        collect(~R, ~(+k => teval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, row(k), at)), p),
        loop_collect(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n, ~row, at, p))

# An invariant established by induction from iteration zero holds at the trip count.
law run_collect:
  for ~inv: Nat -> L.State<Ten> -> Type
  for ~n: Nat -> Nat
  for +body: SBlock
  for +s: L.State<Ten>
  for +count: Nat
  for h: inv(shift(count, 0n), sloop(~n, body, count, 0n, s))
  inv(count, sloop(~n, body, count, 0n, s))

def run_collect(inv, n, body, s, count, h):
  %shift_zero(count) : inv(_, sloop(~n, body, count, 0n, s))
  h
