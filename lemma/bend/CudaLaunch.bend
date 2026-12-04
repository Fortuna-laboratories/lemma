# A schedule of single-writer output cells, most recent store first.
import Base
import ./Prelude.bend as P

def output(~R: Data, ~rhs: Nat -> R, ~initial: Nat -> R, order: +List<Nat>, +at: Nat) -> R:
  match order:
    case Nil{}: initial(at)
    case Con{+lane, before}:
      P.sel(~R, Nat.is_eq(lane, at), rhs(lane), output(~R, ~rhs, ~initial, before, at))

def contains(order: +List<Nat>, +at: Nat) -> Bool:
  match order:
    case Nil{}: False{}
    case Con{+lane, before}: P.sel(~Bool, Nat.is_eq(lane, at), True{}, contains(before, at))

def same_address(~R: Data, ~rhs: Nat -> R, +lane: Nat, +at: Nat, +prior: R) ->
    {P.sel(~R, Nat.is_eq(lane, at), rhs(lane), prior) ==
     P.sel(~R, Nat.is_eq(lane, at), rhs(at), prior) : R}:
  match lane at:
    case 0n 0n: {==}
    case 0n 1n+q: {==}
    case 1n+p 0n: {==}
    case 1n+p 1n+q: same_address(~R, ~(+k => rhs(1n+k)), p, q, prior)

def combine_stores(~R: Data, +here: Bool, +before: Bool, +value: R, +old: R) ->
    {P.sel(~R, here, value, P.sel(~R, before, value, old)) ==
     P.sel(~R, P.sel(~Bool, here, True{}, before), value, old) : R}:
  match here:
    case True{}: {==}
    case False{}: {==}

# This holds even for partial schedules. The only possible change to cell
# at comes from the lane with that index, regardless of earlier stores.
def stores(~R: Data, ~rhs: Nat -> R, ~initial: Nat -> R, +order: +List<Nat>, +at: Nat) ->
    {output(~R, ~rhs, ~initial, order, at) ==
     P.sel(~R, contains(order, at), rhs(at), initial(at)) : R}:
  match order:
    case Nil{}: {==}
    case Con{+lane, before}:
      +hit = Nat.is_eq(lane, at)
      +prior = output(~R, ~rhs, ~initial, before, at)
      +seen = contains(before, at)
      a = same_address(~R, ~rhs, lane, at, prior)
      b = Equal.cong(R, R, x => P.sel(~R, hit, rhs(at), x), prior,
                     P.sel(~R, seen, rhs(at), initial(at)), stores(~R, ~rhs, ~initial, before, at))
      c = combine_stores(~R, hit, seen, rhs(at), initial(at))
      Equal.trans(R, P.sel(~R, hit, rhs(lane), prior), P.sel(~R, hit, rhs(at), prior),
                  P.sel(~R, P.sel(~Bool, hit, True{}, seen), rhs(at), initial(at)), a,
                  Equal.trans(R, P.sel(~R, hit, rhs(at), prior),
                              P.sel(~R, hit, rhs(at), P.sel(~R, seen, rhs(at), initial(at))),
                              P.sel(~R, P.sel(~Bool, hit, True{}, seen), rhs(at), initial(at)), b, c))
