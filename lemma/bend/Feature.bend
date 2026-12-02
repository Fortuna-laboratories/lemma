# A fixed token is a batch/channel slice of a batch/sequence/channel tensor.
# Each function gives the value at a coordinate within its tensor's shape.
# axis3 converts a rank-three axis to its position from the left.
import Base

def selected(~R: Data, ~x: Nat -> Nat -> Nat -> R, b: Nat, t: Nat, c: Nat) -> R:
  x(b,t,c)

def axis3(from_end: Bool, axis: Nat) -> Nat:
  match from_end:
    case False{}: axis
    case True{}: Nat.sub(3n,axis)

def read3(~R: Data, ~x: Nat -> Nat -> Nat -> R, axis: Nat, b: Nat, t: Nat, c: Nat, i: Nat) -> R:
  match axis:
    case 0n: x(i,t,c)
    case 1n: x(b,i,c)
    case 2n+rest: x(b,t,i)

# term(i, output_channel, x[b,t,i]) may multiply by weight[output_channel,i].
# An ordinary sum takes term(i,o,v) = v. finish applies mean scaling or bias.
def fold3(~R: Data, ~add: R -> R -> R, ~z: R, ~x: Nat -> Nat -> Nat -> R,
          ~term: Nat -> Nat -> R -> R, +axis: Nat, +width: Nat, +b: Nat, +t: Nat, +c: Nat) -> R:
  match width:
    case 0n: z
    case 1n+i:
      add(fold3(~R,~add,~z,~x,~term,axis,i,b,t,c),term(i,c,read3(~R,~x,axis,b,t,c,i)))

def fold_row(~R: Data, ~add: R -> R -> R, ~z: R, ~x: Nat -> Nat -> Nat -> R,
             ~term: Nat -> Nat -> R -> R, +width: Nat, +b: Nat, +t: Nat, +c: Nat) -> R:
  match width:
    case 0n: z
    case 1n+i:
      add(fold_row(~R,~add,~z,~x,~term,i,b,t,c),term(i,c,selected(~R,~x,b,t,i)))

def same_fold(~R: Data, ~add: R -> R -> R, ~z: R, ~x: Nat -> Nat -> Nat -> R,
              ~term: Nat -> Nat -> R -> R, +width: Nat, +b: Nat, +t: Nat, +c: Nat) ->
    {fold3(~R,~add,~z,~x,~term,2n,width,b,t,c) == fold_row(~R,~add,~z,~x,~term,width,b,t,c) : R}:
  match width:
    case 0n: {==}
    case 1n+i:
      Equal.cong(R,R, a => add(a,term(i,c,x(b,t,i))),
                 fold3(~R,~add,~z,~x,~term,2n,i,b,t,c),fold_row(~R,~add,~z,~x,~term,i,b,t,c),
                 same_fold(~R,~add,~z,~x,~term,i,b,t,c))

def projection(~R: Data, ~add: R -> R -> R, ~z: R, ~x: Nat -> Nat -> Nat -> R,
               ~term: Nat -> Nat -> R -> R, ~finish: Nat -> R -> R, +width: Nat, +b: Nat, +t: Nat, +c: Nat) ->
    {finish(c,fold3(~R,~add,~z,~x,~term,2n,width,b,t,c)) ==
     finish(c,fold_row(~R,~add,~z,~x,~term,width,b,t,c)) : R}:
  Equal.cong(R,R, a => finish(c,a),fold3(~R,~add,~z,~x,~term,2n,width,b,t,c),
             fold_row(~R,~add,~z,~x,~term,width,b,t,c),same_fold(~R,~add,~z,~x,~term,width,b,t,c))
