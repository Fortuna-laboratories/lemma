import Base
import ./Relational.bend as R
import ./CLAIM.bend as C

def predicted(+n: Nat, +t: Nat) -> C.State:
  C.Slots{C.prefix(~C.row_2, n, t), C.prefix(~C.row_0, n, t), C.prefix(~C.row_1, n, t)}

def induct(+n: Nat, +t: Nat) -> {C.run(n, t) == predicted(n, t) : C.State}:
  match t:
    case 0n: {==}
    case 1n+i:
      Equal.cong(C.State, C.State, s => C.advance(n, i, s),
                 C.run(n, i), predicted(n, i), induct(n, i))

def C.equivalent(n):
  Equal.cong(C.State, R.Term, s => C.observe(s), C.run(n, n), predicted(n, n), induct(n, n))
