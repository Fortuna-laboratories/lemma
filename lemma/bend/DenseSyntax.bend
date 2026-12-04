# Reified straight-line tensor operations. References are arguments or earlier bindings.
import Base

type Ref is Data:
  Arg{id: Nat}
  Var{back: Nat}

type Operand is Data:
  Matrix{ref: Ref}
  Vector{ref: Ref}

type Op is Data:
  Plus{a: Operand, b: Operand}
  Times{a: Operand, b: Operand}
  Minus{a: Operand}
  Relu{a: Operand}
  Matmul{sid: Nat, a: Ref, b: Ref}

type Block is Data:
  Empty{}
  Line{vector: Bool, op: Op, before: Block}
