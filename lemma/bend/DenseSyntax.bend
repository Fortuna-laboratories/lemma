# Reified straight-line tensor operations. References are arguments or earlier bindings.
import Base

type Ref is Data:
  Arg{id: Nat}
  Var{back: Nat}

type Operand is Data:
  Matrix{ref: Ref}
  Vector{ref: Ref}

# Strides are checked against products of the following extents.
type Extent is Data:
  One{}
  Size{id: Nat}

type Axes is Data:
  NoAxes{}
  Axis{width: Extent, stride: Extent, more: Axes}

type Op is Data:
  Plus{a: Operand, b: Operand}
  Times{a: Operand, b: Operand}
  Minus{a: Operand}
  Relu{a: Operand}
  Matmul{sid: Nat, a: Ref, b: Ref}
  Sum0{sid: Nat, a: Ref}
  Sum1{sid: Nat, a: Ref}
  Flatten{a: Ref, tail: Axes}

type Block is Data:
  Empty{}
  Line{vector: Bool, op: Op, before: Block}
