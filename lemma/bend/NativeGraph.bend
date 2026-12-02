# A scalar equation is a syntax tree. A tensor DAG applies each equation
# to its ordered list of input tensors. The interpretation may choose any
# pure total operations and arbitrary values for the public inputs.
import Base

type ScalarCode is Data:
  Atom{value: Nat}
  Args{head: ScalarCode, tail: ScalarCode}
  End{}

type Graph is Data:
  Input{id: Nat}
  Operands{}
  Operand{value: Graph, more: Graph}
  Compute{equation: ScalarCode, operands: Graph}

def interpret(~V: Data, ~input: Nat -> V, ~empty: V, ~cons: V -> V -> V,
              ~apply: ScalarCode -> V -> V, graph: Graph) -> V:
  match graph:
    case Input{i}: input(i)
    case Operands{}: empty
    case Operand{v,vs}:
      cons(interpret(~V,~input,~empty,~cons,~apply,v),interpret(~V,~input,~empty,~cons,~apply,vs))
    case Compute{code,vs}: apply(code,interpret(~V,~input,~empty,~cons,~apply,vs))

def operand_eq(+a: Graph, +b: Graph, +xs: Graph, +ys: Graph,
               value: {a == b : Graph}, rest: {xs == ys : Graph}) ->
    {Operand{a,xs} == Operand{b,ys} : Graph}:
  %value : {Operand{a,xs} == Operand{_,ys} : Graph}
  Equal.cong(Graph,Graph,tail => Operand{a,tail},xs,ys,rest)

def stage_eq(+a: ScalarCode, +b: ScalarCode, +xs: Graph, +ys: Graph,
             equation: {a == b : ScalarCode}, operands: {xs == ys : Graph}) ->
    {Compute{a,xs} == Compute{b,ys} : Graph}:
  %equation : {Compute{a,xs} == Compute{_,ys} : Graph}
  Equal.cong(Graph,Graph,tail => Compute{a,tail},xs,ys,operands)

def observable(~V: Data, ~input: Nat -> V, ~empty: V, ~cons: V -> V -> V, ~apply: ScalarCode -> V -> V,
               +a: Graph, +b: Graph, equal: {a == b : Graph}) ->
    {interpret(~V,~input,~empty,~cons,~apply,a) == interpret(~V,~input,~empty,~cons,~apply,b) : V}:
  Equal.cong(Graph,V,g => interpret(~V,~input,~empty,~cons,~apply,g),a,b,equal)
