# Graph simulation for folds, guarded loops, and recursive calls.
# A label specifies the complete instruction, including its non-control operands.
# At a call the two edges are its callee and its saved return address.
import Base

type Node is Data:
  At{label: Nat, first: Nat, second: Nat}

def label(node: Node) -> Nat:
  match node:
    case At{op, a, b}: op

def edge(node: Node, choice: Bool) -> Nat:
  match node:
    case At{op, a, b}:
      match choice:
        case True{}: a
        case False{}: b

def project(~f: @+p: Nat -> Nat, node: Node) -> Node:
  match node:
    case At{op, a, b}: At{op, f(a), f(b)}

def project_label(~f: @+p: Nat -> Nat, +node: Node) ->
    {label(project(~f, node)) == label(node) : Nat}:
  match node:
    case At{op, a, b}: {==}

def project_edge(~f: @+p: Nat -> Nat, +node: Node, +choice: Bool) ->
    {edge(project(~f, node), choice) == f(edge(node, choice)) : Nat}:
  match node:
    case At{op, a, b}:
      match choice:
        case True{}: {==}
        case False{}: {==}

# The observation at the end of any finite path. Quantifying over *all*
# paths checks both outcomes of every guard and both edges of every call.
def observe(~code: @+p: Nat -> Node, +path: List<&2,Bool>, +pc: Nat) -> Nat:
  match path:
    case []: label(code(pc))
    case bit <> rest:
      observe(~code, rest, edge(code(pc), bit))
