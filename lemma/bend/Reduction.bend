# A shared-memory reduction groups contiguous leaves of this tree at each barrier.
import Base

type Tree is Data:
  Leaf{i: Nat}
  Pair{left: Tree, right: Tree}

def value(~R: Data, ~add: R -> R -> R, ~f: @+i: Nat -> R, tree: Tree) -> R:
  match tree:
    case Leaf{i}:
      f(i)
    case Pair{left,right}:
      add(value(~R, ~add, ~f, left), value(~R, ~add, ~f, right))

def fold(~R: Data, ~add: R -> R -> R, ~f: @+i: Nat -> R, tree: Tree, z: R) -> R:
  match tree:
    case Leaf{i}:
      add(z, f(i))
    case Pair{left,right}:
      fold(~R, ~add, ~f, right, fold(~R, ~add, ~f, left, z))

# Grouping neighboring leaves preserves a left fold for every associative add.
law reassociate:
  for ~R: Data
  for ~add: R -> R -> R
  for ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~f: @+i: Nat -> R
  for +tree: Tree
  for +z: R
  {fold(~R, ~add, ~f, tree, z) == add(z, value(~R, ~add, ~f, tree)) : R}

def reassociate(R, add, assoc, f, tree, z):
  match tree:
    case Leaf{i}:
      {==}
    case Pair{+left,+right}:
      vl = value(~R, ~add, ~f, left)
      vr = value(~R, ~add, ~f, right)
      fl = fold(~R, ~add, ~f, left, z)
      %assoc(z, vl, vr) : {fold(~R, ~add, ~f, right, fl) == _ : R}
      %reassociate(~R, ~add, ~assoc, ~f, left, z) : {fold(~R, ~add, ~f, right, fl) == add(_, vr) : R}
      reassociate(~R, ~add, ~assoc, ~f, right, fl)
