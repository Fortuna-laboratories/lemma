# The length of a finite row sequence, interpreted from its actual constructors.
import Base
import ./SequenceOrder.bend as O
import ./SequenceConcat.bend as C

type Count is Data:
  Known{n: Nat}
  Dimension{i: Nat}
  SegmentLength{i: Nat}
  Increment{x: Count}
  Addition{x: Count, y: Count}

def value(~A: Data, ~dim: Nat -> Nat, ~segment: Nat -> List<&2,A>, x: Count) -> Nat:
  match x:
    case Known{n}: n
    case Dimension{i}: dim(i)
    case SegmentLength{i}: List.length(&2, A, segment(i))
    case Increment{v}: 1n+value(~A, ~dim, ~segment, v)
    case Addition{a, b}: Nat.add(value(~A, ~dim, ~segment, a), value(~A, ~dim, ~segment, b))

def left_constant(+k: Nat, +b: Count) -> Count:
  match k:
    case 0n: b
    case 1n: Increment{b}
    case 2n+p: Addition{Known{2n+p}, b}

def right_constant(+a: Count, +k: Nat) -> Count:
  match k:
    case 0n: a
    case 1n: Increment{a}
    case 2n+p: Addition{a, Known{2n+p}}

def known_plus(+k: Nat, +b: Count) -> Count:
  match b:
    case Known{j}: Known{Nat.add(k,j)}
    case Dimension{i}: left_constant(k,Dimension{i})
    case SegmentLength{i}: left_constant(k,SegmentLength{i})
    case Increment{v}: left_constant(k,Increment{v})
    case Addition{u,v}: left_constant(k,Addition{u,v})

def other_plus(+a: Count, +b: Count) -> Count:
  match b:
    case Known{j}: right_constant(a,j)
    case Dimension{i}: Addition{a,Dimension{i}}
    case SegmentLength{i}: Addition{a,SegmentLength{i}}
    case Increment{v}: Addition{a,Increment{v}}
    case Addition{u,v}: Addition{a,Addition{u,v}}

def plus(+a: Count, +b: Count) -> Count:
  match a:
    case Known{k}: known_plus(k,b)
    case Dimension{i}: other_plus(Dimension{i},b)
    case SegmentLength{i}: other_plus(SegmentLength{i},b)
    case Increment{v}: other_plus(Increment{v},b)
    case Addition{u,v}: other_plus(Addition{u,v},b)

def left_ok(~A: Data, ~dim: Nat -> Nat, ~segment: Nat -> List<&2,A>, +k: Nat, +b: Count) ->
    {value(~A,~dim,~segment,left_constant(k,b)) == Nat.add(k,value(~A,~dim,~segment,b)) : Nat}:
  match k:
    case 0n: {==}
    case 1n: {==}
    case 2n+p: {==}

def right_ok(~A: Data, ~dim: Nat -> Nat, ~segment: Nat -> List<&2,A>, +a: Count, +k: Nat) ->
    {value(~A,~dim,~segment,right_constant(a,k)) == Nat.add(value(~A,~dim,~segment,a),k) : Nat}:
  match k:
    case 0n:
      n = value(~A,~dim,~segment,a)
      Equal.sym(Nat,Nat.add(n,0n),n,O.plus_zero(n))
    case 1n: O.plus_comm(1n,value(~A,~dim,~segment,a))
    case 2n+p: {==}

def known_ok(~A: Data, ~dim: Nat -> Nat, ~segment: Nat -> List<&2,A>, +k: Nat, +b: Count) ->
    {value(~A,~dim,~segment,known_plus(k,b)) == Nat.add(k,value(~A,~dim,~segment,b)) : Nat}:
  match b:
    case Known{j}: {==}
    case Dimension{i}: left_ok(~A,~dim,~segment,k,Dimension{i})
    case SegmentLength{i}: left_ok(~A,~dim,~segment,k,SegmentLength{i})
    case Increment{v}: left_ok(~A,~dim,~segment,k,Increment{v})
    case Addition{u,v}: left_ok(~A,~dim,~segment,k,Addition{u,v})

def other_ok(~A: Data, ~dim: Nat -> Nat, ~segment: Nat -> List<&2,A>, +a: Count, +b: Count) ->
    {value(~A,~dim,~segment,other_plus(a,b)) == Nat.add(value(~A,~dim,~segment,a),value(~A,~dim,~segment,b)) : Nat}:
  match b:
    case Known{j}: right_ok(~A,~dim,~segment,a,j)
    case Dimension{i}: {==}
    case SegmentLength{i}: {==}
    case Increment{v}: {==}
    case Addition{u,v}: {==}

def plus_ok(~A: Data, ~dim: Nat -> Nat, ~segment: Nat -> List<&2,A>, +a: Count, +b: Count) ->
    {value(~A,~dim,~segment,plus(a,b)) == Nat.add(value(~A,~dim,~segment,a), value(~A,~dim,~segment,b)) : Nat}:
  match a:
    case Known{k}: known_ok(~A,~dim,~segment,k,b)
    case Dimension{i}: other_ok(~A,~dim,~segment,Dimension{i},b)
    case SegmentLength{i}: other_ok(~A,~dim,~segment,SegmentLength{i},b)
    case Increment{v}: other_ok(~A,~dim,~segment,Increment{v},b)
    case Addition{u,v}: other_ok(~A,~dim,~segment,Addition{u,v},b)

type ShapeSeq is Data:
  ShapeEmpty{}
  ShapeRow{i: Nat}
  ShapeTab{n: Count, body: Nat}
  ShapeJoin{a: ShapeSeq, b: ShapeSeq}
  ShapeSegment{i: Nat}

def size(s: ShapeSeq) -> Count:
  match s:
    case ShapeEmpty{}: Known{0n}
    case ShapeRow{i}: Known{1n}
    case ShapeTab{n, i}: n
    case ShapeJoin{a,b}: plus(size(a), size(b))
    case ShapeSegment{i}: SegmentLength{i}

def table(~A: Data, ~row: Nat -> Nat -> A, +n: Nat, +id: Nat, +i: Nat) -> List<&2,A>:
  match n:
    case 0n: []
    case 1n+p: row(id,i) <> table(~A,~row,p,id,1n+i)

def table_length(~A: Data, ~row: Nat -> Nat -> A, +n: Nat, +id: Nat, +i: Nat) ->
    {List.length(&2,A,table(~A,~row,n,id,i)) == n : Nat}:
  match n:
    case 0n: {==}
    case 1n+p:
      Equal.cong(Nat,Nat,k => 1n+k,List.length(&2,A,table(~A,~row,p,id,1n+i)),p,
                 table_length(~A,~row,p,id,1n+i))

def run(~A: Data, ~dim: Nat -> Nat, ~segment: Nat -> List<&2,A>, ~row: Nat -> Nat -> A, s: ShapeSeq) -> List<&2,A>:
  match s:
    case ShapeEmpty{}: []
    case ShapeRow{i}: [row(i,0n)]
    case ShapeTab{n,i}: table(~A,~row,value(~A,~dim,~segment,n),i,0n)
    case ShapeSegment{i}: segment(i)
    case ShapeJoin{a,b}: List.append(&2,A,run(~A,~dim,~segment,~row,a),run(~A,~dim,~segment,~row,b))

def size_ok(~A: Data, ~dim: Nat -> Nat, ~segment: Nat -> List<&2,A>, ~row: Nat -> Nat -> A, +s: ShapeSeq) ->
    {List.length(&2,A,run(~A,~dim,~segment,~row,s)) == value(~A,~dim,~segment,size(s)) : Nat}:
  match s:
    case ShapeEmpty{}: {==}
    case ShapeRow{i}: {==}
    case ShapeTab{n,i}: table_length(~A,~row,value(~A,~dim,~segment,n),i,0n)
    case ShapeSegment{i}: {==}
    case ShapeJoin{a,b}:
      +xs = run(~A,~dim,~segment,~row,a)
      +ys = run(~A,~dim,~segment,~row,b)
      +l = value(~A,~dim,~segment,size(a))
      +r = value(~A,~dim,~segment,size(b))
      %Equal.sym(Nat, value(~A,~dim,~segment,plus(size(a),size(b))), Nat.add(l,r),
                 plus_ok(~A,~dim,~segment,size(a),size(b))) :
           {List.length(&2,A,List.append(&2,A,xs,ys)) == _ : Nat}
      %size_ok(~A,~dim,~segment,~row,a) : {List.length(&2,A,List.append(&2,A,xs,ys)) == Nat.add(_,r) : Nat}
      %size_ok(~A,~dim,~segment,~row,b) :
           {List.length(&2,A,List.append(&2,A,xs,ys)) == Nat.add(List.length(&2,A,xs),_) : Nat}
      C.length_append(~A,xs,ys)
