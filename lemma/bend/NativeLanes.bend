# A CUDA thread starts at lane and advances by width after each store.
# Observe the destination addresses ordered by round, then by lane.
import Base
import ./SequenceOrder.bend as O

type Stores is Data:
  Start{}
  Store{before: Stores, destination: Nat}

def sequential(+n: Nat) -> Stores:
  match n:
    case 0n: Start{}
    case 1n+p: Store{sequential(p), p}

def strided(+width: Nat, +lane: Nat, round: Nat) -> Nat:
  match round:
    case 0n: lane
    case 1n+p: Nat.add(width, strided(width, lane, p))

def consecutive(+width: Nat, +lane: Nat, +round: Nat) ->
    {strided(width, 1n+lane, round) == 1n+strided(width, lane, round) : Nat}:
  match round:
    case 0n: {==}
    case 1n+p:
      before = strided(width, lane, p)
      %Equal.sym(Nat, strided(width, 1n+lane, p), 1n+before, consecutive(width, lane, p)) : {Nat.add(width, _) == 1n+Nat.add(width, before) : Nat}
      O.plus_succ(width, before)

# The first active lanes of one round (all lanes for a full round).
def wave(+width: Nat, +round: Nat, +lanes: Nat, +before: Stores) -> Stores:
  match lanes:
    case 0n: before
    case 1n+p: Store{wave(width, round, p, before), strided(width, p, round)}

def wave_end(+width: Nat, +round: Nat, +lanes: Nat) ->
    {wave(width, round, lanes, sequential(strided(width, 0n, round))) ==
     sequential(strided(width, lanes, round)) : Stores}:
  match lanes:
    case 0n: {==}
    case 1n+p:
      %Equal.sym(Nat, strided(width, 1n+p, round), 1n+strided(width, p, round), consecutive(width, p, round)) : {Store{wave(width, round, p, sequential(strided(width, 0n, round))), strided(width, p, round)} == sequential(_) : Stores}
      Equal.cong(Stores, Stores, x => Store{x, strided(width, p, round)},
                 wave(width, round, p, sequential(strided(width, 0n, round))),
                 sequential(strided(width, p, round)), wave_end(width, round, p))

def next_round(+width: Nat, +round: Nat) ->
    {strided(width, width, round) == strided(width, 0n, 1n+round) : Nat}:
  match round:
    case 0n:
      Equal.sym(Nat, Nat.add(width, 0n), width, O.plus_zero(width))
    case 1n+p:
      Equal.cong(Nat, Nat, x => Nat.add(width, x), strided(width, width, p),
                 strided(width, 0n, 1n+p), next_round(width, p))

def rounds(+width: Nat, +count: Nat) -> Stores:
  match count:
    case 0n: Start{}
    case 1n+p: wave(width, p, width, rounds(width, p))

def full_rounds(+width: Nat, +count: Nat) ->
    {rounds(width, count) == sequential(strided(width, 0n, count)) : Stores}:
  match count:
    case 0n: {==}
    case 1n+p:
      %Equal.sym(Stores, rounds(width, p), sequential(strided(width, 0n, p)), full_rounds(width, p)) : {wave(width, p, width, _) == sequential(strided(width, 0n, 1n+p)) : Stores}
      %next_round(width, p) : {wave(width, p, width, sequential(strided(width, 0n, p))) == sequential(_) : Stores}
      wave_end(width, p, width)

law launch_coverage:
  for +width: Nat
  for +count: Nat
  for +tail: Nat
  for +size: Nat
  for +end: {strided(width, tail, count) == size : Nat}
  for +partial: {Nat.is_lt(tail, width) == True{} : Bool}
  {wave(width, count, tail, rounds(width, count)) == sequential(size) : Stores}

def launch_coverage(width, count, tail, size, end, partial):
  %Equal.sym(Stores, rounds(width, count), sequential(strided(width, 0n, count)), full_rounds(width, count)) : {wave(width, count, tail, _) == sequential(size) : Stores}
  %end : {wave(width, count, tail, sequential(strided(width, 0n, count))) == sequential(_) : Stores}
  wave_end(width, count, tail)

def within(+round: Nat, +count: Nat, +lane: Nat, +tail: Nat) -> Bool:
  match round count:
    case 0n 0n: Nat.is_lt(lane, tail)
    case 0n 1n+p: True{}
    case 1n+p 0n: False{}
    case 1n+p 1n+q: within(p, q, lane, tail)

def strict_bound(+a: Nat, +b: Nat, p: {Nat.is_lt(a,b) == True{} : Bool}) -> O.Le(1n+a,b):
  match a b:
    case 0n 0n: p
    case 1n+i 0n: p
    case 0n 1n+j: O.zero_le(j)
    case 1n+i 1n+j: strict_bound(i,j,p)

def less(+a: Nat, +b: Nat, p: O.Le(1n+a,b)) -> {Nat.is_lt(a,b) == True{} : Bool}:
  match a b:
    case 0n 0n: p
    case 1n+i 0n: p
    case 0n 1n+j: {==}
    case 1n+i 1n+j: less(i,j,p)

def not_less(+a: Nat, +b: Nat, p: O.Le(b,a)) -> {Nat.is_lt(a,b) == False{} : Bool}:
  match a b:
    case 0n 0n: {==}
    case 1n+i 0n: {==}
    case 0n 1n+j: O.absurd({Nat.is_lt(0n,1n+j) == False{} : Bool},p)
    case 1n+i 1n+j: not_less(i,j,p)

def prefix_le(+a: Nat, +b: Nat) -> O.Le(a,Nat.add(a,b)):
  match a:
    case 0n: O.zero_le(b)
    case 1n+i: prefix_le(i,b)

def common_stride(+width: Nat, +a: Nat, +b: Nat) ->
    {Nat.is_lt(Nat.add(width,a), Nat.add(width,b)) == Nat.is_lt(a,b) : Bool}:
  match width:
    case 0n: {==}
    case 1n+p: common_stride(p,a,b)

# The actual i < size guard selects exactly the visits counted by launch_coverage.
law guard:
  for +round: Nat
  for +count: Nat
  for +width: Nat
  for +lane: Nat
  for +tail: Nat
  for +worker: {Nat.is_lt(lane,width) == True{} : Bool}
  for +partial: {Nat.is_lt(tail,width) == True{} : Bool}
  {Nat.is_lt(strided(width,lane,round), strided(width,tail,count)) ==
   within(round,count,lane,tail) : Bool}

def guard(round, count, width, lane, tail, worker, partial):
  match round count:
    case 0n 0n: {==}
    case 0n 1n+q:
      +b = strided(width,tail,q)
      less(lane,Nat.add(width,b),O.trans(1n+lane,width,Nat.add(width,b),strict_bound(lane,width,worker),prefix_le(width,b)))
    case 1n+p 0n:
      +a = strided(width,lane,p)
      le = O.trans(tail,1n+tail,width,O.weaken(tail,tail,O.refl(tail)),strict_bound(tail,width,partial))
      not_less(Nat.add(width,a),tail,O.trans(tail,width,Nat.add(width,a),le,prefix_le(width,a)))
    case 1n+p 1n+q:
      +a = strided(width,lane,p)
      +b = strided(width,tail,q)
      Equal.trans(Bool,Nat.is_lt(Nat.add(width,a),Nat.add(width,b)),Nat.is_lt(a,b),within(p,q,lane,tail),
                  common_stride(width,a,b),guard(p,q,width,lane,tail,worker,partial))
