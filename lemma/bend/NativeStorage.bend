# Partition physical scratch addresses into adjacent half-open intervals.
# A calendar records the writer and inclusive lifetime of every booking in
# that interval. Two live bookings must be separated by a barrier.
import Base
import ./SequenceOrder.bend as O

type Booking is Data:
  Missing{}
  Reserved{epoch: Nat, last: Nat, writer: Nat}

type Calendar is Data:
  Free{}
  Book{prior: Calendar, entry: Booking}

def previous(cal: Calendar, start: Nat) -> Bool:
  match cal:
    case Free{}: True{}
    case Book{prior, entry}:
      match entry:
        case Missing{}: False{}
        case Reserved{epoch, last, writer}: Nat.is_le(1n+last, start)

def valid_calendar(cal: Calendar) -> Bool:
  match cal:
    case Free{}: True{}
    case Book{+prior, entry}:
      match entry:
        case Missing{}: False{}
        case Reserved{+epoch, last, writer}:
          Bool.and(Nat.is_le(epoch, last), Bool.and(previous(prior, epoch), valid_calendar(prior)))

def booking(cal: Calendar, i: Nat) -> Booking:
  match cal i:
    case Free{} _: Missing{}
    case Book{prior, entry} 0n: entry
    case Book{prior, entry} 1n+p: booking(prior, p)

type Region is Data:
  Span{start: Nat, stop: Nat, calendar: Calendar}

type Atlas is Data:
  Single{region: Region}
  Adjacent{left: Atlas, right: Atlas}

def start(r: Region) -> Nat:
  match r:
    case Span{a, b, cal}: a

def stop(r: Region) -> Nat:
  match r:
    case Span{a, b, cal}: b

def first(tree: Atlas) -> Nat:
  match tree:
    case Single{r}: start(r)
    case Adjacent{a, b}: first(a)

def last(tree: Atlas) -> Nat:
  match tree:
    case Single{r}: stop(r)
    case Adjacent{a, b}: last(b)

def valid_atlas(tree: Atlas) -> Bool:
  match tree:
    case Single{r}:
      match r:
        case Span{a, b, cal}: Bool.and(Nat.is_lt(a, b), valid_calendar(cal))
    case Adjacent{+a, +b}:
      Bool.and(Nat.is_eq(last(a), first(b)), Bool.and(valid_atlas(a), valid_atlas(b)))

def and_true(+a: Bool, +b: Bool, x: {a == True{} : Bool}, y: {b == True{} : Bool}) ->
    {Bool.and(a, b) == True{} : Bool}:
  %Equal.sym(Bool, a, True{}, x) : {Bool.and(_, b) == True{} : Bool}
  y

def join_valid(+a: Atlas, +b: Atlas, adjacent: {Nat.is_eq(last(a), first(b)) == True{} : Bool},
               l: {valid_atlas(a) == True{} : Bool}, r: {valid_atlas(b) == True{} : Bool}) ->
    {valid_atlas(Adjacent{a, b}) == True{} : Bool}:
  and_true(Nat.is_eq(last(a), first(b)), Bool.and(valid_atlas(a),valid_atlas(b)), adjacent,
           and_true(valid_atlas(a), valid_atlas(b), l, r))

def locate(tree: Atlas, path: List<&2,Bool>) -> Region:
  match tree:
    case Single{r}: r
    case Adjacent{a,b}:
      match path:
        case []: Span{0n, 0n, Free{}}
        case dir <> rest:
          match dir:
            case False{}: locate(a, rest)
            case True{}: locate(b, rest)

type Pieces is Data:
  Covered{}
  More{region: Region, position: Nat, after: Pieces}

def same_booking(a: Booking, b: Booking) -> Bool:
  match a b:
    case Reserved{s,t,i} Reserved{x,y,j}:
      Bool.and(Nat.is_eq(s, x), Bool.and(Nat.is_eq(t, y), Nat.is_eq(i, j)))
    case _ _: False{}

# The witnesses must cover the entire allocation with no hole, and the same
# stage must own every region for the full certified lifetime.
def booked(pieces: Pieces, +owner: Booking, low: Nat, +high: Nat) -> Bool:
  match pieces:
    case Covered{}: Nat.is_eq(low, high)
    case More{region, pos, rest}:
      match region:
        case Span{a, b, c}:
          Bool.and(Nat.is_eq(low, a), Bool.and(same_booking(booking(c, pos), owner),
                                               booked(rest, owner, b, high)))

def left_true(+a: Bool, +b: Bool, h: {Bool.and(a,b) == True{} : Bool}) -> {a == True{} : Bool}:
  match a:
    case True{}: {==}
    case False{}: h

def right_true(+a: Bool, +b: Bool, h: {Bool.and(a,b) == True{} : Bool}) -> {b == True{} : Bool}:
  match a:
    case True{}: h
    case False{}: O.absurd({b == True{} : Bool},h)

def active(+t: Nat, entry: Booking) -> Bool:
  match entry:
    case Missing{}: False{}
    case Reserved{s, e, i}: Bool.and(Nat.is_le(s,t), Nat.is_le(t,e))

def writer(+t: Nat, cal: Calendar) -> Booking:
  match cal:
    case Free{}: Missing{}
    case Book{prior, +entry}: Bool.pick(Booking, active(t,entry), entry, writer(t,prior))

# Every live reservation in the previous calendar ends before the new birth.
def earlier(+cal: Calendar, +i: Nat, +t: Nat, +birth: Nat,
            +valid: {valid_calendar(cal) == True{} : Bool},
            prior_end: {previous(cal,birth) == True{} : Bool},
            live: {active(t,booking(cal,i)) == True{} : Bool}) -> O.Le(1n+t,birth):
  match cal:
    case Free{}:
      match i:
        case 0n: O.absurd(O.Le(1n+t,birth), live)
        case 1n+p: O.absurd(O.Le(1n+t,birth), live)
    case Book{prior, entry}:
      match entry:
        case Missing{}: O.absurd(O.Le(1n+t,birth), valid)
        case Reserved{s,e,id}:
          match i:
            case 0n:
              ebound = right_true(Nat.is_le(s,t), Nat.is_le(t,e), live)
              O.trans(1n+t,1n+e,birth,ebound,prior_end)
            case 1n+p:
              +older = Bool.and(previous(prior,s), valid_calendar(prior))
              +good = right_true(Nat.is_le(s,e),older,valid)
              ok = right_true(previous(prior,s),valid_calendar(prior),good)
              old_end = left_true(previous(prior,s),valid_calendar(prior),good)
              prev = earlier(prior,p,t,s,ok,old_end,live)
              s_le_e = left_true(Nat.is_le(s,e),older,valid)
              O.trans(1n+t,s,birth,prev,O.trans(s,1n+e,birth,O.weaken(s,e,s_le_e),prior_end))

def too_early(+t: Nat, +s: Nat, before: O.Le(1n+t,s)) -> {Nat.is_le(s,t) == False{} : Bool}:
  match t s:
    case _ 0n: O.absurd({Nat.is_le(0n,t) == False{} : Bool}, before)
    case 0n 1n+p: {==}
    case 1n+i 1n+j: too_early(i,j,before)

def prior_writer(+t: Nat, +s: Nat, +e: Nat, +id: Nat, +prior: Calendar, early: O.Le(1n+t,s)) ->
    {writer(t,Book{prior,Reserved{s,e,id}}) == writer(t,prior) : Booking}:
  %Equal.sym(Bool,Nat.is_le(s,t),False{},too_early(t,s,early)) :
    {Bool.pick(Booking,Bool.and(_,Nat.is_le(t,e)),Reserved{s,e,id},writer(t,prior)) == writer(t,prior) : Booking}
  {==}

# At any epoch every live booking in an accepted region resolves to one writer.
law unique_writer:
  for +cal: Calendar
  for +i: Nat
  for +t: Nat
  for +valid: {valid_calendar(cal) == True{} : Bool}
  for +live: {active(t,booking(cal,i)) == True{} : Bool}
  {writer(t,cal) == booking(cal,i) : Booking}

def unique_writer(cal,i,t,valid,live):
  match cal:
    case Free{}:
      match i:
        case 0n: {==}
        case 1n+p: {==}
    case Book{prior,entry}:
      match entry:
        case Missing{}: O.absurd({writer(t,Book{prior,Missing{}}) == booking(Book{prior,Missing{}},i) : Booking},valid)
        case Reserved{s,e,id}:
          match i:
            case 0n:
              %Equal.sym(Bool,active(t,Reserved{s,e,id}),True{},live) :
                {Bool.pick(Booking,_,Reserved{s,e,id},writer(t,prior)) == Reserved{s,e,id} : Booking}
              {==}
            case 1n+p:
              +good = right_true(Nat.is_le(s,e),Bool.and(previous(prior,s),valid_calendar(prior)),valid)
              +ok = right_true(previous(prior,s),valid_calendar(prior),good)
              old_end = left_true(previous(prior,s),valid_calendar(prior),good)
              early = earlier(prior,p,t,s,ok,old_end,live)
              Equal.trans(Booking,writer(t,Book{prior,Reserved{s,e,id}}),writer(t,prior),booking(prior,p),
                          prior_writer(t,s,e,id,prior,early),unique_writer(prior,p,t,ok,live))

# Read the physical writer independently of the placement's proposed position.
# The resulting boolean compares every segment of the requested buffer.
def resolves(pieces: Pieces, +wanted: Booking, +t: Nat, low: Nat, +high: Nat) -> Bool:
  match pieces:
    case Covered{}: Nat.is_eq(low, high)
    case More{region, pos, rest}:
      match region:
        case Span{a, b, cal}:
          Bool.and(Nat.is_eq(low, a), Bool.and(same_booking(writer(t,cal), wanted),
                                               resolves(rest, wanted, t, b, high)))
