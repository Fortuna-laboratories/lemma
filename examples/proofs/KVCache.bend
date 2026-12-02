# One causal layer on a finite sequence of batched token rows.
# key and value project one row each. emit(row, keys, values) computes the
# row's query, attends to both histories, and applies the output block.
import Base

# Snoc{before, row} appends row at the end, preserving token order.
type History<-A: Data> is Data:
  Empty{}
  Snoc{before: History<A>, row: A}

def project(~R: Data, ~H: Data, ~f: R -> H, rows: History<R>) -> History<H>:
  match rows:
    case Empty{}: Empty{}
    case Snoc{before, row}: Snoc{project(~R, ~H, ~f, before), f(row)}

# Full prefill. The caller projects the whole prefix, so the three histories
# have the same length. Each output sees all keys and values through its row.
def prefill(~R: Data, ~H: Data, ~emit: R -> History<H> -> History<H> -> R,
            rows: History<R>, +keys: History<H>, +values: History<H>) -> History<R>:
  match rows keys values:
    case Snoc{xs, x} Snoc{ks, k} Snoc{vs, v}:
      earlier = prefill(~R, ~H, ~emit, xs, ks, vs)
      Snoc{earlier, emit(x, Snoc{ks, k}, Snoc{vs, v})}
    case _ _ _: Empty{}

def append_last(~R: Data, outputs: History<R>, block: History<R>) -> History<R>:
  match block:
    case Empty{}: outputs
    case Snoc{before, last}: Snoc{outputs, last}

def replay(~R: Data, ~H: Data, ~key: R -> H, ~value: R -> H,
           ~emit: R -> History<H> -> History<H> -> R, +rows: History<R>) -> History<R>:
  match rows:
    case Empty{}: Empty{}
    case Snoc{before, row}:
      +prefix = {Snoc{before, row} : History<R>}
      block = prefill(~R, ~H, ~emit, prefix, project(~R, ~H, ~key, prefix),
                      project(~R, ~H, ~value, prefix))
      append_last(~R, replay(~R, ~H, ~key, ~value, ~emit, before), block)

type State<-R: Data, -H: Data> is Data:
  Cache{keys: History<H>, values: History<H>, outputs: History<R>}

def advance(~R: Data, ~H: Data, ~key: R -> H, ~value: R -> H,
            ~emit: R -> History<H> -> History<H> -> R, state: State<R,H>, +row: R) -> State<R,H>:
  match state:
    case Cache{ks, vs, outputs}:
      +keys = {Snoc{ks, key(row)} : History<H>}
      +values = {Snoc{vs, value(row)} : History<H>}
      Cache{keys, values, Snoc{outputs, emit(row, keys, values)}}

def cached(~R: Data, ~H: Data, ~key: R -> H, ~value: R -> H,
           ~emit: R -> History<H> -> History<H> -> R, rows: History<R>) -> State<R,H>:
  match rows:
    case Empty{}: Cache{Empty{}, Empty{}, Empty{}}
    case Snoc{before, row}:
      state = cached(~R, ~H, ~key, ~value, ~emit, before)
      advance(~R, ~H, ~key, ~value, ~emit, state, row)

# Induction invariant. The two private caches hold the projections of this
# exact prefix, and the emitted history already agrees with replay.
def expected(~R: Data, ~H: Data, ~key: R -> H, ~value: R -> H,
             ~emit: R -> History<H> -> History<H> -> R, +rows: History<R>) -> State<R,H>:
  Cache{project(~R, ~H, ~key, rows), project(~R, ~H, ~value, rows),
        replay(~R, ~H, ~key, ~value, ~emit, rows)}

law cache_invariant:
  for ~R: Data
  for ~H: Data
  for ~key: R -> H
  for ~value: R -> H
  for ~emit: R -> History<H> -> History<H> -> R
  for +rows: History<R>
  {cached(~R, ~H, ~key, ~value, ~emit, rows) ==
   expected(~R, ~H, ~key, ~value, ~emit, rows) : State<R,H>}

def cache_invariant(R, H, key, value, emit, rows):
  match rows:
    case Empty{}: {==}
    case Snoc{before, row}:
      # On the replay side, projecting this prefix appends key(row) and
      # value(row). Taking the last prefill output therefore reduces to
      # applying advance to the expected state of the shorter prefix.
      ih = cache_invariant(~R, ~H, ~key, ~value, ~emit, before)
      Equal.cong(State<R,H>, State<R,H>,
                 s => advance(~R, ~H, ~key, ~value, ~emit, s, row),
                 cached(~R, ~H, ~key, ~value, ~emit, before),
                 expected(~R, ~H, ~key, ~value, ~emit, before), ih)

def outputs(~R: Data, ~H: Data, state: State<R,H>) -> History<R>:
  match state:
    case Cache{ks, vs, ys}: ys

law same_outputs:
  for ~R: Data
  for ~H: Data
  for ~key: R -> H
  for ~value: R -> H
  for ~emit: R -> History<H> -> History<H> -> R
  for +rows: History<R>
  {outputs(~R, ~H, cached(~R, ~H, ~key, ~value, ~emit, rows)) ==
   replay(~R, ~H, ~key, ~value, ~emit, rows) : History<R>}

def same_outputs(R, H, key, value, emit, rows):
  Equal.cong(State<R,H>, History<R>, s => outputs(~R, ~H, s),
             cached(~R, ~H, ~key, ~value, ~emit, rows),
             expected(~R, ~H, ~key, ~value, ~emit, rows),
             cache_invariant(~R, ~H, ~key, ~value, ~emit, rows))
