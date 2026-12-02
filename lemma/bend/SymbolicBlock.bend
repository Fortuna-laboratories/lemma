# A finite block of pure expressions. Each assignment pushes its value on
# the frame. Locals are indexed from the newest assignment. An append to an
# owned list is an assignment whose operands are its old history and new row.
import Base

type Expr is Data:
  Local{slot: Nat}
  Atom{tag: Nat}
  Op{tag: Nat, left: Expr, right: Expr}

type Frame<-V: Data> is Data:
  Entry{}
  Push{value: V, before: Frame<V>}

type Block is Data:
  EndBlock{}
  Bind{expr: Expr, rest: Block}

def read(~V: Data, ~input: Nat -> V, frame: Frame<V>, slot: Nat) -> V:
  match frame slot:
    case Entry{} i: input(i)
    case Push{x, rest} 0n: x
    case Push{x, rest} 1n+i: read(~V, ~input, rest, i)

# All data operators share this interface. The theorem quantifies over the
# interpretation of every operation, as well as over every input value.
def eval(~V: Data, ~input: Nat -> V, ~atom: Nat -> V, ~op: Nat -> V -> V -> V,
         expr: Expr, +frame: Frame<V>) -> V:
  match expr:
    case Local{i}: read(~V, ~input, frame, i)
    case Atom{t}: atom(t)
    case Op{t, l, r}:
      op(t, eval(~V, ~input, ~atom, ~op, l, frame), eval(~V, ~input, ~atom, ~op, r, frame))

def variable(i: Nat) -> Expr:
  Local{i}

def substitute(expr: Expr, +frame: Frame<Expr>) -> Expr:
  match expr:
    case Local{i}: read(~Expr, ~variable, frame, i)
    case Atom{t}: Atom{t}
    case Op{t, l, r}: Op{t, substitute(l, frame), substitute(r, frame)}

def denote(~V: Data, ~input: Nat -> V, ~atom: Nat -> V, ~op: Nat -> V -> V -> V,
           frame: Frame<Expr>) -> Frame<V>:
  match frame:
    case Entry{}: Entry{}
    case Push{x, xs}: Push{eval(~V, ~input, ~atom, ~op, x, Entry{}),
                            denote(~V, ~input, ~atom, ~op, xs)}

def read_sound(~V: Data, ~input: Nat -> V, ~atom: Nat -> V, ~op: Nat -> V -> V -> V,
               +frame: Frame<Expr>, +slot: Nat) ->
    {eval(~V, ~input, ~atom, ~op, read(~Expr, ~variable, frame, slot), Entry{}) ==
     read(~V, ~input, denote(~V, ~input, ~atom, ~op, frame), slot) : V}:
  match frame slot:
    case Entry{} i: {==}
    case Push{x, rest} 0n: {==}
    case Push{x, rest} 1n+i: read_sound(~V, ~input, ~atom, ~op, rest, i)

def substitution_sound(~V: Data, ~input: Nat -> V, ~atom: Nat -> V, ~op: Nat -> V -> V -> V,
                       +expr: Expr, +frame: Frame<Expr>) ->
    {eval(~V, ~input, ~atom, ~op, substitute(expr, frame), Entry{}) ==
     eval(~V, ~input, ~atom, ~op, expr, denote(~V, ~input, ~atom, ~op, frame)) : V}:
  match expr:
    case Local{i}: read_sound(~V, ~input, ~atom, ~op, frame, i)
    case Atom{t}: {==}
    case Op{t, l, r}:
      env = denote(~V, ~input, ~atom, ~op, frame)
      %substitution_sound(~V, ~input, ~atom, ~op, l, frame) :
        {op(t, eval(~V, ~input, ~atom, ~op, substitute(l, frame), Entry{}),
               eval(~V, ~input, ~atom, ~op, substitute(r, frame), Entry{})) ==
         op(t, _, eval(~V, ~input, ~atom, ~op, r, env)) : V}
      %substitution_sound(~V, ~input, ~atom, ~op, r, frame) :
        {op(t, eval(~V, ~input, ~atom, ~op, substitute(l, frame), Entry{}),
               eval(~V, ~input, ~atom, ~op, substitute(r, frame), Entry{})) ==
         op(t, eval(~V, ~input, ~atom, ~op, substitute(l, frame), Entry{}), _) : V}
      {==}

def run(~V: Data, ~input: Nat -> V, ~atom: Nat -> V, ~op: Nat -> V -> V -> V,
        block: Block, +frame: Frame<V>) -> Frame<V>:
  match block:
    case EndBlock{}: frame
    case Bind{e, rest}:
      run(~V, ~input, ~atom, ~op, rest, Push{eval(~V, ~input, ~atom, ~op, e, frame), frame})

def symbolic(block: Block, +frame: Frame<Expr>) -> Frame<Expr>:
  match block:
    case EndBlock{}: frame
    case Bind{e, rest}: symbolic(rest, Push{substitute(e, frame), frame})

# Every binding, including overwritten locals and reads of updated histories,
# appears in the resulting frame. The final observable can select any slot.
law block_sound:
  for ~V: Data
  for ~input: Nat -> V
  for ~atom: Nat -> V
  for ~op: Nat -> V -> V -> V
  for +block: Block
  for +frame: Frame<Expr>
  {denote(~V, ~input, ~atom, ~op, symbolic(block, frame)) ==
   run(~V, ~input, ~atom, ~op, block, denote(~V, ~input, ~atom, ~op, frame)) : Frame<V>}

def block_sound(V, input, atom, op, block, frame):
  match block:
    case EndBlock{}: {==}
    case Bind{e, rest}:
      env = denote(~V, ~input, ~atom, ~op, frame)
      sym = {Push{substitute(e, frame), frame} : Frame<Expr>}
      %substitution_sound(~V, ~input, ~atom, ~op, e, frame) :
        {denote(~V, ~input, ~atom, ~op, symbolic(rest, sym)) ==
         run(~V, ~input, ~atom, ~op, rest, Push{_, env}) : Frame<V>}
      block_sound(~V, ~input, ~atom, ~op, rest, sym)

# A source Local carries a name here. The translation to stack positions is
# itself checked against lookup in an environment of named assignments.
type NamedBlock is Data:
  EndNamed{}
  Assign{name: Nat, expr: Expr, rest: NamedBlock}

type Store<-V: Data> is Data:
  Initial{}
  Write{name: Nat, value: V, before: Store<V>}

def names(~V: Data, store: Store<V>) -> Frame<Nat>:
  match store:
    case Initial{}: Entry{}
    case Write{k, v, s}: Push{k, names(~V, s)}

def values(~V: Data, store: Store<V>) -> Frame<V>:
  match store:
    case Initial{}: Entry{}
    case Write{k, v, s}: Push{v, values(~V, s)}

def select_value(~V: Data, equal: Bool, here: V, outer: V) -> V:
  match equal:
    case True{}: here
    case False{}: outer

def named_read(~V: Data, ~input: Nat -> V, store: Store<V>, +name: Nat) -> V:
  match store:
    case Initial{}: input(name)
    case Write{k, v, s}:
      select_value(~V, Nat.is_eq(k, name), v, named_read(~V, ~input, s, name))

def position(locals: Frame<Nat>, +name: Nat) -> Nat:
  match locals:
    case Entry{}: name
    case Push{k, s}: select_value(~Nat, Nat.is_eq(k, name), 0n, 1n+position(s, name))

def choose_slot(~V: Data, ~input: Nat -> V, +same: Bool, +v: V, +s: Frame<V>, +i: Nat) ->
    {read(~V, ~input, Push{v, s}, select_value(~Nat, same, 0n, 1n+i)) ==
     select_value(~V, same, v, read(~V, ~input, s, i)) : V}:
  match same:
    case True{}: {==}
    case False{}: {==}

def position_sound(~V: Data, ~input: Nat -> V, +store: Store<V>, +name: Nat) ->
    {read(~V, ~input, values(~V, store), position(names(~V, store), name)) ==
     named_read(~V, ~input, store, name) : V}:
  match store:
    case Initial{}: {==}
    case Write{k, v, s}:
      %position_sound(~V, ~input, s, name) :
        {read(~V, ~input, Push{v, values(~V, s)},
              select_value(~Nat, Nat.is_eq(k, name), 0n, 1n+position(names(~V, s), name))) ==
         select_value(~V, Nat.is_eq(k, name), v, _) : V}
      choose_slot(~V, ~input, Nat.is_eq(k, name), v, values(~V, s), position(names(~V, s), name))

def resolve_expr(expr: Expr, +locals: Frame<Nat>) -> Expr:
  match expr:
    case Local{k}: Local{position(locals, k)}
    case Atom{t}: Atom{t}
    case Op{t, l, r}: Op{t, resolve_expr(l, locals), resolve_expr(r, locals)}

def named_eval(~V: Data, ~input: Nat -> V, ~atom: Nat -> V, ~op: Nat -> V -> V -> V,
               expr: Expr, +store: Store<V>) -> V:
  match expr:
    case Local{k}: named_read(~V, ~input, store, k)
    case Atom{t}: atom(t)
    case Op{t, l, r}:
      op(t, named_eval(~V, ~input, ~atom, ~op, l, store), named_eval(~V, ~input, ~atom, ~op, r, store))

def resolve_sound(~V: Data, ~input: Nat -> V, ~atom: Nat -> V, ~op: Nat -> V -> V -> V,
                  +e: Expr, +s: Store<V>) ->
    {eval(~V, ~input, ~atom, ~op, resolve_expr(e, names(~V, s)), values(~V, s)) ==
     named_eval(~V, ~input, ~atom, ~op, e, s) : V}:
  match e:
    case Local{i}: position_sound(~V, ~input, s, i)
    case Atom{t}: {==}
    case Op{t, l, r}:
      env = values(~V, s)
      ns = names(~V, s)
      %resolve_sound(~V, ~input, ~atom, ~op, l, s) :
        {op(t, eval(~V, ~input, ~atom, ~op, resolve_expr(l, ns), env),
               eval(~V, ~input, ~atom, ~op, resolve_expr(r, ns), env)) ==
         op(t, _, named_eval(~V, ~input, ~atom, ~op, r, s)) : V}
      %resolve_sound(~V, ~input, ~atom, ~op, r, s) :
        {op(t, eval(~V, ~input, ~atom, ~op, resolve_expr(l, ns), env),
               eval(~V, ~input, ~atom, ~op, resolve_expr(r, ns), env)) ==
         op(t, eval(~V, ~input, ~atom, ~op, resolve_expr(l, ns), env), _) : V}
      {==}

def lower(block: NamedBlock, +locals: Frame<Nat>) -> Block:
  match block:
    case EndNamed{}: EndBlock{}
    case Assign{k, e, rest}: Bind{resolve_expr(e, locals), lower(rest, Push{k, locals})}

def named_run(~V: Data, ~input: Nat -> V, ~atom: Nat -> V, ~op: Nat -> V -> V -> V,
              block: NamedBlock, +store: Store<V>) -> Frame<V>:
  match block:
    case EndNamed{}: values(~V, store)
    case Assign{k, e, rest}:
      v = named_eval(~V, ~input, ~atom, ~op, e, store)
      named_run(~V, ~input, ~atom, ~op, rest, Write{k, v, store})

def lower_sound(~V: Data, ~input: Nat -> V, ~atom: Nat -> V, ~op: Nat -> V -> V -> V,
                +block: NamedBlock, +s: Store<V>) ->
    {run(~V, ~input, ~atom, ~op, lower(block, names(~V, s)), values(~V, s)) ==
     named_run(~V, ~input, ~atom, ~op, block, s) : Frame<V>}:
  match block:
    case EndNamed{}: {==}
    case Assign{k, e, rest}:
      nv = named_eval(~V, ~input, ~atom, ~op, e, s)
      sv = eval(~V, ~input, ~atom, ~op, resolve_expr(e, names(~V, s)), values(~V, s))
      suffix = lower(rest, Push{k, names(~V, s)})
      %Equal.sym(V, sv, nv, resolve_sound(~V, ~input, ~atom, ~op, e, s)) :
        {run(~V, ~input, ~atom, ~op, suffix, Push{_, values(~V, s)}) ==
         named_run(~V, ~input, ~atom, ~op, rest, Write{k, nv, s}) : Frame<V>}
      lower_sound(~V, ~input, ~atom, ~op, rest, Write{k, nv, s})
