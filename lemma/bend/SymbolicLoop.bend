# A finite range loop over batched token rows. A tensor primitive consumes
# abstract row values. A fresh history, an append, and a newest-row read have
# their concrete ordered-history meanings.
import Base
import ./SymbolicBlock.bend as S

type Value<-V: Data> is Data:
  Datum{v: V}
  NoRows{}
  MoreRows{before: Value<V>, last: Value<V>}

def newest(~V: Data, v: Value<V>) -> Value<V>:
  match v:
    case Datum{x}: NoRows{}
    case NoRows{}: NoRows{}
    case MoreRows{before, last}: last

def atom(~V: Data, ~constant: Nat -> V, +tag: Nat) -> Value<V>:
  S.select_value(~Value<V>, Nat.is_eq(tag, 3n), NoRows{}, Datum{constant(tag)})

def apply(~V: Data, ~op: Nat -> Value<V> -> Value<V> -> V,
          +tag: Nat, +a: Value<V>, +b: Value<V>) -> Value<V>:
  S.select_value(~Value<V>, Nat.is_eq(tag, 1n), MoreRows{a, b},
    S.select_value(~Value<V>, Nat.is_eq(tag, 2n), newest(~V, a), Datum{op(tag, a, b)}))

# Retain the names of all writes so that the next iteration can read them.
def execute(~V: Data, ~input: Nat -> V, ~atom: Nat -> V, ~op: Nat -> V -> V -> V,
            block: S.NamedBlock, +store: S.Store<V>) -> S.Store<V>:
  match block:
    case S.EndNamed{}: store
    case S.Assign{k, e, rest}:
      v = S.named_eval(~V, ~input, ~atom, ~op, e, store)
      execute(~V, ~input, ~atom, ~op, rest, S.Write{k, v, store})

# Retaining names preserves the operational semantics used by block certificates.
def execution_sound(~V: Data, ~input: Nat -> V, ~atom: Nat -> V, ~op: Nat -> V -> V -> V,
                    +block: S.NamedBlock, +store: S.Store<V>) ->
    {S.values(~V, execute(~V, ~input, ~atom, ~op, block, store)) ==
     S.named_run(~V, ~input, ~atom, ~op, block, store) : S.Frame<V>}:
  match block:
    case S.EndNamed{}: {==}
    case S.Assign{k, e, rest}:
      v = S.named_eval(~V, ~input, ~atom, ~op, e, store)
      execution_sound(~V, ~input, ~atom, ~op, rest, S.Write{k, v, store})

def unbound(~V: Data, k: Nat) -> Value<V>:
  NoRows{}
