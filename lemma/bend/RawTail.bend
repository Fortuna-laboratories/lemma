# Operational stack and local-frame semantics for single-header tail loops.
# Lists keep the newest operand at the head. Tensor primitives consume their
# arguments in source order. The concrete program supplies every jump target.
import Base
import ./SymbolicBlock.bend as S
import ./Progress.bend as P
import ./SequenceOrder.bend as O

type Op is Data:
  Literal{tag: Nat, go: Nat}
  Load{slot: Nat, go: Nat}
  StoreAt{slot: Nat, go: Nat}
  Apply{tag: Nat, count: Nat, go: Nat}
  TailCall{count: Nat, go: Nat}
  Jump{go: Nat}
  Branch{yes: Nat, no: Nat}
  Ret{}

type Raw<-V:Data> is Data:
  AtPc{pc: Nat, env: S.Store<V>, stack: List<&2,V>}
  ReturnValue{v: V}
  Invalid{}

type State<-V:Data> is Data:
  Head{env: S.Store<V>}
  Outcome{v: V}
  Stuck{}

def has_args(~V:Data, n:Nat, stack:List<&2,V>) -> Bool:
  match n stack:
    case 0n _: True{}
    case 1n+p Nil{}: False{}
    case 1n+p Con{x,xs}: has_args(~V,p,xs)

def args(~V:Data,n: Nat, stack:List<&2,V>, acc:List<&2,V>) -> List<&2,V>:
  match n stack:
    case 0n _: acc
    case 1n+p Nil{}: acc
    case 1n+p Con{v,rest}: args(~V,p,rest,v <> acc)

def skip(~V:Data,n:Nat,stack:List<&2,V>) -> List<&2,V>:
  match n stack:
    case 0n xs: xs
    case 1n+p Nil{}: []
    case 1n+p Con{v,rest}: skip(~V,p,rest)

def params(~V:Data, xs:List<&2,V>, +i:Nat, env:S.Store<V>) -> S.Store<V>:
  match xs:
    case Nil{}: env
    case x <> rest: params(~V,rest,1n+i,S.Write{i,x,env})

def choose(b:Bool, yes:Nat, no:Nat) -> Nat:
  match b:
    case True{}: yes
    case False{}: no

def instruction(~V: Data, ~undef:Nat -> V, ~atom:Nat -> V, ~op:Nat -> List<&2,V> -> V,
                cmd:Op, +env:S.Store<V>, +stack:List<&2,V>, choice:Bool) -> Raw<V>:
  match cmd stack:
    case Literal{tag,g} xs: AtPc{g,env,atom(tag) <> xs}
    case Load{k,g} xs: AtPc{g,env,S.named_read(~V,~undef,env,k) <> xs}
    case StoreAt{k,g} Nil{}: Invalid{}
    case StoreAt{k,g} Con{x,xs}: AtPc{g,S.Write{k,x,env},xs}
    case Apply{tag,+n,g} +xs:
      S.select_value(~Raw<V>,has_args(~V,n,xs),AtPc{g,env,op(tag,args(~V,n,xs,[])) <> skip(~V,n,xs)},Invalid{})
    case TailCall{+n,g} +xs:
      S.select_value(~Raw<V>,has_args(~V,n,xs),AtPc{g,params(~V,args(~V,n,xs,[]),0n,S.Initial{}),[]},Invalid{})
    case Jump{g} xs: AtPc{g,env,xs}
    case Branch{yes,no} Nil{}: Invalid{}
    case Branch{yes,no} Con{x,xs}: AtPc{choose(choice,yes,no),env,xs}
    case Ret{} Nil{}: Invalid{}
    case Ret{} Con{x,xs}: ReturnValue{x}

def test(~V:Data, ~truth:V -> Bool, state:Raw<V>) -> Bool:
  match state:
    case AtPc{p,env,Nil{}} : False{}
    case AtPc{p,env,Con{x,xs}}: truth(x)
    case ReturnValue{v}: False{}
    case Invalid{}: False{}

def with_choice(~V:Data, ~undef:Nat -> V, ~atom:Nat -> V, ~op:Nat -> List<&2,V> -> V,
                ~code: @+p: Nat -> Op, state:Raw<V>, choice:Bool) -> Raw<V>:
  match state:
    case AtPc{p,env,xs}: instruction(~V,~undef,~atom,~op,code(p),env,xs,choice)
    case ReturnValue{v}: ReturnValue{v}
    case Invalid{}: Invalid{}

def raw_step(~V:Data, ~undef:Nat -> V, ~atom:Nat -> V, ~op:Nat -> List<&2,V> -> V,
             ~truth:V -> Bool, ~code: @+p: Nat -> Op, +state:Raw<V>) -> Raw<V>:
  with_choice(~V,~undef,~atom,~op,~code,state,test(~V,~truth,state))

def walk(~V:Data, ~undef:Nat -> V, ~atom:Nat -> V, ~op:Nat -> List<&2,V> -> V,
         ~truth:V -> Bool, ~code: @+p: Nat -> Op, n:Nat, state:Raw<V>) -> Raw<V>:
  P.run(~Raw<V>, ~(s => raw_step(~V,~undef,~atom,~op,~truth,~code,s)), n,state)

def cut(~V:Data, s:Raw<V>) -> State<V>:
  match s:
    case AtPc{0n,env,Nil{}}: Head{env}
    case AtPc{p,env,xs}: Stuck{}
    case ReturnValue{v}: Outcome{v}
    case Invalid{}: Stuck{}

def phase(~V:Data, s:State<V>) -> Nat:
  match s:
    case Head{env}: 0n
    case Outcome{v}: 1n
    case Stuck{}: 2n

def observed(~V:Data, s:State<V>) -> Maybe<&2,V>:
  match s:
    case Head{env}: None{}
    case Outcome{v}: Some{v}
    case Stuck{}: None{}

def expand(~V:Data, s:State<V>) -> Raw<V>:
  match s:
    case Head{env}: AtPc{0n,env,[]}
    case Outcome{v}: ReturnValue{v}
    case Stuck{}: Invalid{}

def chunks(~S:Data, ~cost:S -> Nat, ~step:S -> S, n:Nat, +s:S) -> Nat:
  match n:
    case 0n: 0n
    case 1n+p: Nat.add(cost(s),chunks(~S,~cost,~step,p,step(s)))

def exact(~S:Data, ~T:Data, ~chunk:S -> S, ~tick:T -> T, ~cost:S -> Nat, ~expand:S -> T,
          ~one:@+s:S -> {expand(chunk(s)) == P.run(~T,~tick,cost(s),expand(s)) : T},
          +n:Nat,+s:S) ->
    {expand(P.run(~S,~chunk,n,s)) == P.run(~T,~tick,chunks(~S,~cost,~chunk,n,s),expand(s)) : T}:
  match n:
    case 0n: {==}
    case 1n+p:
      +next = chunk(s)
      +k = cost(s)
      +rest = chunks(~S,~cost,~chunk,p,next)
      %Equal.sym(T,P.run(~T,~tick,Nat.add(k,rest),expand(s)),
                 P.run(~T,~tick,rest,P.run(~T,~tick,k,expand(s))),P.split(~T,~tick,k,rest,expand(s))) :
        {expand(P.run(~S,~chunk,p,next)) == _ : T}
      %one(s) :
        {expand(P.run(~S,~chunk,p,next)) == P.run(~T,~tick,rest,_) : T}
      exact(~S,~T,~chunk,~tick,~cost,~expand,~one,p,next)

def projected_run(~S:Data, ~view:S -> S, ~step:S -> S, ~shared:S -> S,
                  ~one:@+s:S -> {view(step(s)) == shared(view(s)) : S},
                  +n:Nat, +s:S) ->
    {view(P.run(~S,~step,n,s)) == P.run(~S,~shared,n,view(s)) : S}:
  match n:
    case 0n: {==}
    case 1n+p:
      %one(s) : {view(P.run(~S,~step,p,step(s))) == P.run(~S,~shared,p,_) : S}
      projected_run(~S,~view,~step,~shared,~one,p,step(s))

def swap_plus(+a:Nat,+b:Nat,+c:Nat) -> {Nat.add(a,Nat.add(b,c)) == Nat.add(b,Nat.add(a,c)) : Nat}:
  match a:
    case 0n: {==}
    case 1n+p:
      left = Equal.cong(Nat,Nat,n=>1n+n,Nat.add(p,Nat.add(b,c)),Nat.add(b,Nat.add(p,c)),swap_plus(p,b,c))
      +k = Nat.add(p,c)
      right = Equal.sym(Nat,Nat.add(b,1n+k),1n+Nat.add(b,k),O.plus_succ(b,k))
      Equal.trans(Nat,1n+Nat.add(p,Nat.add(b,c)),1n+Nat.add(b,k),Nat.add(b,1n+k),left,right)

# A round costs one tick plus some additional instructions, even at a
# terminal state. Thus N rounds always cover at least N raw instructions.
def positive(~S:Data,~extra:S -> Nat,~step:S -> S,n:Nat,s:S) -> Nat:
  chunks(~S,~(x=>1n+extra(x)),~step,n,s)

def positive_exact(~S:Data, ~T:Data, ~chunk:S -> S, ~tick:T -> T, ~extra:S -> Nat, ~expand:S -> T,
                   ~one:@+s:S -> {expand(chunk(s)) == P.run(~T,~tick,1n+extra(s),expand(s)) : T},
                   +n:Nat,+s:S) ->
    {expand(P.run(~S,~chunk,n,s)) == P.run(~T,~tick,positive(~S,~extra,~chunk,n,s),expand(s)) : T}:
  exact(~S,~T,~chunk,~tick,~(x=>1n+extra(x)),~expand,~one,n,s)

def fuel_covers(~S:Data,~extra:S -> Nat,~step:S -> S,+n:Nat,+s:S) ->
    {positive(~S,~extra,~step,n,s) == Nat.add(n,chunks(~S,~extra,~step,n,s)) : Nat}:
  match n:
    case 0n: {==}
    case 1n+p:
      +t = step(s)
      +k = extra(s)
      +r = chunks(~S,~extra,~step,p,t)
      %Equal.sym(Nat,chunks(~S,~(x=>1n+extra(x)),~step,p,t),Nat.add(p,r),fuel_covers(~S,~extra,~step,p,t)) :
        {1n+Nat.add(k,_) == 1n+Nat.add(p,Nat.add(k,r)) : Nat}
      Equal.cong(Nat,Nat,n=>1n+n,Nat.add(k,Nat.add(p,r)),Nat.add(p,Nat.add(k,r)),swap_plus(k,p,r))

def stable(~S:Data,~step:S -> S,+n:Nat,+s:S,+fixed:{step(s) == s : S}) ->
    {P.run(~S,~step,n,s) == s : S}:
  match n:
    case 0n: {==}
    case 1n+p:
      %Equal.sym(S,step(s),s,fixed) : {P.run(~S,~step,p,_) == s : S}
      stable(~S,~step,p,s,fixed)

def persists(~S:Data,~step:S -> S,+n:Nat,+more:Nat,+start:S,+final:S,
             h:{P.run(~S,~step,n,start) == final : S},+fixed:{step(final) == final : S}) ->
    {P.run(~S,~step,Nat.add(n,more),start) == final : S}:
  %Equal.sym(S,P.run(~S,~step,Nat.add(n,more),start),P.run(~S,~step,more,P.run(~S,~step,n,start)),
             P.split(~S,~step,n,more,start)) : {_ == final : S}
  %Equal.sym(S,P.run(~S,~step,n,start),final,h) : {P.run(~S,~step,more,_) == final : S}
  stable(~S,~step,more,final,fixed)

def raw_output(~V:Data, s:Raw<V>) -> Maybe<&2,V>:
  match s:
    case AtPc{p,env,stack}: None{}
    case ReturnValue{v}: Some{v}
    case Invalid{}: None{}
