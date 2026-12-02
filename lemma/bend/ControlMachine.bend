# A no-map control graph executes one instruction at a time. A shared
# interpretation of each complete instruction label computes its data effects.
# The graph itself determines the control edges, including return addresses.
import Base
import ./Control.bend as C
import ./Progress.bend as P

type ControlKind is Data:
  NextPc{}
  Guard{}
  EnterCall{}
  LeaveCall{}

type Effect<-F: Data, -V: Data> is Data:
  BadStep{}
  EffectOf{next: F, saved: F, first: Bool, out: V}

type Stack<-F: Data> is Data:
  NoCaller{}
  Caller{pc: Nat, frame: F, outer: Stack<F>}

type Machine<-F: Data, -V: Data> is Data:
  Active{pc: Nat, frame: F, stack: Stack<F>}
  Finished{value: V}
  Failed{}

def choose_pc(b: Bool, first: Nat, second: Nat) -> Nat:
  match b:
    case True{}: first
    case False{}: second

def pop(~F: Data, ~V: Data, ~resume: F -> V -> F, stack: Stack<F>, v: V) -> Machine<F,V>:
  match stack:
    case NoCaller{}: Finished{v}
    case Caller{pc, saved, outer}: Active{pc, resume(saved,v), outer}

def route(~F: Data, ~V: Data, ~resume: F -> V -> F, k: ControlKind, e: Effect<F,V>,
          first: Nat, second: Nat, stack: Stack<F>) -> Machine<F,V>:
  match k e:
    case _ BadStep{}: Failed{}
    case NextPc{} EffectOf{next, saved, choice, v}: Active{first, next, stack}
    case Guard{} EffectOf{next, saved, choice, v}: Active{choose_pc(choice,first,second), next, stack}
    case EnterCall{} EffectOf{next, saved, choice, v}: Active{first, next, Caller{second, saved, stack}}
    case LeaveCall{} EffectOf{next, saved, choice, v}: pop(~F, ~V, ~resume, stack, v)

def node_step(~F: Data, ~V: Data, ~kind: Nat -> ControlKind, ~effect: Nat -> F -> Effect<F,V>,
              ~resume: F -> V -> F, node: C.Node, frame: F, stack: Stack<F>) -> Machine<F,V>:
  match node:
    case C.At{+tag, a, b}: route(~F, ~V, ~resume, kind(tag), effect(tag,frame), a,b,stack)

def step(~F: Data, ~V: Data, ~kind: Nat -> ControlKind, ~effect: Nat -> F -> Effect<F,V>,
         ~resume: F -> V -> F, ~code: @+p: Nat -> C.Node, state: Machine<F,V>) -> Machine<F,V>:
  match state:
    case Active{p,f,s}: node_step(~F,~V,~kind,~effect,~resume,code(p),f,s)
    case Finished{v}: Finished{v}
    case Failed{}: Failed{}

def stack_map(~F: Data, ~to: @+p: Nat -> Nat, stack: Stack<F>) -> Stack<F>:
  match stack:
    case NoCaller{}: NoCaller{}
    case Caller{p,x,s}: Caller{to(p), x, stack_map(~F,~to,s)}

def mapped(~F: Data, ~V: Data, ~to: @+p: Nat -> Nat, state: Machine<F,V>) -> Machine<F,V>:
  match state:
    case Active{p,f,s}: Active{to(p),f,stack_map(~F,~to,s)}
    case Finished{v}: Finished{v}
    case Failed{}: Failed{}

def pop_map(~F: Data, ~V: Data, ~resume: F -> V -> F, ~to: @+p: Nat -> Nat,
            +s: Stack<F>, +v: V) ->
    {pop(~F,~V,~resume,stack_map(~F,~to,s),v) == mapped(~F,~V,~to,pop(~F,~V,~resume,s,v)) : Machine<F,V>}:
  match s:
    case NoCaller{}: {==}
    case Caller{p,f,r}: {==}

def choose_map(~to: @+p: Nat -> Nat, +b: Bool, +l: Nat, +r: Nat) ->
    {choose_pc(b,to(l),to(r)) == to(choose_pc(b,l,r)) : Nat}:
  match b:
    case True{}: {==}
    case False{}: {==}

def route_map(~F: Data, ~V: Data, ~resume: F -> V -> F, ~to: @+p: Nat -> Nat,
              +k: ControlKind, +e: Effect<F,V>, +a: Nat, +b: Nat, +s: Stack<F>) ->
    {route(~F,~V,~resume,k,e,to(a),to(b),stack_map(~F,~to,s)) ==
     mapped(~F,~V,~to,route(~F,~V,~resume,k,e,a,b,s)) : Machine<F,V>}:
  match k e:
    case _ BadStep{}: {==}
    case NextPc{} EffectOf{next,saved,choice,v}: {==}
    case Guard{} EffectOf{next,saved,choice,v}:
      Equal.cong(Nat, Machine<F,V>, p => Active{p,next,stack_map(~F,~to,s)},
                 choose_pc(choice,to(a),to(b)),to(choose_pc(choice,a,b)),choose_map(~to,choice,a,b))
    case EnterCall{} EffectOf{next,saved,choice,v}: {==}
    case LeaveCall{} EffectOf{next,saved,choice,v}: pop_map(~F,~V,~resume,~to,s,v)

def node_map(~F: Data, ~V: Data, ~kind: Nat -> ControlKind, ~effect: Nat -> F -> Effect<F,V>,
             ~resume: F -> V -> F, ~to: @+p: Nat -> Nat, +n: C.Node, +f: F, +s: Stack<F>) ->
    {node_step(~F,~V,~kind,~effect,~resume,C.project(~to,n),f,stack_map(~F,~to,s)) ==
     mapped(~F,~V,~to,node_step(~F,~V,~kind,~effect,~resume,n,f,s)) : Machine<F,V>}:
  match n:
    case C.At{tag,a,b}: route_map(~F,~V,~resume,~to,kind(tag),effect(tag,f),a,b,s)

def step_map(~F: Data, ~V: Data, ~kind: Nat -> ControlKind, ~effect: Nat -> F -> Effect<F,V>,
             ~resume: F -> V -> F, ~code: @+p: Nat -> C.Node, ~model: @+p: Nat -> C.Node,
             ~to: @+p: Nat -> Nat, ~linked: @+p: Nat -> {code(to(p)) == C.project(~to,model(p)) : C.Node},
             +w: Machine<F,V>) ->
    {step(~F,~V,~kind,~effect,~resume,~code,mapped(~F,~V,~to,w)) ==
     mapped(~F,~V,~to,step(~F,~V,~kind,~effect,~resume,~model,w)) : Machine<F,V>}:
  match w:
    case Active{p,f,s}:
      %Equal.sym(C.Node,code(to(p)),C.project(~to,model(p)),linked(p)) :
        {node_step(~F,~V,~kind,~effect,~resume,_,f,stack_map(~F,~to,s)) ==
         mapped(~F,~V,~to,node_step(~F,~V,~kind,~effect,~resume,model(p),f,s)) : Machine<F,V>}
      node_map(~F,~V,~kind,~effect,~resume,~to,model(p),f,s)
    case Finished{v}: {==}
    case Failed{}: {==}

def run(~F: Data, ~V: Data, ~kind: Nat -> ControlKind, ~effect: Nat -> F -> Effect<F,V>,
        ~resume: F -> V -> F, ~code: @+p: Nat -> C.Node, n: Nat, w: Machine<F,V>) -> Machine<F,V>:
  P.run(~Machine<F,V>, ~(s => step(~F,~V,~kind,~effect,~resume,~code,s)), n,w)

def run_map(~F: Data, ~V: Data, ~kind: Nat -> ControlKind, ~effect: Nat -> F -> Effect<F,V>,
            ~resume: F -> V -> F, ~code: @+p: Nat -> C.Node, ~model: @+p: Nat -> C.Node,
            ~to: @+p: Nat -> Nat, ~linked: @+p: Nat -> {code(to(p)) == C.project(~to,model(p)) : C.Node},
            +n: Nat, +w: Machine<F,V>) ->
    {run(~F,~V,~kind,~effect,~resume,~code,n,mapped(~F,~V,~to,w)) ==
     mapped(~F,~V,~to,run(~F,~V,~kind,~effect,~resume,~model,n,w)) : Machine<F,V>}:
  match n:
    case 0n: {==}
    case 1n+p:
      next = step(~F,~V,~kind,~effect,~resume,~model,w)
      actual = step(~F,~V,~kind,~effect,~resume,~code,mapped(~F,~V,~to,w))
      %Equal.sym(Machine<F,V>, actual, mapped(~F,~V,~to,next),
                 step_map(~F,~V,~kind,~effect,~resume,~code,~model,~to,~linked,w)) :
        {run(~F,~V,~kind,~effect,~resume,~code,p,_) ==
         mapped(~F,~V,~to,run(~F,~V,~kind,~effect,~resume,~model,p,next)) : Machine<F,V>}
      run_map(~F,~V,~kind,~effect,~resume,~code,~model,~to,~linked,p,next)

type Observation<-V:Data> is Data:
  Running{}
  ErrorState{}
  Returned{value: V}

def observe(~F: Data, ~V: Data, w: Machine<F,V>) -> Observation<V>:
  match w:
    case Active{p,f,s}: Running{}
    case Finished{v}: Returned{v}
    case Failed{}: ErrorState{}

def observe_map(~F: Data, ~V: Data, ~to: @+p: Nat -> Nat, +w: Machine<F,V>) ->
    {observe(~F,~V,mapped(~F,~V,~to,w)) == observe(~F,~V,w) : Observation<V>}:
  match w:
    case Active{p,f,s}: {==}
    case Finished{v}: {==}
    case Failed{}: {==}

def observed_run(~F: Data, ~V: Data, ~kind: Nat -> ControlKind, ~effect: Nat -> F -> Effect<F,V>,
                 ~resume: F -> V -> F, ~code: @+p: Nat -> C.Node, +n: Nat, f: F) -> Observation<V>:
  observe(~F,~V,run(~F,~V,~kind,~effect,~resume,~code,n,Active{0n,f,NoCaller{}}))

def observed_map(~F: Data, ~V: Data, ~kind: Nat -> ControlKind, ~effect: Nat -> F -> Effect<F,V>,
                 ~resume: F -> V -> F, ~code: @+p: Nat -> C.Node, ~model: @+p: Nat -> C.Node,
                 ~to: @+p: Nat -> Nat, ~linked: @+p: Nat -> {code(to(p)) == C.project(~to,model(p)) : C.Node},
                 +n: Nat, +f: F) ->
    {observe(~F,~V,run(~F,~V,~kind,~effect,~resume,~code,n,Active{to(0n),f,NoCaller{}})) ==
     observed_run(~F,~V,~kind,~effect,~resume,~model,n,f) : Observation<V>}:
  +w = {Active{0n,f,NoCaller{}} : Machine<F,V>}
  +end = run(~F,~V,~kind,~effect,~resume,~model,n,w)
  +actual = run(~F,~V,~kind,~effect,~resume,~code,n,Active{to(0n),f,NoCaller{}})
  equality = run_map(~F,~V,~kind,~effect,~resume,~code,~model,~to,~linked,n,w)
  via = Equal.cong(Machine<F,V>,Observation<V>,s => observe(~F,~V,s),actual,mapped(~F,~V,~to,end),equality)
  Equal.trans(Observation<V>, observe(~F,~V,actual), observe(~F,~V,mapped(~F,~V,~to,end)),
              observe(~F,~V,end), via, observe_map(~F,~V,~to,end))
