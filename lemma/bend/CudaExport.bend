# A wire format for materializing the compiler's Kernel.Defs in Python.
# The resulting Python Program is reified and compared with ir() in Bend.
import Base
import ./Kernel.bend as K

def expression(e: K.Exp) -> String:
  match e:
    case K.Input{id,K.ICons{K.IVar{0n},K.INil{}}}: Nat.show(id)
    case K.Add{a,b}: "[\"add\"," ++ expression(a) ++ "," ++ expression(b) ++ "]"
    case K.Mul{a,b}: "[\"mul\"," ++ expression(a) ++ "," ++ expression(b) ++ "]"
    case K.Neg{a}: "[\"neg\"," ++ expression(a) ++ "]"
    case _: "null"

def program(result: Maybe<&2,K.Defs>) -> String:
  match result:
    case None{}: "false"
    case Some{K.Def{body,K.End{}}}: expression(body)
    case _: "null"
