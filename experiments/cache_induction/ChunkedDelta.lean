import Std

/- Chunked and streaming Gated DeltaNet, over any commutative ring.
   K and V are the key and value dimensions. Each row emits its readout
   after the state update. A chunk carries a dense transform and an offset. -/
namespace ChunkedDelta
open Lean.Grind
variable {R : Type} [CommRing R]

private def total : (n : Nat) → (Fin n → R) → R
  | 0, _ => 0
  | n+1, f => f 0 + total n (fun j => f j.succ)

private theorem total_zero (n : Nat) : total n (fun _ => (0 : R)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [total, ih]; grind

private theorem total_add {n} (f g : Fin n → R) :
    total n (fun j => f j + g j) = total n f + total n g := by
  induction n with
  | zero => simp [total]; grind
  | succ n ih => simp only [total, ih]; grind

private theorem total_scale {n} (a : R) (f : Fin n → R) :
    total n (fun j => a * f j) = a * total n f := by
  induction n with
  | zero => simp [total]; grind
  | succ n ih => simp only [total, ih]; grind

private theorem total_swap {n m} (f : Fin n → Fin m → R) :
    total n (fun i => total m (f i)) = total m (fun j => total n (fun i => f i j)) := by
  induction n with
  | zero => simp only [total, total_zero]
  | succ n ih =>
    simp only [total, total_add]
    rw [ih (fun i j => f i.succ j)]

private theorem total_select {n} (i : Fin n) (f : Fin n → R) :
    total n (fun j => if i = j then f j else 0) = f i := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    cases i using Fin.cases with
    | zero => simp [total, Ne.symm (Fin.succ_ne_zero _), total_zero]; grind
    | succ i => simp [total, ih]; grind

abbrev Mat (k v : Nat) (R : Type) := Fin k → Fin v → R
private def mm {k m v} (a : Mat k m R) (b : Mat m v R) : Mat k v R :=
  fun i j => total m (fun l => a i l * b l j)

structure Affine (k v : Nat) (R : Type) where
  linear : Mat k k R
  bias : Mat k v R

private def applyMap {k v} (a : Affine k v R) (h : Mat k v R) : Mat k v R :=
  fun i j => mm a.linear h i j + a.bias i j

private def compose {k v} (b a : Affine k v R) : Affine k v R :=
  ⟨mm b.linear a.linear, fun i j => mm b.linear a.bias i j + b.bias i j⟩

private theorem mm_assoc {k l m v} (a : Mat k l R) (b : Mat l m R) (h : Mat m v R) :
    mm (mm a b) h = mm a (mm b h) := by
  funext i j
  unfold mm
  calc
    _ = total m (fun t => total l (fun s => a i s * b s t * h t j)) := by
      congr 1; funext t
      conv => lhs; rw [Lean.Grind.CommSemiring.mul_comm, ← total_scale]
      congr 1; funext s; grind
    _ = total l (fun s => total m (fun t => a i s * b s t * h t j)) := total_swap _
    _ = _ := by
      congr 1; funext s
      rw [← total_scale]
      congr 1; funext t; grind

private theorem apply_compose {k v} (b a : Affine k v R) (h : Mat k v R) :
    applyMap (compose b a) h = applyMap b (applyMap a h) := by
  funext i j
  simp only [applyMap, compose, mm_assoc]
  unfold mm
  have split (t : Fin k) : b.linear i t * (total k (fun l => a.linear t l * h l j) + a.bias t j) =
      b.linear i t * total k (fun l => a.linear t l * h l j) + b.linear i t * a.bias t j := by grind
  simp only [applyMap, mm, split, total_add]; grind

structure Token (k v : Nat) (R : Type) where
  q : Fin k → R
  key : Fin k → R
  val : Fin v → R
  decay : R
  beta : R

private def update {k v} (t : Token k v R) (h : Mat k v R) : Mat k v R :=
  fun i j => t.decay * h i j + t.key i * (t.beta *
    (t.val j - total k (fun l => t.key l * (t.decay * h l j))))

private def tokenMap {k v} (t : Token k v R) : Affine k v R :=
  ⟨fun i l => t.decay * ((if i = l then 1 else 0) - t.beta * t.key i * t.key l),
   fun i j => t.beta * t.key i * t.val j⟩

private theorem token_correct {k v} (t : Token k v R) (h : Mat k v R) :
    applyMap (tokenMap t) h = update t h := by
  funext i j
  simp only [applyMap, tokenMap, mm, update]
  have term (l : Fin k) : t.decay * ((if i = l then 1 else 0) - t.beta * t.key i * t.key l) * h l j =
      t.decay * (if i = l then h l j else 0) + (-(t.key i * t.beta)) * (t.key l * (t.decay * h l j)) := by
    split <;> grind
  simp only [term, total_add, total_scale, total_select]; grind

private def identityMap (k v : Nat) : Affine k v R :=
  ⟨fun i l => if i = l then 1 else 0, fun _ _ => 0⟩

private theorem apply_identity {k v} (h : Mat k v R) : applyMap (identityMap k v) h = h := by
  funext i j
  simp only [applyMap, identityMap, mm]
  have term (l : Fin k) : (if i = l then (1 : R) else 0) * h l j = (if i = l then h l j else 0) := by
    split <;> grind
  simp only [term, total_select]; grind

private def readout {k v} (t : Token k v R) (h : Mat k v R) : Fin v → R :=
  fun j => total k (fun i => t.q i * h i j)

abbrev Run (k v : Nat) (R : Type) := List (Fin v → R) × Mat k v R

def streaming {k v} : List (Token k v R) → Mat k v R → Run k v R
  | [], h => ([], h)
  | t :: ts, h =>
    let next := update t h
    let (outputs, final) := streaming ts next
    (readout t next :: outputs, final)

private def inChunk {k v} (seed : Mat k v R) : List (Token k v R) → Affine k v R → Run k v R
  | [], current => ([], applyMap current seed)
  | t :: ts, current =>
    let next := compose (tokenMap t) current
    let (outputs, final) := inChunk seed ts next
    (readout t (applyMap next seed) :: outputs, final)

private theorem chunk_correct {k v} (seed : Mat k v R) (ts : List (Token k v R)) (current : Affine k v R) :
    inChunk seed ts current = streaming ts (applyMap current seed) := by
  induction ts generalizing current with
  | nil => rfl
  | cons t ts ih => simp only [inChunk, streaming, ih, apply_compose, token_correct]

private theorem stream_append {k v} (xs ys : List (Token k v R)) (h : Mat k v R) :
    streaming (xs ++ ys) h =
    (let (o, mid) := streaming xs h
     let (p, fin) := streaming ys mid
     (o ++ p, fin)) := by
  induction xs generalizing h with
  | nil => simp [streaming]
  | cons x xs ih => simp [streaming, ih]

def chunked {k v} : List (List (Token k v R)) → Mat k v R → Run k v R
  | [], h => ([], h)
  | xs :: xss, h =>
    let (block, mid) := inChunk h xs (identityMap k v)
    let (rest, final) := chunked xss mid
    (block ++ rest, final)

theorem chunked_eq_streaming {k v} (chunks : List (List (Token k v R))) (h : Mat k v R) :
    chunked chunks h = streaming chunks.flatten h := by
  induction chunks generalizing h with
  | nil => rfl
  | cons xs xss ih =>
    simp only [chunked, chunk_correct, apply_identity, ih, List.flatten_cons, stream_append]
end ChunkedDelta
