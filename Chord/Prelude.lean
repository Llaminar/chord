/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
SPDX-License-Identifier: AGPL-3.0-or-later
Source: https://github.com/Llaminar/chord
-/

import Mathlib.Analysis.Real.Sqrt
import Mathlib.Data.Fintype.Pi
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Information capacity of exact storage

A slot carries one symbol of a fixed finite alphabet. Independent words must
remain distinguishable even if the encoder is nonlinear.
-/

namespace Chord

/-- Exact recovery of every word requires at least its original slot count. -/
theorem lossless_slots {q n m : ℕ} (hq : 1 < q)
    (encode : (Fin n → Fin q) → Fin m → Fin q)
    (decode : (Fin m → Fin q) → Fin n → Fin q)
    (recover : Function.LeftInverse decode encode) : n ≤ m := by
  have h := Fintype.card_le_of_injective encode recover.injective
  simpa [Fintype.card_fun, pow_le_pow_iff_right₀ hq] using h

end Chord
