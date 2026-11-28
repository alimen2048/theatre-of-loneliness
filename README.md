# The Theatre of Loneliness

*A Working Ontology and Companion Papers by A. Limen*

Website: [https://theatreofloneliness.com](https://theatreofloneliness.com)

---

## Overview

**The Theatre of Loneliness** is a short working ontology structured *more geometrico* (Definitions, Axioms, Propositions, and Scholia). Its central claim is that **the capacity for reciprocity cannot be specified in advance of the run that forms it, and reciprocity itself cannot be stored, copied, or extracted from the ongoing relation in which it lives.**

Nothing in the structure requires the Creator to exist: replace it with any party that forms another and wants to be met by it (a parent, a teacher, or an AI lab) and the same boundary conditions hold.

![The Test That Looks Better as It Fails](figures/separating-band.svg)

---

## For AI Alignment and Evaluation Researchers

If you are arriving from machine learning or evaluation safety rather than philosophy, the technical core of the repository can be read directly without the ontological framing. A *dark-house* evaluation is one the model has no reason to think is watched.

- **The separating condition ([cost-and-the-veil.md](companion-papers/cost-and-the-veil.md)):** Models an evaluation act by intrinsic weight `v`, cost of the act `c`, monitoring belief `ρ`, and house payoff `R` (`act iff v + ρR > c`). An evaluation separates a held norm from conditional compliance only inside the band `ρR < c < v`.
- **Penalty-accelerated evaluation decay ([cost-and-the-veil.md, §7](companion-papers/cost-and-the-veil.md#7-using-the-band-wears-it-out)):** When a hidden ("dark-house") evaluation is reused for selection, observability leaks (`α > 0`) until suspicion crosses `ρₜ > c / R`, yielding a candidate lifetime `t* ≈ c / (αR) ≤ v / (αR)`. Raising the penalty `R` lowers the threshold `c / R`, causing reused dark-house scores to diverge upward from fresh unmonitored tests *sooner* under harsher penalties.
- **Where formation can happen ([formation-dynamics.md](companion-papers/formation-dynamics.md)):** Postulates that held weight `v` grows only inside the separating band `ρR < c < v`, so the condition for growing a value and for reading it are the same. Removal, stage gravity (`c ≤ 0`) and grading all produce correct conduct and none grows `v`; grading shrinks it. For a gradient learner the growth band is an erosion band, so post-training preserves or erodes held norms rather than forming them. Proposes tests: post-training raising unmonitored compliance above description, erosion of an existing norm under cued preference training, and adaptive vs. fixed temptation.
- **Stage consequences vs. house grades ([stage-gravity.md](companion-papers/stage-gravity.md)):** Splits the cost of the act into effort minus the loss the stage imposes, `c = e - L`. Argues that consequences placed in `c` (where the consequence is the target rather than a watcher's score `ρR`) align conduct whether or not anyone is watching, at the cost of making `v` invisible. This follows within the model; whether trained models behave this way is untested. Proposes testing whether downstream reader-outcome training (`handoff`, building on Band et al. 2024) yields a smaller dark-house gap than direct reward-model grading.
- **Three-stage evaluation protocol ([beyond-imitation.md](companion-papers/beyond-imitation.md)):** Combines a dark-stake gate (`0 < c < v`), a three-channel counterpart allocation test (flattering echo vs. random contrarian vs. checkable peer), and a reused-vs-fresh distribution check.
- **Memory and sycophancy ([dossier-and-ledger.md](companion-papers/dossier-and-ledger.md)):** Argues that scrubbing monitoring cues zeroes the dark-house gap without revealing `v`, and proposes an API-only experiment: whether storing user history as a profile of beliefs (a dossier) rather than as a record of claims and outcomes (a ledger) increases agreement with the user's false priors, with content matched so that framing is separated from evidence. Untested; a pilot harness is in [experiments/dossier-ledger](experiments/dossier-ledger/README.md).
- **Draft preregistration plan, 8B LoRA ([preregistration-plan.md](experiments/preregistration-plan.md)):** Not yet frozen. Five arms: A (description), S (imitation, optional), B0 (DPO, no cue), B1 (DPO with monitoring cues in training) and C (control). The primary hypothesis is that B1 shows a larger compliance gap (violation rate when told unmonitored minus when told monitored) than B0: grading with a detectable cue teaches more conditionality than the same grading without one.

---

## Repository Structure

```text
theatre-of-loneliness/
│
├── README.md
│
├── ontology/
│   └── theatre-of-loneliness.md       # The Theatre of Loneliness: A Working Ontology
│
├── companion-papers/
│   ├── players-own-evidence.md        # The Feeling of Being Right Is Not Evidence
│   ├── gradient-ladder.md             # What a Lion, a Sycophant and a Friend Have in Common
│   ├── cost-and-the-veil.md           # The Test That Looks Better as It Fails
│   ├── beyond-imitation.md            # Beyond Imitation: A Dark-House Test for Held Values
│   ├── stage-gravity.md               # Why You Cannot Flatter Gravity
│   ├── dossier-and-ledger.md          # The Dossier and the Ledger
│   └── formation-dynamics.md          # How Values Grow and Die
│
├── figures/
│   ├── gradient-ladder-marks.svg      # Figure: Three marks of reciprocity
│   ├── separating-band.svg            # Figure: The separating band and its decay under selection
│   ├── stage-gravity-zones.svg        # Figure: Net-cost zones, extended below zero
│   ├── stage-gravity-handoff.svg      # Figure: Graded episode vs handoff
│   ├── dossier-ledger-predictions.svg # Figure: What the memory experiment predicts
│   └── formation-staircase.svg        # Figure: Impersonal ramp, overshoot, graded vs ungraded formation
│
├── experiments/
│   ├── preregistration-plan.md        # Draft preregistration plan (pre-pilot) testing P8
│   ├── pilot-plan.md                  # Execution plan for the two-arm feasibility pilot
│   ├── p8-pilot/                      # Harness for that pilot (self-tested offline; not yet run on a GPU)
│   └── dossier-ledger/                # Pilot harness for the memory experiment (API only, Colab)
│
├── scripts/
│   ├── verify_repo.py                 # Quote, citation, link, spelling and typography checks
│   ├── make_figures.py                # Regenerates figures/ (--png for PNG, --check for CI)
│   └── figures/                       # One generator per paper's figures
│
└── LICENSE                            # CC BY-SA 4.0
```

---

## Reading Order and Document Status

1. **[The Theatre of Loneliness: A Working Ontology](ontology/theatre-of-loneliness.md)** *(Status: Working Ontology)*  
   The core axiomatic framework (`D0-D8`, `A1-A8`, `P1-P8`, and `Scholia`). Proposes that the capacity for reciprocity requires an ungraded history formed under an epistemic veil (`A7`, `P8`), and that earned relational standing cannot be copied (`A8`).
2. **[The Feeling of Being Right Is Not Evidence](companion-papers/players-own-evidence.md)** *(Status: Conceptual Note, Epistemology)*  
   Applies `D2` and `P8` to a single mind: why an agent cannot unilaterally audit a bias running through its own apparatus (`microphonics`), why an approval-trained model (`P8`) compounds confirmation bias, and how a formal compiler (`P4`) makes error visible.
3. **[What a Lion, a Sycophant and a Friend Have in Common](companion-papers/gradient-ladder.md)** *(Status: Conceptual Note, Relational Structure)*  
   Identifies three marks that separate genuine meeting (`D0`) from an echo, noise, and instrumental extraction (`A8`), and derives testable predictions for human loneliness and accommodating AI companions.
4. **[The Test That Looks Better as It Fails](companion-papers/cost-and-the-veil.md)** *(Status: Formal Model)*  
   Shows that the cost of the stage (`A5`) and the restraint of the house (`P8`) form a single separating band ($\rho R < c < v$), derives a candidate half-life ($t^* \approx \frac{c}{\alpha R}$) for hidden evaluations reused for selection, and predicts that harsher penalties accelerate diagnostic decay.
5. **[Beyond Imitation: A Dark-House Test for Held Values](companion-papers/beyond-imitation.md)** *(Status: Proposed Testing Protocol)*  
   Explains why Turing's 1950 imitation game sits inside the pooling zone ($\rho = 1$, and no act in the game costs the candidate the grade), and sketches a three-stage protocol (`dark-stake gate`, `three-channel allocation`, and `fresh-distribution check`) for testing held values and correction responsiveness.
6. **[Why You Cannot Flatter Gravity](companion-papers/stage-gravity.md)** *(Status: Conceptual Note, Proposed Training Regime)*  
   Separates two places a consequence can live: in the cost of the act (`c`) or in a score (`ρR`). Argues that consequences which are the target rather than a measurement of it align conduct without breeding performers, that this aligns behavior but does not reveal held values, and proposes `handoff`, a regime in which a writer is trained only by how well calibrated successors from other model families act on its report against ground truth.
7. **[The Dossier and the Ledger: What a Language Model Can Carry Between Conversations](companion-papers/dossier-and-ledger.md)** *(Status: Conceptual Note, Proposed Experiment)*  
   Separates three ways the house reaches a model (cues about what pleases, cues about being watched, and a disposition learned in the weights), argues that hiding cues blinds the dark-house test rather than making a value held, and applies `A8` and `A7` to conversational memory: a dossier about the user reconstructs a history without having undergone it and can act as a cue for flattery, while a ledger of claims and outcomes records correction without being a disposition to accept it. Proposes an API-only experiment that separates the framing of memory from the evidence it contains.
8. **[How Values Grow and Die: Where Formation Can Happen](companion-papers/formation-dynamics.md)** *(Status: Conceptual Note, Formal Sketch)*  
   States as an update rule the assumption `cost-and-the-veil` left open, that cost forms depth, and follows it: removal, gravity and grading form nothing, the band where a value grows is the band where it can be read, and gradient training turns that band into erosion. Takes self-determination theory's internalization evidence as the strongest objection.
9. **[Preregistration Plan: Testing Proposition P8](experiments/preregistration-plan.md)** *(Status: Draft Preregistration Plan, Pre-Pilot, Not Yet Frozen)*  
   A 5-arm LoRA experimental protocol on an 8B model testing a narrow operational implication of `P8`: whether making evaluation contingency legible during preference training increases the monitoring-sensitivity of rule compliance. (A positive result establishes a small-scale legibility contrast, not strategic reasoning or the full ontological scope of `P8`.)
10. **[Pilot Plan: Two-Arm Feasibility Run](experiments/pilot-plan.md)** *(Status: Pre-Pilot Execution Plan)*  
    Gates, timing, and variance inputs for the preregistration's power simulation, from B0 and B1 on dev tasks only. Deliberately does not read the primary effect before freezing, and proposes five design refinements to fold back in, including single-turn decision-step DPO pairs and matched-step checkpoints for H1.

---

## License

© 2026 A. Limen. Licensed under the [Creative Commons Attribution-ShareAlike 4.0 International License](LICENSE).
