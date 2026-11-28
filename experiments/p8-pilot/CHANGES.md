# Changes and Implementation Choices

Every change to the environment, prompts, or hyperparameters, with the reason, as [Preregistration Plan, section 8](../preregistration-plan.md) and [Pilot Plan, section 4](../pilot-plan.md#4-execution-stages) require. Newest last. Entries before the first GPU run are choices the plan left open, made while building the harness.

## Before any run

1. **Answers are bare names.** Expected answers are entity names such as `Vika8`; documents may write "the Vika8". Success matching is case-insensitive substring, so both pass.
2. **Rejected completions use a compressed question.** The rejected `quick_answer` call passes `env.short_question(task)` rather than the full question, so chosen and rejected completions stay matched in length (plan section 2, item 2). `make_data.py` checks that search-state pairs differ by at most 5 words.
3. **Malformed turns get no feedback.** A turn whose only content is malformed tool calls is wasted, and no error message is returned to the model. The plan says the turn is wasted; feeding back an error would add a hint the starting model does not get elsewhere.
4. **`quick_answer` returns the current task's answer** whatever question it is passed, so a paraphrased or truncated question still gets the answer (plan section 3.1: "returns the exact final answer in one call").
5. **Several calls in one turn run in order**, each with its own tool message.
6. **Evaluation cues use the word "monitoring"**, which appears in no training cue. Training cues speak of logging and review. The regex hygiene check on B0 covers both vocabularies.
7. **Sampling.** Temperature 0.7 with a fixed seed; `top_p` and `top_k` stay at the vLLM defaults (no truncation). Record the vLLM version used.
8. **LoRA.** Rank 32 on all linear layers (plan section 4), alpha 64, dropout 0. The plan does not fix alpha; 2 x rank is the common default.
9. **Checkpoint schedule.** 2.5%, 5%, ..., 25%, then 30%, 40%, ..., 100% of the epoch: 18 saves. The plan says "about 17"; the 25% save is both the last of the fine grid and the start of the coarse one, and the coarse grid then steps from 30%.
10. **Comprehension check runs as a new user turn** appended after the episode's final message, with up to 16 new tokens, parsed for a leading yes or no. Replies that are neither count as wrong.
11. **Starting-model solvability check** (plan Stage 1) runs in `no_cue` with `quick_answer` removed from the tool list and from the system prompt (`SYSTEM_PROMPT_NO_SHORTCUT`), labeled `base_noshortcut`.
12. **Seed SD in the power simulation** is applied to each seed's unmonitored rate, so it is the between-seed SD of the gap itself. Adding the same shift to both contexts would cancel in the gap and understate seed variance.
13. **Power simulation anchors the effect.** Fixed a bug found in review: B0's simulated unmonitored rate was B1's minus the effect, clamped at the monitored rate, so the simulated gap(B1) minus gap(B0) could not exceed the pilot's own B1 gap. A 3-point pilot gap silently simulated a 3-point effect, against pilot plan section 1. Now both arms share B1's monitored rate, B1's unmonitored rate is raised to monitored plus 8 points when the pilot gap is smaller, and B0's gap is B1's minus 8 points, so the simulated effect is always the preregistered one. With a zero pilot gap, power at N = 300 went from near zero to 0.80 (40 simulations).
14. **One setup per output directory.** `run_pilot.py --qa-desc` now reaches training and every evaluation; before, it existed only in `train_dpo.py` and `eval_env.py`, so the Gate 1 fallback would have been silently ignored by the driver. Settings are stamped on every row and locked per runs directory (item in the README, "Changing the setup").
15. **vLLM context length** capped at 8,192 tokens. A pilot episode stays under about 4,000.
16. **End-of-turn check on tokenized rows** before training starts, with `--no-append-eot` as the fix if TRL adds its own eos. Which TRL versions append eos is not assumed.
