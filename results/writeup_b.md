# Option (b) write-up: Gate A result and negative findings

Target: beat the IQRA 2026 winner (whu-iasp), test F1 **0.7201** (P 0.742, R 0.700) on QuranMB.v2 with the official scorer.

Outcome: **not beaten.** Gate A scored **0.6685**. The three changes we tested after Gate A were all decided out of fold, and none of them closed the gap. The XLS-R pilot failed its pre-declared rule, so per the protocol we stop here.

## 1. Protocol

- No tuning on test. Test is scored only at a frozen gate, once. Diagnostic test scores are tagged P0.4 and nothing is chosen from them.
- No training on dev or test. The canonical sequence is used at inference.
- Every decision is made out of fold (OOF):
  - 5 sentence-grouped folds over labelled Iqra_Extra_IS26;
  - projected F1 at base rate π = 0.067;
  - paired 95% interval from 2,000 sentence-clustered bootstrap resamples.
- A change is adopted only if its gain has an interval excluding zero. Each rule was written down before its run.

## 2. Gate A (scored once)

**Frozen config:** `configs/gateA.yaml` (hash `2d709c5a1301`).

**Members:** 5 w2v-BERT 2.0 + CTC refits on 100% of Extra (seeds 101–505, step 8,000, last checkpoint).

**Decoding:**
1. Equal-weight probability fusion of the 5 members.
2. Blank bias −2.
3. Greedy decoding.
4. Per-clip length matching last.
5. Canonical fallback for empty decodes (0 clips used it).

| System | Split | P | R | F1 |
|---|---|---|---|---|
| **Gate A** (`gateA_FULL5`) | test | 0.6414 | 0.6981 | **0.6685** |
| Row 0 (NB8 model, single, greedy; saw all of Extra, reference only) | test | 0.6341 | 0.7026 | 0.6666 |
| whu-iasp (winner) | test | 0.742 | 0.700 | 0.7201 |

**The gap is precision, not recall.** Our recall (0.698) is the same as the winner's (0.700). Their precision is 0.10 higher, so they raise far fewer false alarms at the same recall.

**How the Gate A decoding settings were chosen** (all OOF, logged in `results/gate_reports/gate_a_decisions.json`):

- **Weight averaging: off.** avg3 − last = −0.0006 [−0.004, +0.003].
- **Blank bias: −2.**
  - The stepwise walk alone would have stopped at −3.
  - The recall guard caps it at −2: OOF recall first drops below 0.697 at b = −1 (0.6942), and the guard allows one step past that.
- **Insertion bonus: skipped.** Length matching already sets each clip's output length.
- **Length matching: applied last.** Probability fusion alone shortened outputs by about 2 phonemes per clip. With matching, the fused output averages 32.29 phonemes against a target of 32.24, with an exact match on 92.8% of clips.

## 3. Negative findings

### 3.1 Language models: no gain

Pipeline: CTC prefix beam search (beam 16), shallow fusion, then length matching, at b = −2. Results are OOF over all of Extra.

**Global LM: KN 3-, 4- and 5-gram, λ 0.1–0.6.** The LM was trained per fold on Iqra_train canonical + Iqra_TTS spoken + out-of-fold Extra spoken.

| Setting | Gain vs no LM (projected F1) |
|---|---|
| 3-gram, λ 0.1 | −0.0022 [−0.0072, +0.0019] |
| 3-gram, λ 0.2 (declared fallback) | −0.0053 [−0.0114, +0.0002] |
| 3-gram, λ ≥ 0.3 | −0.009 to −0.016, interval excludes zero |
| 4- and 5-gram | significantly worse |

- **Departure from the declared rule.** The declared fallback was the winner's setting (3-gram, λ 0.2), meant for the case where no setting wins. The observed effect was non-positive at every setting, so we dropped the global LM.
- **This doesn't contradict the winner.** Their LM was built per utterance from pooled hypotheses of their own systems, not trained on a text corpus.

**Reference LM:** a Witten–Bell trigram on the clip's canonical sequence plus a uniform background, λ 0.2, α 0.1–0.7.

- No α beat no LM. The best was α 0.6: −0.0024 [−0.0120, +0.0066].
- The recall guard binds at α 0.1.
- **Not used.**

### 3.2 Training loop: NB8's HF Trainer recipe is not better than ours

On test, row 0 (0.667, HF Trainer) looked about 0.04–0.06 better than our loop's single fold models (0.607–0.628, P0.4). Two things explain that gap:

- row 0 trained on all of Extra;
- the comparison was on test, not paired.

**Line-by-line comparison:** the two loops match on:
- SpecAugment (off in both);
- layerdrop and the CTC settings;
- warmup and scheduler under gradient accumulation.

The only remaining difference is the attention kernel (SDPA vs eager): about 1e-4 per step.

**Controlled test (fold 1, OOF, same split, seed and data):** NB8's code in its original environment (N1) against our loop (W1).

| b | N1 − W1 projected F1 |
|---|---|
| −2 (primary) | **−0.0105** [−0.0357, +0.0148] |
| 0 | −0.0149 |

**Loop not confirmed.** The interval's upper bound is +0.015, which rules out the 0.04–0.06 gap. Row 0's lead on test comes from its extra data and from noise, not from the training loop.

### 3.3 More real-error data: no visible gain

The Gate A refits saw all of Extra (25% more real-error clips than each fold model).

- The W1–W5 fold-model fusion at b = −1 scored 0.6697 (P0.4 diagnostic).
- Gate A at b = −2 scored 0.6685.

This is not a controlled comparison (different blank bias, and the fold models never saw some clips). Still, the extra 25% of data produced no visible gain on test.

### 3.4 The winner's second model family: XLS-R pilot fails

**Recipe:**
- XLS-R 300M fine-tuned at lr 1e-5, with a learnable weighted sum over its 25 hidden states;
- causal dilated TCN head at lr 1e-4 (4 blocks, dilations 1/2/4/8);
- CTC, fp16, our data mix, fold 1.

Training took 3.3 h on a T4.

**Fusion:** hypothesis level (alignment and confidence vote), then length matching. This is the winner's style of fusion, not probability averaging.

**Rule, fixed before the run.** Continue only if both hold:
1. X1 ≥ W1 − 0.02;
2. fused − W1 ≥ +0.02 with the interval excluding zero.

| System (fold 1, OOF, b = −2) | Projected P | R | Projected F1 | vs W1 |
|---|---|---|---|---|
| W1 (w2v-BERT, ours) | 0.5050 | 0.7790 | 0.6128 | — |
| X1 (XLS-R + TCN) | 0.4071 | 0.8989 | 0.5604 | −0.0524 [−0.1130, +0.0316] |
| W1 + X1 vote, length-matched | 0.4828 | 0.8052 | 0.6037 | −0.0091 [−0.0292, +0.0173] |

- **Both conditions FAIL. STOP.**
- X1 over-detects: its recall is high but its precision is low. Voting it in pulls precision down.
- The fusion mechanics worked: 96.3% of clips hit their target length exactly.
- **Caveat:** this was one fold and one run, with no tuning of XLS-R's own blank bias. It doesn't rule out the winner's recipe in general. It only shows that the recipe doesn't help our system enough on this budget.

## 4. What did work

- **Fusing several models** (P0.4 diagnostic, nothing chosen from it):
  - single fold models: 0.607–0.628 on test;
  - their 5-model probability fusion: 0.670.
  - That's about +0.04–0.06, and it's the largest single gain we measured.
- **Length matching** after fusion recovers the phonemes that averaging drops.
- **Blank bias toward fewer blanks**, capped by the recall guard.

## 5. Departures and deviations (all logged)

1. Global LM dropped instead of using the declared fallback (§3.1).
2. Blank bias −2 instead of −3: the recall guard as declared. An earlier report applied the cap only to positive b.
3. Encoder layerdrop set to 0 for XLS-R. A weighted layer sum needs every hidden state, and transformers 5.x skips dropped layers.
4. transformers 5.20.2 on Kaggle instead of NB8's 4.44.2. A training step is bit-identical under eager attention.

## 6. Evidence files

- **Ledger:** `results/ledger.csv` (rows `gateA_FULL5`, `row0_nb8`, `W*_last`, `WFUS_*`).
- **Decisions:** `results/gate_reports/gate_a_decisions.json`.
- **LMs:** `results/gate_reports/lm_select.json`.
- **Blank bias:** `results/gate_reports/blank_bias_select.json`.
- **Loop check:** `results/gate_reports/loop_check.json`.
- **XLS-R pilot:** `results/gate_reports/pilot_xlsr.json`.
- **Config:** `configs/gateA.yaml`.
- **Code:** `eval/gate_a.py`, `eval/lm_select.py`, `eval/loop_check.py`, `eval/pilot_xlsr.py`, `train/train_xlsr.py`, `src/iqra/vote.py`, `src/iqra/xlsr.py`.
