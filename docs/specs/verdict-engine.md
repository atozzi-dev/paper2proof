# Spec — Verdict engine

Source: architecture §3.3 (v0.2). This spec is normative.

## Purpose

`decide(claim, measurements, cfg) -> Verdict` turns measured numbers into one of four verdicts. It is a **pure function**: no I/O, no randomness, no LLM. The asymmetry is deliberate: it is easy to say "inconclusive" and hard to say "not reproduced".

## Types (in `app/domain/models.py`)

```python
class ClaimType(StrEnum):
    ABSOLUTE = "ABSOLUTE"   # "method reaches 94.1% top-1 on CIFAR-10"
    RELATIVE = "RELATIVE"   # "method beats ResNet-18 by 1.7 points" / "beats ResNet-18"

class Scale(StrEnum):
    FULL = "FULL"
    REDUCED = "REDUCED"

class VerdictKind(StrEnum):
    REPRODUCED = "REPRODUCED"
    REPRODUCED_AT_REDUCED_SCALE = "REPRODUCED_AT_REDUCED_SCALE"
    NOT_REPRODUCED = "NOT_REPRODUCED"
    INCONCLUSIVE = "INCONCLUSIVE"

class ReasonCode(StrEnum):
    BUDGET = "BUDGET"
    CAPACITY = "CAPACITY"
    MISSING_DATA = "MISSING_DATA"
    RUNTIME_ERROR = "RUNTIME_ERROR"
    UNDERSPECIFIED_CLAIM = "UNDERSPECIFIED_CLAIM"
    INSUFFICIENT_SEEDS = "INSUFFICIENT_SEEDS"
    HIGH_VARIANCE = "HIGH_VARIANCE"
    REDUCED_SCALE_ABSOLUTE = "REDUCED_SCALE_ABSOLUTE"
    REDUCED_SCALE_CONTRADICTS = "REDUCED_SCALE_CONTRADICTS"
    IMPLAUSIBLE_GAP = "IMPLAUSIBLE_GAP"  # ABSOLUTE, more than implausible_ratio times off
    BASELINE_MISMATCH = "BASELINE_MISMATCH"  # RELATIVE: our baseline did not reach the paper's
    TIE_EXCEEDED = "TIE_EXCEEDED"            # a claimed tie: the method was clearly better
    BETTER_THAN_CLAIMED = "BETTER_THAN_CLAIMED"  # a claimed loss: the method was clearly better
    IDENTICAL_VALUES = "IDENTICAL_VALUES"    # RELATIVE: method and baseline equal at every seed
    NOT_MEASURED = "NOT_MEASURED"  # set by VERDICT, never by decide()

class Claim(BaseModel):
    id: str
    text: str
    claim_type: ClaimType
    metric: str
    higher_is_better: bool
    dataset: str
    setting: str
    reported_value: float | None        # required for ABSOLUTE
    reported_std: float | None = None
    baseline_name: str | None = None    # required for RELATIVE
    claimed_delta: float | None = None  # RELATIVE; None means "just better", 0 means a tie
    source_ref: str                     # "Table 2", "Sec 4.1", "Fig 3"

class Measurements(BaseModel):
    scale: Scale
    per_seed: list[float]
    baseline_per_seed: list[float] | None = None   # same length and seed order as per_seed

class VerdictConfig(BaseModel):
    tol_rel: float = 0.02
    tol_abs: dict[str, float] = {}      # per metric name
    default_tol_abs: float = 0.0
    fraction_metrics: list[str] = []    # metrics in [0, 1]: a paper value above 1 is a percent
    rho: float = 0.5
    min_seeds: int = 3
    confidence: float = 0.95
    implausible_ratio: float | None = 2.0  # k, finite and > 1; None disables the rule
    calibration_factor: float | None = 2.0  # c, finite and >= 1; None disables the rule

class Verdict(BaseModel):
    kind: VerdictKind
    reason: ReasonCode | None           # set iff kind == INCONCLUSIVE
    n_seeds: int
    mean: float | None
    std: float | None
    ci_low: float | None
    ci_high: float | None
    tolerance: dict[str, float]         # {"w": ..., "v": ...} or {"rho": ..., "delta": ...}
                                        # or, for a tie, {"tie": w, "delta": 0.0}
```

Config is loaded from `config/verdict.yaml`; its SHA-256 is stored with every verdict.
Every field has a default, so a config written before a field existed still loads; the
repository file states every field, so the hashed bytes pin the whole rule.

## Algorithm

Normalize direction first: if `higher_is_better` is false, negate `reported_value`, `claimed_delta`, every measurement and every baseline measurement. After that, "higher is better" everywhere. A RELATIVE claim that says the method is worse is negated once more, so that positive is always what the paper says (A claimed loss, below).

```
if claim.claim_type == ABSOLUTE and claim.reported_value is None: return INCONCLUSIVE(UNDERSPECIFIED_CLAIM)
if claim.claim_type == RELATIVE and m.baseline_per_seed is None:  return INCONCLUSIVE(UNDERSPECIFIED_CLAIM)
if len(m.per_seed) < cfg.min_seeds:                               return INCONCLUSIVE(INSUFFICIENT_SEEDS)
if is_tie(claim) and tie_band(claim) is None:                     return INCONCLUSIVE(UNDERSPECIFIED_CLAIM)   # see A claimed tie
if any value is not finite or |value| > 1e100 (MAX_METRIC_ABS): return INCONCLUSIVE(RUNTIME_ERROR)

k      = len(values)
mean   = average(values)
s      = sample std (ddof=1)
half   = t.ppf((1 + cfg.confidence) / 2, df=k-1) * s / sqrt(k)
ci     = (mean - half, mean + half)
```

`values` is `per_seed` for ABSOLUTE and `d_i = per_seed[i] - baseline_per_seed[i]` for RELATIVE.

**How many seeds (A-46).** The number of seeds is decided by the runner's clock, and no value is
read to decide it: the plan lists up to `max_seeds` (`config/budgets.yaml`), and after the first
`min_seeds` the runner starts the next one only if it should end within the time target
(execution-contracts §7). Nothing that reads a value ever decides whether another seed runs, so
the runner never stops because the interval looked good (optional stopping). One limit, stated
plainly: the clock measures the experiment script, so a script whose run time depends on its own
results (early stopping, a retry on divergence, or a hostile one that sleeps) can still shift
the count; at least `min_seeds` always run, and such a script could as well write false values.

### ABSOLUTE

```
v = reported_value
w = max(2 * (reported_std or 0), cfg.tol_rel * abs(v), cfg.tol_abs.get(metric, cfg.default_tol_abs))
if scale == REDUCED:            return INCONCLUSIVE(REDUCED_SCALE_ABSOLUTE)   # numbers still returned
if |v| > w and every measurement == 0:
                                return INCONCLUSIVE(IMPLAUSIBLE_GAP)          # A-89, below
if mean >= v - w:               return REPRODUCED
if implausible_gap(mean, v):    return INCONCLUSIVE(IMPLAUSIBLE_GAP)          # numbers still returned
if ci_high < v - w:             return NOT_REPRODUCED
return INCONCLUSIVE(HIGH_VARIANCE)
```

#### Implausible gap

The experiment is written by a model, and a broken one must not accuse the paper. With
`k = cfg.implausible_ratio`:

```
implausible_gap(mean, v) = mean != 0 and v != 0 and sign(mean) == sign(v)
                           and (|mean| > k * |v| or |v| > k * |mean|)
```

i.e. the ratio `mean / v` is outside `[1/k, k]` (computed by multiplication: no division,
no overflow). A genuinely wrong claim is off by a few to tens of percent (the canary set's
falsified claims: 0.990 vs 0.895, 0.920 vs 0.846, RMSE 1.300 vs 1.429, 0.900 vs 0.80, 0.910
vs 0.83, ratios 0.89 to 1.10); a gap of several times is broken training (a run at chance
level) or a unit mismatch (a count against a rate, a fraction against a percent the scale
alignment could not fix). Such a gap is evidence about the experiment, not about the claim.

- **Only NOT_REPRODUCED and HIGH_VARIANCE are replaced.** For HIGH_VARIANCE the gap is the
  more useful reason (more seeds would not fix a broken experiment), and the reason then
  depends on the mean only, so spreading the values never changes it (P2).
- **REPRODUCED is never replaced.** On the side worse than the paper, REPRODUCED and the
  gap coincide only when `w >= (1 - 1/k) * |v|`: never through `tol_rel` (2% against 67%
  for k = 3), only when the paper's own std (x2) or the metric's `tol_abs` is that wide, and
  then the configured tolerance accepts the gap by definition. On the better side the window
  is one-sided, so a mean k times better than the paper is REPRODUCED: P3 (better is never
  worse) keeps it so. A broken experiment that looks far better than the paper is not
  caught by this rule.
- **REDUCED scale** keeps REDUCED_SCALE_ABSOLUTE: it is already inconclusive and says why.
- **RELATIVE claims are never judged on their delta**: a planted reversal legitimately
  differs from the claimed delta by several times (and usually has the opposite sign). They
  have their own rule on the method's own value (below).
- **Opposite signs, or a zero mean or paper value**: no ratio, no change, except for the next rule.
- **Exactly zero at every seed (A-89)**, where the paper's value is further from 0 than the
  tolerance: a script that counted nothing (an empty test set) reports 0 errors, better than any
  paper, or an accuracy of 0, worse than any. INCONCLUSIVE in both directions: neither praise nor
  an accusation. It is the one exception to P3, and a real perfect result is not called a
  reproduction either. Zero at some seeds only is judged as usual. For a RELATIVE claim it is the
  method's own value that counts, where the paper gives one, at the scales of its own gap rule.
  Off with `implausible_ratio = None`.

Known limit: a mismatch whose numbers happen to be close is not caught. A claim of 74 test
errors (a count) measured as an 89% error rate has a ratio of 1.2 and stays NOT_REPRODUCED.

### RELATIVE

A claim whose `claimed_delta` is exactly 0 is a tie and has its own rule (A claimed tie, below).
One whose `claimed_delta` does not favour the method is judged in the paper's direction (A claimed
loss, below).

```
delta = claimed_delta or 0.0
positive = ci_low > 0 and mean >= cfg.rho * delta
if per_seed == baseline_per_seed: return INCONCLUSIVE(IDENTICAL_VALUES)   # at any scale; numbers still returned (A-74)
own = mean(per_seed)                       # the method's own value, raw direction
if scale == FULL and reported_value is not None and implausible_method(own, reported_value):
    return INCONCLUSIVE(IMPLAUSIBLE_GAP)   # numbers still returned; tolerance["method_mean"] = own
if positive:  return REPRODUCED if scale == FULL else REPRODUCED_AT_REDUCED_SCALE
if ci_high <= 0:
    if is_loss(claim):          return INCONCLUSIVE(BETTER_THAN_CLAIMED)   # any scale
    if scale != FULL:           return INCONCLUSIVE(REDUCED_SCALE_CONTRADICTS)
    if baseline_below_paper():  return INCONCLUSIVE(BASELINE_MISMATCH)   # see Baseline calibration
    return NOT_REPRODUCED
return INCONCLUSIVE(HIGH_VARIANCE)
```

#### Method gap (RELATIVE)

`reported_value` of a RELATIVE claim is the method's own value, when the paper gives it. The
direction of a difference measured on an experiment that is not the paper's proves nothing:
production, 2026-10-30, a KAN against an MLP on a stand-in function (not the Jacobian
elliptic functions the claim named) measured the method's RMSE at 36 times the paper's and
was REPRODUCED on the direction alone. So, at full scale:

```
implausible_method(own, v) = implausible_gap(own, v)
                             and implausible_gap(100 * own, v) and implausible_gap(own, 100 * v)
```

- **Any outcome is replaced**, REPRODUCED included: unlike an ABSOLUTE claim, a RELATIVE
  claim has no window that a far-off method value could legitimately pass.
- **A factor of 100 is excused**: it is a fraction against a percent (the scale alignment
  decides a RELATIVE claim's unit from its delta alone, so "94.1% vs 92.4% (+1.7)" keeps the
  method at 0.941), not another experiment, and the direction still holds.
- **REDUCED scale is unchanged**: a reduced run is expected to land away from the paper's
  value, and its verdict already says it ran at reduced scale.
- `tolerance["method_mean"]` carries `own` for the Judge's Facts (the verdict's `mean` is the
  difference).

#### Baseline calibration (RELATIVE)

The same comparison decides, before `decide()`, whether a run whose training schedule the paper
does not state is at full scale at all (A-85, execution-contracts §6.1).

An experiment written by a model can be far below the paper's level and still look like the
paper's: production, 2026-10-30, a KAN-against-MLP run labelled full scale trained for 200 steps
and measured the MLP baseline at 0.020 where the paper reports 0.00065. For accuracy-like
metrics the method gap above never fires (0.80 against 0.95 is within a factor of two), so an
under-trained method that loses to its baseline would be NOT_REPRODUCED: a false accusation.
When the paper gives both the method's value and the delta, its baseline is known and is an
anchor that is measured, not declared:

```
applies when the verdict would be NOT_REPRODUCED (so at full scale, after the method gap),
             cfg.calibration_factor is not None,
             reported_value is not None and claimed_delta is not None

paper_b = reported_value - claimed_delta          # the paper's baseline, raw direction
ours_b  = mean(baseline_per_seed)                 # raw direction
band(v) = cfg.calibration_factor * max(cfg.tol_rel * |v|, cfg.tol_abs.get(metric, cfg.default_tol_abs))
worse   = sign * ours_b < sign * paper_b - band(paper_b)          # sign: +1 higher is better
unit    = |100 * ours_b - paper_b| <= band(paper_b) or |ours_b - 100 * paper_b| <= band(100 * paper_b)
baseline_below_paper = worse and not unit
```

- **One-sided.** A baseline better than the paper's changes nothing: a paper that understates
  its baseline is exactly the false claim to catch (the canary set's planted RELATIVE claims
  are built that way), and "our baseline is too good" is no evidence against our run.
- **It only stops an accusation.** NOT_REPRODUCED becomes INCONCLUSIVE(BASELINE_MISMATCH);
  REPRODUCED and HIGH_VARIANCE are unchanged. The anchor is derived from two extracted
  numbers, too weak to take a verdict away: on the canary set (2026-11-13) a version that
  also lowered REPRODUCED hit two true claims, because their papers' own method value was
  the planted false number and it moved the derived baseline. Enough to refuse to accuse,
  in line with the engine's asymmetry.
- **A fraction against a percent** is a unit mismatch, not another experiment, as for the
  method gap; it is excused only when the value times 100 lands on the paper's (two-sided),
  never merely by being better.
- `tolerance["baseline_mean"]` and `tolerance["baseline_paper"]` carry `ours_b` and `paper_b`
  when the rule fires, for the Judge's Facts.
- Without `reported_value` or `claimed_delta` there is no anchor: the rule is skipped.

Known limit: the baseline is derived from `claimed_delta`. A delta extracted with the wrong
sign moves the anchor, and the rule can then fire wrongly; all it can do then is turn a
NOT_REPRODUCED into INCONCLUSIVE.

#### A claimed tie (RELATIVE, `claimed_delta == 0`, A-68)

"EBM ties XGBoost at 0.995 AUROC" is not "EBM beats XGBoost by 0": judged by the rule above, a
true tie can never be reproduced, and a gap of a thousandth in the baseline's favour accuses the
paper (production, 2026-12-29). A missing delta keeps meaning "just better".

```
is_tie(claim) = claim_type == RELATIVE and claimed_delta == 0

tie_band(claim):                                   # in the paper's own unit
    if reported_value is None: return None         # no value: neither the unit nor the size is known
    tol = cfg.tol_abs.get(metric)
    if tol is None:                                     w = max(cfg.tol_rel * |reported_value|, cfg.default_tol_abs)
    elif metric in cfg.fraction_metrics and |reported_value| > 1:  w = 100 * tol      # percent
    else:                                               w = tol
    return w if w > 0 else None

if implausible_gap(own, reported_value):  return INCONCLUSIVE(IMPLAUSIBLE_GAP)      # any scale
if ci_low >= -w and ci_high <= w:         kind = REPRODUCED if scale == FULL else REPRODUCED_AT_REDUCED_SCALE
elif ci_high < -w:                        kind = NOT_REPRODUCED if scale == FULL else INCONCLUSIVE(REDUCED_SCALE_CONTRADICTS)
elif ci_low > w:                          return INCONCLUSIVE(TIE_EXCEEDED)
else:                                     return INCONCLUSIVE(HIGH_VARIANCE)
if kind is not INCONCLUSIVE and baseline_below_paper():  return INCONCLUSIVE(BASELINE_MISMATCH)
```

- **The band is the metric's own `tol_abs`**, not the wider 2% of an ABSOLUTE claim: 0.975
  against 0.995 AUROC is not a tie. `tol_rel` is used only for a metric without one.
- **Clearly better than a tie is INCONCLUSIVE**: the claim as stated did not hold, and it is
  nothing to accuse the paper of.
- **A factor of 100 is not excused** in the method gap, unlike for a difference: the band is in
  the paper's unit, so on a unit mismatch it means nothing.
- **The calibration also takes REPRODUCED away here**, at any scale: two under-trained models
  tie at chance level, which says nothing about a tie at the paper's level. The paper's baseline
  is its method's value, stated and not derived, so the anchor is a strong one.
- `tolerance` is `{"tie": w, "delta": 0.0}`, plus the keys of the gap and of the calibration.

#### A claimed loss (RELATIVE, the paper says the method is worse, A-79)

"NMU reaches a 98% success rate vs 100%, 2 points lower" is not "NMU is better". Read that way, a
run that measured exactly the paper's numbers was NOT_REPRODUCED, and one that measured the
opposite was reproduced (production, 2026-12-31).

```
is_loss(claim) = claim_type == RELATIVE and claimed_delta not in (None, 0)
                 and (claimed_delta > 0) != higher_is_better
```

Such a claim is judged in the direction the paper states: the differences and the delta are
negated once more, so `positive` means the whole interval is on the paper's side of zero and the
mean reaches `rho` of the claimed difference. The numbers are still reported in the original
direction, with the same `tolerance` (`rho`, `delta`).

- **The opposite is never an accusation**: INCONCLUSIVE(BETTER_THAN_CLAIMED), at any scale. A
  method better than its own paper says is nothing to hold against the paper, as for a tie. And
  the sign is often the extraction's mistake, not the paper's words: of the 6 different claims of
  this kind seen in production, 3 said the method was faster, or reduced the error, and had the
  metric's direction or the sign of the delta wrong.
- The method gap and IDENTICAL_VALUES apply as for any difference. The baseline calibration has
  nothing to stop here, since it only replaces an accusation.

Known limit: a method that our script implements badly is worse than its baseline too, so a
claimed loss can be reproduced for the wrong reason. Only the method gap (full scale, a factor
of two) catches that; it is the mirror of a broken baseline that makes a claimed gain easy.

Use `scipy.stats.t.ppf`. If `s == 0`, then `half = 0` (deterministic runs are allowed).

`mean`, `std`, `ci_low` and `ci_high` are reported back in the **original direction** (un-negate before returning).

## Scale alignment before `decide()` (`app/verdict/scale.py`)

Papers often state accuracy-like metrics in percent ("94.1%", "by 1.7 points") while scripts
write fractions (0.941). The factor is decided from two declared facts, never inferred from the
measured values:
- **the metric's unit**: each of the Coder's `finish` measures declares a `unit` (`fraction`,
  `percent` or `raw`). SMOKE_TESTING refuses it when the last smoke run's values for that
  measure's keys do not fit (`fraction` in [0, 1], `percent` in [0, 100]; `raw` is unchecked)
  and stores it, per claim, in `smoke_result.json`;
- **whether the claim is in percent**: the claim's own number (`reported_value`, or
  `claimed_delta` for RELATIVE, compared without its sign; `reported_value` for a tie, whose
  delta of 0 has no unit) appears in its text followed by `%`
  (LaTeX `\%` too), "percent", "per cent", "points" or "pp", optionally with a `± std` in
  between (`94.1 ± 0.2%`, `94.1 \pm 0.2\%`). A `%` attached to any other number does not
  count.

VERDICT calls `align_to_claim(claim, measurements, unit)` before `decide()`:

| Unit | Claim | Factor |
|---|---|---|
| `fraction` | in percent | ×100 (both arms of a RELATIVE claim) |
| `percent` | ABSOLUTE or a tie, higher is better, not in percent, number in [0, 1] | ×0.01 |
| anything else (incl. `raw`, or no unit in a run from before this field) | any | ×1 |

- A bare RELATIVE delta measured in percent is never divided: "improves by 0.5" may be in
  points.
- A lower-is-better metric is never divided: shrinking an error or a loss makes it look
  better, and the one-sided ABSOLUTE comparison would turn a failure into REPRODUCED.
- The decided values (both arms) are checked against the declared unit again, since the smoke
  run was only a sample. If they don't fit, the factor is ×1 and the `Scale:` line says so.
- Values declared in percent that are all at most 1 are in doubt (A-94) when the paper's own
  value is above 1 and over twice the largest of them or, without such a value, when the claimed
  difference is 1 point or more. They are not converted either.
- A verdict on values that do not fit their unit, or whose unit is in doubt, is
  INCONCLUSIVE/IMPLAUSIBLE_GAP, unless it was already inconclusive for a reason of its own (too
  few seeds, a crash, no budget, equal values). `in_its_unit` can only lower a verdict, and the
  values never choose a conversion.

The conversion is deterministic (invariant 2 holds). It gets its own `Scale:` line in the
verdict's Limitations, and that line is written by code: one of the `ScaleNote` constants.
`verdict.json` keeps, for each claim, `measurements` (aligned), `measured` (as the script
wrote them) and `scale_factor`.

A run decides every claim of its plan. A claim the experiment does not measure (the Coder
declared it unmeasured at `finish`) is decided as if it had no seeds, and VERDICT replaces
INSUFFICIENT_SEEDS with `NOT_MEASURED`: still INCONCLUSIVE, the reason set by code.

Known limit: for values in [0, 1], both units pass the smoke check, so the Coder's declaration
alone picks ×100 or ×1. A wrong declaration there can mislead in either direction: a 0.9%
success rate declared as a fraction becomes 90. That gives the Coder no power it lacks
already, since it writes the script that produces the values. The declared unit is recorded
in `smoke_result.json` and the Proof Bundle, and the factor in `verdict.json` and the
`Scale:` line, so a reviewer can always see it.

## Required tests (`tests/verdict/test_engine.py`)

Table-driven examples, all with `cfg` defaults unless stated:

| # | Claim | Measurements | Expected |
|---|---|---|---|
| 1 | ABSOLUTE v=0.941, metric `top1_accuracy` (tol_abs 0.005) | FULL [0.940, 0.942, 0.939] | REPRODUCED |
| 2 | ABSOLUTE v=0.941 | FULL [0.95, 0.96, 0.955] (better than paper) | REPRODUCED |
| 3 | ABSOLUTE v=0.941 | FULL [0.85, 0.851, 0.849] | NOT_REPRODUCED |
| 4 | ABSOLUTE v=0.941 | FULL [0.80, 0.95, 0.88] | INCONCLUSIVE/HIGH_VARIANCE |
| 5 | ABSOLUTE v=0.941 | REDUCED [0.85, 0.85, 0.85] | INCONCLUSIVE/REDUCED_SCALE_ABSOLUTE |
| 6 | RELATIVE delta=0.017 | FULL method [0.92,0.921,0.919], base [0.90,0.901,0.902] | REPRODUCED |
| 7 | RELATIVE delta=0.017 | REDUCED same as #6 | REPRODUCED_AT_REDUCED_SCALE |
| 8 | RELATIVE delta=0.017 | FULL method == base - 0.01 each seed | NOT_REPRODUCED |
| 9 | RELATIVE delta=0.017 | REDUCED method == base - 0.01 each seed | INCONCLUSIVE/REDUCED_SCALE_CONTRADICTS |
| 10 | ABSOLUTE loss v=0.30, higher_is_better=False | FULL [0.29, 0.30, 0.31] | REPRODUCED |
| 11 | any | 2 seeds | INCONCLUSIVE/INSUFFICIENT_SEEDS |
| 12 | ABSOLUTE v=None | any | INCONCLUSIVE/UNDERSPECIFIED_CLAIM |
| 13 | any | contains NaN | INCONCLUSIVE/RUNTIME_ERROR |
| 14 | ABSOLUTE v=94.1 (percent) | FULL [0.940, 0.941, 0.939] (a fraction: 100 times off) | INCONCLUSIVE/IMPLAUSIBLE_GAP |
| 15 | ABSOLUTE v=0.9 | FULL [0.01, 0.02, 0.8] (mean 0.277, wide CI) | INCONCLUSIVE/IMPLAUSIBLE_GAP |
| 16 | ABSOLUTE v=0.990 (a falsified claim) | FULL [0.894, 0.895, 0.896] (ratio 0.90) | NOT_REPRODUCED |
| 17 | ABSOLUTE v=2.0 | FULL [1.0, 1.0, 1.0] (exactly k = 2 times: inside the band) | NOT_REPRODUCED |
| 18 | ABSOLUTE v=0.5 | FULL [-2.0, -2.1, -1.9] (opposite signs) | NOT_REPRODUCED |
| 19 | RELATIVE delta=0.017, v=0.941 (paper baseline 0.924) | FULL method [0.82,0.821,0.819], base [0.80,0.801,0.802] | REPRODUCED (the calibration never takes it away) |
| 20 | as #19 | FULL base [0.80,0.801,0.802], method == base - 0.01 each seed | INCONCLUSIVE/BASELINE_MISMATCH |
| 21 | as #19 | FULL base [0.95,0.951,0.952] (better than the paper's), method == base - 0.01 | NOT_REPRODUCED |
| 22 | as #19 | FULL base [0.92,0.921,0.922] (inside the band), method [0.94,0.941,0.939] | REPRODUCED |
| 23 | RELATIVE delta=1.7, v=94.1 (percent) | FULL base [0.924,0.925,0.923], method [0.941,0.942,0.940] (fractions) | calibration does not fire |
| 24 | as #20, `calibration_factor = None` | FULL | NOT_REPRODUCED |
| 25 | RELATIVE delta=0, v=0.995, metric `auc` (band 0.005) | FULL base [0.99,0.991,0.992], method == base - 0.001 each seed | REPRODUCED |
| 26 | as #25 | FULL method == base - 0.01 each seed | NOT_REPRODUCED |
| 27 | as #25 | FULL method == base + 0.01 each seed | INCONCLUSIVE/TIE_EXCEEDED |
| 28 | as #25 | FULL, interval across the edge of the band | INCONCLUSIVE/HIGH_VARIANCE |
| 29 | as #25 | REDUCED as #25 / as #26 | REPRODUCED_AT_REDUCED_SCALE / INCONCLUSIVE/REDUCED_SCALE_CONTRADICTS |
| 30 | as #25 | FULL or REDUCED, both arms at 0.60 | INCONCLUSIVE/BASELINE_MISMATCH |
| 31 | as #25, v=99.5 (percent, band 0.5) | FULL as #25 (fractions) | INCONCLUSIVE/IMPLAUSIBLE_GAP |
| 32 | RELATIVE delta=0, v=None | any | INCONCLUSIVE/UNDERSPECIFIED_CLAIM |
| 33 | RELATIVE delta=-2, v=98, higher is better | FULL / REDUCED method == base - 2 | REPRODUCED / REPRODUCED_AT_REDUCED_SCALE |
| 34 | as #33 | FULL or REDUCED method == base + 1 | INCONCLUSIVE/BETTER_THAN_CLAIMED |
| 35 | as #33 | FULL or REDUCED method == base - 0.5 (less than rho * delta) | INCONCLUSIVE/HIGH_VARIANCE |
| 36 | RELATIVE delta=7, v=74, lower is better | FULL about 7 more / 6 fewer errors than the baseline | REPRODUCED / INCONCLUSIVE/BETTER_THAN_CLAIMED |
| 37 | as #33 | FULL method == base / method at 11 | INCONCLUSIVE/IDENTICAL_VALUES / INCONCLUSIVE/IMPLAUSIBLE_GAP |

Property-based tests with Hypothesis (`tests/verdict/test_engine_properties.py`):

- **P1 (no false accusation at reduced scale):** for any claim and any REDUCED measurements, `kind != NOT_REPRODUCED`.
- **P2 (variance monotonicity):** if `decide(c, m)` is INCONCLUSIVE/HIGH_VARIANCE, then spreading the same values further apart around the same mean never yields NOT_REPRODUCED.
- **P3 (better is never worse):** for ABSOLUTE FULL, adding a constant `ε > 0` to every measurement never changes REPRODUCED into anything else, unless every measurement becomes exactly 0 (A-89).
- **P4 (direction symmetry):** negating every measurement, every baseline measurement, `reported_value` and `claimed_delta`, and flipping `higher_is_better`, yields the same `kind`.
- **P5 (purity):** two calls with equal inputs return equal outputs.
- **P6:** `reason is not None` if and only if `kind == INCONCLUSIVE`.
- **P7 (no accusation from an implausible gap):** for any ABSOLUTE claim whose measured
  mean and `reported_value` have the same sign, are both non-zero and are more than
  `implausible_ratio` times apart (either way), at any scale, `kind != NOT_REPRODUCED`.
- **P8 (the gap rule only replaces an accusation or high variance):** compared with
  `implausible_ratio = None` (the rule disabled), a verdict either is unchanged or, at full
  scale with the measured mean far off `reported_value`, is now INCONCLUSIVE/IMPLAUSIBLE_GAP
  with the same numbers; for an ABSOLUTE claim it was NOT_REPRODUCED or
  INCONCLUSIVE/HIGH_VARIANCE, or REPRODUCED with exactly 0 at every seed (A-89; such a mean counts as far off). (Ties excepted: their gap applies at any scale.)
- **P10 (no accusation from a baseline below the paper's):** for any RELATIVE claim at
  full scale with `reported_value` and `claimed_delta`, whose baseline mean is worse than
  the paper's baseline beyond the band and not within the band at a factor of 100 either
  way, `kind != NOT_REPRODUCED`.
- **P11 (a baseline at or above the paper's changes nothing):** when the baseline mean is
  not worse than the paper's baseline, the verdict equals the one with
  `calibration_factor = None`.
- **P9 (method gap):** for any RELATIVE claim at full scale whose method is measured more
  than `implausible_ratio` times off `reported_value` (same sign, both non-zero), and not by a
  factor of about 100, `kind == INCONCLUSIVE` and `reason == IMPLAUSIBLE_GAP`.
- **P12 (the calibration only replaces an accusation):** compared with
  `calibration_factor = None`, a verdict on a difference (not a tie) is unchanged, or was
  NOT_REPRODUCED and is now INCONCLUSIVE/BASELINE_MISMATCH with the same numbers.
- **P13 (a tie never accuses inside its band):** for any tie, `NOT_REPRODUCED` implies full scale
  and a whole CI worse than the band; a REPRODUCED implies a whole CI inside it.
- **P14 (a claimed loss never accuses):** for any claimed loss, `kind != NOT_REPRODUCED`, and it is
  reproduced only when the method is measured worse than its baseline.
- **P15 (the paper's own numbers reproduce it):** a method and a baseline measured at the paper's
  values (small spread across seeds) give REPRODUCED, or REPRODUCED_AT_REDUCED_SCALE, for a gain and for a loss.

- **P16 (nothing measured is no evidence, A-89):** at full scale, exactly 0 at every seed where
  the paper's value is further from 0 than the tolerance is INCONCLUSIVE, whatever the direction.