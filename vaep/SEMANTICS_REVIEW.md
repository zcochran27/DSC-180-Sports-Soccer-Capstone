# Wyscout v3 semantics review for VAEP

Reviewed November 13, 2026. This is evidence and implementation guidance, not a
claim that a completed converter has already been validated. Sources are official
Wyscout definitions and the socceraction authors' implementation/issues.

## Coordinate orientation: resolved

Wyscout's [pitch-coordinate definition](https://dataglossary.wyscout.com/pitch_coordinates/)
states that coordinates are percentages from the acting subject's perspective:
own goal at x=0, opponent goal at x=100. Therefore do not flip an individual event
just because the team is away or the period is the second half. Scale to an
explicitly chosen reference pitch (e.g. 105 by 68 metres); this is a reference
geometry, not a measurement of each NCAA venue.

For a history viewed from the current acting team's perspective, an opposing
team's previous event must be rotated on both axes (100-x, 100-y) before computing
cross-action spatial differences. This differs from keeping every event in its
own team-relative coordinates. Record the representation in the feature schema.

The sample independently supports the definition: opposite-team paired duels
occur at complementary locations, e.g. (79,36) and (21,64).

## V3 converter compatibility: custom adapter required

The authors' [open v3 support issue](https://github.com/ML-KULeuven/socceraction/issues/156)
identifies substantial format changes. The current
[Wyscout converter source](https://raw.githubusercontent.com/ML-KULeuven/socceraction/master/socceraction/spadl/wyscout.py)
expects the legacy positions, integer type/subtype, and numeric-tag representation,
not our flattened v3 fields. Renaming columns alone is insufficient.

Recommendation: implement an explicit, versioned native-v3 adapter and conversion
ledger. Do not describe it as the official socceraction Wyscout converter. If its
vocabulary or event handling intentionally differs from SPADL, describe the output
as a project action representation used for a VAEP-style baseline. Preserve source
IDs, inferred endpoints, unknown outcomes, and every exclusion reason.

## Duels and exact timestamp ties

The [duel glossary](https://dataglossary.wyscout.com/duel/) defines paired opposing
views of a contest; aerial contests can yield multiple pair records. An actor ID
of zero means unidentified, so zero must not count as an identified player.

In the original 1,733-event sample, the 142 exact timestamp tie groups consist of:
137 duel pairs, three triple-duel groups, one quadruple-duel group, and one
duel/duel/pass group. This is local evidence, not a dataset-wide guarantee.

Use related-duel IDs and opposing-team/coordinate evidence to represent one
contest, preserving constituent events. A fixed event-ID tie-break should not be
treated as verified chronology. Unresolved simultaneous groups should be flagged,
with modelling histories/labels kept from crossing ambiguous sequence boundaries.
Possession indexes are not a global ordering across possessions.

The [defensive-duel definition](https://dataglossary.wyscout.com/defensive_duel/)
also warns against interpreting a won duel as necessarily winning possession:
forcing the attacker backwards can qualify. The
[dribble definition](https://dataglossary.wyscout.com/dribble/) distinguishes
dribbling past an opponent from shielding the ball. Keep provider outcomes or
unknowns; do not replace them with possession-win assumptions.

## Goals, penalties, and own goals

The existing sample has one ordinary shot goal and one goal whose primary event
type is `penalty` (98:44.104). An adapter restricted to primary type `shot` would
miss the equalizer. Use the shot payload and explicit set-piece type/tag rules.
Free kicks can also contain shots. Keeper `shot_against` rows are opposing views,
not additional goals. The current source audit's goal check correctly includes
all true shot-goal flags regardless of primary type.

Wyscout's [own-goal definition](https://dataglossary.wyscout.com/own_goal/) credits
the opponent team rather than the player who scored it. Preserve the conceding
actor and store the beneficiary explicitly. Reconstruct score over converted goal
events; final match scores are a validation target, never an action-time feature.

## Histories and labels

The authors' [feature implementation](https://raw.githubusercontent.com/ML-KULeuven/socceraction/master/socceraction/vaep/features.py)
groups prior-action histories by game and period and includes the current action
plus two earlier ones by default. Avoid histories crossing match/period boundaries.
Additional breaks for unresolved/missing action sequences are a defensible
conservative project choice and must be documented.

The [label implementation](https://raw.githubusercontent.com/ML-KULeuven/socceraction/master/socceraction/vaep/labels.py)
uses the current converted action plus the next nine for its default horizon of
ten, not ten raw events and not strictly the next ten excluding the current one.
Specify this convention explicitly and test goal and own-goal perspective. Match
ends need boundary handling without borrowing events from another match. Do not
condition labels on possession outcomes or arbitrarily exclude opposition actions.

## Clock status

The sample's `match_timestamp` adds fractional seconds to the minute/second fields.
Second-half timestamps already start around minute 45. This supports preserving
raw clock and period together, rather than adding 45 minutes again. Absolute
elapsed-time semantics across periods are not verified by this sample alone;
use within-period differences and record the normalization rule. No official
guarantee that event IDs resolve tied timestamps was found in the consulted
[API documentation](https://apidocs.wyscout.com/).

## Empirical pilot validation — November 13

An independent read of all 40 local pilot event exports found **69,765 source
events**, covering August 17–November 16, 2025. Each file's row count agrees with
its expected database count. Source match IDs agree with the manifest. These are
the selected pilot matches, not a census of the complete season.

All 40 final scores reconcile after including three primary `own_goal` events
and crediting their opponents. There are **120 total match goals**. The own-goal
events do not necessarily contain an own-goal secondary tag or a true shot-goal
flag; primary type must be checked first. The cases are:

| Match | Event | Conceding actor team | Beneficiary team |
|---|---|---|---|
| 5728848 | 2722355829 | 28351 | 27954 |
| 5730301 | 2672671572 | 28799 | 27045 |
| 5754941 | 2719980561 | 68155 | 24494 |

Coordinate expectations provide additional support for the official convention:

- 887 of 888 ordinary shots begin beyond x=50; the remaining shot begins at x=44.
- All 17 penalty events begin at x=90.
- All 387 `shot_against` events begin between x=0 and x=22.
- All 416 corners begin at x=100.
- Of 655 goal kicks, 654 begin in the own half. One begins at (100,3), discussed below.

**Semantic anomaly:** match 5733837, event 2709832759, is tagged `goal_kick` at
(100,3), ending at (98,14), at 01:20:26.884. These are numerically valid but
inconsistent with a goal kick taken from the defending team's goal area.
Quarantine the action and histories/label windows that cross it rather than
flipping coordinates or inventing a replacement type. This example shows why
range checks alone are insufficient. It does not invalidate the general
coordinate convention.

All pilot periods are 1H/2H. No missing/zero team IDs occur, but **5,499** events
have missing/zero player IDs, mostly game interruptions (3,167) and duels (2,148).
An unknown actor does not necessarily invalidate the team-level game state, but
must not receive an individual player rating. Preserve unknown identity in keys,
and decide modelling eligibility independently from player attribution.

The observed primary vocabulary contains 19 types. Besides ordinary passes/shots,
it includes `own_goal`, `fairplay`, `shot_against`, and `acceleration`; every type
needs an explicit conversion-ledger decision. Carries are often primary `touch`
with a secondary `carry` tag and endpoint payload. Passing/restart events may also
carry extra carry payloads; avoid emitting multiple actions without a documented
rule and provenance.

The independent per-match count and goal checks are saved in
`outputs/pilot_semantics_checks.json`. These checks establish export/goal integrity
and basic semantic plausibility, not full converter equivalence to SPADL.
