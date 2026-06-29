# V2 Next Abstractions

This file is generated from `baseline_results.csv`; it is a taxonomy review, not a row-ID solver plan.

## Current Status

- `ok`: 1414
- `unsupported`: 291
- `wrong`: 35
- `validator_failed`: 5

## Wrong Rows First

- `electrostatics_target_geometry_or_vector`: 26 rows; samples: LD017, LD024, LD028, LD067, LD076, LD086
- `common_formula_wrong`: 4 rows; samples: LD034, QA372, QA1769, QA2407
- `capacitor_target_or_formula`: 2 rows; samples: TD395, NL346
- `capacitor_voltage_capacitance_target_ambiguity`: 1 rows; samples: TD364
- `capacitor_state_change`: 1 rows; samples: TD398
- `energy_power_wrong`: 1 rows; samples: CH243

## Validator Failures

- `geometry_relation_missing`: 2 rows; samples: DT001, LD343
- `geometry_right_triangle_or_perpendicular`: 2 rows; samples: LD355, LD358
- `geometry_perpendicular_bisector_or_equidistant`: 1 rows; samples: LD066

## Unsupported Clusters To Unlock

- `U001` `qa_motion_unsupported`: 68 rows (qa_motion); samples: QA8003243; QA8004135; QA8004828; QA8005296; QA8005701; QA8005868; QA8006015; QA8006019
- `U002` `unknown_unsupported`: 60 rows (unknown); samples: QA8002023; QA8003182; QA8003187; QA8003191; QA8005914; QA8008128; QA488; QA1460
- `U003` `qa_oscillation_unsupported`: 38 rows (qa_oscillation); samples: QA7996106; QA7997689; QA7999926; QA8003932; QA8007526; QA8008692; QA363; QA436
- `U004` `qa_motion_unsupported`: 19 rows (qa_motion); samples: QA482; QA570; QA656; QA676; QA929; QA1000; QA1157; QA1557
- `U005` `electrostatics_relation_or_vector_gap`: 14 rows (electrostatics_field); samples: LD085; LD092; DT028; DT049; DT050; DT062; DT063; DT073
- `U006` `electrostatics_relation_or_vector_gap`: 13 rows (electrostatics_field); samples: DT020; DT027; DT088; NL030; NL039; NL120; NL312; NL320
- `U007` `electrostatics_relation_or_vector_gap`: 12 rows (electrostatics_force); samples: QA546; QA547; QA891; QA1706; QA1762; QA2920; QA3102; QA3461
- `U008` `energy_power_primitives`: 12 rows (energy_power); samples: QA7999151; QA8001784; QA2030; QA2229; QA2523; QA4531; QA5319; QA5458
- `U009` `rlc_formula_family`: 6 rows (ac_rlc); samples: CH241; QA911; QA920; QA2610; QA3748; QA308
- `U010` `electrostatics_perpendicular_distance`: 6 rows (electrostatics_field); samples: DT007; DT008; DT044; DT081; DT089; DT095
- `U011` `electrostatics_charge_target_mapping`: 6 rows (electrostatics_force); samples: LD047; QA2244; QA2280; QA3492; QA5407; QA5419
- `U012` `electrostatics_charge_target_mapping`: 5 rows (electrostatics_field); samples: LD077; LD087; DT072; DT087; DT091
- `U013` `electrostatics_charge_target_mapping`: 5 rows (electrostatics_force); samples: QA816; QA1902; QA2143; QA3153; QA4395
- `U014` `electrostatics_charge_target_mapping`: 3 rows (electrostatics_field); samples: DT060; DT080; QA2178
- `U015` `electrostatics_equilateral_vertices`: 3 rows (electrostatics_force); samples: LD030; LD033; QA894
- `U016` `electrostatics_perpendicular_distance`: 3 rows (electrostatics_force); samples: QA8003443; QA549; QA4879
- `U017` `electrostatics_midpoint_target`: 2 rows (electrostatics_field); samples: QA3113; QA5529
- `U018` `electrostatics_midpoint_target`: 2 rows (electrostatics_field); samples: LD078; DT061
- `U019` `electrostatics_midpoint_target`: 2 rows (electrostatics_force); samples: QA4741; QA5472
- `U020` `measurement_statistic_or_contract`: 2 rows (measurement); samples: QA1774; QA5153

## Implementation Guardrails

- Keep Qwen outside trusted execution until the controlled IR schema is stable.
- Add primitives by reasoning shape, not by row ID.
- Every newly solved row should expose target, primitive, grounded observations, relations, and formula in `trace`.
- Wrong rows are higher priority than raising raw coverage.
