# Physics Baseline Failure Taxonomy

## Status Counts

- `ok`: 1414
- `unsupported`: 291
- `wrong`: 35
- `validator_failed`: 5

## Failure Buckets

### qa motion formula not covered

Rows: 68

- `QA8003243` family=`qa_motion` gold=`36; 44 km/h; km/h` pred=` -`
- `QA8004135` family=`qa_motion` gold=`108.8 km` pred=` -`
- `QA8004828` family=`qa_motion` gold=`130/3 km` pred=` -`
- `QA8005296` family=`qa_motion` gold=`10; 3.3 km/h; h` pred=` -`
- `QA8005701` family=`qa_motion` gold=`108; 09:30; 100 km; -; km` pred=` -`
- `QA8005868` family=`qa_motion` gold=`225; 11:30; 180 km; hh:mm; km` pred=` -`
- `QA8006015` family=`qa_motion` gold=`160 km` pred=` -`
- `QA8006019` family=`qa_motion` gold=`120 km` pred=` -`

### RLC formula not covered

Rows: 66

- `CH241` family=`ac_rlc` gold=`172.73 W` pred=` -`
- `QA8002023` family=`unknown` gold=`300; 300; 300 m; m; m` pred=` -`
- `QA8003182` family=`unknown` gold=`sqrt(2gR) m/s` pred=` -`
- `QA8003187` family=`unknown` gold=`Make or break an electrical circuit; Terminals; contacts; actuator; housing; Voltage rating; current rating; contact resistance; insulation resistance; operating temperature; mechanical lifetime -; -; -` pred=` -`
- `QA8003191` family=`unknown` gold=`Provide connection to electrical supply; Faceplate; slots; internal contacts; terminals; Voltage rating 120 or 230 V; current rating 15 or 20 A; frequency 50 or 60 Hz; plug type NEMA/Schuko/BS 1363; safety features -; -; -` pred=` -`
- `QA8005914` family=`unknown` gold=`x0 cosh(sqrt(k/; x0 sqrt(k/sinh(sqrt(k/; (k/x0 cosh(sqrt(k/ -; -; -` pred=` -`
- `QA8008128` family=`unknown` gold=`7600 m/s` pred=` -`
- `QA488` family=`unknown` gold=`nuclear fission; nuclear fusion; particle-antiparticle annihilation; mass defect -; -; -; -` pred=` -`

### qa oscillation formula not covered

Rows: 38

- `QA7996106` family=`qa_oscillation` gold=`1; -43.53; 43.53; -157.91; 0.333; 1.667 s; cm/s; cm/s; cm/s^2; s; s` pred=` -`
- `QA7997689` family=`qa_oscillation` gold=`5T/24 s` pred=` -`
- `QA7999926` family=`qa_oscillation` gold=`pi/4; 33 pi/4 rad; rad` pred=` -`
- `QA8003932` family=`qa_oscillation` gold=`(√103/5) cos(200t + π + arctan(√3/10)); (√103/5) cos(200t + 3.3126) cm; cm` pred=` -`
- `QA8007526` family=`qa_oscillation` gold=`5 sin(t - 0.6435) cm` pred=` -`
- `QA8008692` family=`qa_oscillation` gold=`48; 0 cm/s; cm/s` pred=` -`
- `QA363` family=`qa_oscillation` gold=`0.35 s` pred=` -`
- `QA436` family=`qa_oscillation` gold=`-0.2 sin(10 pi m` pred=` -`

### prediction did not match ground truth (numeric_unit_tolerant)

Rows: 33

- `LD017` family=`electrostatics_force` gold=`3.6 N` pred=`5.4 N`
- `LD024` family=`electrostatics_force` gold=`6.04 N` pred=`1.272792 N`
- `LD028` family=`electrostatics_force` gold=`27.65 × 10^-3 N` pred=`0.02304 N`
- `LD034` family=`common_formula` gold=`4 × 10^-7 N` pred=`4e-05 N`
- `LD067` family=`electrostatics_field` gold=`9.8 × 10^5 N/C` pred=`2.16e+06 V/m`
- `LD076` family=`electrostatics_field` gold=`-4 × 10^-7 C` pred=`3 cm`
- `LD086` family=`electrostatics_field` gold=`27 cm` pred=`-18 cm`
- `DT005` family=`electrostatics_field` gold=`0.094 N` pred=`3.125e+06 V/m`

### field source charges not identified

Rows: 28

- `LD077` family=`electrostatics_field` gold=`E1 = (3/4)E2 -` pred=` -`
- `LD078` family=`electrostatics_field` gold=`16 V/m` pred=` -`
- `LD085` family=`electrostatics_field` gold=`2 × sqrt(2) × k × q / a^2 -` pred=` -`
- `LD087` family=`electrostatics_field` gold=`-2\sqrt{2} x q -` pred=` -`
- `LD092` family=`electrostatics_field` gold=`2459 V/m` pred=` -`
- `DT007` family=`electrostatics_field` gold=`a/ \sqrt{2} m` pred=` -`
- `DT008` family=`electrostatics_field` gold=`/frac{2k \q h}{(a^2 + h^2)^1.5} V/m` pred=` -`
- `DT028` family=`electrostatics_field` gold=`4 cm` pred=` -`

### target charge not identified

Rows: 22

- `LD047` family=`electrostatics_force` gold=`Towards q₂ -` pred=` -`
- `QA8003443` family=`electrostatics_force` gold=`2.72 × 10^-7 < q < 3.24 × 10^-7 C` pred=` -`
- `QA546` family=`electrostatics_force` gold=`Explanation given -` pred=` -`
- `QA547` family=`electrostatics_force` gold=`0.58 -` pred=` -`
- `QA549` family=`electrostatics_force` gold=`q^2 x / (pi epsilon0 epsilon (a^2+x^2)^(3/2)) N` pred=` -`
- `QA891` family=`electrostatics_force` gold=`0.2; repulsive; 8.32e-8 N; -; N` pred=` -`
- `QA1706` family=`electrostatics_force` gold=`6.243e-7 N` pred=` -`
- `QA1762` family=`electrostatics_force` gold=`0.0276 N` pred=` -`

### qa motion asks for symbolic position equations

Rows: 19

- `QA482` family=`qa_motion` gold=`x = 40t -` pred=` -`
- `QA570` family=`qa_motion` gold=`20*t; 50 - 25*t km; km` pred=` -`
- `QA656` family=`qa_motion` gold=`xA=15t; xB=200-10t; 8; 120; 4; 12 -; -; s; m; s; s` pred=` -`
- `QA676` family=`qa_motion` gold=`x_A(= 20t; x_B(= 13.2 - 15t; no km; km; -` pred=` -`
- `QA929` family=`qa_motion` gold=`xA=36t; xB=100-14t; 50; 9:00 AM; 72 -; -; km; -; km` pred=` -`
- `QA1000` family=`qa_motion` gold=`x(= -20 + 40t -` pred=` -`
- `QA1157` family=`qa_motion` gold=`x(= 5t; 2.5; 2.5 -; km; km` pred=` -`
- `QA1557` family=`qa_motion` gold=`66; x_A = 54 t; x_B = 240 - 66 t; 108 km/h; -; km` pred=` -`

### target field point not identified

Rows: 16

- `DT020` family=`electrostatics_field` gold=`\frac{4 \sqrt{2} k q}{\epsilon a^2} V/m` pred=` -`
- `DT027` family=`electrostatics_field` gold=`8 cm` pred=` -`
- `DT060` family=`electrostatics_field` gold=`1/4 \pi rad` pred=` -`
- `DT080` family=`electrostatics_field` gold=`3.4 . 10^{-7} kg` pred=` -`
- `DT088` family=`electrostatics_field` gold=`10^{-11} C` pred=` -`
- `NL030` family=`electrostatics_field` gold=`70.7 %` pred=` -`
- `NL039` family=`electrostatics_field` gold=`86.6 %` pred=` -`
- `NL120` family=`electrostatics_field` gold=`maximum —` pred=` -`

### capacitor formula not covered

Rows: 12

- `QA7999151` family=`energy_power` gold=`12.5; 20; 10; 40 J; m/s; m; J` pred=` -`
- `QA8001784` family=`energy_power` gold=`6.99; 0 deg C; deg C` pred=` -`
- `QA2030` family=`energy_power` gold=`2.5; 12.25 A; V` pred=` -`
- `QA2229` family=`energy_power` gold=`-19 °C` pred=` -`
- `QA2523` family=`energy_power` gold=`947 J` pred=` -`
- `QA4531` family=`energy_power` gold=`L = (m_w c_n + m_v c_2) * (Delta T / t1) * t2 / Delta m; Measure time to vaporize a known volume; using density to convert volume to mass; and assume steady power from heating phase -; -` pred=` -`
- `QA5319` family=`energy_power` gold=`36 V` pred=` -`
- `QA5458` family=`energy_power` gold=`3π/(2ω) -` pred=` -`

### electrostatics multi-part geometry is not covered by the deterministic single-target solver

Rows: 12

- `QA816` family=`electrostatics_force` gold=`0.0504; 0.04176 N; N` pred=` -`
- `QA848` family=`electrostatics_force` gold=`0.18; 0.015; 0.268 N; m; m` pred=` -`
- `QA1902` family=`electrostatics_force` gold=`0.000268; 0.001035; 0.00000000893 N; N; C` pred=` -`
- `QA2143` family=`electrostatics_force` gold=`0.06; 0.0378 m; m` pred=` -`
- `QA2167` family=`electrostatics_force` gold=`2 k q^2 x / (d^2 + x^2)^(3/2); 3317.76 -; N` pred=` -`
- `QA3113` family=`electrostatics_field` gold=`2880; 360 N/C; N/C` pred=` -`
- `QA3153` family=`electrostatics_force` gold=`a. 43.2 N, attractive; b1. 146.25 N from A to B; b2. 18.75 N, making about 36.9° from the force due to q1 toward the force due to q2; b3. C lies on the extension beyond A, with CA ≈ 64.5 cm N; N; N; cm` pred=` -`
- `QA4395` family=`electrostatics_force` gold=`1.5; 0.79 N; N` pred=` -`

### could not build field geometry coordinates

Rows: 5

- `LD066` family=`electrostatics_field` gold=`2000 V/m` pred=` -`
- `DT001` family=`electrostatics_field` gold=`0 V/m` pred=` -`
- `LD343` family=`electrostatics_field` gold=`2.027*10^6 V/m` pred=` -`
- `LD355` family=`electrostatics_field` gold=`6.68 × 10^6 V/m` pred=` -`
- `LD358` family=`electrostatics_field` gold=`3.47 × 10^6 V/m` pred=` -`

### mixed-sign equilateral-center vector problem is not covered by the deterministic symmetry rule

Rows: 3

- `LD030` family=`electrostatics_force` gold=`7.2 × 10^-4 N` pred=` -`
- `LD033` family=`electrostatics_force` gold=`8.4 × 10^-4 N` pred=` -`
- `QA894` family=`electrostatics_force` gold=`0 N` pred=` -`

### no source charge distances to target

Rows: 3

- `LD018` family=`electrostatics_force` gold=`3.12 N` pred=` -`
- `LD031` family=`electrostatics_force` gold=`1.125 × 10^-1 N` pred=` -`
- `QA5616` family=`electrostatics_force` gold=`80.76 N` pred=` -`

### measurement formula not covered

Rows: 2

- `QA1774` family=`measurement` gold=`0; 0; 100; 3; 0.03; 100; 6; 0.06; 100; 9; 0.09; 100 V; A; ohm; V; A; ohm; V; A; ohm; V; A; ohm` pred=` -`
- `QA5153` family=`measurement` gold=`40 km` pred=` -`

### prediction did not match ground truth (unparsed_or_shape_mismatch)

Rows: 2

- `QA1769` family=`common_formula` gold=`7.07e4; 1.41e-4 N/C; N` pred=`0.00025 N`
- `QA2407` family=`common_formula` gold=`3.56e-4; 6.92 N; degree` pred=`5.184e-06 N`

### qa optics formula not covered

Rows: 1

- `QA451` family=`qa_optics` gold=`undefined; undefined; undefined -; -; -` pred=` -`

### thin lens quantities not found

Rows: 1

- `QA866` family=`qa_optics` gold=`real; upright; diminished; 9; 0.25 -; cm; cm` pred=` -`

## Known Architectural Bottlenecks

- Free-form PoT can produce executable but physically wrong formulas; keep it behind IR validation.
- Geometry facts such as right angle, between, and included angle must come from deterministic relations when possible.
- Unsupported rows are explicit baseline gaps, not silent model guesses.
