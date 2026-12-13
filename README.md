# CISC/CMPE 330 Assignment 4

Tasks 1–6 cover frame registration, single-beam dose factors and beam geometry for the Gamma Knife coursework model. Distances are in mm.

## Run the verification

Tested with Python 3.9. From the repository root run

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python verify.py
~~~

The suite contains 16 tests. The last command prints both full tables, saves CSV files in `data/` and regenerates the plots in `figures/`.

The included data/source_offsets.csv makes the tests independent of the original HTML. To regenerate it from the supplied scene, run

~~~sh
python -c 'from beam_directions import load_beam_geometry; load_beam_geometry("Gamma-Knife-Interacive-3D-Scene.html")'
~~~

## Run one task

Each module prints its own results. Run its matching tests with the command in the second column.

| Task | Tests |
|---|---|
| 1. `python gamma_knife_to_mri_transform.py` | `python -m unittest -v test_gamma_knife_to_mri_transform` |
| 2. `python effective_dose_rate.py` | `python -m unittest -v test_effective_dose_rate` |
| 3. `python dose_absorption_function.py` | `python -m unittest -v test_dose_absorption_function` |
| 4. `python radial_dose_function.py` | `python -m unittest -v test_radial_dose_function` |
| 5. `python beam_directions.py` | `python -m unittest -v test_beam_directions` |
| 6. `python skin_entry_points.py` | `python -m unittest -v test_skin_entry_points` |

Tasks 3 and 4 share lookup_table.py. Task 6 obtains its input directly from Task 5. Running verify.py also produces the combined report figures.

## Basic calculations and outputs

### 1. Gamma Knife to MRI transform

Marker A2 lies `80.28 / 120 = 0.669` of the way along its diagonal rod. Its frame height is `60 − 120 × 0.669 = −20.28 mm`. Fitting the three diagonal crossings gives the following frame-to-MRI transform, rounded to six decimals.

~~~text
 1.000000  -0.000002   0.000000   0.000086
 0.000002   0.984804  -0.173668  -0.001477
 0.000000   0.173668   0.984804   0.000000
 0.000000   0.000000   0.000000   1.000000
~~~

The rotation about X is **+10.0012°**. The [nine marker crossings](figures/registration.png) have an RMS error of **0.00350 mm**.

### 2. Effective dose rate

After 2.1 years, a single source with a 5.27-year half-life gives

$$0.01 \times 2^{-2.1/5.27} = 0.00758656\ \text{Gy/min}.$$

### 3. Dose absorption function (DAF)

The normalized factor rises from 0.5 to 1 over the first 20 mm, then decreases by 0.005 per mm. At 70 mm, `DAF = 1 − 0.005 × (70 − 20) = 0.75`. The [depth table](data/daf.csv) assumes the same slope beyond the plotted range through 200 mm.

### 4. Radial dose function (RDF)

The factor is 1 through 7.5 mm and falls linearly to zero at 22.5 mm. At 15 mm, `RDF = (22.5 − 15) / 15 = 0.5`. The [radial table](data/rdf.csv) includes both half-millimetre breakpoints.

| Depth (mm) | DAF | Radius (mm) | RDF |
|---:|---:|---:|---:|
| 0 | 0.50 | 0 | 1.00 |
| 20 | 1.00 | 7.5 | 1.00 |
| 70 | 0.75 | 15 | 0.50 |
| 120 | 0.50 | 22.5 | 0.00 |

[Compare both profiles with the assignment curves](figures/profiles.png)

### 5. Beam directions

The planning scan uses aligned frames. For each source S and focus I = (−30, 60, 0) mm, the inward unit vector is `u = (I − S) / ‖I − S‖`.

The five rings contain **44 + 44 + 39 + 39 + 35 = 201 beams**. Beam 1 has direction (0.065045, 0.992393, −0.104528). The maximum distance from the computed endpoints to the focus was **3.18 × 10⁻¹⁴ mm**.

### 6. Skin entry points

Substitute `S + tu` into `(x/80)² + (y/100)² + (z/80)² = 1` and take the first forward intersection. For example, at y = 60 and z = 0, a ray approaching from positive X enters at `x = 80√(1 − 0.6²) = 64 mm`.

All **201 beams** entered before reaching the focus. The largest absolute residual in the ellipsoid equation was **1.60 × 10⁻¹⁴**.

[Beam directions and entry coordinates](data/beams.csv) · [3D geometry](figures/geometry.png)
