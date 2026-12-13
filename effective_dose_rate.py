"""
Task 2 — effective central-beam rate in Gy/min after radioactive decay.

References
  * Radiosurgery, Gabor Fichtinger (Stereotactic Radiosurgery)
  * EBRT-2026, The Perk Lab (External Beam Therapies)
  * HW-Gamma-Knife.pdf, Gamma Knife Radiosurgery Treatment Planning
"""

import numpy as np

# [Radiosurgery slide 10, Gamma Knife]
# [EBRT-2026 slide 12, Gamma (X-ray) Therapy]
# [HW-Gamma-Knife p. 5, commissioned rate and service time]
HALF_LIFE = 5.27
NOMINAL_RATE = 0.01
SERVICE_YEARS = 2.1


def effective_dose_rate(d0=NOMINAL_RATE, elapsed_years=SERVICE_YEARS,
                        half_life=HALF_LIFE):

    # A positive half-life keeps the decay exponent defined.
    if not np.isfinite([d0, elapsed_years, half_life]).all() or (
            d0 < 0 or elapsed_years < 0 or half_life <= 0):
        raise ValueError("Invalid rate, time or half-life")

    # The elapsed fraction of a half-life is dimensionless.
    return d0 * 2 ** (-elapsed_years / half_life)


def run():
    # Report the rate for one source before applying any exposure time.
    print("Single beam (Gy/min)", effective_dose_rate())


if __name__ == "__main__":
    run()
