"""The template-free no-wiggle split, and the BAO feature it isolates.

``NoWigglePower`` does not fit an analytic shape. It transforms *your* linear spectrum to
a correlation function, splines the acoustic feature out of r^2 xi(r) over a window in
separation, transforms back, and applies the ratio. The broadband is therefore taken
from your input rather than from an analytic form, and only the oscillation is divided
out; where the two meet is set by the separation window of item 3.

What this script shows:

  1. P_lin / P_nw, whose oscillation is the BAO wiggle. Its period in k is set by the
     sound horizon; the spacing of the extrema gives a rough estimate of it.
  2. xi(s) - xi_nw(s), where the same feature appears as the acoustic peak.
  3. The window is a definition, not a measurement: narrowing it moves P_nw by a fraction
     of the BAO amplitude itself, so one window has to be fixed and kept.
"""
import numpy as np

import plin_planck18
from ulptkit import LinearPower, NoWigglePower, pk2xi


def main():
    k_lin, P_lin, _ = plin_planck18.load(z=0.5)
    lin = LinearPower(k_lin, P_lin)
    nw = NoWigglePower(lin)

    k = np.geomspace(0.02, 0.45, 400)
    ratio = lin(k) / nw(k)

    print("--- 1. the wiggle in P_lin / P_nw ---")
    print(f"  peak-to-peak amplitude over k = 0.02-0.45 : "
          f"{ratio.max() - ratio.min():.4f}")

    # Extrema of the oscillation are half a period apart, and the period is 2 pi / r_s.
    turn = np.diff(np.sign(np.diff(ratio))).nonzero()[0] + 1
    if turn.size >= 2:
        half_period = np.diff(k[turn]).mean()
        print(f"  extrema found                             : {turn.size}")
        print(f"  acoustic scale from their spacing (rough) : "
              f"{np.pi / half_period:.1f} Mpc/h")

    print("\n--- 2. the same feature as the acoustic peak in xi(s) ---")
    # The transform needs a full-range grid, so evaluate the two spectra on the grid the
    # transform itself uses rather than on the plotting window above.
    from ulptkit import k_dense
    kd = k_dense()
    s, xi = pk2xi(kd, lin(kd), 0)
    _, xi_nw = pk2xi(kd, nw(kd), 0)
    band = (s > 60.0) & (s < 160.0)
    peak = s[band][np.argmax((xi - xi_nw)[band])]
    print(f"  peak of xi - xi_nw                        : s = {peak:.1f} Mpc/h")

    print("\n--- 3. the window is a definition ---")
    narrow = NoWigglePower(lin, r_lo=80.0, r_hi=170.0)
    shift = np.abs(narrow(k) / nw(k) - 1.0)
    print(f"  moving the window to [80, 170] shifts P_nw : "
          f"{100 * shift.max():.2f} per cent at k = {k[shift.argmax()]:.3f}")
    print(f"  ... against a BAO amplitude of about       : "
          f"{100 * (ratio.max() - ratio.min()) / 2:.1f} per cent")
    print("  so fix one window and keep it; do not mix results from different ones.")


if __name__ == "__main__":
    main()
