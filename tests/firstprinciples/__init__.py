"""Independent routes to the one-loop source, used by ``test_firstprinciples``.

``lpt`` solves the Lagrangian equations of motion for the displacement kernels and builds
the Jacobian kernels from them, so the chain starts at the equations of motion rather than
at a published kernel. ``loops`` integrates those kernels by brute force, ``fast13`` and
``fast22`` reach the same loop by a Mellin convolution and a FAST-PT factorisation, and
``closure`` extracts the matching object from the package.

None of this is production code. It is deliberately slower and more direct than the
package, which is what makes it a check.
"""
