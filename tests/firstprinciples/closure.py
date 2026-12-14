"""(a)_s from the PRODUCTION components, for the brute-force closure tests.

The scalar source content is the even (l, 0) loop components of
``components.SourceComponents`` minus the tree Kaiser rows: the component-route
counterpart of the brute-force (a)_s of ``loops``, so the brute-force comparison
exercises the production source directly.
"""


def code_a_s(model, bias, cross=False):
    """{l2: (a)_s multipole on model.kg}: component loop rows minus tree."""
    from ulptkit.ulpt.components import kaiser_components
    b1u, b2u, b3u = (float(b) for b in bias)
    b1 = 1.0 + b1u
    legs = (0.0, model.f) if cross else (model.f, model.f)
    src = model._component_src(legs)
    rows = src.loop_components_p(b1, b2u, b3u)
    tree = kaiser_components(b1, *legs)
    return {l: rows[(l, 0)] - tree.get((l, 0), 0.0) * src.P
            for l in (0, 2, 4)}
