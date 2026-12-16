import sympy as sp


def derive_projectile_equations(v0_val: float, angle_deg: float, y0_val: float = 0.0, g_val: float = 9.81) -> dict:
    """Uses SymPy to derive symbolic and evaluated expressions for position, velocity, and acceleration."""
    t, v0, theta, y0, g = sp.symbols("t v_0 theta y_0 g", positive=True, real=True)

    x_sym = v0 * sp.cos(theta) * t
    y_sym = y0 + v0 * sp.sin(theta) * t - sp.Rational(1, 2) * g * t**2

    vx_sym = sp.diff(x_sym, t)
    vy_sym = sp.diff(y_sym, t)
    ax_sym = sp.diff(vx_sym, t)
    ay_sym = sp.diff(vy_sym, t)

    subs_map = {
        v0: round(float(v0_val), 3),
        theta: sp.rad(round(float(angle_deg), 3)),
        y0: round(float(y0_val), 3),
        g: round(float(g_val), 3),
    }

    return {
        "x_latex": sp.latex(x_sym.subs(subs_map)),
        "y_latex": sp.latex(y_sym.subs(subs_map)),
        "vx_latex": sp.latex(vx_sym.subs(subs_map)),
        "vy_latex": sp.latex(vy_sym.subs(subs_map)),
        "ax_latex": sp.latex(ax_sym.subs(subs_map)),
        "ay_latex": sp.latex(ay_sym.subs(subs_map)),
    }


def solve_symbolic_derivative(expr_str: str, var_name: str = "t") -> dict:
    """Computes first and second derivatives of a user-provided expression with respect to var_name."""
    var = sp.Symbol(var_name, real=True)
    allowed_locals = {
        var_name: var,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "exp": sp.exp,
        "log": sp.log,
        "sqrt": sp.sqrt,
        "pi": sp.pi,
    }
    expr = sp.sympify(expr_str, locals=allowed_locals)
    d1 = sp.simplify(sp.diff(expr, var))
    d2 = sp.simplify(sp.diff(d1, var))

    return {
        "original_latex": sp.latex(expr),
        "first_latex": sp.latex(d1),
        "second_latex": sp.latex(d2),
    }
