import numpy as np


def rk4_step(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t + h/2, y + h/2 * k1)
    k3 = f(t + h/2, y + h/2 * k2)
    k4 = f(t + h, y + h * k3)

    return y + h/6 * (k1 + 2*k2 + 2*k3 + k4)


def integrate(f, t0, y0, tf, h, post_step=None):
    if h <= 0 or tf <= t0:
        raise ValueError("Invalid step size or final time")

    y0 = np.atleast_1d(np.array(y0, dtype=float))

    N = max(1, int(np.ceil((tf - t0) / h - 1e-9)))

    t_out = np.zeros(N + 1)
    y_out = np.zeros((N + 1, len(y0)))
    t_out[0] = t0
    y_out[0] = y0

    for k in range(N):
        t_next = tf if k == N - 1 else t0 + (k + 1) * h
        y_next = rk4_step(f, t_out[k], y_out[k], t_next - t_out[k])
        if post_step is not None:
            y_next = post_step(y_next)
        t_out[k + 1] = t_next
        y_out[k + 1] = y_next

    return t_out, y_out