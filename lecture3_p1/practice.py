import numpy as np
import matplotlib.pyplot as plt


def numerical_jacobian(F, x, h=1e-6):
    x = np.asarray(x, dtype=float)
    columns = []
    for e in np.eye(x.size):
        columns.append((F(x + h*e) - F(x - h*e)) / (2*h))
    return np.column_stack(columns)


def sigmoid(t):
    return 1 / (1 + np.exp(-t))


def norms():
    theta = np.linspace(0, 2*np.pi, 10000, endpoint=False)
    u = np.column_stack((np.cos(theta), np.sin(theta)))
    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    for order, label in [(1, "1"), (2, "2"), (np.inf, r"\infty")]:
        length = np.linalg.norm(u, ord=order, axis=1)
        boundary = u / length[:, None]
        closed = np.vstack((boundary, boundary[0]))
        ax.plot(*closed.T, label=rf"$\ell_{{{label}}}$", lw=2)
        print(f"p={order}: min={length.min():.9f}, max={length.max():.9f}")
    print("sqrt(2) =", np.sqrt(2), "1/sqrt(2) =", 1/np.sqrt(2))
    ax.set(aspect="equal", xlabel="x", ylabel="y")
    ax.legend(loc="center left", bbox_to_anchor=(1, .5))
    ax.grid(alpha=.2)
    fig.savefig("norms.png", dpi=200)


def check_derivatives():
    rng = np.random.default_rng(3)
    W = np.array([[1, 2], [-1, 1]])
    b = np.array([-3, 0])

    def F(v):
        x, y = v
        return np.array([x + y**2, x*y])

    def layer(v):
        return sigmoid(W @ v + b)

    largest = np.zeros(3)
    for trial in range(5):
        v = rng.normal(size=2)
        x, y = v
        J = np.array([[1, 2*y], [y, x]])
        s = layer(v)
        D = np.diag(s*(1-s)) @ W
        w, features = rng.normal(size=(2, 2))

        def loss(weights):
            return (sigmoid(weights @ features) - 1)**2

        p = sigmoid(w @ features)
        gradient = 2*(p-1)*p*(1-p)*features
        errors = [np.max(np.abs(numerical_jacobian(fun, point) - exact))
                  for fun, point, exact in [(F, v, J), (layer, v, D),
                                            (loss, w, gradient[None, :])]]
        largest = np.maximum(largest, errors)
    for name, error in zip(["7a", "7c", "8c"], largest):
        print(f"{name} maximum absolute error: {error:.4e}")


def differences():
    h = 10.0 ** (-np.arange(1, 13))
    forward = ((1+h)**3 - 1) / h
    central = ((1+h)**3 - (1-h)**3) / (2*h)
    print("h       forward error   central error")
    for step, a, b in zip(h, abs(forward-3), abs(central-3)):
        print(f"{step:.0e}   {a:.6e}    {b:.6e}")
    fig, ax = plt.subplots(figsize=(6, 3.3), layout="constrained")
    for values, label in [(forward, "Forward"), (central, "Central")]:
        error = abs(values-3)
        slope = np.polyfit(np.log(h[:3]), np.log(error[:3]), 1)[0]
        print(f"{label} slope (first three steps): {slope:.4f}")
        ax.loglog(h, error, "o-", label=label)
    ax.set(xlabel="Step h", ylabel="Absolute error")
    ax.grid(alpha=.25)
    ax.legend()
    fig.savefig("errors.png", dpi=200)


if __name__ == "__main__":
    norms()
    check_derivatives()
    differences()
