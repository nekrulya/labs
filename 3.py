import numpy as np
import math
import pandas as pd
import matplotlib.pyplot as plt
from numpy.linalg import solve, cond

a, b = 0.0, 1.0          # границы
mu1, mu2 = 0.0, 0.0      # граничные условия
n = 10                   # число базисных функций sin(k*pi*x/(b-a))

# Коэффициенты уравнения
k_fun = lambda x: 1.0 + x
q_fun = lambda x: x

# Точное решение
u_exact = lambda x: math.sin(math.pi * x)

# Правая часть f(x), подстроенная под u(x)
f_fun = lambda x: -math.pi * math.cos(math.pi * x) \
                  + (1 + x) * (math.pi**2) * math.sin(math.pi * x) \
                  + x * math.sin(math.pi * x)

def phi0(x):
    return mu1 + (mu2 - mu1) * math.sin(math.pi * (x - a) / (2 * (b - a)))

def dphi0(x):
    return (mu2 - mu1) * (math.pi / (2 * (b - a))) * math.cos(math.pi * (x - a) / (2 * (b - a)))

def phik(k):
    return lambda x: math.sin(k * math.pi * (x - a) / (b - a))

def dphik(k):
    coef = k * math.pi / (b - a)
    return lambda x: coef * math.cos(k * math.pi * (x - a) / (b - a))

# Проверим, нужна ли phi0 (если mu1=mu2, то она нулевая)
def approx_norm(func, m=10):
    xs = [a + i * (b - a) / m for i in range(m + 1)]
    return math.sqrt(sum(func(x)**2 for x in xs) * (b - a) / m)

phis, dphis, names = [], [], []

if abs(approx_norm(phi0)) > 1e-12:
    phis.append(phi0)
    dphis.append(dphi0)
    names.append("phi0")

for k in range(1, n + 1):
    phis.append(phik(k))
    dphis.append(dphik(k))
    names.append(f"phi{k}")

m_basis = len(phis)
print(f"Используется базис из {m_basis} функций: {names}")

# ----------------------- Адаптивная формула Симпсона -----------------------
def adaptive_simpson(f, a0, b0, eps=1e-6, maxrec=20):
    def simpson(f, a, b):
        c = (a + b) / 2
        return (b - a) * (f(a) + 4 * f(c) + f(b)) / 6

    def recurse(f, a, b, eps, S, fa, fb, fc, rec):
        c = (a + b) / 2
        ld, rd = (a + c) / 2, (c + b) / 2
        fld, frd = f(ld), f(rd)
        Sleft = (c - a) * (fa + 4 * fld + fc) / 6
        Sright = (b - c) * (fc + 4 * frd + fb) / 6
        if rec <= 0 or abs(Sleft + Sright - S) <= 15 * eps:
            return Sleft + Sright + (Sleft + Sright - S) / 15
        return recurse(f, a, c, eps / 2, Sleft, fa, fc, fld, rec - 1) + \
               recurse(f, c, b, eps / 2, Sright, fc, fb, frd, rec - 1)

    fa, fb, fc = f(a0), f(b0), f((a0 + b0) / 2)
    S = simpson(f, a0, b0)
    return recurse(f, a0, b0, eps, S, fa, fb, fc, maxrec)

# ----------------------- Формирование системы -----------------------
A = np.zeros((m_basis, m_basis))
L = np.zeros(m_basis)
eps_int = 1e-6

for i in range(m_basis):
    for j in range(i, m_basis):
        def integrand(x, i=i, j=j):
            return k_fun(x) * dphis[i](x) * dphis[j](x) + q_fun(x) * phis[i](x) * phis[j](x)
        A[i, j] = adaptive_simpson(integrand, a, b, eps=eps_int)
        A[j, i] = A[i, j]
    def integrand_L(x, i=i):
        return f_fun(x) * phis[i](x)
    L[i] = adaptive_simpson(integrand_L, a, b, eps=eps_int)

# ----------------------- Решение СЛАУ -----------------------
condA = cond(A)
c = solve(A, L)

print("Коэффициенты c_k:")
for name, val in zip(names, c):
    print(f"{name}: {val:.6e}")

print(f"Число обусловленности матрицы A (2-норма): {condA:.6e}")

# ----------------------- Расчёт решения на сетке -----------------------
m = 10
xs = np.linspace(a, b, m + 1)
u_vals = []
u_ex_vals = []

for x0 in xs:
    u_val = sum(c_i * phi_i(x0) for c_i, phi_i in zip(c, phis))
    u_vals.append(u_val)
    u_ex_vals.append(u_exact(x0))

df = pd.DataFrame({
    "x": xs,
    "u_ritz": u_vals,
    "u_exact": u_ex_vals,
    "abs_err": np.abs(np.array(u_vals) - np.array(u_ex_vals))
})

print("Результаты на узлах (11 точек):")
print(df.to_string(index=False))

# ----------------------- График -----------------------
plt.figure(figsize=(8, 4))
plt.plot(xs, u_ex_vals, label="u_exact")
plt.plot(xs, u_vals, marker='o', linestyle='--', label="u_ritz")
plt.xlabel("x")
plt.ylabel("u")
plt.title(f"Решение методом Ритца (n={n}), cond(A)={condA:.3e}")
plt.legend()
plt.grid(True)
plt.show()