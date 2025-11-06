import numpy as np
import math
import matplotlib.pyplot as plt
import pandas as pd

a, b = 0.0, 1.0
mu1, mu2 = 0.0, 0.0
N = 50

def k(x):
    return 1.0 + x

def q(x):
    return x

def u_exact(x):
    return math.sin(math.pi * x)

def f(x):
    return -math.pi * math.cos(math.pi * x) + (1 + x) * (math.pi**2) * math.sin(math.pi * x) + x * math.sin(math.pi * x)

# Сетка
h = (b - a) / N
x = np.linspace(a, b, N+1)

# Подготовка коэффициентов трёхдиагонной системы
A = np.zeros(N+1)   # при u_{i-1}
B = np.zeros(N+1)   # при u_i
C = np.zeros(N+1)   # при u_{i+1}
F = np.zeros(N+1)   # правая часть

def k_half_at(i):   # k_{i+1/2} при i - индекс левой точки отрезка
    return k(a + i*h + 0.5*h)

# Заполнение для внутренних узлов i = 1..N-1
for i in range(1, N):
    k_i_minus = k_half_at(i-1)   # k_{i-1/2}
    k_i_plus  = k_half_at(i)     # k_{i+1/2}
    A[i] = - k_i_minus / h**2
    C[i] = - k_i_plus  / h**2
    B[i] = (k_i_plus + k_i_minus) / h**2 + q(a + i*h)
    F[i] = f(a + i*h)

# Метод левой прогонки (прямой ход): u_i = xi_i * u_{i+1} + eta_i
xi = np.zeros(N+1)
eta = np.zeros(N+1)

# i = 1 (учитываем известное u0 = mu1)
i = 1
den = B[i]
if abs(den) < 1e-15:
    raise ZeroDivisionError("Деноминатор при i=1 близок к нулю.")
xi[i]  = - C[i] / den
eta[i] = (F[i] - A[i] * mu1) / den

# i = 2 .. N-1
for i in range(2, N):
    den = B[i] + A[i] * xi[i-1]
    if abs(den) < 1e-15:
        raise ZeroDivisionError(f"Деноминатор при i={i} близок к нулю.")
    xi[i]  = - C[i] / den
    eta[i] = (F[i] - A[i] * eta[i-1]) / den

# Обратный ход: известны u0=mu1, uN=mu2
u = np.zeros(N+1)
u[0] = mu1
u[N] = mu2

# восстановление u_{N-1}
u[N-1] = xi[N-1] * u[N] + eta[N-1]
# затем влево
for i in range(N-2, 0, -1):
    u[i] = xi[i] * u[i+1] + eta[i]

# Точное решение и погрешности
u_ex = np.array([u_exact(xx) for xx in x])
abs_err = np.abs(u - u_ex)
max_err = np.max(abs_err)

# Вывод результатов (часть таблицы)
df = pd.DataFrame({
    "x": x,
    "u_num": u,
    "u_exact": u_ex,
    "abs_err": abs_err
})
pd.set_option('display.float_format', lambda v: f"{v:.6e}")

print("Первые 15 узлов (x, u_num, u_exact, abs_err):")
print(df.head(15).to_string(index=False))

print(f"Параметры: a={a}, b={b}, N={N}, h={h:.5f}")
print(f"Max absolute error = {max_err:.6e}")

# График
plt.figure(figsize=(8,4))
plt.plot(x, u_ex, label="u_exact")
plt.plot(x, u, marker='o', linestyle='--', label="u_num")
plt.xlabel("x")
plt.ylabel("u")
plt.title(f"Численное vs точное решение (N={N}), max abs err = {max_err:.3e}")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Опционально: сохранить данные в CSV
df.to_csv("bvp_solution_table.csv", index=False)
print("Таблица сохранена в bvp_solution_table.csv.")