import numpy as np
import math
import matplotlib.pyplot as plt
import pandas as pd

a, b = 0.0, 1.0
N = 50
h = (b - a) / N

# Модельные функции
def k(x):
    return 1.0 + x

def q(x):
    return x

def u_exact(x):
    return math.sin(math.pi * x)

def f(x):
    return -math.pi * math.cos(math.pi * x) + (1 + x) * (math.pi**2) * math.sin(math.pi * x) + x * math.sin(math.pi * x)

# Параметры граничных условий (Robbin слева, Dirichlet справа)
beta1 = 1.0                   # β1
# Для согласованности возьмём mu1, mu2 из точного решения:
mu2 = u_exact(b)
# mu1 = -k(a) u'(a) + beta1 * u(a)
mu1 = -k(a) * (math.pi * math.cos(math.pi * a)) + beta1 * u_exact(a)

print("Параметры граничных условий: beta1 =", beta1)
print("mu1 (Левая гран.) =", mu1, "; mu2 (Правая гран.) =", mu2)

# Сетка
x = np.linspace(a, b, N+1)

# Массивы коэффициентов (индексы 0..N)
A = np.zeros(N+1)   # при u_{i-1}
B = np.zeros(N+1)   # при u_i
C = np.zeros(N+1)   # при u_{i+1}
F = np.zeros(N+1)   # правая часть

# вспомогательная функция k_{i+1/2}
def k_half(i):   # i - индекс левой точки: возвращает k(x_i + h/2)
    xi = a + i*h
    return k(xi + 0.5*h)

# Внутренние узлы i = 1..N-1 (стандартная схема)
for i in range(1, N):
    k_i_minus = k_half(i-1)   # k_{i-1/2}
    k_i_plus  = k_half(i)     # k_{i+1/2}
    A[i] = - k_i_minus / h**2
    C[i] = - k_i_plus  / h**2
    B[i] = (k_i_plus + k_i_minus) / h**2 + q(a + i*h)
    F[i] = f(a + i*h)

# Левая граничная ячейка (i = 0): аппроксимация через поток
# Уравнение (из вывода выше):
# -k_{1/2}/h^2*(u1 - u0) + (beta1*u0 - mu1)/h + q0*u0 = f0
k12 = k_half(0)
q0 = q(a)
B[0] = k12 / h**2 + beta1 / h + q0
C[0] = - k12 / h**2
A[0] = 0.0
F[0] = f(a) + mu1 / h   # правая часть включает + mu1/h

# Правая граничная точка u_N = mu2 (известна) => в уравнениях для i=N-1 учитываем uN известную
# У нас массив коэффициентов задан для i=1..N-1; для i=N мы не формируем уравнение (u_N задан)
A[N] = 0.0; B[N] = 1.0; C[N] = 0.0; F[N] = mu2

# Теперь решаем трёхдиагонную систему методом левой прогонки
# Представляем u_i = xi_i * u_{i+1} + eta_i, i=0..N-1

xi = np.zeros(N+1)
eta = np.zeros(N+1)

# Начальный шаг: i = 0 (здесь уравнение содержит u0 и u1)
i = 0
den = B[i]
if abs(den) < 1e-15:
    raise ZeroDivisionError("Деноминатор на шаге i=0 близок к нулю.")
xi[i] = - C[i] / den
eta[i] = F[i] / den

# Прямой ход: i = 1 .. N-1
for i in range(1, N):
    den = B[i] + A[i] * xi[i-1]
    if abs(den) < 1e-15:
        raise ZeroDivisionError(f"Деноминатор при i={i} близок к нулю.")
    xi[i]  = - C[i] / den
    eta[i] = (F[i] - A[i] * eta[i-1]) / den

# Обратный ход: восстановим решение, зная u_N = mu2
u = np.zeros(N+1)
u[N] = mu2
# u_{N-1}
u[N-1] = xi[N-1] * u[N] + eta[N-1]
for i in range(N-2, -1, -1):
    u[i] = xi[i] * u[i+1] + eta[i]

# Точное решение и погрешности
u_ex = np.array([u_exact(xx) for xx in x])
abs_err = np.abs(u - u_ex)
max_err = np.max(abs_err)

# Вывод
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
plt.title(f"Решение с Робином слева (N={N}), max abs err = {max_err:.3e}")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Сохранение таблицы (опционально)
df.to_csv("bvp_robin_solution.csv", index=False)
print("Таблица сохранена в 'bvp_robin_solution.csv'.")