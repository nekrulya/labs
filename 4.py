import numpy as np
import math
from numpy.linalg import solve, cond
import pandas as pd
import matplotlib.pyplot as plt

# -------------------- Исходные данные --------------------
a, b = 0.0, 1.0      # границы области
mu1, mu2 = 0.0, 0.0  # граничные условия u(a), u(b)
N = 10               # число элементов (отрезок [a,b] разбиваем на N частей)
h = (b - a) / N      # шаг сетки

# Коэффициенты уравнения
k_fun = lambda x: 1.0 + x       # k(x)
q_fun = lambda x: x             # q(x)

# Модельное (точное) решение, из предыдущего задания
u_exact = lambda x: math.sin(math.pi * x)

# Правая часть f(x), полученная под подстановке точного решения в уравнение
f_fun = lambda x: -math.pi * math.cos(math.pi * x) + (1 + x) * (math.pi**2) * math.sin(math.pi * x) + x * math.sin(math.pi * x)

# -------------------- Построение сетки --------------------
xs = np.linspace(a, b, N + 1)   # координаты узлов сетки (N+1 узел)

# -------------------- Квадратурная формула Гаусса (3 точки) --------------------
# Узлы и веса на [-1, 1] для интегрирования с высокой точностью
gp = np.array([-math.sqrt(3/5), 0.0,  math.sqrt(3/5)])  # точки
gw = np.array([5/9, 8/9, 5/9])                          # веса

# Функция для перехода от локальной координаты xi ∈ [-1,1] к глобальной x ∈ [xL,xR]
def map_to_elem(xL, xR, xi):
    return 0.5*(xR - xL)*xi + 0.5*(xR + xL)

# -------------------- Локальные матрицы элемента --------------------
def local_element_matrices(xL, xR):
    """
    Вычисляет локальные матрицы элемента:
      Ke — локальная матрица жесткости (2x2)
      Fe — локальный вектор правой части (2)
    для кусочно-линейных базисных функций на элементе [xL, xR].
    """
    Ke = np.zeros((2,2))
    Fe = np.zeros(2)
    # производные базисных функций постоянны на элементе
    dphi = np.array([-1.0/h, 1.0/h])
    # Численное интегрирование по элементу с 3-точечной квадратурой Гаусса
    for (xi, wi) in zip(gp, gw):
        xg = map_to_elem(xL, xR, xi)   # глобальная координата точки интегрирования
        kx = k_fun(xg)
        qx = q_fun(xg)
        fg = f_fun(xg)
        # значения базисных функций в точке xg
        phiL = (xR - xg) / h
        phiR = (xg - xL) / h
        phi = np.array([phiL, phiR])
        # добавляем вклад в локальную матрицу жесткости
        Ke += wi * ( kx * np.outer(dphi, dphi) + qx * np.outer(phi, phi) ) * ( (xR - xL) / 2.0 )
        # добавляем вклад в локальный вектор правой части
        Fe += wi * fg * phi * ( (xR - xL) / 2.0 )
    return Ke, Fe

# -------------------- Сборка глобальной системы --------------------
ndofs = N + 1                     # всего узлов
free_idx = np.arange(1, ndofs-1)  # внутренние узлы (без граничных)
n_free = len(free_idx)

A = np.zeros((n_free, n_free))  # глобальная матрица жёсткости
L = np.zeros(n_free)            # глобальный вектор правой части

# Цикл по элементам сетки
for e in range(N):
    i = e  # левый узел элемента
    xL = xs[i]
    xR = xs[i+1]
    # вычисляем локальные матрицы элемента
    Ke, Fe = local_element_matrices(xL, xR)
    # локальные индексы в глобальные
    loc2glob = [i, i+1]
    # добавляем вклад от матрицы Ke
    for a_loc in range(2):
        Ig = loc2glob[a_loc]
        for b_loc in range(2):
            Jg = loc2glob[b_loc]
            val = Ke[a_loc, b_loc]
            # если обе степени свободы внутренние
            if 0 < Ig < N and 0 < Jg < N:
                A[Ig-1, Jg-1] += val
            # если один узел граничный, добавляем вклад в правую часть
            elif 0 < Ig < N and not (0 < Jg < N):
                u_dir = mu1 if Jg == 0 else mu2
                L[Ig-1] -= val * u_dir
    # добавляем вклад от вектора Fe
    for a_loc in range(2):
        Ig = loc2glob[a_loc]
        if 0 < Ig < N:
            L[Ig-1] += Fe[a_loc]

# -------------------- Решение системы --------------------
# Число обусловленности матрицы (по 2-норме)
condA = cond(A)

# Решаем систему A * u_free = L
u_free = solve(A, L)

# Восстанавливаем полное решение (с учётом граничных значений)
u = np.zeros(ndofs)
u[0] = mu1
u[-1] = mu2
for idx, val in enumerate(u_free, start=1):
    u[idx] = val

# -------------------- Сравнение с точным решением --------------------
u_ex = np.array([u_exact(x) for x in xs])
abs_err = np.abs(u - u_ex)
max_err = np.max(abs_err)

# -------------------- Вывод результатов --------------------
pd.set_option('display.float_format', lambda v: f"{v:.6e}")
df = pd.DataFrame({
    'x': xs,
    'u_fem': u,
    'u_exact': u_ex,
    'abs_err': abs_err
})

print("Размерность матрицы A:", A.shape)
print("Число обусловленности (2-норма):", condA)
print("\nРешение в узлах (N = {} элементов, {} узлов):".format(N, ndofs))
print(df.to_string(index=False))
print("\nМаксимальная абсолютная погрешность:", max_err)

# -------------------- График решения --------------------
plt.figure(figsize=(8,4))
plt.plot(xs, u_ex, label='Точное решение u(x)')
plt.plot(xs, u, 'o--', label='Вариационно-разностное решение (FEM)')
plt.xlabel('x')
plt.ylabel('u')
plt.title(f'Вариационно-разностный метод, N={N}, cond(A)={condA:.3e}')
plt.legend()
plt.grid(True)
plt.show()