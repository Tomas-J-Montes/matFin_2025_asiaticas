import numpy as np

# Semilla para reproducibilidad
np.random.seed(42)

def opcion_asiatica_hull_white(
    S0, K, r, sigma, T, steps=40, 
    tipo_de_opcion='call', ejercer='europea', M=4
):
    """
    
    Parameters
    ----------
    S0 : float
        Precio inicial del activo subyacente
    K : float
        Strike
    r : float
        Tasa de interés libre de riesgo (anual, continua)
    sigma : float
        Volatilidad (anual)
    T : float
        Tiempo hasta madurez (años)
    steps : int
        Numero de pasos en el arbol
    tipo_de_opcion : str
        'call' o 'put'
    ejercer : str
        'europea' o 'americana'
    M : int
        Numero de representativos de promedios en cada nodo
    
    Returns
    -------
    float
        Precio de la opción asiática
    """
    
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp(r * dt) - d) / (u - d)
    disc = np.exp(-r * dt)
    
    # Crear arbol de precios
    S = np.zeros((steps + 1, steps + 1))
    for i in range(steps + 1):
        for j in range(i + 1):
            S[i, j] = S0 * (u ** j) * (d ** (i - j))
    

    A_min = np.zeros_like(S)
    A_max = np.zeros_like(S)

    # Caso Base
    A_min[0, 0] = A_max[0, 0] = S0

    # Inducción hacia adelante para min/max promedios
    for i in range(1, steps + 1):
        for j in range(i + 1):
            S_ij = S[i, j]
            candidates_min = []
            candidates_max = []

            # Parent: came from DOWN (i-1, j)
            if j <= i - 1:
                candidates_min.append((i * A_min[i - 1, j] + S_ij) / (i + 1))
                candidates_max.append((i * A_max[i - 1, j] + S_ij) / (i + 1))

            # Parent: came from UP (i-1, j-1)
            if j - 1 >= 0:
                candidates_min.append((i * A_min[i - 1, j - 1] + S_ij) / (i + 1))
                candidates_max.append((i * A_max[i - 1, j - 1] + S_ij) / (i + 1))

            A_min[i, j] = np.min(candidates_min)
            A_max[i, j] = np.max(candidates_max)

    # Crear grilla de promedios
    A_grid = [[None for j in range(i + 1)] for i in range(steps + 1)]

    
    A_grid[0][0] = np.array([float(S0)])
    for i in range(1, steps + 1):
        for j in range(i + 1):
            A_grid[i][j] = np.linspace(A_min[i, j], A_max[i, j], M)
        
    
    # Inicializar matriz de valores de la opción
    V = [[None for j in range(i + 1)] for i in range(steps + 1)]

    for j in range(steps + 1):
        A_vals = A_grid[steps][j]
        if tipo_de_opcion == "call":
            V[steps][j] = np.maximum(A_vals - K, 0)
        else:
            V[steps][j] = np.maximum(K - A_vals, 0)
               
    # Initialize V arrays for all nodes (same shape as A_grid)
    for i in range(steps):
        for j in range(i + 1):
            V[i][j] = np.zeros_like(A_grid[i][j])

        
    # Backward induction
    for i in range(steps - 1, -1, -1):
        for j in range(i + 1):
            Su, Sd = S[i + 1, j + 1], S[i + 1, j]
            for k, A in enumerate(A_grid[i][j]):
                
                # New averages if move up or down
                Au = (A * (i + 1) + Su) / (i + 2)
                Ad = (A * (i + 1) + Sd) / (i + 2)
                
                # Interpolate value in next step
                def interp(x, x_grid, y_vals):
                    if x <= x_grid[0]:
                        return y_vals[0]
                    if x >= x_grid[-1]:
                        return y_vals[-1]
                    idx = np.searchsorted(x_grid, x) - 1
                    x0, x1 = x_grid[idx], x_grid[idx + 1]
                    y0, y1 = y_vals[idx], y_vals[idx + 1]
                    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
                
                Vu = interp(Au, A_grid[i + 1][j + 1], V[i + 1][j + 1])
                Vd = interp(Ad, A_grid[i + 1][j], V[i + 1][j])
                
                cont_value = disc * (p * Vu + (1 - p) * Vd)
                
                if ejercer == 'americana':
                    intrinsic = max(A - K, 0) if tipo_de_opcion == 'call' else max(K - A, 0)
                    V[i][j][k] = max(cont_value, intrinsic)
                else:
                    V[i][j][k] = cont_value
                    
    return float(V[0][0][0])

def opcion_asiatica_montecarlo(
    S0=50, K=50, r=0.1, sigma=0.4, T=1.0,
    q=0.0, steps=60, n_caminos=10_000, tipo_de_opcion='call'
):
    dt = T / steps
    disc = np.exp(-r * T)
    payoffs = np.zeros(n_caminos)
    

    for camino in range(n_caminos):
        S = S0
        S_sum = 0.0
        for _ in range(steps):
            Z = np.random.standard_normal()
            S *= np.exp((r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z)
            S_sum += S
        S_avg = S_sum / steps
        if tipo_de_opcion == 'call':
            payoffs[camino] = max(S_avg - K, 0)
        else:
            payoffs[camino] = max(K - S_avg, 0)
       
    # Precio estimado
    precio = disc * np.mean(payoffs)

    # Desviación estándar muestral (de los payoffs)
    std_payoffs = np.std(payoffs, ddof=1)

    # Error estándar del precio estimado
    se = disc * std_payoffs / np.sqrt(n_caminos)

    # Intervalo de confianza
    z = 1.96 # para 95%
    ic_lower = precio - z * se
    ic_upper = precio + z * se

    return precio, se, (ic_lower, ic_upper)


import time
import matplotlib.pyplot as plt

# ======= Parámetros comunes =======
S0, K, r, sigma, T = 50, 50, 0.1, 0.4, 1.0

# ======= Evaluar Monte Carlo =======
steps_mc = 60
N = [10000, 100000]

t_mc = []
V_MC, error_std, IC = [], [], []

for n in N:
    t0 = time.time()
    V, err, ic = opcion_asiatica_montecarlo(S0, K, r, sigma, T, steps=steps_mc, n_caminos=n)
    t_mc.append(time.time() - t0)
    V_MC.append(V)
    error_std.append(err)
    IC.append(ic)


# ======= Evaluar Hull–White =======

steps_list = [10, 20, 40, 60, 100, 150]

errors_10k = []
errors_100k = []
times = []
prices = []
times_mc = []
prices_mc = []

for steps in steps_list:
    t0 = time.time()
    price_hw = opcion_asiatica_hull_white(S0, K, r, sigma, T, steps=steps, M=steps*2)
    times.append(time.time() - t0)
    prices.append(price_hw)
    errors_10k.append(abs(price_hw - V_MC[0]) / V_MC[0] * 100)
    errors_100k.append(abs(price_hw - V_MC[1]) / V_MC[1] * 100)
    

# ======= Graficar resultados =======    

# Convergencia de precios

plt.figure(figsize=(7,4))
plt.plot(steps_list, prices[:len(steps_list)], 'o-', label='Hull–White')
plt.axhline(y=V_MC[0], color='r', linestyle='--', label='Monte Carlo')
plt.fill_between(steps_list, 
                 V_MC[0]-error_std[0], 
                 V_MC[0]+error_std[0], 
                 color='r', alpha=0.2, label='IC 95% MC')
plt.xlabel('Steps (árbol Hull–White)')
plt.ylabel('Precio de la opción asiática')
plt.title('Convergencia de Hull–White vs Monte Carlo N = 10000')
plt.ylim(bottom=V_MC[0]-error_std[0]*3, top=V_MC[0]+error_std[0]*3)
plt.grid(True)
plt.legend()

plt.figure(figsize=(7,4))
plt.plot(steps_list, prices[:len(steps_list)], 'o-', label='Hull–White')
plt.axhline(y=V_MC[1], color='r', linestyle='--', label='Monte Carlo')
plt.fill_between(steps_list, 
                 V_MC[1]-error_std[1], 
                 V_MC[1]+error_std[1], 
                 color='r', alpha=0.2, label='IC 95% MC')
plt.xlabel('Steps (árbol Hull–White)')
plt.ylabel('Precio de la opción asiática')
plt.title('Convergencia de Hull–White vs Monte Carlo N = 100000')
plt.ylim(bottom=V_MC[1]-error_std[1]*3, top=V_MC[1]+error_std[1]*3)
plt.grid(True)
plt.legend()

# Errores relativos

plt.figure(figsize=(7,4))
plt.plot(steps_list, errors_10k, 'o-', color='red', label='Error relativo (%)')
plt.xlabel('Steps (árbol Hull–White)')
plt.ylabel('Error (%)')
plt.title('Error relativo de Hull–White vs Monte Carlo N = 10000')
plt.grid(True)
plt.legend()

plt.figure(figsize=(7,4))
plt.plot(steps_list, errors_100k, 'o-', color='green', label='Error relativo (%)')
plt.xlabel('Steps (árbol Hull–White)')
plt.ylabel('Error (%)')
plt.title('Error relativo de Hull–White vs Monte Carlo N = 100000')
plt.grid(True)
plt.legend()

# Graficar tiempos de computo

plt.figure(figsize=(7,4))
plt.plot(steps_list, times, 'o-', color='orange', label='Tiempo (s)')
plt.axhline(y=t_mc[0], color='r', linestyle='--', label='Tiempo Monte Carlo N=10000')
plt.axhline(y=t_mc[1], color='g', linestyle='--', label='Tiempo Monte Carlo N=100000')
plt.xlabel('Steps (árbol Hull–White)')
plt.ylabel('Tiempo (s)')
plt.title('Costo computacional de Hull–White')
plt.grid(True)
plt.legend()
plt.show()
