"""
Simulación de la Inestabilidad de Doble Haz (Two-Stream Instability)
Método Particle-in-Cell (PIC) Electrostático 1D

Este código sirve como herramienta informática ilustrativa para la exposición
de la "Descripción cinética de los plasmas". Muestra la transición entre la teoría
cinética (función de distribución en el espacio de fases x-v) y los modelos de fluidos.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

# Crear directorio para guardar las figuras si no existe
os.makedirs("figuras", exist_ok=True)

# 1. PARÁMETROS FÍSICOS Y NUMÉRICOS
Np = 100000          # Número total de partículas (electrones)
Ng = 64              # Número de celdas en la malla espacial
L = 2.0 * np.pi      # Longitud del dominio periódico (k_1 = 2*pi/L = 1.0)
dt = 0.1             # Paso de tiempo
Nt = 300             # Número de pasos de tiempo (t_max = 30)
vd = 1.0             # Velocidad de deriva de los haces (v_drift)
vth = 0.1            # Velocidad térmica (dispersión de velocidad)
eps0 = 1.0           # Permisividad del vacío (unidades normalizadas)
q_over_m = -1.0      # Relación carga/masa del electrón
dx = L / Ng          # Espaciado de malla

# Carga de cada partícula para mantener la densidad promedio n0 = 1
# La densidad de iones de fondo es inmóvil y neutraliza exactamente la carga de los electrones.
qp = (L * eps0 * 1.0) / Np 

# 2. INICIALIZACIÓN DE PARTÍCULAS (Haces simétricos)
np.random.seed(42)
xp = np.linspace(0.0, L, Np, endpoint=False) # Distribución espacial uniforme

# Mitad de partículas hacia la derecha (+vd), mitad hacia la izquierda (-vd)
vp = np.zeros(Np)
vp[:Np//2] = vd + vth * np.random.randn(Np//2)
vp[Np//2:] = -vd + vth * np.random.randn(Np//2)

# Perturbación espacial para sembrar la inestabilidad (Modo m=1)
m = 1
k = m * 2.0 * np.pi / L
amplitude = 0.05
xp += amplitude * np.cos(k * xp)

# Asegurar condiciones de frontera periódicas en la posición inicial
xp = np.mod(xp, L)

# Variables para almacenar diagnósticos
tiempos = np.arange(Nt) * dt
energia_electrostica = np.zeros(Nt)

# Snapshots que queremos guardar en PNG para las láminas
snapshots = {
    0: "figuras/0_estado_inicial.png",
    70: "figuras/1_fase_lineal.png",
    140: "figuras/2_saturacion.png",
    250: "figuras/3_phase_mixing.png"
}

# 3. FUNCIONES DEL CICLO PIC
def deposit_charge(xp, qp, Ng, L, dx):
    """
    Depósito de carga en la malla mediante interpolación lineal (Cloud-in-Cell, CIC).
    """
    rho = np.zeros(Ng)
    for x in xp:
        # Encontrar celda izquierda y peso de interpolación
        i = int(np.floor(x / dx))
        frac = (x / dx) - i
        
        # Periodicidad en la malla
        i_L = i % Ng
        i_R = (i + 1) % Ng
        
        rho[i_L] += qp * (1.0 - frac)
        rho[i_R] += qp * frac
        
    # Restar el fondo de iones inmóviles neutrales
    # Densidad de carga total = rho_electrones + rho_iones
    rho = rho / dx - (Np * qp / L)
    return rho

def solve_poisson(rho, Ng, dx):
    """
    Resuelve la ecuación de Poisson 1D en el espacio de Fourier:
    dE/dx = rho / eps0  =>  i*k * E_k = rho_k / eps0
    """
    rho_k = np.fft.fft(rho)
    k_vec = 2.0 * np.pi * np.fft.fftfreq(Ng, d=dx)
    
    # Evitar división por cero en el modo DC (k=0)
    E_k = np.zeros(Ng, dtype=complex)
    E_k[1:] = -1j * rho_k[1:] / (k_vec[1:] * eps0)
    E_k[0] = 0.0
    
    E = np.real(np.fft.ifft(E_k))
    return E

def gather_field(xp, E, Ng, dx):
    """
    Interpolación lineal del campo eléctrico de la malla a las posiciones de las partículas.
    """
    Ep = np.zeros(len(xp))
    for j, x in enumerate(xp):
        i = int(np.floor(x / dx))
        frac = (x / dx) - i
        
        i_L = i % Ng
        i_R = (i + 1) % Ng
        
        Ep[j] = E[i_L] * (1.0 - frac) + E[i_R] * frac
    return Ep

# 4. BUCLE PRINCIPAL DE LA SIMULACIÓN
print("Iniciando simulación PIC...")

# Primer paso de velocidad desplazado hacia atrás en dt/2 (para el algoritmo Leapfrog)
# v^{n-1/2} = v^0 - 0.5 * dt * (q/m) * E(x^0)
rho = deposit_charge(xp, qp, Ng, L, dx)
E = solve_poisson(rho, Ng, dx)
Ep = gather_field(xp, E, Ng, dx)
vp = vp - 0.5 * dt * q_over_m * Ep

for step in range(Nt):
    t = step * dt
    
    # Leapfrog: Actualizar posiciones
    # x^{n+1} = x^n + v^{n+1/2} * dt
    xp = xp + vp * dt
    xp = np.mod(xp, L) # Fronteras periódicas
    
    # Calcular densidad de carga y campo eléctrico en t^{n+1}
    rho = deposit_charge(xp, qp, Ng, L, dx)
    E = solve_poisson(rho, Ng, dx)
    Ep = gather_field(xp, E, Ng, dx)
    
    # Leapfrog: Actualizar velocidades
    # v^{n+3/2} = v^{n+1/2} + (q/m) * E(x^{n+1}) * dt
    vp = vp + q_over_m * Ep * dt
    
    # Medir energía electrostática: U_E = 0.5 * eps0 * \int E^2 dx
    energia_electrostica[step] = 0.5 * eps0 * np.sum(E**2) * dx
    
    # Guardar snapshots
    if step in snapshots:
        plt.figure(figsize=(8, 6))
        # Graficar solo una fracción de partículas en el espacio de fases para no saturar la imagen
        indices_graficar = np.random.choice(Np, size=15000, replace=False)
        plt.scatter(xp[indices_graficar], vp[indices_graficar], s=0.2, c='cyan', alpha=0.5)
        
        plt.xlim(0, L)
        plt.ylim(-3.5, 3.5)
        plt.title(f"Espacio de Fases: $t = {t:.1f}$", fontsize=14, color='white')
        plt.xlabel("Posición $x$", fontsize=12, color='white')
        plt.ylabel("Velocidad $v$", fontsize=12, color='white')
        
        # Estética de fondo oscuro y premium
        plt.gca().set_facecolor('#1e1e24')
        plt.gcf().set_facecolor('#0f0f12')
        plt.tick_params(colors='white')
        plt.grid(True, linestyle='--', alpha=0.2)
        
        plt.savefig(snapshots[step], dpi=150, facecolor='#0f0f12', edgecolor='none')
        plt.close()
        print(f"Snapshot guardado: {snapshots[step]} (t={t:.1f})")

# 5. DIAGNÓSTICO FINAL: EVOLUCIÓN DE LA ENERGÍA
plt.figure(figsize=(8, 5))
plt.semilogy(tiempos, energia_electrostica, color='#ff7f0e', linewidth=2, label='Energía Electrostática $U_E$')
plt.title("Evolución de la Energía Electrostática ($U_E$)", fontsize=14, color='white')
plt.xlabel("Tiempo $t$", fontsize=12, color='white')
plt.ylabel("Energía $U_E(t)$ (escala logarítmica)", fontsize=12, color='white')

# Mostrar las tres fases: Lineal, Saturación, Phase-mixing
plt.axvline(x=7.0, color='gray', linestyle=':', alpha=0.7)
plt.axvline(x=14.0, color='gray', linestyle=':', alpha=0.7)
plt.text(2.0, 1e-4, 'Crecimiento\nLineal', color='#cccccc', fontsize=10)
plt.text(8.5, 1e-4, 'Saturación\n(Atrapamiento)', color='#cccccc', fontsize=10)
plt.text(17.0, 1e-4, 'Mezcla en Fase\n(Turbulencia)', color='#cccccc', fontsize=10)

plt.gca().set_facecolor('#1e1e24')
plt.gcf().set_facecolor('#0f0f12')
plt.tick_params(colors='white')
plt.grid(True, which='both', linestyle='--', alpha=0.2)
plt.legend(facecolor='#1e1e24', edgecolor='none', labelcolor='white')

energia_path = "figuras/4_evolucion_energia.png"
plt.savefig(energia_path, dpi=150, facecolor='#0f0f12', edgecolor='none')
plt.close()
print(f"Gráfico de energía guardado en: {energia_path}")

print("Simulación PIC finalizada con éxito.")
