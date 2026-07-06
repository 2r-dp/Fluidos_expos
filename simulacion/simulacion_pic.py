#!/usr/bin/env python3
"""
Simulación de la Inestabilidad de Doble Haz (Two-Stream Instability)
Método Particle-in-Cell (PIC) Electrostático 1D con Animación en Vivo y GIF

Este script simula y anima la evolución en el espacio de fases (x-v) de los electrones
y la energía del campo eléctrico, mostrando la fase lineal, saturación (vórtices)
y mezcla en fase (phase mixing).
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# Asegurar que existan directorios de salida
os.makedirs("resultados", exist_ok=True)

# 1. PARÁMETROS FÍSICOS Y NUMÉRICOS
Np = 60000           # Número de partículas (suficiente para buena resolución y velocidad)
Ng = 64              # Número de celdas de la malla espacial
L = 2.0 * np.pi      # Longitud del dominio (k = 1.0)
dt = 0.1             # Paso de tiempo
Nt = 250             # Número de pasos de tiempo (t_max = 25)
vd = 1.0             # Velocidad de deriva (v_drift)
vth = 0.1            # Velocidad térmica (dispersión)
eps0 = 1.0           # Permisividad del vacío
q_over_m = -1.0      # Relación q/m de electrones
dx = L / Ng

# Carga de la macropartícula
qp = (L * eps0 * 1.0) / Np

# 2. INICIALIZACIÓN
np.random.seed(42)
xp = np.linspace(0.0, L, Np, endpoint=False)

# Dos haces simétricos (+vd y -vd) con dispersión térmica
vp = np.zeros(Np)
vp[:Np//2] = vd + vth * np.random.randn(Np//2)
vp[Np//2:] = -vd + vth * np.random.randn(Np//2)

# Perturbación espacial (modo sinusoidal 1)
k = 1.0
amplitude = 0.05
xp += amplitude * np.cos(k * xp)
xp = np.mod(xp, L)  # Periodicidad espacial

# Diagnósticos
tiempos = np.arange(Nt) * dt
energia_hist = np.zeros(Nt)

# 3. IMPLEMENTACIÓN DE FUNCIONES DEL MÉTODO PIC
def deposit_charge(xp, qp, Ng, L, dx):
    """Depósito de carga (Cloud-in-Cell, CIC)"""
    rho = np.zeros(Ng)
    for x in xp:
        i = int(np.floor(x / dx))
        frac = (x / dx) - i
        i_L = i % Ng
        i_R = (i + 1) % Ng
        rho[i_L] += qp * (1.0 - frac)
        rho[i_R] += qp * frac
    # Carga neta = electrones + iones de fondo neutralizadores
    return (rho / dx) - (Np * qp / L)

def solve_poisson(rho, Ng, dx):
    """Resuelve la ec. de Poisson en el espacio de Fourier"""
    rho_k = np.fft.fft(rho)
    k_vec = 2.0 * np.pi * np.fft.fftfreq(Ng, d=dx)
    E_k = np.zeros(Ng, dtype=complex)
    E_k[1:] = -1j * rho_k[1:] / (k_vec[1:] * eps0)
    E_k[0] = 0.0
    return np.real(np.fft.ifft(E_k))

def gather_field(xp, E, Ng, dx):
    """Interpola el campo E de la malla a las partículas (CIC)"""
    Ep = np.zeros(len(xp))
    for j, x in enumerate(xp):
        i = int(np.floor(x / dx))
        frac = (x / dx) - i
        i_L = i % Ng
        i_R = (i + 1) % Ng
        Ep[j] = E[i_L] * (1.0 - frac) + E[i_R] * frac
    return Ep

# 4. CICLO DE PRE-INICIALIZACIÓN (Leapfrog corrector de velocidad a t = -dt/2)
rho = deposit_charge(xp, qp, Ng, L, dx)
E = solve_poisson(rho, Ng, dx)
Ep = gather_field(xp, E, Ng, dx)
vp = vp - 0.5 * dt * q_over_m * Ep

# 5. ANIMACIÓN Y CONFIGURACIÓN GRÁFICA
# Estilo premium oscuro
plt.style.use('dark_background')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle("Simulación PIC: Inestabilidad de Doble Haz (Two-Stream Instability)", fontsize=16, fontweight='bold', color='#4ECDC4')

# Ejes 1: Espacio de Fases (x-v)
indices_graficar = np.random.choice(Np, size=12000, replace=False)
scat = ax1.scatter(xp[indices_graficar], vp[indices_graficar], s=0.3, c='#4ECDC4', alpha=0.6)
ax1.set_xlim(0, L)
ax1.set_ylim(-3.2, 3.2)
ax1.set_xlabel("Posición $x$ (normalizada)", fontsize=12)
ax1.set_ylabel("Velocidad $v$ (normalizada)", fontsize=12)
ax1.set_title("Espacio de Fases de los Electrones ($x, v$)", fontsize=13, color='white')
ax1.grid(True, linestyle='--', alpha=0.15)
ax1.set_facecolor('#111116')

# Ejes 2: Energía del Campo Eléctrico
linea_energia, = ax2.semilogy([], [], color='#FF6B6B', linewidth=2.5, label='Energía Electrostática $U_E$')
ax2.set_xlim(0, Nt * dt)
ax2.set_ylim(1e-6, 1.0)
ax2.set_xlabel("Tiempo $t$", fontsize=12)
ax2.set_ylabel("Energía $U_E(t)$", fontsize=12)
ax2.set_title("Evolución de la Energía del Campo Eléctrico", fontsize=13, color='white')
ax2.grid(True, which='both', linestyle='--', alpha=0.15)
ax2.set_facecolor('#111116')
ax2.legend(loc='upper left', frameon=False)

# Texto de información en vivo
info_text = ax1.text(0.02, 0.95, '', transform=ax1.transAxes, color='white', fontsize=10,
                     bbox=dict(boxstyle="round", facecolor='#1E1E24', alpha=0.7, edgecolor='none'))

def init():
    linea_energia.set_data([], [])
    info_text.set_text('')
    return scat, linea_energia, info_text

# Definir el bucle de actualización para la animación
state = {'xp': xp, 'vp': vp}

def update(frame):
    xp_curr = state['xp']
    vp_curr = state['vp']
    
    # Leapfrog
    xp_curr = xp_curr + vp_curr * dt
    xp_curr = np.mod(xp_curr, L)
    
    rho = deposit_charge(xp_curr, qp, Ng, L, dx)
    E = solve_poisson(rho, Ng, dx)
    Ep = gather_field(xp_curr, E, Ng, dx)
    
    vp_curr = vp_curr + q_over_m * Ep * dt
    
    # Guardar estado para el próximo paso
    state['xp'] = xp_curr
    state['vp'] = vp_curr
    
    # Diagnóstico de energía
    U_E = 0.5 * eps0 * np.sum(E**2) * dx
    energia_hist[frame] = U_E
    
    # Actualizar gráficos
    scat.set_offsets(np.column_stack((xp_curr[indices_graficar], vp_curr[indices_graficar])))
    
    t_curr = frame * dt
    linea_energia.set_data(tiempos[:frame+1], energia_hist[:frame+1])
    
    # Identificar fase actual para el texto informativo
    if t_curr < 6.0:
        fase = "Crecimiento Lineal (Perturbación exponencial)"
    elif t_curr < 13.0:
        fase = "Saturación No Lineal (Atrapamiento y formación de vórtices)"
    else:
        fase = "Mezcla en Fase / Phase-Mixing (Turbulencia y disipación)"
        
    info_text.set_text(f"Paso: {frame}/{Nt}\nTiempo: {t_curr:.1f}\nFase: {fase}")
    
    # Cambiar de color el espacio de fases dinámicamente según la fase
    if t_curr < 6.0:
        scat.set_color('#4ECDC4')  # Turquesa
    elif t_curr < 13.0:
        scat.set_color('#FFE66D')  # Amarillo (saturación)
    else:
        scat.set_color('#FF6B6B')  # Coral (mezcla)
        
    return scat, linea_energia, info_text

print("Generando animación. Esto puede tomar alrededor de 30-45 segundos...")
ani = FuncAnimation(fig, update, frames=Nt, init_func=init, blit=True, interval=50)

# Guardar la animación como GIF en la carpeta resultados
gif_path = "resultados/inestabilidad_doble_haz.gif"
writer = PillowWriter(fps=20)
ani.save(gif_path, writer=writer)
plt.close()

print(f"¡Animación guardada con éxito en: {gif_path}!")

# Generar un gráfico estático con los resultados finales de energía
plt.figure(figsize=(10, 6))
plt.semilogy(tiempos, energia_hist, color='#FF6B6B', linewidth=2.5, label='Energía de campo $U_E$')
plt.axvline(x=6.0, color='#FFE66D', linestyle='--', alpha=0.8, label='Inicio de saturación')
plt.axvline(x=13.0, color='#4ECDC4', linestyle='--', alpha=0.8, label='Inicio de phase-mixing')
plt.title("Energía Electrostática a lo largo del tiempo", fontsize=14, fontweight='bold', color='#4ECDC4')
plt.xlabel("Tiempo $t$", fontsize=12)
plt.ylabel("Energía $U_E$", fontsize=12)
plt.grid(True, which='both', linestyle=':', alpha=0.2)
plt.legend(frameon=False)
plt.savefig("resultados/evolucion_energia_final.png", dpi=200)
plt.close()
print("Gráfico estático guardado en: resultados/evolucion_energia_final.png")
