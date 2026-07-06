#!/usr/bin/env bash
# Script para configurar el entorno virtual de Python y correr la simulación

# Detener en caso de error
set -e

# Cambiar a la carpeta del script para consistencia en rutas relativas
cd "$(dirname "$0")"

echo -e "\e[1;36m=== CONFIGURANDO ENTORNO VIRTUAL PARA LA SIMULACIÓN ===\e[0m"

if [ ! -d "venv" ]; then
    echo -e "\e[33mCreando entorno virtual (venv) en './venv'...\e[0m"
    python3 -m venv venv
else
    echo -e "\e[32mEl entorno virtual 'venv' ya existe.\e[0m"
fi

echo -e "\e[33mActivando entorno virtual...\e[0m"
source venv/bin/activate

echo -e "\e[33mInstalando dependencias necesarias (numpy, matplotlib, pillow)...\e[0m"
pip install --upgrade pip
pip install numpy matplotlib pillow

# Hacer ejecutable el script de python por si acaso
chmod +x simulacion_pic.py

echo -e "\e[1;36m=== INICIANDO SIMULACIÓN Y GENERANDO ANIMACIÓN ===\e[0m"
python3 simulacion_pic.py

echo -e "\e[1;32m=== PROCESO COMPLETADO CON ÉXITO ===\e[0m"
echo -e "Los archivos de salida se encuentran en la carpeta \e[35m'simulacion/resultados/'\e[0m:"
echo -e "  - \e[34minestabilidad_doble_haz.gif\e[0m (Animación completa en GIF de la simulación)"
echo -e "  - \e[34mevolucion_energia_final.png\e[0m (Gráfico de evolución temporal de la energía)"
