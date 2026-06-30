import os
import subprocess
import glob
import sys

def check_figures():
    required_figures = [
        "figuras/0_estado_inicial.png",
        "figuras/1_fase_lineal.png",
        "figuras/2_saturacion.png",
        "figuras/3_phase_mixing.png",
        "figuras/4_evolucion_energia.png"
    ]
    missing = [fig for fig in required_figures if not os.path.exists(fig)]
    if missing:
        print(f"Figuras faltantes: {missing}. Ejecutando simulacion_cinetica.py...")
        result = subprocess.run([sys.executable, "simulacion_cinetica.py"], capture_output=False)
        if result.returncode != 0:
            print("Error al ejecutar la simulación.")
            return False
    else:
        print("Todas las figuras de la simulación ya existen.")
    return True

def compile_latex(filename):
    name = os.path.splitext(filename)[0]
    print(f"\nCompilando {filename} (Paso 1 de 2)...")
    # Correr pdflatex
    res1 = subprocess.run(["pdflatex", "-interaction=nonstopmode", filename], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    print(f"Compilando {filename} (Paso 2 de 2 para resolver referencias)...")
    res2 = subprocess.run(["pdflatex", "-interaction=nonstopmode", filename], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    if res2.returncode == 0:
        print(f"¡{name}.pdf generado con éxito!")
        return True
    else:
        print(f"Error de compilación en {filename}. Revisa los logs de LaTeX.")
        return False

def clean_auxiliary_files():
    print("\nLimpiando archivos auxiliares de LaTeX...")
    extensions = [".aux", ".log", ".nav", ".out", ".snm", ".toc", ".vrb", ".synctex.gz"]
    for ext in extensions:
        for f in glob.glob(f"*{ext}"):
            try:
                os.remove(f)
                print(f"Eliminado: {f}")
            except OSError as e:
                print(f"No se pudo eliminar {f}: {e}")

if __name__ == "__main__":
    print("=== PIPELINE DE PREPARACIÓN DE LA EXPOSICIÓN ===")
    
    if not check_figures():
        sys.exit(1)
        
    success_apuntes = compile_latex("apuntes_cinetica.tex")
    success_presentacion = compile_latex("presentacion_cinetica.tex")
    
    clean_auxiliary_files()
    
    if success_apuntes and success_presentacion:
        print("\n=== PIPELINE COMPLETADO CON ÉXITO ===")
        print("Archivos generados:")
        print("  - apuntes_cinetica.pdf (Apuntes de clase)")
        print("  - presentacion_cinetica.pdf (Láminas Beamer)")
        print("  - simulacion_cinetica.py (Código de simulación)")
        print("  - figuras/ (Carpeta con gráficos de diagnóstico)")
    else:
        print("\n=== PIPELINE FINALIZADO CON ERRORES ===")
        sys.exit(1)
