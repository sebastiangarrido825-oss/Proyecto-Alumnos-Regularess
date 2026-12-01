"""Comando único reproducible: descarga, limpia, analiza, modela, genera reportes y ejecuta pruebas."""
import subprocess
import sys
import time
from src.descarga import descargar_faltantes
from src.ejecucion import obtener, preparar
from src.analisis import eda
from src.modelado import modelar

if __name__ == '__main__':
    t0 = time.time()
    descargar_faltantes()
    obtener()
    preparar()
    eda()
    modelar()
    subprocess.run([sys.executable, '-m', 'pytest', '-v'], check=True)
    print(f'Ejecución completa exitosa en {time.time() - t0:.1f} segundos.')
