# Sistema de Alerta Temprana de Riesgo de No Promoción Escolar (MINEDUC 2023–2025)
**Universidad Técnica Federico Santa María (USM) · EIN146A25 Taller de Ciencia de Datos · Semestre 2026-2**  
**Equipo:** Sebastián Garrido y Benjamín Enríquez · **Fecha:** 01/12/2026  
**Repositorio:** https://github.com/sebastiangarrido825-oss/Proyecto-Alumnos-Regularess

## Qué es este proyecto
Modelo predictivo basado en Regresión Logística Regularizada (`C=1`) que estima la probabilidad de no promoción o retiro escolar (`SIT_FIN_R` en `{R, Y}`) al inicio del año lectivo utilizando exclusivamente registros históricos del año anterior (notas normalizadas, indicador de nota faltante, asistencia, repitencia/retiro previo y tipo de enseñanza). Sobre la cohorte de prueba 2025 ($n = 2.898.803$ estudiantes), el modelo alcanza un **Average Precision (AP) de 0,315** (9,1 veces superior al azar de 0,034) y detecta el **57,0%** de los casos de riesgo emitiendo alertas solo para el **8,6%** de la matrícula.

## Estructura de carpetas
```text
├── data/
│   ├── raw/                  # CSV oficiales MINEDUC (ignorados en git por tamaño; descargados automáticamente)
│   └── processed/            # Cohortes procesadas cohorte_2024.pkl y cohorte_2025.pkl (ignoradas en git)
├── figs/                     # Figuras finales de EDA y evaluación (01_objetivo.png a 08_subgrupos_genero.png)
├── models/                   # Pipeline serializado (modelo_final.joblib)
├── notebooks/                # Notebooks originales 01-obtencion a 04-modelado
├── reports/                  # Tabla de resultados generada por código (tabla_resultados.md y .csv)
├── results/                  # Métricas JSON/CSV, auditorías por género, anonimato y hashes SHA-256
├── src/                      # Código modular reutilizable con docstrings (descarga, ejecucion, analisis, modelado)
├── tests/                    # Pruebas automatizadas con pytest (test_pipeline.py)
├── run_all.py                # Comando único de ejecución completa
├── generar_informe.py        # Generador automático del Informe 5 en PDF
└── requirements.txt          # Dependencias con versiones fijadas
