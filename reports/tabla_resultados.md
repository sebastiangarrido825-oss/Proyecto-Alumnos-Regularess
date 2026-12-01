# Tabla de resultados de validación cruzada (2024) y evaluación final (2025)

| Modelo | AP (CV media ± DE) | ROC-AUC (CV media ± DE) | Recall u=0,5 (CV) | Precisión u=0,5 (CV) | AP Test 2025 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| HistGradientBoosting | 0.331 ± 0.006 | 0.871 ± 0.007 | 0.145 ± 0.024 | 0.599 ± 0.043 | — |
| **Logistica (Ganador)** | **0.322 ± 0.017** | 0.867 ± 0.006 | 0.164 ± 0.027 | 0.579 ± 0.032 | **0.315** |
| Bosque | 0.304 ± 0.019 | 0.861 ± 0.010 | 0.012 ± 0.012 | 0.385 ± 0.349 | — |
| Arbol | 0.289 ± 0.018 | 0.859 ± 0.005 | 0.091 ± 0.028 | 0.614 ± 0.125 | — |
| Estratificado (Baseline) | 0.036 ± 0.001 | 0.503 ± 0.005 | 0.042 ± 0.010 | 0.042 ± 0.011 | 0.036 |
| Mayoritaria (Baseline) | 0.036 ± 0.000 | 0.500 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 |

*Nota al pie:* Métricas calculadas sobre n = 60,000 estudiantes de la cohorte 2024 (3 pliegues externos estratificados; mayor es mejor en todas las columnas). La columna Test 2025 corresponde a la evaluación única sobre el universo elegible de n = 2,898,803 estudiantes (prevalencia base = 3.443%). Empate práctico declarado en CV entre HistGradientBoosting (AP = 0,331 ± 0,006) y Logística (AP = 0,322 ± 0,017), resolviéndose por parsimonia, estabilidad entre pliegues e interpretabilidad.