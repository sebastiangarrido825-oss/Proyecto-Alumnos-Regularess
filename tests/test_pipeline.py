import pandas as pd
import numpy as np
from sklearn.metrics import average_precision_score
from src.ejecucion import VARS, Y, SEED
from src.modelado import pipe


def _datos_sinteticos(n=200):
    """Genera un dataset sintético con el esquema oficial para pruebas unitarias."""
    rng = np.random.default_rng(SEED)
    df = pd.DataFrame(
        {
            'prom_notas_norm_prev': rng.uniform(2.5, 6.8, size=n),
            'prom_prev_faltante': rng.choice([0, 1], size=n, p=[0.9, 0.1]),
            'asistencia_prev': rng.uniform(50.0, 100.0, size=n),
            'repro_prev': rng.choice([0, 1], size=n, p=[0.92, 0.08]),
            'retiro_prev': rng.choice([0, 1], size=n, p=[0.96, 0.04]),
            'COD_ENSE': rng.choice([110, 310, 510], size=n),
        }
    )
    logit = -1.5 * (df['prom_notas_norm_prev'] - 4.5) - 0.05 * (df['asistencia_prev'] - 85.0) + 1.2 * df['repro_prev']
    prob = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < prob).astype(int)
    return df, y


def test_esquema_variables():
    """Verifica que las 6 variables declaradas en la ficha estén presentes sin fuga ni atributos protegidos."""
    assert len(VARS) == 6
    assert Y not in VARS
    assert 'GEN_ALU' not in VARS


def test_pipeline_tolera_faltantes():
    """Comprueba que el Pipeline no falla con valores faltantes o categorías nuevas."""
    X, y = _datos_sinteticos(150)
    modelo = pipe('Logistica', VARS).fit(X, y)
    X_test = X.iloc[:10].copy()
    X_test.loc[0, 'prom_notas_norm_prev'] = np.nan
    X_test.loc[1, 'asistencia_prev'] = np.nan
    X_test.loc[2, 'COD_ENSE'] = 999
    preds = modelo.predict_proba(X_test)[:, 1]
    assert preds.shape == (10,)
    assert np.all(np.isfinite(preds))
    assert np.all((preds >= 0.0) & (preds <= 1.0))


def test_modelo_supera_baseline():
    """Valida que el Pipeline seleccionado supere al baseline mayoritario en Average Precision."""
    X, y = _datos_sinteticos(300)
    modelo = pipe('Logistica', VARS).fit(X[:200], y[:200])
    base = pipe('Mayoritaria', VARS).fit(X[:200], y[:200])
    ap_mod = average_precision_score(y[200:], modelo.predict_proba(X[200:])[:, 1])
    ap_base = average_precision_score(y[200:], base.predict_proba(X[200:])[:, 1])
    assert ap_mod > ap_base


def test_reproducibilidad_semilla():
    """Garantiza determinismo: dos ejecuciones con la misma semilla dan idénticas probabilidades."""
    X, y = _datos_sinteticos(200)
    p1 = pipe('Logistica', VARS).fit(X, y).predict_proba(X)[:, 1]
    p2 = pipe('Logistica', VARS).fit(X, y).predict_proba(X)[:, 1]
    np.testing.assert_allclose(p1, p2)
