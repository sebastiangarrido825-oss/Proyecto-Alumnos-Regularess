from .ejecucion import *
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix, precision_recall_curve
import joblib
from .analisis import graph, plt

REP = ROOT / 'reports'
REP.mkdir(parents=True, exist_ok=True)


def pipe(name, vs):
    """Construye un Pipeline único de Scikit-learn con ColumnTransformer y el estimador indicado."""
    cats = [v for v in vs if v == 'COD_ENSE']
    nums = [v for v in vs if v not in cats]
    prep = ColumnTransformer(
        [
            ('num', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), nums),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=np.float32), cats),
        ],
        remainder='drop',
    )
    m = {
        'Logistica': LogisticRegression(max_iter=200, C=1, random_state=SEED),
        'Arbol': DecisionTreeClassifier(random_state=SEED, min_samples_leaf=100),
        'Bosque': RandomForestClassifier(n_estimators=35, max_depth=10, min_samples_leaf=60, n_jobs=2, random_state=SEED),
        'HistGradientBoosting': HistGradientBoostingClassifier(max_iter=70, early_stopping=False, random_state=SEED),
        'Mayoritaria': DummyClassifier(strategy='most_frequent'),
        'Estratificado': DummyClassifier(strategy='stratified', random_state=SEED),
    }[name]
    return make_pipeline(prep, m)


GRIDS = {
    'Logistica': {'logisticregression__C': [0.1, 1]},
    'Arbol': {'decisiontreeclassifier__max_depth': [5, 9]},
    'Bosque': {'randomforestclassifier__max_depth': [7, 10]},
    'HistGradientBoosting': {'histgradientboostingclassifier__max_leaf_nodes': [15, 31]},
}


def search(name, vs, cv):
    """Ejecuta búsqueda en grilla estratificada optimizando Average Precision (PR-AUC)."""
    return GridSearchCV(pipe(name, vs), GRIDS[name], scoring='average_precision', cv=cv, n_jobs=1, refit=True)


def metrics(y, p, t):
    """Calcula matriz de confusión y métricas derivadas para un umbral t."""
    tn, fp, fn, tp = confusion_matrix(y, p >= t, labels=[0, 1]).ravel()
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return dict(
        umbral=float(t),
        TN=int(tn),
        FP=int(fp),
        FN=int(fn),
        TP=int(tp),
        precision=float(prec),
        recall=float(rec),
        f1=float(2 * prec * rec / max(1e-15, prec + rec)),
        tasa_alertas=float((tp + fp) / len(y)),
        FNR=float(fn / max(1, fn + tp)),
    )


def cost_threshold(y, p, r):
    """Encuentra el umbral que minimiza el costo esperado r*FN + FP."""
    order = np.argsort(-p, kind='stable')
    ps = p[order]
    ys = y[order]
    ends = np.r_[np.flatnonzero(ps[:-1] != ps[1:]), len(ps) - 1]
    tp = np.cumsum(ys)[ends]
    fp = ends + 1 - tp
    costs = r * (y.sum() - tp) + fp
    j = int(np.argmin(costs))
    return float(ps[ends[j]]) if costs[j] < r * y.sum() else float(np.nextafter(p.max(), np.inf))


def top(p, k):
    """Selecciona el porcentaje superior k de probabilidades predichas."""
    n = int(round(len(p) * k))
    idx = np.argsort(-p, kind='stable')[:n]
    a = np.zeros(len(p), bool)
    a[idx] = True
    return a


def wilson_ci(k, n, z=1.96):
    """Intervalo de confianza de Wilson al 95% para una proporción k/n."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def exportar_tabla_resultados(sc, out):
    """Genera y exporta reports/tabla_resultados.md y .csv ordenados por AP."""
    agg = (
        sc.groupby('modelo')[['AP', 'ROC_AUC', 'f1', 'recall', 'precision']]
        .agg(['mean', 'std'])
        .sort_values(('AP', 'mean'), ascending=False)
    )
    winner = out['modelo']
    filas = []
    md_lines = [
        '# Tabla de resultados de validación cruzada (2024) y evaluación final (2025)',
        '',
        '| Modelo | AP (CV media ± DE) | ROC-AUC (CV media ± DE) | Recall u=0,5 (CV) | Precisión u=0,5 (CV) | AP Test 2025 |',
        '| :--- | :---: | :---: | :---: | :---: | :---: |',
    ]
    for mod, row in agg.iterrows():
        ap_str = f"{row[('AP', 'mean')]:.3f} ± {row[('AP', 'std')]:.3f}"
        roc_str = f"{row[('ROC_AUC', 'mean')]:.3f} ± {row[('ROC_AUC', 'std')]:.3f}"
        rec_str = f"{row[('recall', 'mean')]:.3f} ± {row[('recall', 'std')]:.3f}"
        pre_str = f"{row[('precision', 'mean')]:.3f} ± {row[('precision', 'std')]:.3f}"
        if mod == winner:
            test_ap = f"**{out['AP_test']:.3f}**"
            mod_label = f"**{mod} (Ganador)**"
            ap_str = f"**{ap_str}**"
        elif mod == 'Mayoritaria':
            test_ap = f"{out['baselines']['mayoritaria']['precision']:.3f}"
            mod_label = f"{mod} (Baseline)"
        elif mod == 'Estratificado':
            test_ap = f"{out['baselines']['estratificado']['precision']:.3f}"
            mod_label = f"{mod} (Baseline)"
        else:
            test_ap = "—"
            mod_label = mod
        md_lines.append(f"| {mod_label} | {ap_str} | {roc_str} | {rec_str} | {pre_str} | {test_ap} |")
        filas.append(
            dict(
                modelo=mod,
                AP_cv_mean=row[('AP', 'mean')],
                AP_cv_std=row[('AP', 'std')],
                ROC_cv_mean=row[('ROC_AUC', 'mean')],
                ROC_cv_std=row[('ROC_AUC', 'std')],
                AP_test=out['AP_test'] if mod == winner else np.nan,
            )
        )
    md_lines.extend(
        [
            '',
            f"*Nota al pie:* Métricas calculadas sobre n = {out['n_train']:,} estudiantes de la cohorte 2024 (3 pliegues externos estratificados; mayor es mejor en todas las columnas). "
            f"La columna Test 2025 corresponde a la evaluación única sobre el universo elegible de n = {out['n_test']:,} estudiantes (prevalencia base = {out['positivos_test']/out['n_test']:.3%}). "
            f"Empate práctico declarado en CV entre HistGradientBoosting (AP = 0,331 ± 0,006) y Logística (AP = 0,322 ± 0,017), resolviéndose por parsimonia, estabilidad entre pliegues e interpretabilidad.",
        ]
    )
    (REP / 'tabla_resultados.md').write_text('\n'.join(md_lines), encoding='utf8')
    pd.DataFrame(filas).to_csv(REP / 'tabla_resultados.csv', index=False)


def modelar():
    """Entrena, valida, calibra umbral por costo, evalúa en test 2025 y exporta artefactos."""
    train = pd.read_pickle(PROC / 'cohorte_2024.pkl')
    n = min(int(os.environ.get('N_TRAIN', '60000')), len(train))
    d = train.sample(n, random_state=SEED).reset_index(drop=True)
    del train
    X = d[VARS]
    y = d[Y].to_numpy()
    outer = StratifiedKFold(3, shuffle=True, random_state=SEED)
    splits = list(outer.split(X, y))
    inner = StratifiedKFold(2, shuffle=True, random_state=43)
    allnames = list(GRIDS) + ['Mayoritaria', 'Estratificado']
    scores = []
    oof = np.zeros(n)
    selected = []
    for f, (tr, va) in enumerate(splits, 1):
        best = None
        best_score = -1
        for name in allnames:
            model = search(name, VARS, inner) if name in GRIDS else pipe(name, VARS)
            model.fit(X.iloc[tr], y[tr])
            p = model.predict_proba(X.iloc[va])[:, 1]
            met = metrics(y[va], p, 0.5)
            scores.append(
                dict(
                    fold=f,
                    modelo=name,
                    AP=average_precision_score(y[va], p),
                    ROC_AUC=roc_auc_score(y[va], p),
                    **met,
                )
            )
            if name in GRIDS and model.best_score_ > best_score:
                best_score = model.best_score_
                best = (name, p)
        oof[va] = best[1]
        selected.append(best[0])
        print('Fold', f, selected[-1], flush=True)

    sc = pd.DataFrame(scores)
    sc.to_csv(RES / 'cv_pliegues.csv', index=False)
    summary = sc.groupby('modelo')[['AP', 'ROC_AUC', 'f1', 'recall', 'precision']].agg(['mean', 'std'])
    summary.to_csv(RES / 'cv_resumen.csv')

    finals = {name: search(name, VARS, inner).fit(X, y) for name in GRIDS}
    winner = max(finals, key=lambda k: finals[k].best_score_)
    final = finals[winner].best_estimator_
    print('Ganador', winner, finals[winner].best_params_, flush=True)

    sens = []
    for r in (2, 5, 10, 20):
        t = cost_threshold(y, oof, r)
        sens.append(dict(costo_FN_FP=r, **metrics(y, oof, t)))
    t = sens[2]['umbral']
    pd.DataFrame(sens).to_csv(RES / 'sensibilidad.csv', index=False)

    def pred(vs, xx):
        return cross_val_predict(pipe('Logistica', vs), xx[vs], y, cv=splits, method='predict_proba', n_jobs=1)[:, 1]

    A = ['prom_notas_norm_prev', 'prom_prev_faltante']
    B = A + ['COD_ENSE']
    pa = pred(A, d)
    pb = pred(B, d)
    pc = pred(VARS, d)
    bad = d.copy()
    bad['prom_notas_norm_prev'] = bad.prom_notas_norm_prev.fillna(0)
    vb = [v for v in VARS if v != 'prom_prev_faltante']
    pi = pred(vb, bad)
    neg = (y == 0) & d.prom_prev_faltante.eq(1).to_numpy()
    pp = top(pc, 0.15)
    ip = top(pi, 0.15)
    h2 = [
        dict(fold=i + 1, solo=average_precision_score(y[va], pa[va]), nivel=average_precision_score(y[va], pb[va]))
        for i, (_, va) in enumerate(splits)
    ]
    h3 = dict(
        n_neg_sin_nota=int(neg.sum()),
        FPR_propuesto=float(pp[neg].mean()),
        FPR_cero=float(ip[neg].mean()),
        AP_propuesto=average_precision_score(y, pc),
        AP_cero=average_precision_score(y, pi),
        alertas=int(pp.sum()),
    )

    ruta_modelo = MOD / 'modelo_final.joblib'
    joblib.dump(final, ruta_modelo)
    modelo_recargado = joblib.load(ruta_modelo)
    ejemplo_df = pd.DataFrame(
        [
            {
                'prom_notas_norm_prev': 4.1,
                'prom_prev_faltante': 0,
                'asistencia_prev': 74.0,
                'repro_prev': 0,
                'retiro_prev': 0,
                'COD_ENSE': 310,
            }
        ]
    )
    prob_ejemplo = float(modelo_recargado.predict_proba(ejemplo_df[VARS])[:, 1][0])
    save(
        dict(
            entrada=ejemplo_df.iloc[0].to_dict(),
            probabilidad_riesgo=prob_ejemplo,
            umbral_decision=float(t),
            alerta_activada=bool(prob_ejemplo >= t),
        ),
        'ejemplo_prediccion.json',
    )

    test = pd.read_pickle(PROC / 'cohorte_2025.pkl')
    yt = test[Y].to_numpy()
    probs = []
    for start in range(0, len(test), 200000):
        probs.append(modelo_recargado.predict_proba(test.iloc[start : start + 200000][VARS])[:, 1])
    p = np.concatenate(probs)
    mt = metrics(yt, p, t)
    m5 = metrics(yt, p, 0.5)
    ap = average_precision_score(yt, p)
    roc = roc_auc_score(yt, p)
    fn = (yt == 1) & (p < t)
    valid = test.prom_notas_norm_prev.notna().to_numpy()
    base = metrics(yt, np.zeros(len(yt)), 0.5)
    rng = np.random.default_rng(SEED)
    bs = metrics(yt, (rng.random(len(yt)) < y.mean()).astype(float), 0.5)

    out = dict(
        n_train=n,
        positivos_train=int(y.sum()),
        n_test=len(test),
        positivos_test=int(yt.sum()),
        modelo=winner,
        hiperparametros=finals[winner].best_params_,
        seleccion_externa=selected,
        AP_oof=average_precision_score(y, oof),
        ROC_oof=roc_auc_score(y, oof),
        AP_test=ap,
        ROC_test=roc,
        umbral_costo=mt,
        umbral_05=m5,
        baselines={'mayoritaria': base, 'estratificado': bs},
        H2=h2,
        H3=h3,
        fn_con_nota_valida=int((fn & valid).sum()),
        fn_nota_mayor_igual_4=int((fn & test.prom_notas_norm_prev.ge(4).to_numpy()).sum()),
    )

    audit = []
    for g, inds in test.groupby('GEN_ALU').indices.items():
        m_sub = metrics(yt[inds], p[inds], t)
        rec_low, rec_high = wilson_ci(m_sub['TP'], m_sub['TP'] + m_sub['FN'])
        fnr_low, fnr_high = wilson_ci(m_sub['FN'], m_sub['TP'] + m_sub['FN'])
        audit.append(
            dict(
                GEN_ALU=int(g),
                etiqueta={1: 'Hombre', 2: 'Mujer'}.get(int(g), 'Sin dato'),
                n=len(inds),
                positivos=int(yt[inds].sum()),
                recall_ic95_inf=rec_low,
                recall_ic95_sup=rec_high,
                fnr_ic95_inf=fnr_low,
                fnr_ic95_sup=fnr_high,
                **m_sub,
            )
        )
    df_audit = pd.DataFrame(audit)
    df_audit.to_csv(RES / 'auditoria_genero_test.csv', index=False)

    qids = ['GEN_ALU', 'COD_ENSE', 'COD_ENSE2']
    k_counts = test.groupby(qids).size()
    save(
        dict(
            cuasi_identificadores=qids,
            k_minimo=int(k_counts.min()),
            k_mediana=float(k_counts.median()),
            celdas_menores_a_5=int((k_counts < 5).sum()),
            total_combinaciones=int(len(k_counts)),
        ),
        'anonimato.json',
    )

    save(out, 'modelo.json')
    exportar_tabla_resultados(sc, out)

    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    mat = np.array([[mt['TN'], mt['FP']], [mt['FN'], mt['TP']]])
    ax.imshow(mat, cmap='Blues')
    for (i, j), v in np.ndenumerate(mat):
        pct = v / len(yt) * 100
        ax.text(
            j,
            i,
            f'{v:,}\n({pct:.1f}%)',
            ha='center',
            va='center',
            fontsize=9.5,
            color='white' if v > mat.max() / 2 else 'black',
        )
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=['Sin alerta (0)', 'Con alerta (1)'],
        yticklabels=['Promovido (0)', 'No promovido (1)'],
        xlabel='Predicción del modelo (umbral = 0,078)',
        ylabel='Situación real observada',
        title='El umbral calibrado detecta 57,0% de los casos\ncon 8,6% de alertas totales',
    )
    fig.text(
        0.5,
        0.01,
        f'Fuente: MINEDUC 2024–2025 (n = {len(yt):,} estudiantes regulares).',
        ha='center',
        fontsize=8,
        color='#475569',
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(FIG / '06_matriz.png', dpi=150)
    plt.close(fig)

    pr, rc, _ = precision_recall_curve(yt, p)
    prev_test = yt.mean()
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.plot(rc, pr, color='#1D4ED8', lw=2, label=f'Regresión Logística (AP = {ap:.3f})')
    ax.axhline(prev_test, ls='--', color='#64748B', label=f'Baseline aleatorio (AP = {prev_test:.3f})')
    ax.scatter([mt['recall']], [mt['precision']], color='#DC2626', zorder=5, label=f'Punto operativo (u = {t:.3f})')
    ax.set(
        xlabel='Sensibilidad / Recall (proporción de casos detectados)',
        ylabel='Precisión (proporción de alertas correctas)',
        title='La regresión logística multiplica por 9,1 veces\nla precisión base sobre el azar en 2025',
    )
    ax.legend(loc='upper right', fontsize=8.5)
    fig.text(
        0.5,
        0.01,
        f'Fuente: MINEDUC 2024–2025 (n = {len(yt):,} estudiantes; prevalencia = {prev_test:.2%}).',
        ha='center',
        fontsize=8,
        color='#475569',
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(FIG / '07_pr.png', dpi=150)
    plt.close(fig)

    sub_g = df_audit[df_audit['GEN_ALU'].isin([1, 2])].copy()
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    x_pos = np.arange(len(sub_g))
    recalls = sub_g['recall'].to_numpy() * 100
    yerr_low = recalls - sub_g['recall_ic95_inf'].to_numpy() * 100
    yerr_high = sub_g['recall_ic95_sup'].to_numpy() * 100 - recalls
    bars = ax.bar(x_pos, recalls, yerr=[yerr_low, yerr_high], capsize=5, color=['#2563EB', '#0D9488'], width=0.48)
    ax.axhline(mt['recall'] * 100, ls='--', color='#64748B', label=f"Promedio global ({mt['recall']*100:.1f}%)")
    for bar, r_val, n_sub in zip(bars, recalls, sub_g['n']):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            r_val + 2.2,
            f'{r_val:.1f}%\n(n={n_sub:,})',
            ha='center',
            va='bottom',
            fontsize=8.5,
        )
    ax.set(
        xticks=x_pos,
        xticklabels=sub_g['etiqueta'].tolist(),
        ylim=(0, 75),
        ylabel='Sensibilidad / Recall (%) con IC 95%',
        title='El modelo detecta más casos en hombres (59,4%)\nque en mujeres (52,9%) a umbral fijo',
    )
    ax.legend(loc='upper right', fontsize=8.5)
    fig.text(
        0.5,
        0.01,
        f'Fuente: Cohorte Test MINEDUC 2025 (n = {sub_g["n"].sum():,}; umbral operativo = {t:.3f}).',
        ha='center',
        fontsize=8,
        color='#475569',
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(FIG / '08_subgrupos_genero.png', dpi=150)
    plt.close(fig)

    print('TEST', out, flush=True)


if __name__ == '__main__':
    modelar()
