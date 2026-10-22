# ==========================================================
# PATCH 2: secao 13 corrigida.
# - guarda de amostra minima agora vale para TPR/FPR/taxa_pos, nao so AUC
# - grupo sem rotulo (NaN) nao entra mais no calculo de disparidade
# - imprime cobertura do atributo e quais subgrupos foram excluidos
# Cole numa CELULA NOVA e rode so ela: nao usa GPU, leva segundos.
# ==========================================================

# ============================================================
# 13. ANÁLISE DE VIÉS POR SUBGRUPO
# ============================================================
# O risco em rastreamento mamográfico não é de alocação (quem recebe um
# recurso) e sim de QUALIDADE DE SERVIÇO: a rede pode errar mais em mamas
# densas, onde a lesão já é mais difícil de ver, e assim concentrar os
# falsos negativos num subgrupo. Por isso o indicador principal aqui é a
# disparidade de AUC/sensibilidade entre subgrupos (prediction quality
# disparity), e não só a paridade das taxas de predição positiva.
#
#   taxa_pos  -> paridade demográfica / regra dos 80%
#   TPR       -> igualdade de oportunidade (gap = diferença de sensibilidade)
#   TPR e FPR -> odds equalizados (violação = o maior dos dois gaps)
#   AUC       -> disparidade de qualidade; min/max = critério Max-Min

MIN_SUB = _cfg("MIN_SUB", 5)   # mínimo de casos por classe para reportar AUC

def breast_level_frame(frame, probs):
    """Predições agregadas por mama, carregando os metadados do subgrupo.

    'first' é exato para age/density/implant porque esses atributos são
    constantes dentro de um par (patient_id, laterality) no RSNA.
    """
    cols = [c for c in ("age", "density", "implant") if c in frame.columns]
    tmp  = frame[["patient_id", "laterality", "cancer"] + cols].copy()
    tmp["prob"] = probs
    agg = {"cancer": ("cancer", "max"), "prob": ("prob", AGG)}
    agg.update({c: (c, "first") for c in cols})
    return tmp.groupby(["patient_id", "laterality"], as_index=False).agg(**agg)

def subgroup_report(bf, by, threshold, min_sub=MIN_SUB):
    """Tabela por subgrupo.

    Todas as métricas são reportadas, inclusive para subgrupos pequenos, mas
    cada linha carrega duas marcas que controlam o que entra no cálculo de
    disparidade:

      rotulado -- False quando o "subgrupo" é apenas a ausência do atributo
                  (NaN). Dado faltante não é um grupo de pacientes e não
                  pode figurar como o pior ou o melhor grupo.
      valido   -- False quando o subgrupo não tem min_sub casos de cada
                  classe. Num subgrupo com 2 positivos, uma TPR de 0,500
                  significa "1 de 2" e não sustenta comparação.
    """
    rows = []
    for name, g in bf.groupby(by, dropna=False, observed=True):
        y    = g["cancer"].values
        yhat = (g["prob"].values >= threshold).astype(int)
        npos, nneg = int(y.sum()), int(len(y) - y.sum())
        nan = float("nan")
        rotulado = not (name is None or (isinstance(name, float) and pd.isna(name)))
        valido   = bool(npos >= min_sub and nneg >= min_sub)
        rows.append({
            "subgrupo": "sem rotulo" if not rotulado else str(name),
            "n":        len(g),
            "n_pos":    npos,
            "taxa_pos": float(yhat.mean()),
            "tpr": float(yhat[y == 1].mean()) if npos else nan,
            "fpr": float(yhat[y == 0].mean()) if nneg else nan,
            "auc": (float(roc_auc_score(y, g["prob"].values)) if valido else nan),
            "rotulado": rotulado,
            "valido":   valido,
        })
    return pd.DataFrame(rows)

def disparity(rep, col):
    """Gap (máx - mín) e razão mín/máx da métrica entre os subgrupos.

    Usa apenas subgrupos rotulados e com amostra suficiente. Sem esse filtro,
    o pior grupo acaba sendo sempre o menor grupo, e a disparidade medida é
    ruído amostral em vez de desigualdade de desempenho.
    """
    elegiveis = rep[rep["rotulado"] & rep["valido"]]
    v = elegiveis[col].dropna()
    if len(v) < 2:
        return None
    hi, lo = float(v.max()), float(v.min())
    return {"max": hi, "min": lo, "gap": hi - lo,
            "ratio": (lo / hi) if hi > 0 else float("nan"),
            "n_subgrupos": int(len(v))}

fairness = {}
if RUN_FAIRNESS:
    bf = breast_level_frame(test_df, test_res["probs"])

    if "density" in bf.columns:
        # Contraste clinicamente relevante: mama densa (C/D) esconde a lesão.
        bf["densidade"] = bf["density"].map(
            {"A": "A/B nao densa", "B": "A/B nao densa",
             "C": "C/D densa",     "D": "C/D densa"})
    if "age" in bf.columns:
        bf["faixa_etaria"] = pd.cut(bf["age"], bins=[0, 49, 59, 69, 200],
                                    labels=["<50", "50-59", "60-69", ">=70"])

    eixos = [c for c in ("density", "densidade", "faixa_etaria", "implant")
             if c in bf.columns]

    for eixo in eixos:
        rep = subgroup_report(bf, eixo, THRESHOLD)
        rep.to_csv(OUTPUT_DIR / f"subgrupos_{eixo}.csv", index=False)
        print(f"\n--- Desempenho por {eixo} (threshold={THRESHOLD:.3f}) ---")
        print(rep.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

        # Transparência sobre o que sustenta (e o que não sustenta) a análise.
        sem_rotulo = rep.loc[~rep["rotulado"], "n"].sum()
        excluidos  = rep[rep["rotulado"] & ~rep["valido"]]["subgrupo"].tolist()
        cobertura  = 1.0 - sem_rotulo / rep["n"].sum()
        print(f"  cobertura do atributo    : {cobertura:.1%} "
              f"({int(sem_rotulo)} mamas sem rotulo)")
        if excluidos:
            print(f"  excluidos da disparidade : {', '.join(excluidos)} "
                  f"(menos de {MIN_SUB} casos de alguma classe)")

        disp = {m: disparity(rep, m) for m in ("auc", "tpr", "fpr", "taxa_pos")}
        fairness[eixo] = {"tabela": rep.to_dict(orient="records"),
                          "disparidade": disp,
                          "cobertura": float(cobertura),
                          "excluidos": excluidos}

        if disp["auc"]:
            print(f"  disparidade de AUC       : gap {disp['auc']['gap']:.3f} "
                  f"(min {disp['auc']['min']:.3f} / max {disp['auc']['max']:.3f})")
        if disp["tpr"]:
            print(f"  igualdade de oportunidade: gap de TPR {disp['tpr']['gap']:.3f}")
        if disp["tpr"] and disp["fpr"]:
            eo = max(disp["tpr"]["gap"], disp["fpr"]["gap"])
            fairness[eixo]["equalized_odds_violation"] = eo
            print(f"  odds equalizados         : violacao {eo:.3f}")
        if disp["taxa_pos"]:
            r = disp["taxa_pos"]["ratio"]
            fairness[eixo]["regra_80_ok"] = bool(r >= 0.8)
            print(f"  paridade demografica     : razao {r:.3f} "
                  f"({'passa' if r >= 0.8 else 'FALHA'} na regra dos 80%)")
else:
    print("\n[FAIRNESS] análise por subgrupo desligada (RUN_FAIRNESS=False)")

# metrics.json foi escrito na seção 10; reescreve agora com XAI + viés.
metrics["xai"]      = xai_results
metrics["fairness"] = fairness
(OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
print(f"\nMétricas (modelo + XAI + viés) salvas em {OUTPUT_DIR / 'metrics.json'}")
