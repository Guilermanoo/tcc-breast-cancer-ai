"""
Intervalos de confiança de 95% por bootstrap com reamostragem de pacientes.

Não treina nem roda o modelo: usa as probabilidades já salvas pelo treino_v4.

    python notebooks/bootstrap_ic.py dados_kaggle

A pasta precisa ter test_probs.npy e test_frame.csv. Se também tiver
val_probs.npy e val_frame.csv, os thresholds são recalculados na validação
exatamente como no treino_v4; sem eles, usam-se os valores impressos no log.

Saída: resultados_v4/bootstrap_ic.json, só com valores agregados.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score

B = 2000           # replicações
SEED = 42
MIN_SUB = 5        # mínimo de casos de cada classe para calcular a AUC de um subgrupo
THR_LOG = {"max_f1": 0.5553, "recall_alvo": 0.0656}   # usados só sem os arquivos de validação
TARGET_RECALL = 0.80

PASTA = Path(sys.argv[1] if len(sys.argv) > 1 else "dados_kaggle")
SAIDA = Path(__file__).resolve().parents[1] / "resultados_v4" / "bootstrap_ic.json"


def por_mama(frame, probs):
    tmp = frame[["patient_id", "laterality", "cancer", "age", "density", "implant"]].copy()
    tmp["prob"] = probs
    g = tmp.groupby(["patient_id", "laterality"], as_index=False)
    out = g.agg(cancer=("cancer", "max"), p_mean=("prob", "mean"), p_max=("prob", "max"),
                age=("age", "first"), density=("density", "first"), implant=("implant", "first"))
    return out


def thresholds(val_frame, val_probs):
    b = por_mama(val_frame, val_probs)
    prec, rec, thr = precision_recall_curve(b["cancer"], b["p_mean"])
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    t_f1 = float(thr[int(np.nanargmax(f1[:-1]))])
    ok = np.nonzero(rec[:-1] >= TARGET_RECALL)[0]
    t_rec = float(thr[ok[-1]]) if len(ok) else 0.0
    return {"max_f1": t_f1, "recall_alvo": t_rec}, b


def subgrupos(b):
    dens = b["density"]
    idade = pd.cut(b["age"], bins=[0, 49, 59, 69, 200], labels=["<50", "50-59", "60-69", ">=70"])
    g = {
        "densidade_A": dens == "A", "densidade_B": dens == "B",
        "densidade_C": dens == "C", "densidade_D": dens == "D",
        "densidade_A/B": dens.isin(["A", "B"]), "densidade_C/D": dens.isin(["C", "D"]),
        "densidade_sem_rotulo": dens.isna(),
        "idade_<50": idade == "<50", "idade_50-59": idade == "50-59",
        "idade_60-69": idade == "60-69", "idade_>=70": idade == ">=70",
        "implante_0": b["implant"] == 0, "implante_1": b["implant"] == 1,
    }
    return {k: np.asarray(v, dtype=bool) for k, v in g.items()}


def auc_ok(y, p):
    npos = int(y.sum())
    if npos < MIN_SUB or len(y) - npos < MIN_SUB:
        return np.nan
    return roc_auc_score(y, p)


def ponto(y, p, t):
    yh = p >= t
    tp = int((yh & (y == 1)).sum()); fp = int((yh & (y == 0)).sum())
    fn = int((~yh & (y == 1)).sum()); tn = int((~yh & (y == 0)).sum())
    rec, prec = tp / max(tp + fn, 1), tp / max(tp + fp, 1)
    return {"recall": rec, "precisao": prec, "f1": 2 * prec * rec / max(prec + rec, 1e-9),
            "especificidade": tn / max(tn + fp, 1), "acuracia": (tp + tn) / max(len(y), 1),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def metricas(b_y, b_pm, b_px, i_y, i_p, grupos, thr, i_site):
    m = {"auc_mama": roc_auc_score(b_y, b_pm), "auc_mama_max": roc_auc_score(b_y, b_px),
         "auc_imagem": roc_auc_score(i_y, i_p)}
    m["dif_auc_mama_menos_imagem"] = m["auc_mama"] - m["auc_imagem"]
    m["dif_auc_media_menos_max"] = m["auc_mama"] - m["auc_mama_max"]
    for s in (1, 2):
        sel = i_site == s
        m[f"auc_imagem_site{s}"] = auc_ok(i_y[sel], i_p[sel])
    m["auc_site_id_como_preditor"] = roc_auc_score(i_y, (i_site == 1).astype(float))
    for nome, t in thr.items():
        pt = ponto(b_y, b_pm, t)
        for k in ("recall", "precisao", "f1", "especificidade", "acuracia"):
            m[f"{nome}_{k}"] = pt[k]
    for g, mask in grupos.items():
        y, p = b_y[mask], b_pm[mask]
        m[f"auc_{g}"] = auc_ok(y, p)
        pos = y == 1
        m[f"tpr_{g}"] = float((p[pos] >= thr["max_f1"]).mean()) if pos.any() else np.nan
    m["dif_auc_A/B_menos_C/D"] = m["auc_densidade_A/B"] - m["auc_densidade_C/D"]
    m["dif_auc_B_menos_C"] = m["auc_densidade_B"] - m["auc_densidade_C"]
    m["dif_auc_<50_menos_>=70"] = m["auc_idade_<50"] - m["auc_idade_>=70"]
    m["dif_tpr_A/B_menos_C/D"] = m["tpr_densidade_A/B"] - m["tpr_densidade_C/D"]
    m["dif_tpr_B_menos_C"] = m["tpr_densidade_B"] - m["tpr_densidade_C"]
    m["dif_tpr_>=70_menos_50-59"] = m["tpr_idade_>=70"] - m["tpr_idade_50-59"]
    return m


def main():
    test_frame = pd.read_csv(PASTA / "test_frame.csv")
    test_probs = np.load(PASTA / "test_probs.npy")
    assert len(test_frame) == len(test_probs), "test_frame.csv e test_probs.npy não têm o mesmo tamanho"

    val_ok = (PASTA / "val_probs.npy").exists() and (PASTA / "val_frame.csv").exists()
    if val_ok:
        thr, vb = thresholds(pd.read_csv(PASTA / "val_frame.csv"), np.load(PASTA / "val_probs.npy"))
        print(f"Thresholds recalculados na validação: {thr}")
    elif (PASTA / "metrics.json").exists():
        mj = json.loads((PASTA / "metrics.json").read_text(encoding="utf-8").replace("NaN", "null"))
        thr, vb = {"max_f1": float(mj["threshold"]), "recall_alvo": float(mj["threshold_recall"])}, None
        print(f"Thresholds de validação lidos do metrics.json: {thr}")
    else:
        thr, vb = dict(THR_LOG), None
        print(f"[aviso] sem arquivos de validação; usando os thresholds do log: {thr}")

    b = por_mama(test_frame, test_probs)
    grupos = subgrupos(b)
    b_y, b_pm, b_px = b["cancer"].to_numpy(), b["p_mean"].to_numpy(), b["p_max"].to_numpy()
    i_y, i_p = test_frame["cancer"].to_numpy(), test_probs
    i_site = test_frame["site_id"].to_numpy()

    # Índices de pacientes para a reamostragem.
    pacientes = np.array(sorted(test_frame["patient_id"].unique()))
    pos_pac = {p: i for i, p in enumerate(pacientes)}
    b_pac = b["patient_id"].map(pos_pac).to_numpy()
    i_pac = test_frame["patient_id"].map(pos_pac).to_numpy()

    base = metricas(b_y, b_pm, b_px, i_y, i_p, grupos, thr, i_site)
    print("\nConferência com os valores já reportados no TCC:")
    for k, ref in [("auc_mama", 0.8086), ("auc_mama_max", 0.8078), ("auc_imagem", 0.7803)]:
        print(f"  {k:<14} {base[k]:.4f}  (TCC: {ref})")
    for nome in thr:
        print(f"  {nome:<14} {ponto(b_y, b_pm, thr[nome])}")
    print("  (TCC: max_f1 tp=21 fp=23 fn=79; recall_alvo tp=83 fp=1922 fn=17)")

    rng = np.random.default_rng(SEED)
    reps = {k: [] for k in base}
    for _ in range(B):
        cont = np.bincount(rng.integers(0, len(pacientes), len(pacientes)), minlength=len(pacientes))
        ib = np.repeat(np.arange(len(b_y)), cont[b_pac])
        ii = np.repeat(np.arange(len(i_y)), cont[i_pac])
        gr = {g: m[ib] for g, m in grupos.items()}
        r = metricas(b_y[ib], b_pm[ib], b_px[ib], i_y[ii], i_p[ii], gr, thr, i_site[ii])
        for k, v in r.items():
            reps[k].append(v)

    res = {"B": B, "seed": SEED, "min_sub": MIN_SUB, "thresholds": thr,
           "thresholds_da_validacao": val_ok, "n_pacientes_teste": int(len(pacientes)),
           "metricas": {}, "subgrupos_n": {}}
    for k, v in reps.items():
        v = np.asarray(v, dtype=float)
        val = v[~np.isnan(v)]
        res["metricas"][k] = {
            "ponto": None if np.isnan(base[k]) else float(base[k]),
            "ic95": [float(np.percentile(val, 2.5)), float(np.percentile(val, 97.5))] if len(val) else None,
            "replicacoes_validas": int(len(val)),
        }
    for g, m in grupos.items():
        res["subgrupos_n"][g] = {"mamas": int(m.sum()), "positivas": int(b_y[m].sum())}

    if vb is not None:
        vpac = np.array(sorted(vb["patient_id"].unique()))
        vmap = {p: i for i, p in enumerate(vpac)}
        vb_pac = vb["patient_id"].map(vmap).to_numpy()
        vy, vp = vb["cancer"].to_numpy(), vb["p_mean"].to_numpy()
        vr = []
        for _ in range(B):
            cont = np.bincount(rng.integers(0, len(vpac), len(vpac)), minlength=len(vpac))
            ib = np.repeat(np.arange(len(vy)), cont[vb_pac])
            vr.append(roc_auc_score(vy[ib], vp[ib]))
        res["metricas"]["auc_mama_validacao"] = {"ponto": float(roc_auc_score(vy, vp)),
                                                 "ic95": [float(np.percentile(vr, 2.5)), float(np.percentile(vr, 97.5))],
                                                 "replicacoes_validas": B}

    SAIDA.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n{'métrica':<34} {'valor':>6}  IC 95%")
    for k, d in res["metricas"].items():
        if d["ponto"] is None or d["ic95"] is None:
            continue
        print(f"{k:<34} {d['ponto']:6.3f}  [{d['ic95'][0]:.3f}; {d['ic95'][1]:.3f}]  ({d['replicacoes_validas']} válidas)")
    print(f"\nSalvo em {SAIDA}")


if __name__ == "__main__":
    main()
