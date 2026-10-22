# ==========================================================
# PATCH: secoes 12 e 13 corrigidas (IndexError no squeeze).
# Cole numa CELULA NOVA no fim do notebook e rode so ela.
# Nao re-execute a celula do treino: o modelo final, test_res e
# test_dataset ja estao na memoria desta sessao.
# ==========================================================

# ============================================================
# 12. GRAD-CAM++ E AVALIAÇÃO OBJETIVA DAS EXPLICAÇÕES
# ============================================================
# Grad-CAM++ (CHATTOPADHAY et al., 2018) e as três métricas objetivas
# propostas no mesmo artigo (Seção 5.1). Até aqui o Grad-CAM era avaliado
# só por inspeção visual; estas métricas tornam a explicabilidade
# mensurável, o que é o que permite reportá-la numa tabela.
import torch.nn.functional as F
from torch.utils.data import Subset

class CAMExtractor:
    """Grad-CAM e Grad-CAM++ sobre a mesma camada, em lote.

    O Grad-CAM pondera cada mapa de ativação pela MÉDIA global dos
    gradientes. O Grad-CAM++ troca essa média por uma média ponderada
    pelos coeficientes alpha (Eq. 19 do artigo):

        alpha_ij = (dS/dA_ij)^2 / ( 2*(dS/dA_ij)^2 + sum_ab A_ab * (dS/dA_ij)^3 )
        w_k      = sum_ij alpha_ij * relu(dS/dA_ij)

    Isso dá peso igual a cada região que contribui positivamente, em vez de
    deixar uma única região dominar a média — é a razão pela qual o
    Grad-CAM++ localiza melhor múltiplas instâncias do mesmo achado.

    O artigo define Y = exp(S). Como exp(S) > 0 é um escalar por amostra,
    relu(dY/dA) é proporcional a relu(dS/dA) e o fator desaparece na
    normalização min-max final — por isso usamos o gradiente do logit.
    """

    def __init__(self, model, target_layer):
        self.model = model
        self.acts  = None
        self.grads = None
        self.handles = [
            target_layer.register_forward_hook(
                lambda m, i, o: setattr(self, "acts", o.detach())),
            target_layer.register_full_backward_hook(
                lambda m, gi, go: setattr(self, "grads", go[0].detach())),
        ]

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def __enter__(self):  return self
    def __exit__(self, *a): self.close()

    def __call__(self, x, method="gradcam"):
        """x: (N,3,H,W) já no device. Retorna (logits (N,), cam (N,H,W) em [0,1]).

        Sem AMP de propósito: alpha não é invariante à escala do gradiente
        (o termo sum_ab A*g^3 cresce com o cubo), logo o fator do GradScaler
        distorceria os pesos do Grad-CAM++. Em fp32 o resultado é exato.
        """
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            # reshape(-1) e nao squeeze(1): ResNet50Binary.forward ja devolve
            # (N,), entao squeeze(1) quebraria com IndexError.
            logits = self.model(x).reshape(-1)
            # Um único backward para todo o lote: as amostras são
            # independentes, portanto d(sum_n S_n)/dA_i = dS_i/dA_i.
            logits.sum().backward()

        acts, grads = self.acts.float(), self.grads.float()

        if method == "gradcam":
            w = grads.mean(dim=(2, 3))
        elif method == "gradcam++":
            g2    = grads.pow(2)
            g3    = g2 * grads
            sum_a = acts.sum(dim=(2, 3), keepdim=True)
            denom = 2.0 * g2 + sum_a * g3
            alpha = torch.where(denom.abs() > 1e-7, g2 / denom, torch.zeros_like(denom))
            w     = (alpha * torch.relu(grads)).sum(dim=(2, 3))
        else:
            raise ValueError(f"metodo desconhecido: {method}")

        cam = torch.relu((w[:, :, None, None] * acts).sum(dim=1))          # (N,h,w)
        cam = F.interpolate(cam.unsqueeze(1), size=x.shape[-2:],
                            mode="bilinear", align_corners=False).squeeze(1)
        flat = cam.flatten(1)
        lo   = flat.min(dim=1).values[:, None, None]
        hi   = flat.max(dim=1).values[:, None, None]
        return logits.detach(), ((cam - lo) / (hi - lo + 1e-8)).detach()

_MEAN_T = torch.tensor(IMAGENET_MEAN, device=DEVICE).view(1, 3, 1, 1)
_STD_T  = torch.tensor(IMAGENET_STD,  device=DEVICE).view(1, 3, 1, 1)

def explanation_map(x_norm, cam):
    """E = L o I — produto de Hadamard do mapa com a imagem (Eq. 1 do artigo).

    O mascaramento é feito na imagem em [0,1] e só depois renormalizado.
    Multiplicar direto o tensor já normalizado levaria o pixel a 0 no espaço
    NORMALIZADO, que corresponde ao cinza médio da ImageNet — ou seja, ainda
    injetaria sinal onde a intenção é remover sinal.
    """
    raw = (x_norm * _STD_T + _MEAN_T).clamp(0, 1)
    return ((raw * cam.unsqueeze(1)) - _MEAN_T) / _STD_T

@torch.no_grad()
def _confidence(net, x):
    return torch.sigmoid(net(x).reshape(-1))

def eval_explanations(net, layer, indices, methods=("gradcam", "gradcam++")):
    """Average Drop %, % Increase in Confidence e Win % (Seção 5.1 do artigo).

      Average Drop % = 100 * mean( max(0, Y - O) / Y )     -> menor é melhor
      % Increase     = 100 * mean( 1[Y < O] )              -> maior é melhor
      Win %          = 100 * mean( drop_pp < drop_gc )     -> maior é melhor

    Y = confiança na imagem inteira; O = confiança apenas na região que o
    mapa destacou. Se o mapa aponta de fato o que a rede usou, recortar só
    aquela região derruba pouco a confiança.
    """
    loader = DataLoader(Subset(test_dataset, [int(i) for i in indices]),
                        batch_size=BATCH_SIZE, shuffle=False, **loader_kw)
    drops = {m: [] for m in methods}
    incr  = {m: [] for m in methods}

    with CAMExtractor(net, layer) as ex:
        for x, _, _ in loader:
            x = x.to(DEVICE, non_blocking=True).to(memory_format=torch.channels_last)
            y = _confidence(net, x)                                    # Y
            for m in methods:
                _, cam = ex(x, method=m)
                o = _confidence(net, explanation_map(x, cam))          # O
                drops[m].append(((y - o).clamp(min=0) / y.clamp_min(1e-8)).cpu())
                incr[m].append((o > y).float().cpu())

    d = {m: torch.cat(drops[m]) for m in methods}
    i = {m: torch.cat(incr[m])  for m in methods}
    out = {"n_images": int(d[methods[0]].numel())}
    for m in methods:
        out[m] = {"avg_drop_pct":      float(d[m].mean()) * 100,
                  "pct_increase_conf": float(i[m].mean()) * 100}
    if "gradcam" in methods and "gradcam++" in methods:
        win = (d["gradcam++"] < d["gradcam"]).float().mean()
        out["gradcam++"]["win_pct_vs_gradcam"] = float(win) * 100
    return out

xai_results = {}
if RUN_XAI_EVAL:
    target_layer = final.backbone.layer4[-1].conv3
    rng = np.random.default_rng(SEED)

    # Casos positivos: é onde existe uma lesão para localizar, logo é a
    # avaliação que interessa clinicamente. Explicar "câncer" numa mama
    # saudável não tem alvo de localização definido.
    subsets = {
        "positivos": np.nonzero(test_res["labels"] == 1)[0][:XAI_EVAL_N],
        # Amostra geral, para comparar com o protocolo original do artigo.
        "amostra_geral": rng.choice(len(test_dataset),
                                    size=min(XAI_EVAL_N, len(test_dataset)),
                                    replace=False),
    }

    for nome, idxs in subsets.items():
        if len(idxs) == 0:
            continue
        print(f"\nAvaliando explicações — {nome} ({len(idxs)} imagens)...")
        t0  = time.time()
        res = eval_explanations(final, target_layer, idxs)
        xai_results[nome] = res
        print(f"  ({time.time() - t0:.0f}s)")
        print(f"  {'metodo':<12} {'Avg Drop %':>11} {'% Incr Conf':>12} {'Win %':>8}")
        for m in ("gradcam", "gradcam++"):
            r   = res[m]
            win = r.get("win_pct_vs_gradcam")
            print(f"  {m:<12} {r['avg_drop_pct']:>11.2f} "
                  f"{r['pct_increase_conf']:>12.2f} "
                  f"{(format(win, '.2f') if win is not None else '-'):>8}")
else:
    print("\n[XAI] avaliação objetiva das explicações desligada (RUN_XAI_EVAL=False)")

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
    rows = []
    for name, g in bf.groupby(by, dropna=False, observed=True):
        y    = g["cancer"].values
        yhat = (g["prob"].values >= threshold).astype(int)
        npos, nneg = int(y.sum()), int(len(y) - y.sum())
        nan = float("nan")
        rows.append({
            "subgrupo": str(name),
            "n":        len(g),
            "n_pos":    npos,
            "taxa_pos": float(yhat.mean()),
            "tpr": float(yhat[y == 1].mean()) if npos else nan,
            "fpr": float(yhat[y == 0].mean()) if nneg else nan,
            # AUC exige as duas classes e um n mínimo: num subgrupo com 2
            # positivos o valor oscila tanto que não significa nada.
            "auc": (float(roc_auc_score(y, g["prob"].values))
                    if npos >= min_sub and nneg >= min_sub else nan),
        })
    return pd.DataFrame(rows)

def disparity(rep, col):
    """Gap (máx - mín) e razão mín/máx da métrica entre os subgrupos."""
    v = rep[col].dropna()
    if len(v) < 2:
        return None
    hi, lo = float(v.max()), float(v.min())
    return {"max": hi, "min": lo, "gap": hi - lo,
            "ratio": (lo / hi) if hi > 0 else float("nan")}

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

        disp = {m: disparity(rep, m) for m in ("auc", "tpr", "fpr", "taxa_pos")}
        fairness[eixo] = {"tabela": rep.to_dict(orient="records"),
                          "disparidade": disp}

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
