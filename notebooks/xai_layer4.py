"""
XAI NA CAMADA CORRIGIDA + CHECAGEM DAS MARCACOES GRAVADAS NA IMAGEM

Nao treina nada. Usa best_model.pt, test_frame.csv e, se existir, test_probs.npy.
Cole em uma celula do Kaggle e rode so ela. Caminhos opcionais: DIAG_CKPT,
DIAG_FRAME, DIAG_PROBS, DIAG_DATA e DIAG_OUT.

1. Refaz as metricas do Grad-CAM e do Grad-CAM++ nas mesmas imagens do TCC.
   A conv3 serve de controle: precisa reproduzir os numeros ja publicados
   (30,88 / 41,20 / 69,51 / 11,16 / 19,31 nas positivas).
2. Gera as figuras das 4 imagens do TCC na layer4[-1], com mapa de logit em
   escala com sinal.
3. Mede onde cai o pico da layer4 (mama, perto de marcacao, resto do fundo).
4. Detecta marcacoes em todo o teste e verifica se elas se associam ao rotulo,
   ao escore do modelo e ao site_id.

Saidas em /kaggle/working/xai_layer4: resultado.json, gradcam_layer4_0..3.png e
marcacoes_exemplos.png.
"""
import glob, json, os
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision import models

SEED, IMG_SIZE, BATCH = 42, 512, 16
XAI_N = int(os.environ.get("DIAG_XAI_N", 400))
N_PICO = int(os.environ.get("DIAG_N", 100))     # imagens por classe na checagem do pico
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN_D, STD_D = MEAN[None].to(DEVICE), STD[None].to(DEVICE)


def achar(nome, env, obrigatorio=True):
    if os.environ.get(env):
        return Path(os.environ[env])
    cand = [f"/kaggle/working/outputs/{nome}", f"/kaggle/working/{nome}"]
    for prof in ("*", "*/*", "*/*/*", "*/*/*/*"):
        cand += sorted(glob.glob(f"/kaggle/input/{prof}/{nome}"))
    for c in cand:
        if Path(c).is_file():
            return Path(c)
    if obrigatorio:
        raise FileNotFoundError(f"{nome} nao encontrado. Defina {env}.")
    return None


def achar_imagens():
    if os.environ.get("DIAG_DATA"):
        return Path(os.environ["DIAG_DATA"])
    padrao = Path("/kaggle/input/datasets/theoviel/rsna-breast-cancer-512-pngs")
    if padrao.exists():
        return padrao
    for prof in ("*", "*/*", "*/*/*"):
        for d in sorted(glob.glob(f"/kaggle/input/{prof}")):
            if Path(d).is_dir() and next(Path(d).glob("*.png"), None) is not None:
                return Path(d)
    raise FileNotFoundError("PNGs nao encontrados. Defina DIAG_DATA.")


class ResNet50Binary(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.resnet50(weights=None)
        self.backbone.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(2048, 1))

    def forward(self, x):
        return self.backbone(x).reshape(-1)


def carregar(path):
    im = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255.0


def lote(raws):
    return ((torch.stack(raws) - MEAN[None]) / STD[None]).to(DEVICE)


def componentes(raw):
    """Separa a mama (maior componente) das marcacoes (componentes menores e nitidos)."""
    cinza = raw.mean(0).numpy()
    base = (cinza > 0.08).astype(np.uint8)
    n, rot, st, _ = cv2.connectedComponentsWithStats(base, connectivity=8)
    if n <= 1:
        return np.zeros_like(base, bool), np.zeros_like(base, bool)
    maior = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    mama = rot == maior
    forte = ((cinza > 0.25) & ~cv2.dilate(mama.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)).astype(np.uint8)
    n2, rot2, st2, _ = cv2.connectedComponentsWithStats(forte, connectivity=8)
    marca = np.zeros_like(base, bool)
    for k in range(1, n2):
        if 8 <= st2[k, cv2.CC_STAT_AREA] <= 4000:
            marca |= rot2 == k
    return mama, marca


def mapa_cam(net, camada, x, metodo):
    """Mesmas contas do treino_v4. Usa autograd.grad para evitar o hook de retorno
    em um modulo cuja saida passa por ReLU inplace."""
    capt = {}
    h = camada.register_forward_hook(lambda m, i, o: capt.__setitem__("a", o))
    try:
        logits = net(x).reshape(-1)
        g = torch.autograd.grad(logits.sum(), capt["a"])[0].detach().float()
    finally:
        h.remove()
    a = capt["a"].detach().float()
    if metodo == "gradcam":
        w = g.mean(dim=(2, 3))
    else:
        g2, g3 = g.pow(2), g.pow(3)
        den = 2.0 * g2 + a.sum(dim=(2, 3), keepdim=True) * g3
        alpha = torch.where(den.abs() > 1e-7, g2 / den, torch.zeros_like(den))
        w = (alpha * torch.relu(g)).sum(dim=(2, 3))
    cam = torch.relu((w[:, :, None, None] * a).sum(dim=1))
    cam = F.interpolate(cam.unsqueeze(1), size=x.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
    fl = cam.flatten(1)
    lo, hi = fl.min(1).values[:, None, None], fl.max(1).values[:, None, None]
    return ((cam - lo) / (hi - lo + 1e-8)).detach()


@torch.no_grad()
def confianca(net, x):
    return torch.sigmoid(net(x).reshape(-1))


def explicacao(x, cam):
    raw = (x * STD_D + MEAN_D).clamp(0, 1)
    return (raw * cam.unsqueeze(1) - MEAN_D) / STD_D


def avaliar(net, camada, caminhos):
    d, inc = {"gradcam": [], "gradcam++": []}, {"gradcam": [], "gradcam++": []}
    for i in range(0, len(caminhos), BATCH):
        x = lote([carregar(p) for p in caminhos[i:i + BATCH]])
        y = confianca(net, x)
        for m in d:
            o = confianca(net, explicacao(x, mapa_cam(net, camada, x, m)))
            d[m].append(((y - o).clamp(min=0) / y.clamp_min(1e-8)).cpu())
            inc[m].append((o > y).float().cpu())
    d = {m: torch.cat(v) for m, v in d.items()}
    inc = {m: torch.cat(v) for m, v in inc.items()}
    res = {m: {"avg_drop_pct": 100 * float(d[m].mean()), "pct_increase_conf": 100 * float(inc[m].mean())} for m in d}
    res["gradcam++"]["win_pct"] = 100 * float((d["gradcam++"] < d["gradcam"]).float().mean())
    res["n"] = len(caminhos)
    return res


@torch.no_grad()
def mapa_logit(net, x):
    capt = {}
    h = net.backbone.layer4.register_forward_hook(lambda m, i, o: capt.__setitem__("a", o))
    try:
        net(x)
    finally:
        h.remove()
    m = (net.backbone.fc[1].weight[0].view(1, -1, 1, 1) * capt["a"]).sum(dim=1, keepdim=True)
    return F.interpolate(m, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()


@torch.no_grad()
def prob_tta(net, x):
    return float(torch.sigmoid((net(x) + net(torch.flip(x, dims=[3]))) / 2.0)[0])


def auc(y, p):
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None


def main():
    ckpt, frame_csv = achar("best_model.pt", "DIAG_CKPT"), achar("test_frame.csv", "DIAG_FRAME")
    probs_npy, pasta = achar("test_probs.npy", "DIAG_PROBS", False), achar_imagens()
    saida = Path(os.environ.get("DIAG_OUT", "/kaggle/working/xai_layer4"))
    saida.mkdir(parents=True, exist_ok=True)
    print(f"Dispositivo: {DEVICE}\nCheckpoint : {ckpt}\nProbs      : {probs_npy}")

    net = ResNet50Binary().to(DEVICE)
    net.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    net.eval()
    camadas = {"conv3": net.backbone.layer4[-1].conv3, "layer4": net.backbone.layer4[-1]}
    df = pd.read_csv(frame_csv).reset_index(drop=True)
    cam_path = [pasta / f"{p}_{i}.png" for p, i in zip(df["patient_id"], df["image_id"])]
    y = df["cancer"].values
    res = {}

    # ---------- 1. metricas, com os mesmos indices do treino_v4 ----------
    rng = np.random.default_rng(SEED)
    pos = np.nonzero(y == 1)[0][:XAI_N]
    geral = rng.choice(len(df), size=min(XAI_N, len(df)), replace=False)
    res["metricas"] = {}
    for nome, camada in camadas.items():
        res["metricas"][nome] = {
            "positivos": avaliar(net, camada, [cam_path[int(i)] for i in pos]),
            "amostra_geral": avaliar(net, camada, [cam_path[int(i)] for i in geral])}
        print(nome, json.dumps(res["metricas"][nome]))

    # ---------- 2. figuras das 4 imagens do TCC ----------
    idx = list(np.nonzero(y == 1)[0][:2]) + list(np.nonzero(y == 0)[0][:2])
    res["figuras"] = []
    for k, i in enumerate(idx):
        raw = carregar(cam_path[int(i)])
        x = lote([raw])
        cam = mapa_cam(net, camadas["layer4"], x, "gradcam")[0].cpu().numpy()
        ml, p = mapa_logit(net, x), prob_tta(net, x)
        img = raw.permute(1, 2, 0).numpy()
        hm = plt.cm.jet(cam)[..., :3]
        lim = float(np.abs(ml).max()) + 1e-8
        fig, ax = plt.subplots(1, 4, figsize=(15, 4))
        for a, im, kw, t in [(ax[0], img, {}, "Imagem original"), (ax[1], cam, {"cmap": "jet"}, "Grad-CAM (layer4)"),
                             (ax[2], 0.4 * hm + 0.6 * img, {}, "Sobreposicao"),
                             (ax[3], ml, {"cmap": "RdBu_r", "vmin": -lim, "vmax": lim}, "Mapa de logit (com sinal)")]:
            a.imshow(im, **kw); a.set_title(t, fontsize=10); a.axis("off")
        fig.suptitle(f"{'Cancer' if y[int(i)] else 'Normal'} | p = {p:.3f}", fontweight="bold")
        fig.tight_layout(); fig.savefig(saida / f"gradcam_layer4_{k}.png", dpi=150); plt.close(fig)
        res["figuras"].append({"indice": int(i), "cancer": int(y[int(i)]), "p_tta": p})

    # ---------- 3. onde cai o pico da layer4 ----------
    res["pico_layer4"] = {}
    for classe in (0, 1):
        ids = np.nonzero(y == classe)[0]
        ids = rng.choice(ids, size=min(N_PICO, len(ids)), replace=False)
        cont = {"mama": 0, "perto_de_marcacao": 0, "resto_do_fundo": 0, "mapa_vazio": 0}
        for i in ids:
            raw = carregar(cam_path[int(i)])
            cam = mapa_cam(net, camadas["layer4"], lote([raw]), "gradcam")[0].cpu().numpy()
            if cam.max() <= 0:
                cont["mapa_vazio"] += 1
                continue
            mama, marca = componentes(raw)
            lin, col = np.unravel_index(int(np.argmax(cam)), cam.shape)
            perto = cv2.dilate(marca.astype(np.uint8), np.ones((97, 97), np.uint8)).astype(bool)  # 48 px
            cont["mama" if mama[lin, col] else "perto_de_marcacao" if perto[lin, col] else "resto_do_fundo"] += 1
        res["pico_layer4"][f"cancer_{classe}"] = {**cont, "n": len(ids)}

    # ---------- 4. marcacoes em todo o teste ----------
    tem_marca, exemplos = np.zeros(len(df), bool), []
    for i, p in enumerate(cam_path):
        raw = carregar(p)
        _, marca = componentes(raw)
        tem_marca[i] = marca.any()
        if tem_marca[i] and len(exemplos) < 16 and rng.random() < 0.02:
            exemplos.append(raw.permute(1, 2, 0).numpy())
    m = {"pct_imagens_com_marcacao": 100 * float(tem_marca.mean()),
         "prevalencia_com_marcacao_pct": 100 * float(y[tem_marca].mean()) if tem_marca.any() else None,
         "prevalencia_sem_marcacao_pct": 100 * float(y[~tem_marca].mean()) if (~tem_marca).any() else None,
         "auc_so_da_marcacao": auc(y, tem_marca.astype(float))}
    if probs_npy is not None:
        probs = np.load(probs_npy)
        if len(probs) == len(df):
            m["auc_modelo_com_marcacao"] = auc(y[tem_marca], probs[tem_marca]) if tem_marca.any() else None
            m["auc_modelo_sem_marcacao"] = auc(y[~tem_marca], probs[~tem_marca]) if (~tem_marca).any() else None
            m["media_prob_com_marcacao"] = float(probs[tem_marca].mean()) if tem_marca.any() else None
            m["media_prob_sem_marcacao"] = float(probs[~tem_marca].mean()) if (~tem_marca).any() else None
            if "site_id" in df.columns:
                res["por_site"] = {}
                for s, g in df.groupby("site_id"):
                    ii = g.index.values
                    res["por_site"][str(s)] = {
                        "n": len(ii), "prevalencia_pct": 100 * float(y[ii].mean()),
                        "pct_com_marcacao": 100 * float(tem_marca[ii].mean()),
                        "media_prob": float(probs[ii].mean()), "auc_imagem": auc(y[ii], probs[ii])}
                res["auc_so_do_site"] = auc(y, df["site_id"].map(df.groupby("site_id")["cancer"].mean()).values)
    res["marcacoes"] = m

    if exemplos:
        col = 4
        lin = int(np.ceil(len(exemplos) / col))
        fig, ax = plt.subplots(lin, col, figsize=(3 * col, 3 * lin), squeeze=False)
        for a in ax.ravel():
            a.axis("off")
        for a, im in zip(ax.ravel(), exemplos):
            a.imshow(im)
        fig.tight_layout(); fig.savefig(saida / "marcacoes_exemplos.png", dpi=110); plt.close(fig)

    (saida / "resultado.json").write_text(json.dumps(res, indent=2))
    print("\n" + "=" * 60 + "\nRESULTADO (mande este bloco e as figuras)\n" + "=" * 60)
    print(json.dumps(res, indent=2))
    print(f"\nSalvo em {saida}")


if __name__ == "__main__":
    main()
