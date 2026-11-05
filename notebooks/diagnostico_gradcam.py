"""
DIAGNOSTICO: por que o maximo do Grad-CAM cai fora da mama?

Nao treina nada: so carrega o best_model.pt do treino_v4 e roda inferencia.
Com GPU leva poucos minutos. No Kaggle, em uma celula:

    %run /caminho/para/diagnostico_gradcam.py

Arquivos necessarios: best_model.pt, test_frame.csv e os PNGs de 512 px.
O script procura os dois primeiros em /kaggle/working/outputs e /kaggle/input.
Caminhos tambem podem vir das variaveis DIAG_CKPT, DIAG_FRAME, DIAG_DATA e DIAG_OUT.

Saidas em DIAG_OUT: resultado.json, comparacao_camadas.png e mapas_medios.png.

Testes:
  A. Camada: conv3 (usada no TCC) vs. saida completa de layer4[-1].
     Nesta saida, o mapa de logit reconstroi exatamente o logit da rede, entao
     ele mostra onde a evidencia realmente entra na decisao, sem gradientes.
  B. Amostra maior: mamas L e R, positivas e negativas, em vez de 4 imagens.
  C. Espelhamento: o mapa acompanha a imagem ou fica preso a posicao?
  D. Imagem toda preta: a faixa aparece mesmo sem mama?
  E. Pesos aleatorios em layer4 e na cabeca: o mapa depende do que foi aprendido?
"""
import copy, glob, json, os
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
from torchvision import models

N_POR_GRUPO = int(os.environ.get("DIAG_N", 50))   # imagens por lateralidade x classe
N_FLIP      = int(os.environ.get("DIAG_N_FLIP", 40))
N_ALEATORIO = int(os.environ.get("DIAG_N_ALEATORIO", 20))
SEED        = 42
IMG_SIZE    = 512
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def achar(nome, env):
    """Usa a variavel de ambiente ou procura o arquivo nos locais do Kaggle."""
    if os.environ.get(env):
        return Path(os.environ[env])
    candidatos = [f"/kaggle/working/outputs/{nome}", f"/kaggle/working/{nome}"]
    for prof in ("*", "*/*", "*/*/*", "*/*/*/*"):
        candidatos += sorted(glob.glob(f"/kaggle/input/{prof}/{nome}"))
    for c in candidatos:
        if Path(c).is_file():
            return Path(c)
    raise FileNotFoundError(
        f"{nome} nao encontrado. Adicione a saida do treino como Input ou defina {env}.")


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
    raise FileNotFoundError("Diretorio de PNGs nao encontrado. Defina DIAG_DATA.")


class ResNet50Binary(nn.Module):
    """Mesma estrutura do treino_v4, para as chaves do checkpoint coincidirem."""
    def __init__(self):
        super().__init__()
        self.backbone = models.resnet50(weights=None)
        in_f = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(in_f, 1))

    def forward(self, x):
        return self.backbone(x).reshape(-1)


def carregar(path_img):
    img = Image.open(path_img).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    raw = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0
    return raw


def normalizar(raw):
    return ((raw - MEAN) / STD).unsqueeze(0).to(DEVICE)


def mascara_mama(raw):
    """Maior componente conectado acima do fundo; ignora marcacoes como 'L-CC'."""
    cinza = raw.mean(0).numpy()
    m = (cinza > 0.08).astype(np.uint8)
    n, rotulos, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.zeros_like(m, dtype=bool)
    maior = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return rotulos == maior


def cam_gradiente(net, x, camada):
    """Grad-CAM como no TCC. Devolve mapa >= 0 em escala absoluta e o logit."""
    capt = {}
    h = camada.register_forward_hook(lambda m, i, o: capt.__setitem__("a", o))
    try:
        logit = net(x)[0]
        g = torch.autograd.grad(logit, capt["a"])[0]
    finally:
        h.remove()
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * capt["a"]).sum(dim=1))[0]
    return cam.detach().cpu(), float(logit.detach())


@torch.no_grad()
def mapa_logit(net, x):
    """Contribuicao de cada posicao para o logit, com sinal.

    logit = media(mapa) + vies, porque depois de layer4 so ha pooling medio e
    uma camada linear. A igualdade e conferida e o script para se ela falhar.
    """
    capt = {}
    h = net.backbone.layer4.register_forward_hook(lambda m, i, o: capt.__setitem__("a", o))
    try:
        logit = net(x)[0]
    finally:
        h.remove()
    lin = net.backbone.fc[1]
    mapa = (lin.weight[0].view(1, -1, 1, 1) * capt["a"]).sum(dim=1)[0]
    rec = mapa.mean() + lin.bias[0]
    assert abs(float(rec - logit)) < 1e-2 * max(1.0, abs(float(logit))), "mapa nao reconstroi o logit"
    return mapa.cpu(), float(logit)


def ampliar(mapa):
    return F.interpolate(mapa[None, None].float(), size=(IMG_SIZE, IMG_SIZE),
                         mode="bilinear", align_corners=False)[0, 0].numpy()


def normal01(a):
    return (a - a.min()) / (a.max() - a.min() + 1e-8)


def medidas(cam, mask):
    grande = ampliar(cam)
    if grande.max() <= 0:
        return None
    y, x = np.unravel_index(int(np.argmax(grande)), grande.shape)
    return {"pico_na_mama": bool(mask[y, x]),
            "massa_na_mama": float(grande[mask].sum() / (grande.sum() + 1e-8)),
            "area_mama": float(mask.mean())}


def corr(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    if a.std() < 1e-8 or b.std() < 1e-8:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def resumo(linhas):
    validas = [l for l in linhas if l is not None]
    if not validas:
        return {"n": 0}
    return {"n": len(validas),
            "pico_na_mama_pct": 100 * float(np.mean([l["pico_na_mama"] for l in validas])),
            "massa_na_mama_pct": 100 * float(np.mean([l["massa_na_mama"] for l in validas])),
            "area_mama_pct": 100 * float(np.mean([l["area_mama"] for l in validas]))}


def main():
    ckpt, frame_csv = achar("best_model.pt", "DIAG_CKPT"), achar("test_frame.csv", "DIAG_FRAME")
    pasta = achar_imagens()
    saida = Path(os.environ.get("DIAG_OUT", "/kaggle/working/diagnostico_gradcam"))
    saida.mkdir(parents=True, exist_ok=True)
    print(f"Dispositivo: {DEVICE}\nCheckpoint : {ckpt}\nFrame      : {frame_csv}\nImagens    : {pasta}")

    net = ResNet50Binary().to(DEVICE)
    net.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    net.eval()
    camadas = {"conv3": net.backbone.layer4[-1].conv3, "layer4": net.backbone.layer4[-1]}

    df = pd.read_csv(frame_csv).reset_index(drop=True)
    caminho = lambda r: pasta / f"{r['patient_id']}_{r['image_id']}.png"
    rng = np.random.default_rng(SEED)
    res = {}

    # ---------- B. amostra maior, por lateralidade e classe ----------
    grupos, linhas, medias = {}, {m: {} for m in camadas}, {m: {} for m in camadas}
    for lat in ("L", "R"):
        for classe in (0, 1):
            sub = df[(df["laterality"] == lat) & (df["cancer"] == classe)]
            k = min(N_POR_GRUPO, len(sub))
            if k:
                grupos[f"{lat}_{classe}"] = sub.iloc[rng.choice(len(sub), size=k, replace=False)]
    for nome, sub in grupos.items():
        for _, r in sub.iterrows():
            raw = carregar(caminho(r))
            x, mask = normalizar(raw), mascara_mama(raw)
            for m, camada in camadas.items():
                cam, _ = cam_gradiente(net, x, camada)
                linhas[m].setdefault(nome, []).append(medidas(cam, mask))
                if cam.max() > 0:
                    medias[m].setdefault(nome[0], []).append(normal01(ampliar(cam)))
    res["B_amostra"] = {m: {g: resumo(v) for g, v in d.items()} for m, d in linhas.items()}
    res["B_amostra_total"] = {m: resumo([l for v in d.values() for l in v]) for m, d in linhas.items()}

    # ---------- A. mesmas imagens do TCC: 2 primeiras positivas e 2 negativas ----------
    idx = list(df.index[df["cancer"] == 1][:2]) + list(df.index[df["cancer"] == 0][:2])
    fig, eixos = plt.subplots(len(idx), 4, figsize=(14, 3.5 * len(idx)), squeeze=False)
    res["A_mapa_logit"] = []
    for lin, i in enumerate(idx):
        raw = carregar(caminho(df.loc[i]))
        x, mask = normalizar(raw), mascara_mama(raw)
        conv3, logit = cam_gradiente(net, x, camadas["conv3"])
        layer4, _ = cam_gradiente(net, x, camadas["layer4"])
        ml, _ = mapa_logit(net, x)
        grande = ampliar(ml)
        fundo = ~mask
        res["A_mapa_logit"].append({
            "imagem": int(i), "cancer": int(df.loc[i, "cancer"]), "logit": logit,
            "contribuicao_media_mama": float(grande[mask].mean()) if mask.any() else None,
            "contribuicao_media_fundo": float(grande[fundo].mean()) if fundo.any() else None,
            "conv3": medidas(conv3, mask), "layer4": medidas(layer4, mask)})
        lim = float(np.abs(grande).max()) + 1e-8
        paineis = [(raw.permute(1, 2, 0).numpy(), {}, f"Imagem | cancer={df.loc[i, 'cancer']}"),
                   (normal01(ampliar(conv3)), {"cmap": "jet"}, "Grad-CAM conv3 (TCC)"),
                   (normal01(ampliar(layer4)), {"cmap": "jet"}, "Grad-CAM layer4"),
                   (grande, {"cmap": "RdBu_r", "vmin": -lim, "vmax": lim}, f"Mapa de logit | logit={logit:.2f}")]
        for ax, (im, kw, tit) in zip(eixos[lin], paineis):
            ax.imshow(im, **kw); ax.set_title(tit, fontsize=9); ax.axis("off")
    fig.tight_layout(); fig.savefig(saida / "comparacao_camadas.png", dpi=130); plt.close(fig)

    # ---------- C. espelhamento ----------
    amostra = df.iloc[rng.choice(len(df), size=min(N_FLIP, len(df)), replace=False)]
    res["C_flip"] = {}
    for m, camada in camadas.items():
        segue, preso = [], []
        for _, r in amostra.iterrows():
            x = normalizar(carregar(caminho(r)))
            a, _ = cam_gradiente(net, x, camada)
            b, _ = cam_gradiente(net, torch.flip(x, dims=[3]), camada)
            segue.append(corr(b.numpy(), torch.flip(a, dims=[1]).numpy()))
            preso.append(corr(b.numpy(), a.numpy()))
        res["C_flip"][m] = {"corr_acompanha_imagem": float(np.nanmean(segue)),
                            "corr_presa_a_posicao": float(np.nanmean(preso))}

    # ---------- D. imagem toda preta ----------
    x_preto = normalizar(torch.zeros(3, IMG_SIZE, IMG_SIZE))
    res["D_preto"] = {}
    mapas_preto = {}
    for m, camada in camadas.items():
        cam, logit = cam_gradiente(net, x_preto, camada)
        mapas_preto[m] = normal01(ampliar(cam)) if cam.max() > 0 else np.zeros((IMG_SIZE, IMG_SIZE))
        media_real = np.mean(sum(medias[m].values(), []), axis=0) if any(medias[m].values()) else None
        res["D_preto"][m] = {"logit": logit, "prob": float(torch.sigmoid(torch.tensor(logit))),
                             "mapa_vazio": bool(cam.max() <= 0),
                             "corr_com_mapa_medio_real": corr(mapas_preto[m], media_real) if media_real is not None else None}

    # ---------- E. pesos aleatorios em layer4 e na cabeca ----------
    aleatoria = copy.deepcopy(net)
    torch.manual_seed(SEED)
    for mod in list(aleatoria.backbone.layer4.modules()) + list(aleatoria.backbone.fc.modules()):
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            mod.reset_parameters()
    aleatoria.eval()
    amostra = df.iloc[rng.choice(len(df), size=min(N_ALEATORIO, len(df)), replace=False)]
    cam_al = {"conv3": aleatoria.backbone.layer4[-1].conv3, "layer4": aleatoria.backbone.layer4[-1]}
    res["E_pesos_aleatorios"] = {}
    for m, camada in camadas.items():
        cs = []
        for _, r in amostra.iterrows():
            x = normalizar(carregar(caminho(r)))
            a, _ = cam_gradiente(net, x, camada)
            b, _ = cam_gradiente(aleatoria, x, cam_al[m])
            cs.append(corr(a.numpy(), b.numpy()))
        res["E_pesos_aleatorios"][m] = {"corr_com_modelo_treinado": float(np.nanmean(cs))}

    # ---------- mapas medios e mapa da imagem preta ----------
    fig, eixos = plt.subplots(2, 3, figsize=(11, 7))
    for lin, m in enumerate(camadas):
        for col, lat in enumerate(("L", "R")):
            ax = eixos[lin, col]
            if medias[m].get(lat):
                ax.imshow(np.mean(medias[m][lat], axis=0), cmap="jet", vmin=0, vmax=1)
            ax.set_title(f"{m} | media das mamas {lat}", fontsize=9); ax.axis("off")
        eixos[lin, 2].imshow(mapas_preto[m], cmap="jet", vmin=0, vmax=1)
        eixos[lin, 2].set_title(f"{m} | imagem toda preta", fontsize=9); eixos[lin, 2].axis("off")
    fig.tight_layout(); fig.savefig(saida / "mapas_medios.png", dpi=130); plt.close(fig)

    (saida / "resultado.json").write_text(json.dumps(res, indent=2))
    print("\n" + "=" * 60 + "\nRESULTADO (mande este bloco e os 2 PNGs)\n" + "=" * 60)
    print(json.dumps(res, indent=2))
    print(f"\nSalvo em {saida}")


if __name__ == "__main__":
    main()
