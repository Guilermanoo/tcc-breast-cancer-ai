"""
============================================================
 TCC — Validação cruzada, arquiteturas alternativas e ensemble
 Complementa treino_v4.py, cobrindo o Objetivo Específico 7.

 PROTOCOLO
 ---------
 O conjunto de TESTE é exatamente o mesmo de treino_v4.py (mesma
 SEED, mesmo split_off), e permanece intocado. A validação cruzada
 acontece DENTRO do trainval: a cada fold, k-1 partes treinam e 1
 parte valida (early stopping + threshold), e o modelo resultante
 prediz sobre o teste fixo.

 Isso produz:
   - k estimativas independentes de AUC no teste  -> media +- desvio
   - predicoes out-of-fold (OOF) no trainval      -> calibra threshold
   - ensemble = media das predicoes dos k modelos -> SEM treino extra

 ORÇAMENTO DE GPU
 ----------------
 5 folds x 512px ~ 15h; o commit do Kaggle corta em 12h. Por isso o
 script é RETOMÁVEL: cada fold grava seus artefatos e, ao reiniciar,
 folds ja concluidos sao pulados. Rode em sessoes:

     FOLDS_TO_RUN = [0, 1]    # sessao 1
     FOLDS_TO_RUN = [2, 3]    # sessao 2
     FOLDS_TO_RUN = [4]       # sessao 3
     FOLDS_TO_RUN = []        # so agrega o que ja existe

 As arquiteturas alternativas rodam em UM fold apenas (o fold 0),
 o mesmo para todas — comparacao justa a custo de 1 treino cada.
============================================================
"""

import os, random, warnings, time, json, copy, glob, gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve

warnings.filterwarnings("ignore")

def _cfg(name, default):
    return globals().get(name, default)

# ============================================================
# CONFIGURAÇÃO
# ============================================================
SEED        = _cfg("SEED", 42)
IMG_SIZE    = _cfg("IMG_SIZE", 512)
BATCH_SIZE  = _cfg("BATCH_SIZE", 16)
ACCUM_STEPS = _cfg("ACCUM_STEPS", 1)

EPOCHS_FROZEN = _cfg("EPOCHS_FROZEN", 2)
EPOCHS_FULL   = _cfg("EPOCHS_FULL", 14)
PATIENCE      = _cfg("PATIENCE", 4)

LR_HEAD      = _cfg("LR_HEAD", 5e-4)
LR_BACKBONE  = _cfg("LR_BACKBONE", 5e-5)
WEIGHT_DECAY = _cfg("WEIGHT_DECAY", 1e-4)

USE_SAMPLER     = _cfg("USE_SAMPLER", False)
POS_WEIGHT_MODE = _cfg("POS_WEIGHT_MODE", "sqrt")
USE_AMP         = _cfg("USE_AMP", True)
USE_EMA         = _cfg("USE_EMA", True)
EMA_DECAY       = _cfg("EMA_DECAY", 0.999)
USE_TTA         = _cfg("USE_TTA", True)
CUDNN_BENCHMARK = _cfg("CUDNN_BENCHMARK", True)
AGG             = _cfg("AGG", "mean")

# --- validação cruzada ---
N_FOLDS      = _cfg("N_FOLDS", 5)
# None = roda todos os folds pendentes. Lista = roda só esses (sessões curtas).
FOLDS_TO_RUN = _cfg("FOLDS_TO_RUN", None)

# --- arquiteturas ---
# A ResNet50 roda em todos os folds (é o modelo de referência).
# As demais rodam só em ARCH_FOLD, para comparação a custo baixo.
ARCH_REF    = _cfg("ARCH_REF", "resnet50")
ARCHS_EXTRA = _cfg("ARCHS_EXTRA", ["efficientnet_b0", "convnext_tiny"])
ARCH_FOLD   = _cfg("ARCH_FOLD", 0)
# Permite partir a sessao tambem por arquitetura, e nao so por fold:
#     ARCHS_TO_RUN = ["resnet50"]        # so a validacao cruzada de referencia
#     ARCHS_TO_RUN = ["convnext_tiny"]   # so uma arquitetura alternativa
ARCHS_TO_RUN = _cfg("ARCHS_TO_RUN", None)
# ConvNeXt e EfficientNet consomem mais VRAM que a ResNet50 em 512px.
BATCH_BY_ARCH = _cfg("BATCH_BY_ARCH", {"convnext_tiny": 8, "efficientnet_b0": 12})

print(f"CONFIG -> {IMG_SIZE}px | {N_FOLDS} folds | ref={ARCH_REF} "
      f"| extras={ARCHS_EXTRA} (fold {ARCH_FOLD})")

# ============================================================
# 0. REPRODUTIBILIDADE / DEVICE
# ============================================================
def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = not CUDNN_BENCHMARK
    torch.backends.cudnn.benchmark = CUDNN_BENCHMARK

set_seed()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Shim de AMP: a API mudou de torch.cuda.amp para torch.amp.
try:
    from torch.amp import autocast as _autocast, GradScaler as _GradScaler
    def amp_autocast(): return _autocast("cuda", enabled=USE_AMP and DEVICE.type == "cuda")
    def make_scaler():  return _GradScaler("cuda", enabled=USE_AMP and DEVICE.type == "cuda")
except (ImportError, TypeError):
    from torch.cuda.amp import autocast as _autocast, GradScaler as _GradScaler
    def amp_autocast(): return _autocast(enabled=USE_AMP and DEVICE.type == "cuda")
    def make_scaler():  return _GradScaler(enabled=USE_AMP and DEVICE.type == "cuda")

print(f"Dispositivo: {DEVICE} | AMP: {USE_AMP}")

# ============================================================
# 1. CAMINHOS
# ============================================================
# Os caminhos precisam ser LITERALMENTE os mesmos do treino_v4.py. O filtro
# de existencia (p.exists(), adiante) usa DATA_DIR, logo um caminho diferente
# produz um `df` diferente, e `split_off` devolve outra particao de teste --
# caso em que a validacao cruzada mediria em cima de um teste que nao e o
# reportado no TCC. Falha silenciosa e cara: so apareceria ao comparar tabelas.
DATA_DIR = Path(_cfg("DATA_DIR", "/kaggle/input/datasets/theoviel/rsna-breast-cancer-512-pngs"))
CSV_PATH = Path(_cfg("CSV_PATH", "/kaggle/input/competitions/rsna-breast-cancer-detection/train.csv"))
# outputs/test_frame.csv gravado pelo treino_v4: se disponivel, o teste e
# conferido contra ele ANTES de qualquer GPU.
PREV_TEST_FRAME = _cfg("PREV_TEST_FRAME", None)
OUT      = Path(_cfg("OUTPUT_DIR", "/kaggle/working/outputs_cv"))
FOLDS_DIR = OUT / "folds"
FOLDS_DIR.mkdir(parents=True, exist_ok=True)

# --- ponte entre sessoes do Kaggle ---------------------------------------
# /kaggle/working e zerado a cada sessao. Para que a retomada funcione, os
# artefatos dos folds ja treinados precisam ser trazidos de volta: comite a
# sessao (Save & Run All), adicione a saida dessa versao como Input da
# proxima e aponte PREV_RUN para ela. Sem isso, cada sessao recomeca do zero.
#
#     PREV_RUN = "/kaggle/input/tcc-cv/outputs_cv/folds"
#
# Aceita uma lista: a retomada e uma corrente (sessao 3 aponta para a saida da
# sessao 2, que ja carrega as copias da 1). Se uma sessao intermediaria falhar,
# a corrente arrebenta; poder apontar varias origens evita perder folds.
PREV_RUN = _cfg("PREV_RUN", None)
if PREV_RUN:
    import shutil
    origens = [PREV_RUN] if isinstance(PREV_RUN, (str, Path)) else list(PREV_RUN)
    copiados = 0
    for o in origens:
        origem = Path(o)
        if not origem.exists():
            raise FileNotFoundError(
                f"PREV_RUN aponta para {origem}, que nao existe. Confira o nome "
                f"do dataset de entrada em 'Add Input -> Notebook Output'.")
        for f in sorted(origem.glob("*")):
            destino = FOLDS_DIR / f.name
            if f.is_file() and not destino.exists():
                shutil.copy2(f, destino)
                copiados += 1
    print(f"Retomada: {copiados} arquivo(s) recuperados de {len(origens)} origem(ns)")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ============================================================
# 2. CSV + SPLIT  (idêntico ao treino_v4.py — mesmo teste)
# ============================================================
df = pd.read_csv(CSV_PATH)
df["img_path"] = df.apply(
    lambda r: DATA_DIR / f"{r['patient_id']}_{r['image_id']}.png", axis=1)
df = df[df["img_path"].apply(lambda p: p.exists())].reset_index(drop=True)

def split_off(frame, n_splits, seed=SEED):
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rest, hold = next(sgkf.split(frame, frame["cancer"], groups=frame["patient_id"]))
    return frame.iloc[rest].reset_index(drop=True), frame.iloc[hold].reset_index(drop=True)

trainval_df, test_df = split_off(df, n_splits=5)   # MESMO teste do treino_v4
print(f"\ntrainval: {len(trainval_df)} imagens | teste: {len(test_df)} imagens")
print(f"positivos no teste: {int(test_df['cancer'].sum())}")

# Conferencia do protocolo, em segundos e antes de qualquer GPU. Sem ela, uma
# divergencia de caminho, de versao do dataset ou do scikit-learn so seria
# notada depois de horas de treino -- ou nunca.
if PREV_TEST_FRAME:
    _ref = pd.read_csv(PREV_TEST_FRAME)
    _a = set(zip(test_df["patient_id"], test_df["image_id"]))
    _b = set(zip(_ref["patient_id"], _ref["image_id"]))
    if _a != _b:
        raise AssertionError(
            f"O conjunto de teste DIFERE do treino_v4: {len(_a)} vs {len(_b)} imagens, "
            f"{len(_a ^ _b)} divergentes. Confira DATA_DIR/CSV_PATH e a versao do dataset. "
            f"Prosseguir invalidaria a comparacao com os numeros ja reportados.")
    print(f"OK: conjunto de teste identico ao do treino_v4 ({len(_a)} imagens).")
else:
    print("[aviso] PREV_TEST_FRAME nao informado: a identidade do conjunto de "
          "teste com o treino_v4 nao foi verificada.")

# Folds da CV, agrupados por paciente e estratificados por classe.
sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
FOLDS = list(sgkf.split(trainval_df, trainval_df["cancer"],
                        groups=trainval_df["patient_id"]))
for k, (tr, va) in enumerate(FOLDS):
    pos = int(trainval_df.iloc[va]["cancer"].sum())
    print(f"  fold {k}: treino {len(tr)} | val {len(va)} ({pos} positivos)")

# ============================================================
# 3. TRANSFORMS / DATASET
# ============================================================
# IDENTICO ao treino_v4.py, propositalmente. Se a augmentation divergir, a
# media +- desvio produzida aqui nao e a variancia do modelo da v4, e sim de
# outro modelo -- mas seria lida no TCC como "validacao cruzada da v4".
# RandomVerticalFlip fica de fora: numa mamografia o flip vertical joga a
# parede toracica para baixo, orientacao que nao existe no exame real.
train_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    transforms.RandomErasing(p=0.25, scale=(0.02, 0.08)),
])
eval_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

class MammographyDataset(Dataset):
    def __init__(self, frame, transform):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        r = self.frame.iloc[i]
        img = Image.open(r["img_path"]).convert("RGB")
        return self.transform(img), torch.tensor(float(r["cancer"])), i

loader_kw = dict(num_workers=4, pin_memory=True,
                 persistent_workers=True, prefetch_factor=4)

test_dataset = MammographyDataset(test_df, eval_transforms)

# ============================================================
# 4. FÁBRICA DE MODELOS
# ============================================================
# Cada arquitetura difere no nome da camada de classificação e na camada
# alvo do Grad-CAM. O wrapper abaixo uniformiza as duas coisas para que o
# resto do script não precise saber qual rede está rodando.
def make_backbone(arch):
    """Retorna (modelo, nome_da_cabeca, funcao_que_devolve_a_camada_do_gradcam)."""
    if arch == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.fc.in_features, 1))
        return m, "fc", lambda b: b.layer4[-1].conv3

    if arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier = nn.Sequential(nn.Dropout(0.4),
                                     nn.Linear(m.classifier[-1].in_features, 1))
        return m, "classifier", lambda b: b.features[-1]

    if arch == "convnext_tiny":
        m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        # Substitui só a Linear final: a LayerNorm2d e o Flatten do classificador
        # original são parte do pre-processamento da cabeça e devem ser mantidos.
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1)
        return m, "classifier", lambda b: b.features[-1]

    raise ValueError(f"arquitetura desconhecida: {arch}")

class BinaryNet(nn.Module):
    def __init__(self, arch, freeze_backbone=True):
        super().__init__()
        self.arch = arch
        # O nome da cabeça é guardado como string, e não como submódulo: atribuir
        # o módulo a um atributo o registraria duas vezes em .parameters(), e o
        # otimizador rejeitaria os parâmetros duplicados.
        self.backbone, self._head_name, self._cam_fn = make_backbone(arch)
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            for p in self.head_parameters():
                p.requires_grad = True

    def forward(self, x):
        return self.backbone(x).reshape(-1)

    def head_parameters(self):
        return list(getattr(self.backbone, self._head_name).parameters())

    def cam_layer(self):
        return self._cam_fn(self.backbone)

    def unfreeze_all(self):
        for p in self.parameters():
            p.requires_grad = True

class ModelEMA:
    def __init__(self, model, decay=EMA_DECAY):
        self.module = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        for ema_v, m_v in zip(self.module.state_dict().values(),
                              model.state_dict().values()):
            if ema_v.dtype.is_floating_point:
                ema_v.mul_(d).add_(m_v.detach(), alpha=1.0 - d)
            else:
                ema_v.copy_(m_v)

# ============================================================
# 5. MÉTRICAS
# ============================================================
def aggregate_by_breast(frame, probs, how=AGG):
    tmp = frame[["patient_id", "laterality", "cancer"]].copy()
    tmp["prob"] = probs
    g = tmp.groupby(["patient_id", "laterality"]).agg(
        cancer=("cancer", "max"), prob=("prob", how)).reset_index()
    return g["cancer"].values, g["prob"].values

@torch.no_grad()
def predict(net, loader, use_tta=USE_TTA):
    net.eval()
    probs, order = [], []
    for imgs, _, idxs in loader:
        imgs = imgs.to(DEVICE, non_blocking=True).to(memory_format=torch.channels_last)
        with amp_autocast():
            logits = net(imgs)
            if use_tta:
                logits = (logits + net(torch.flip(imgs, dims=[3]))) / 2.0
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        order.append(idxs.numpy())
    probs = np.concatenate(probs)
    order = np.concatenate(order)
    return probs[np.argsort(order)]

def auc_breast(frame, probs):
    y, p = aggregate_by_breast(frame, probs)
    return float(roc_auc_score(y, p))

scaler = make_scaler()

def train_epoch(net, loader, crit, opt, ema=None):
    net.train()
    total, seen = 0.0, 0
    opt.zero_grad(set_to_none=True)
    for i, (imgs, lbls, _) in enumerate(loader):
        imgs = imgs.to(DEVICE, non_blocking=True).to(memory_format=torch.channels_last)
        lbls = lbls.to(DEVICE, non_blocking=True)
        with amp_autocast():
            loss = crit(net(imgs), lbls) / ACCUM_STEPS
        scaler.scale(loss).backward()
        if (i + 1) % ACCUM_STEPS == 0:
            scaler.step(opt); scaler.update()
            opt.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(net)
        total += loss.item() * ACCUM_STEPS * len(lbls)
        seen  += len(lbls)
    return total / max(seen, 1)

# ============================================================
# 6. TREINO DE UM FOLD
# ============================================================
def fold_tag(arch, fold):
    return f"{arch}_fold{fold}"

def fold_done(arch, fold):
    return (FOLDS_DIR / f"{fold_tag(arch, fold)}_metrics.json").exists()

def train_fold(arch, fold):
    """Treina um fold e grava: metricas, probabilidades de val (OOF) e de teste."""
    tag = fold_tag(arch, fold)
    tr_idx, va_idx = FOLDS[fold]
    tr_df = trainval_df.iloc[tr_idx].reset_index(drop=True)
    va_df = trainval_df.iloc[va_idx].reset_index(drop=True)

    bs = BATCH_BY_ARCH.get(arch, BATCH_SIZE)
    set_seed(SEED + fold)   # semente por fold: folds diferentes, protocolo igual

    tr_ds = MammographyDataset(tr_df, train_transforms)
    va_ds = MammographyDataset(va_df, eval_transforms)

    if USE_SAMPLER:
        counts = tr_df["cancer"].value_counts().sort_index().values
        w = 1.0 / torch.tensor(counts, dtype=torch.float32)
        sw = w[tr_df["cancer"].values]
        tr_loader = DataLoader(tr_ds, batch_size=bs,
                               sampler=WeightedRandomSampler(sw, len(sw), True), **loader_kw)
    else:
        tr_loader = DataLoader(tr_ds, batch_size=bs, shuffle=True,
                               drop_last=True, **loader_kw)
    va_loader = DataLoader(va_ds, batch_size=bs * 2, shuffle=False, **loader_kw)
    te_loader = DataLoader(test_dataset, batch_size=bs * 2, shuffle=False, **loader_kw)

    ratio = (tr_df["cancer"] == 0).sum() / max((tr_df["cancer"] == 1).sum(), 1)
    pw = {"full": ratio, "sqrt": float(np.sqrt(ratio)), "none": 1.0}[POS_WEIGHT_MODE]
    crit = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pw], dtype=torch.float32, device=DEVICE))

    net = BinaryNet(arch, freeze_backbone=True).to(DEVICE).to(memory_format=torch.channels_last)
    ema = ModelEMA(net) if USE_EMA else None
    ckpt = FOLDS_DIR / f"{tag}.pt"

    print(f"\n{'=' * 60}\n{tag} | batch {bs} | pos_weight {pw:.2f}\n{'=' * 60}")

    best_auc, best_ep, stale = 0.0, -1, 0
    hist = []

    def step_eval(ep_global):
        nonlocal best_auc, best_ep, stale
        p = predict(ema.module if ema else net, va_loader)
        a = auc_breast(va_df, p)
        hist.append(a)
        if a > best_auc:
            best_auc, best_ep, stale = a, ep_global, 0
            torch.save((ema.module if ema else net).state_dict(), ckpt)
            print(f"    AUC(val,mama)={a:.4f}  <- melhor, salvo")
        else:
            stale += 1
            print(f"    AUC(val,mama)={a:.4f}  (sem ganho {stale}/{PATIENCE})")
        return stale >= PATIENCE

    # fase 1 — cabeça
    opt = optim.AdamW([p for p in net.parameters() if p.requires_grad],
                      lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    for ep in range(1, EPOCHS_FROZEN + 1):
        t0 = time.time()
        loss = train_epoch(net, tr_loader, crit, opt, ema)
        print(f"  [f1] ep {ep}/{EPOCHS_FROZEN} loss={loss:.4f} ({time.time()-t0:.0f}s)")
        step_eval(ep)

    # fase 2 — rede completa
    stale = 0   # a paciencia conta so o fine-tuning, nao as epocas da cabeca
    net.unfreeze_all()
    head = net.head_parameters()
    head_ids = {id(p) for p in head}
    bb = [p for p in net.parameters() if id(p) not in head_ids]
    opt = optim.AdamW([{"params": head, "lr": LR_HEAD},
                       {"params": bb,   "lr": LR_BACKBONE}], weight_decay=WEIGHT_DECAY)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_FULL)
    for ep in range(1, EPOCHS_FULL + 1):
        t0 = time.time()
        loss = train_epoch(net, tr_loader, crit, opt, ema)
        sched.step()
        print(f"  [f2] ep {ep}/{EPOCHS_FULL} loss={loss:.4f} ({time.time()-t0:.0f}s)")
        if step_eval(EPOCHS_FROZEN + ep):
            print("  early stopping")
            break

    # restaura o melhor checkpoint e grava as predições
    net.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    p_val  = predict(net, va_loader)
    p_test = predict(net, te_loader)
    np.save(FOLDS_DIR / f"{tag}_val.npy",  p_val)
    np.save(FOLDS_DIR / f"{tag}_test.npy", p_test)
    va_df[["patient_id", "laterality", "cancer"]].to_csv(
        FOLDS_DIR / f"{tag}_valframe.csv", index=False)

    # A configuracao vai junto: sem ela, artefatos de uma ablacao a 384px ou com
    # AGG="max" deixados no mesmo diretorio entrariam na media +- desvio sem
    # nenhum sinal, produzindo um numero errado e plausivel.
    met = {"arch": arch, "fold": fold, "best_epoch": best_ep,
           "val_auc_breast": best_auc,
           "test_auc_breast": auc_breast(test_df, p_test),
           "test_auc_img": float(roc_auc_score(test_df["cancer"].values, p_test)),
           "history_val_auc": hist, "batch_size": bs, "pos_weight": float(pw),
           "img_size": IMG_SIZE, "seed": SEED, "n_folds": N_FOLDS, "agg": AGG,
           "n_test": len(test_df)}
    (FOLDS_DIR / f"{tag}_metrics.json").write_text(json.dumps(met, indent=2))
    print(f"  -> teste AUC(mama)={met['test_auc_breast']:.4f}")

    # Limpeza entre folds. empty_cache() so devolve blocos LIVRES, entao os
    # estados do AdamW (~200 MB apos unfreeze_all), o scheduler e os loaders
    # precisam sair de escopo antes. Os loaders importam ainda mais: sao
    # recriados a cada fold com persistent_workers=True, 4 workers cada, e os
    # buffers de prefetch somam alguns GB de RAM do host por fold.
    del net, ema, opt, sched, crit, tr_loader, va_loader, te_loader, step_eval
    gc.collect()
    torch.cuda.empty_cache()
    return met

# ============================================================
# 7. EXECUÇÃO (retomável)
# ============================================================
tarefas = [(ARCH_REF, k) for k in range(N_FOLDS)]
tarefas += [(a, ARCH_FOLD) for a in ARCHS_EXTRA]

if FOLDS_TO_RUN is not None:
    tarefas = [(a, k) for a, k in tarefas if k in FOLDS_TO_RUN]
if ARCHS_TO_RUN is not None:
    tarefas = [(a, k) for a, k in tarefas if a in ARCHS_TO_RUN]

# Os dois filtros se aplicam em AND, e o kernel do Kaggle mantem os globais
# entre celulas: um ARCHS_TO_RUN esquecido de uma celula anterior pode zerar a
# selecao sem erro nenhum, e a sessao inteira passaria direto para a agregacao
# sem treinar nada. Melhor falhar alto.
if FOLDS_TO_RUN is not None:
    fora = set(FOLDS_TO_RUN) - set(range(N_FOLDS))
    assert not fora, f"FOLDS_TO_RUN contem fold(s) inexistente(s): {sorted(fora)}"
if not tarefas and FOLDS_TO_RUN != []:
    raise AssertionError(
        f"Nenhuma tarefa selecionada. FOLDS_TO_RUN={FOLDS_TO_RUN}, "
        f"ARCHS_TO_RUN={ARCHS_TO_RUN}. Use FOLDS_TO_RUN=[] se a intencao era "
        f"apenas agregar o que ja existe.")

pendentes = [(a, k) for a, k in tarefas if not fold_done(a, k)]
print(f"\n{len(tarefas)} tarefa(s) nesta sessao | {len(pendentes)} pendente(s)")
for a, k in tarefas:
    if fold_done(a, k):
        print(f"  pulando {fold_tag(a, k)} (ja concluido)")

# Uma falha numa tarefa nao pode levar a agregacao junto: a arquitetura com
# maior risco de OOM e a ultima da fila, e abortar ali descartaria o resumo de
# tudo que ja treinou. Os artefatos em disco bastam para agregar o que deu certo.
falhas = []
for a, k in pendentes:
    try:
        train_fold(a, k)
    except Exception as exc:
        falhas.append((fold_tag(a, k), f"{type(exc).__name__}: {exc}"))
        print(f"\n  FALHOU {fold_tag(a, k)} -> {type(exc).__name__}: {exc}")
        gc.collect()
        torch.cuda.empty_cache()
if falhas:
    print(f"\n{len(falhas)} tarefa(s) falharam:")
    for t, e in falhas:
        print(f"  {t}: {e}")

# ============================================================
# 8. AGREGAÇÃO — média ± desvio e ensemble
# ============================================================
# Varre o diretorio: funciona com o que existir, mesmo que os folds
# tenham sido rodados em sessoes diferentes.
registros, descartados = [], []
_conf_atual = {"img_size": IMG_SIZE, "seed": SEED, "n_folds": N_FOLDS, "agg": AGG}
for f in sorted(glob.glob(str(FOLDS_DIR / "*_metrics.json"))):
    r = json.loads(Path(f).read_text())
    # Artefatos de outra configuracao (outra resolucao, outro AGG, outro
    # N_FOLDS) nao podem entrar na media: o numero sairia errado e plausivel.
    # Registros antigos, sem esses campos, passam com aviso.
    divergente = {k: (r.get(k), v) for k, v in _conf_atual.items()
                  if k in r and r[k] != v}
    if divergente:
        descartados.append((Path(f).name, divergente))
        continue
    registros.append(r)

if descartados:
    print("\n[ATENCAO] registros descartados por configuracao divergente:")
    for nome, d in descartados:
        print(f"  {nome}: " + ", ".join(
            f"{k}={got!r} (atual {want!r})" for k, (got, want) in d.items()))

if not registros:
    print("\nNenhum fold concluido ainda — nada a agregar.")
else:
    res = pd.DataFrame(registros).sort_values(["arch", "fold"])
    print("\n" + "=" * 60)
    print("RESULTADOS POR FOLD")
    print("=" * 60)
    print(res[["arch", "fold", "best_epoch", "val_auc_breast",
               "test_auc_breast", "test_auc_img"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # --- média ± desvio da CV (só a arquitetura de referência) ---
    ref = res[res["arch"] == ARCH_REF]
    resumo = {}
    if len(ref) >= 2:
        m, s = ref["test_auc_breast"].mean(), ref["test_auc_breast"].std(ddof=1)
        mi, si = ref["test_auc_img"].mean(), ref["test_auc_img"].std(ddof=1)
        resumo = {"arch": ARCH_REF, "n_folds": int(len(ref)),
                  "test_auc_breast_mean": float(m), "test_auc_breast_std": float(s),
                  "test_auc_img_mean": float(mi), "test_auc_img_std": float(si)}
        print(f"\nValidacao cruzada ({len(ref)} folds, {ARCH_REF}):")
        # Formato pedido pelo orientador: valor +- desvio, sem casas sobrando.
        print(f"  AUC(mama)  = {m:.3f} +- {s:.3f}")
        print(f"  AUC(imagem)= {mi:.3f} +- {si:.3f}")
    else:
        print(f"\n[CV] apenas {len(ref)} fold(s) de {ARCH_REF}: "
              f"sao necessarios >=2 para reportar desvio.")

    # A corrente de retomada pode arrebentar em silencio: sem este aviso, uma CV
    # de 3 folds seria reportada como se fossem os 5 planejados.
    if len(ref) != N_FOLDS:
        print(f"\n  *** ATENCAO: validacao cruzada INCOMPLETA — {len(ref)} de "
              f"{N_FOLDS} folds de {ARCH_REF}. Nao reporte como CV de "
              f"{N_FOLDS} folds no texto. ***")

    # --- ensemble: media das probabilidades dos folds ---
    def ensemble_auc(tags):
        arqs = [FOLDS_DIR / f"{t}_test.npy" for t in tags]
        # Filtra por comprimento antes de agregar: um .npy vindo de um PREV_RUN
        # cujo `df` filtrado era diferente estouraria o broadcast do np.mean
        # depois de todo o treino, levando a agregacao inteira junto.
        arqs = [a for a in arqs if a.exists()
                and np.load(a, mmap_mode="r").shape[0] == len(test_df)]
        if len(arqs) < 2:
            return None
        P = np.mean([np.load(a) for a in arqs], axis=0)
        return float(roc_auc_score(test_df["cancer"].values, P)), auc_breast(test_df, P), len(arqs)

    print("\n" + "=" * 60)
    print("ENSEMBLE (media das probabilidades — sem treino adicional)")
    print("=" * 60)
    ens = {}

    e = ensemble_auc([fold_tag(ARCH_REF, k) for k in range(N_FOLDS)])
    if e:
        ens["folds_" + ARCH_REF] = {"auc_img": e[0], "auc_breast": e[1], "n_modelos": e[2]}
        print(f"  {ARCH_REF}, {e[2]} folds        : AUC(mama)={e[1]:.4f}")

    tags_arch = [fold_tag(a, ARCH_FOLD) for a in [ARCH_REF] + list(ARCHS_EXTRA)]
    e = ensemble_auc(tags_arch)
    if e:
        ens["arquiteturas"] = {"auc_img": e[0], "auc_breast": e[1], "n_modelos": e[2]}
        print(f"  {e[2]} arquiteturas (fold {ARCH_FOLD}): AUC(mama)={e[1]:.4f}")

    todos = [Path(p).name.replace("_test.npy", "")
             for p in glob.glob(str(FOLDS_DIR / "*_test.npy"))]
    e = ensemble_auc(todos)
    if e:
        ens["todos"] = {"auc_img": e[0], "auc_breast": e[1], "n_modelos": e[2]}
        print(f"  todos os {e[2]} modelos      : AUC(mama)={e[1]:.4f}")

    # --- threshold calibrado nas predicoes OOF, nunca no teste ---
    oof_p, oof_y = [], []
    for k in range(N_FOLDS):
        t = fold_tag(ARCH_REF, k)
        fp, fv = FOLDS_DIR / f"{t}_val.npy", FOLDS_DIR / f"{t}_valframe.csv"
        if fp.exists() and fv.exists():
            vf, pv = pd.read_csv(fv), np.load(fp)
            if len(pv) != len(vf):
                print(f"  [aviso] {t}: {len(pv)} probabilidades para {len(vf)} "
                      f"linhas — fold ignorado no OOF.")
                continue
            y, p = aggregate_by_breast(vf, pv)
            oof_y.append(y); oof_p.append(p)
    thr = None
    if oof_y:
        y = np.concatenate(oof_y); p = np.concatenate(oof_p)
        prec, rec, t = precision_recall_curve(y, p)
        f1s = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
        thr = float(t[int(np.nanargmax(f1s[:-1]))])
        print(f"\nThreshold (max F1 sobre {len(y)} mamas OOF): {thr:.4f}")
        print("  [atencao] em rastreamento o F1 maximo cai num ponto de recall "
              "baixo.\n  Considere fixar um recall-alvo em vez de maximizar F1.")

    (OUT / "cv_resumo.json").write_text(json.dumps(
        {"por_fold": registros, "cv": resumo, "ensemble": ens,
         "threshold_oof": thr}, indent=2, default=str))
    res.to_csv(OUT / "cv_por_fold.csv", index=False)
    print(f"\nSalvo em {OUT}/cv_resumo.json e cv_por_fold.csv")
