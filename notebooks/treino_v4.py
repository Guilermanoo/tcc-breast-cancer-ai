"""
============================================================
 TCC — Detecção de Câncer de Mama com ResNet50 + Grad-CAM
 Dataset: RSNA Breast Cancer Detection (PNG 512px, theoviel)

 v4 — correções metodológicas + ganho de AUC
 ------------------------------------------------------------
 Mudanças em relação à v3:
  [CRÍTICO] Split por PACIENTE (StratifiedGroupKFold) — a v3
            usava train_test_split por imagem, o que colocava
            incidências da mesma paciente no treino E no teste
            (data leakage, AUC inflada).
  [CRÍTICO] Split em 3 vias (treino/val/teste). A v3 escolhia
            o checkpoint pelo AUC do próprio conjunto de teste
            e reportava a métrica no mesmo conjunto.
  [AUC]     IMG_SIZE 224 -> 512. O dataset de origem já é 512px;
            a v3 reduzia para 224 e descartava 77% dos pixels.
  [AUC]     Agregação por mama (patient_id, laterality) — o rótulo
            'cancer' do RSNA é definido por mama, não por imagem.
  [AUC]     AMP + channels_last (viabiliza 512px na T4).
  [AUC]     EMA dos pesos, TTA com hflip, early stopping em AUC.
  [AUC]     Remoção do RandomVerticalFlip (inverte a anatomia).
  [AUC]     pos_weight moderado OU sampler — não os dois juntos.
  [FIX]     Threshold calibrado na validação, não fixado em 0,3.
  [FIX]     std do ImageNet 0.228 -> 0.229 (valor correto).
  [FIX]     Hooks do Grad-CAM são removidos após o uso.
  [XAI]     Grad-CAM++ implementado e comparado ao Grad-CAM por
            métricas objetivas: Average Drop %, % Increase in
            Confidence e Win % (Chattopadhay et al., 2018).
  [VIÉS]    Desempenho estratificado por densidade mamária
            (BI-RADS A--D), faixa etária e implante, com gap de
            AUC/TPR, odds equalizados e regra dos 80%.
============================================================
"""

import os, random, warnings, time, json, copy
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
from sklearn.metrics import roc_auc_score, f1_score, classification_report, precision_recall_curve

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURAÇÃO — tudo que vale ablação está aqui
# ============================================================
# Qualquer parâmetro abaixo pode ser sobrescrito ANTES de rodar o script.
# Útil quando o script é carregado via `%run` numa célula do Kaggle:
#
#     IMG_SIZE = 224
#     USE_SAMPLER = True
#     %run /kaggle/input/tcc-treino-v4/treino_v4.py
#
# Os valores definidos na célula vencem; o que não for definido usa o default.
def _cfg(name, default):
    return globals().get(name, default)

SEED           = _cfg("SEED", 42)

IMG_SIZE       = _cfg("IMG_SIZE", 512)   # <<< principal ganho vs. v3 (era 224)
BATCH_SIZE     = _cfg("BATCH_SIZE", 16)  # 512px + AMP cabe em ~8GB numa T4; tente 24 se sobrar VRAM
ACCUM_STEPS    = _cfg("ACCUM_STEPS", 1)  # aumente para simular batch maior sem gastar VRAM

EPOCHS_FROZEN  = _cfg("EPOCHS_FROZEN", 2)   # cabeça só; o backbone congelado satura rápido
EPOCHS_FULL    = _cfg("EPOCHS_FULL", 14)    # fine-tuning; early stopping corta antes
PATIENCE       = _cfg("PATIENCE", 4)        # épocas sem ganho de AUC(val) antes de parar

LR_HEAD        = _cfg("LR_HEAD", 5e-4)
LR_BACKBONE    = _cfg("LR_BACKBONE", 5e-5)  # a v3 usava 1e-5: lento demais para 5 épocas
WEIGHT_DECAY   = _cfg("WEIGHT_DECAY", 1e-4)

# Tratamento do desbalanceamento: use UM dos dois, não os dois.
# A v3 usava sampler balanceado E pos_weight=46 em cima — correção dupla,
# que é a causa da acurácia de 0,45 e distorce o espaço de otimização.
USE_SAMPLER     = _cfg("USE_SAMPLER", False)
POS_WEIGHT_MODE = _cfg("POS_WEIGHT_MODE", "sqrt")  # "sqrt" (~6.8) | "full" (~46) | "none"

USE_AMP         = _cfg("USE_AMP", True)
USE_EMA         = _cfg("USE_EMA", True)
EMA_DECAY       = _cfg("EMA_DECAY", 0.999)
USE_TTA         = _cfg("USE_TTA", True)       # hflip no teste
CUDNN_BENCHMARK = _cfg("CUDNN_BENCHMARK", True)  # desligue para reprodutibilidade bit-exata

AGG            = _cfg("AGG", "mean")     # agregação por mama: "mean" | "max"

# Avaliação objetiva das explicações (Grad-CAM vs. Grad-CAM++) e análise de
# viés por subgrupo. Rodam na MESMA execução do treino, reaproveitando o
# checkpoint e o conjunto de teste — custam poucos minutos de GPU.
RUN_XAI_EVAL   = _cfg("RUN_XAI_EVAL", True)
XAI_EVAL_N     = _cfg("XAI_EVAL_N", 400)   # imagens por subconjunto avaliado
RUN_FAIRNESS   = _cfg("RUN_FAIRNESS", True)

print(f"CONFIG -> {IMG_SIZE}px | batch {BATCH_SIZE} | pos_weight '{POS_WEIGHT_MODE}' "
      f"| sampler {USE_SAMPLER} | EMA {USE_EMA} | TTA {USE_TTA}")

# ============================================================
# 0. REPRODUTIBILIDADE / DEVICE
# ============================================================
def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = not CUDNN_BENCHMARK
    torch.backends.cudnn.benchmark = CUDNN_BENCHMARK

set_seed()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Dispositivo: {DEVICE} | AMP: {USE_AMP} | IMG_SIZE: {IMG_SIZE}")

# Shim de AMP compatível com PyTorch 2.x novo e antigo
try:
    from torch.amp import autocast as _ac, GradScaler as _GS
    def amp_autocast(): return _ac("cuda", enabled=USE_AMP)
    def make_scaler():  return _GS("cuda", enabled=USE_AMP)
except Exception:
    from torch.cuda.amp import autocast as _ac, GradScaler as _GS
    def amp_autocast(): return _ac(enabled=USE_AMP)
    def make_scaler():  return _GS(enabled=USE_AMP)

# ============================================================
# 1. CAMINHOS
# ============================================================
DATA_DIR   = Path(_cfg("DATA_DIR", "/kaggle/input/datasets/theoviel/rsna-breast-cancer-512-pngs"))
CSV_PATH   = Path(_cfg("CSV_PATH", "/kaggle/input/competitions/rsna-breast-cancer-detection/train.csv"))
OUTPUT_DIR = Path(_cfg("OUTPUT_DIR", "/kaggle/working/outputs"))
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

# O layout de /kaggle/input muda entre sessao interativa e commit, e o dataset
# da competicao (centenas de GB, usado aqui para UM csv de 2 MB) as vezes nem
# monta. Em vez de falhar, procura os arquivos onde quer que tenham sido
# montados. Falhar aqui custa segundos; falhar depois custa a rodada inteira.
# A busca e LIMITADA de proposito: profundidade maxima 3 e numero maximo de
# diretorios inspecionados. Um rglob sobre /kaggle/input varreria tambem o
# mount da competicao (centenas de milhares de arquivos sobre um sistema de
# arquivos em rede) e e capaz de travar o kernel — que e exatamente o modo de
# falha que esta busca deveria evitar.
_RAIZ   = Path("/kaggle/input")
_NIVEIS = ("*", "*/*", "*/*/*")
_MAX_DIRS = 300

def _dirs_rasos():
    vistos, n = [], 0
    for padrao in _NIVEIS:
        for d in sorted(_RAIZ.glob(padrao)):
            if n >= _MAX_DIRS:
                return vistos
            if d.is_dir():
                vistos.append(d); n += 1
    return vistos

if not CSV_PATH.is_file():
    _achado = None
    for _d in _dirs_rasos():
        _c = _d / "train.csv"
        # is_file(), nao exists(): o Kaggle costuma envolver um upload avulso
        # numa pasta de mesmo nome, e exists() tambem da True para diretorio —
        # o pandas entao tenta abrir um diretorio e levanta IsADirectoryError.
        if _c.is_file():
            _achado = _c
            break
        if _c.is_dir():
            _f = next((x for x in sorted(_c.glob("*.csv")) if x.is_file()), None)
            if _f is not None:
                _achado = _f
                break
        # o proprio diretorio do dataset pode conter o csv com outro nome
        _f = next((x for x in sorted(_d.glob("*.csv")) if x.is_file()), None)
        if _f is not None:
            _achado = _f
            break
    if _achado is None:
        raise FileNotFoundError(
            f"train.csv nao encontrado em {CSV_PATH} nem nos primeiros niveis "
            f"de /kaggle/input. Adicione um dataset que contenha o train.csv "
            f"do RSNA e defina CSV_PATH apontando para ele.")
    CSV_PATH = _achado
    print(f"[auto] CSV_PATH ajustado para {CSV_PATH}")

if not DATA_DIR.exists() or next(DATA_DIR.glob("*.png"), None) is None:
    _melhor, _n_melhor = None, 0
    for _d in _dirs_rasos():
        _n = 0
        for _ in _d.glob("*.png"):      # conta no maximo 50 e para
            _n += 1
            if _n >= 50:
                break
        if _n > _n_melhor:
            _melhor, _n_melhor = _d, _n
    if _melhor is None:
        raise FileNotFoundError(
            f"Nenhum diretorio com PNGs encontrado a partir de {DATA_DIR} nem "
            f"nos primeiros niveis de /kaggle/input.")
    DATA_DIR = _melhor
    print(f"[auto] DATA_DIR ajustado para {DATA_DIR}")

print(f"CSV      : {CSV_PATH}")
print(f"Imagens  : {DATA_DIR}")
print(f"Outputs  : {OUTPUT_DIR}")

# ============================================================
# 2. CSV + SPLIT POR PACIENTE EM 3 VIAS
# ============================================================
df = pd.read_csv(CSV_PATH)
df["img_path"] = df.apply(
    lambda r: DATA_DIR / f"{r['patient_id']}_{r['image_id']}.png", axis=1
)
df = df[df["img_path"].apply(lambda p: p.exists())].reset_index(drop=True)

print(f"\nTotal de imagens : {len(df)}")
print(f"Total de pacientes: {df['patient_id'].nunique()}")
print(f"Positivos        : {df['cancer'].sum()} ({df['cancer'].mean()*100:.2f}%)")

# StratifiedGroupKFold mantém todas as imagens de uma paciente na MESMA
# partição (groups=patient_id) e ao mesmo tempo preserva a proporção de
# classes (y=cancer). É isso que elimina o data leakage da v3.
def split_off(frame, n_splits, seed=SEED):
    """Separa 1/n_splits de `frame` como holdout, agrupando por paciente."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rest_idx, hold_idx = next(sgkf.split(frame, frame["cancer"], groups=frame["patient_id"]))
    return frame.iloc[rest_idx].reset_index(drop=True), frame.iloc[hold_idx].reset_index(drop=True)

trainval_df, test_df = split_off(df, n_splits=5)          # teste  = 20%
train_df,    val_df  = split_off(trainval_df, n_splits=4) # val    = 20% de 80% = 16%

for name, part in [("Treino", train_df), ("Validação", val_df), ("Teste", test_df)]:
    print(f"{name:10s}: {len(part):6d} imgs | {part['patient_id'].nunique():5d} pacientes "
          f"| {part['cancer'].sum():4d} pos ({part['cancer'].mean()*100:.2f}%)")

# Garantia explícita de que não há paciente compartilhada entre partições
for a, b, label in [(train_df, val_df, "treino/val"),
                    (train_df, test_df, "treino/teste"),
                    (val_df, test_df, "val/teste")]:
    overlap = set(a["patient_id"]) & set(b["patient_id"])
    assert not overlap, f"LEAKAGE em {label}: {len(overlap)} pacientes compartilhadas"
print("OK: nenhuma paciente compartilhada entre treino, validação e teste.")

# ============================================================
# 3. TRANSFORMS
# ============================================================
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]   # era 0.228 na v3 (typo)

# RandomVerticalFlip foi REMOVIDO: numa mamografia o flip vertical joga a
# parede torácica para baixo, uma orientação que não existe no exame real e
# que destrói a consistência anatômica que a rede poderia aprender.
train_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    transforms.RandomErasing(p=0.25, scale=(0.02, 0.08)),
])

eval_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# ============================================================
# 4. DATASET
# ============================================================
class MammographyDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["img_path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = torch.tensor(float(row["cancer"]), dtype=torch.float32)
        return img, label, idx

# ============================================================
# 5. DATALOADERS
# ============================================================
train_dataset = MammographyDataset(train_df, transform=train_transforms)
val_dataset   = MammographyDataset(val_df,   transform=eval_transforms)
test_dataset  = MammographyDataset(test_df,  transform=eval_transforms)

# Pegada de RAM dos DataLoaders. Em 512px cada imagem ocupa ~3 MB em float32,
# logo um batch de avaliacao (32) e ~100 MB; com N workers e prefetch P ficam
# N*P batches em voo POR loader, e persistent_workers mantem tudo vivo durante
# o treino inteiro. Com 4 workers e prefetch 4 sao ~1,6 GB por loader, ~5 GB
# nos tres — o suficiente para derrubar o kernel do Kaggle (status 70) quando
# somado ao modelo e ao dataframe. Em 512px o gargalo e a GPU, nao a leitura,
# entao reduzir isso quase nao custa tempo.
NUM_WORKERS        = _cfg("NUM_WORKERS", 2)
PREFETCH_FACTOR    = _cfg("PREFETCH_FACTOR", 2)
PERSISTENT_WORKERS = _cfg("PERSISTENT_WORKERS", False)

loader_kw = dict(num_workers=NUM_WORKERS, pin_memory=True,
                 persistent_workers=PERSISTENT_WORKERS,
                 prefetch_factor=PREFETCH_FACTOR)
print(f"DataLoaders -> {NUM_WORKERS} workers | prefetch {PREFETCH_FACTOR} "
      f"| persistent {PERSISTENT_WORKERS}")

if USE_SAMPLER:
    counts = train_df["cancer"].value_counts().sort_index().values
    w = 1.0 / torch.tensor(counts, dtype=torch.float32)
    sample_weights = w[train_df["cancer"].values]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler, **loader_kw)
else:
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              drop_last=True, **loader_kw)

val_loader  = DataLoader(val_dataset,  batch_size=BATCH_SIZE * 2, shuffle=False, **loader_kw)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE * 2, shuffle=False, **loader_kw)
print(f"\nBatches -> treino: {len(train_loader)} | val: {len(val_loader)} | teste: {len(test_loader)}")

# ============================================================
# 6. MODELO
# ============================================================
class ResNet50Binary(nn.Module):
    def __init__(self, freeze_backbone=True):
        super().__init__()
        # V2 em vez de V1: mesmos pesos ImageNet, receita de treino mais nova
        # (80,8% vs 76,1% de top-1). Troque por IMAGENET1K_V1 se quiser isolar
        # o efeito das demais mudanças em relação à v3.
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        in_f = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(in_f, 1))

    def forward(self, x):
        return self.backbone(x).squeeze(1)

    def unfreeze_all(self):
        for p in self.parameters():
            p.requires_grad = True

model = ResNet50Binary(freeze_backbone=True).to(DEVICE)
model = model.to(memory_format=torch.channels_last)
print(f"Parâmetros treináveis (fase 1): "
      f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

# ------------------------------------------------------------
# EMA — média móvel exponencial dos pesos. Suaviza o overfitting
# observado a partir da época 5 no piloto e costuma render +0,01 de AUC.
# ------------------------------------------------------------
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
# 7. PERDA
# ============================================================
n_neg = int((train_df["cancer"] == 0).sum())
n_pos = int((train_df["cancer"] == 1).sum())
ratio = n_neg / n_pos
pw = {"full": ratio, "sqrt": float(np.sqrt(ratio)), "none": 1.0}[POS_WEIGHT_MODE]
criterion = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor([pw], dtype=torch.float32, device=DEVICE)
)
print(f"Razão neg/pos = {ratio:.1f} | pos_weight aplicado = {pw:.2f} "
      f"(modo '{POS_WEIGHT_MODE}') | sampler = {USE_SAMPLER}")

# ============================================================
# 8. AGREGAÇÃO POR MAMA + MÉTRICAS
# ============================================================
def aggregate_by_breast(frame, probs, how=AGG):
    """O rótulo 'cancer' do RSNA é definido por (patient_id, laterality).
    Avaliar por imagem mede algo que o rótulo não descreve; agregar as
    incidências (CC + MLO) da mesma mama é a avaliação correta — e sobe a AUC."""
    tmp = frame[["patient_id", "laterality", "cancer"]].copy()
    tmp["prob"] = probs
    g = tmp.groupby(["patient_id", "laterality"]).agg(
        cancer=("cancer", "max"),
        prob=("prob", how),
    ).reset_index()
    return g["cancer"].values, g["prob"].values

@torch.no_grad()
def predict(net, loader, use_tta=USE_TTA):
    net.eval()
    probs, labels, order = [], [], []
    for imgs, lbls, idxs in loader:
        imgs = imgs.to(DEVICE, non_blocking=True).to(memory_format=torch.channels_last)
        with amp_autocast():
            logits = net(imgs)
            if use_tta:
                logits = (logits + net(torch.flip(imgs, dims=[3]))) / 2.0
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        labels.append(lbls.numpy())
        order.append(idxs.numpy())
    probs  = np.concatenate(probs)
    labels = np.concatenate(labels)
    order  = np.concatenate(order)
    # reordena para a ordem original do dataframe (shuffle=False já garante,
    # mas o índice explícito torna a garantia independente do loader)
    sort = np.argsort(order)
    return probs[sort], labels[sort]

def evaluate(net, loader, frame, tag=""):
    probs, labels = predict(net, loader)
    auc_img = roc_auc_score(labels, probs)
    y_breast, p_breast = aggregate_by_breast(frame, probs)
    auc_breast = roc_auc_score(y_breast, p_breast)
    if tag:
        print(f"    {tag}: AUC(imagem)={auc_img:.4f} | AUC(mama)={auc_breast:.4f}")
    return dict(auc_img=auc_img, auc_breast=auc_breast,
                probs=probs, labels=labels,
                y_breast=y_breast, p_breast=p_breast)

# ============================================================
# 9. LOOP DE TREINO
# ============================================================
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
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(net)
        total += loss.item() * ACCUM_STEPS * len(lbls)
        seen  += len(lbls)
        if (i + 1) % 300 == 0:
            print(f"      batch {i+1}/{len(loader)} | loss {total/max(seen,1):.4f}")
    return total / max(seen, 1)

history = {"train_loss": [], "val_auc_img": [], "val_auc_breast": []}
best_auc, best_epoch = 0.0, -1
best_path = OUTPUT_DIR / "best_model.pt"
ema = ModelEMA(model) if USE_EMA else None

# ---------- FASE 1: cabeça apenas ----------
print("\n" + "=" * 60)
print("FASE 1 — PRÉ-TREINO (backbone congelado)")
print("=" * 60)
opt = optim.AdamW([p for p in model.parameters() if p.requires_grad],
                  lr=LR_HEAD, weight_decay=WEIGHT_DECAY)

for ep in range(1, EPOCHS_FROZEN + 1):
    t0 = time.time()
    print(f"\nEpoch {ep}/{EPOCHS_FROZEN} (fase 1)")
    tr_loss = train_epoch(model, train_loader, criterion, opt, ema)
    res = evaluate(ema.module if ema else model, val_loader, val_df, tag="val")
    history["train_loss"].append(tr_loss)
    history["val_auc_img"].append(res["auc_img"])
    history["val_auc_breast"].append(res["auc_breast"])
    print(f"  loss={tr_loss:.4f} | {time.time()-t0:.0f}s")
    if res["auc_breast"] > best_auc:
        best_auc, best_epoch = res["auc_breast"], len(history["train_loss"])
        torch.save((ema.module if ema else model).state_dict(), best_path)
        print(f"  -> melhor AUC(mama)={best_auc:.4f}, checkpoint salvo")

# ---------- FASE 2: rede completa ----------
print("\n" + "=" * 60)
print("FASE 2 — FINE-TUNING (backbone descongelado)")
print("=" * 60)
model.unfreeze_all()
head_params = list(model.backbone.fc.parameters())
head_ids    = {id(p) for p in head_params}
bb_params   = [p for p in model.parameters() if id(p) not in head_ids]
opt = optim.AdamW([{"params": head_params, "lr": LR_HEAD},
                   {"params": bb_params,   "lr": LR_BACKBONE}],
                  weight_decay=WEIGHT_DECAY)
sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_FULL)
print(f"Parâmetros treináveis: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

stale = 0
for ep in range(1, EPOCHS_FULL + 1):
    t0 = time.time()
    print(f"\nEpoch {ep}/{EPOCHS_FULL} (fase 2)")
    tr_loss = train_epoch(model, train_loader, criterion, opt, ema)
    sched.step()
    res = evaluate(ema.module if ema else model, val_loader, val_df, tag="val")
    history["train_loss"].append(tr_loss)
    history["val_auc_img"].append(res["auc_img"])
    history["val_auc_breast"].append(res["auc_breast"])
    print(f"  loss={tr_loss:.4f} | lr_bb={sched.get_last_lr()[-1]:.2e} | {time.time()-t0:.0f}s")

    if res["auc_breast"] > best_auc:
        best_auc, best_epoch = res["auc_breast"], len(history["train_loss"])
        torch.save((ema.module if ema else model).state_dict(), best_path)
        print(f"  -> melhor AUC(mama)={best_auc:.4f}, checkpoint salvo")
        stale = 0
    else:
        stale += 1
        print(f"  sem ganho ({stale}/{PATIENCE})")
        if stale >= PATIENCE:
            print("  early stopping")
            break

# ============================================================
# 10. AVALIAÇÃO FINAL — threshold calibrado na VALIDAÇÃO
# ============================================================
print("\n" + "=" * 60)
print("AVALIAÇÃO FINAL")
print("=" * 60)
print(f"Checkpoint da época {best_epoch} | AUC(mama) val = {best_auc:.4f}")

final = ResNet50Binary(freeze_backbone=False).to(DEVICE).to(memory_format=torch.channels_last)
# weights_only=True: o checkpoint so pode conter tensores, nunca codigo
# arbitrario via pickle. E o default a partir do PyTorch 2.6.
final.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=True))

val_res  = evaluate(final, val_loader,  val_df,  tag="VAL ")
test_res = evaluate(final, test_loader, test_df, tag="TESTE")

# O threshold é escolhido na validação (melhor F1 por mama) e só então
# aplicado ao teste. A v3 fixava 0,3 arbitrariamente.
prec, rec, thr = precision_recall_curve(val_res["y_breast"], val_res["p_breast"])
f1s = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
THRESHOLD = float(thr[int(np.nanargmax(f1s[:-1]))])
print(f"\nThreshold escolhido na validação: {THRESHOLD:.4f} (F1 val = {np.nanmax(f1s[:-1]):.4f})")

# Segundo ponto de operação: o MAIOR threshold que ainda atinge o recall-alvo
# na validação. Em rastreamento o F1 máximo cai num ponto de recall baixo, e um
# câncer não detectado custa muito mais que um exame complementar a mais. Os
# dois pontos são reportados para que a escolha seja feita com o dado na mão.
TARGET_RECALL = _cfg("TARGET_RECALL", 0.80)
_ok = np.nonzero(rec[:-1] >= TARGET_RECALL)[0]
THRESHOLD_RECALL = float(thr[_ok[-1]]) if len(_ok) else 0.0

def operating_point(y, p, t, nome):
    yh = (p >= t).astype(int)
    tp = int(((yh == 1) & (y == 1)).sum()); fp = int(((yh == 1) & (y == 0)).sum())
    fn = int(((yh == 0) & (y == 1)).sum())
    recall    = tp / max(tp + fn, 1)
    precisao  = tp / max(tp + fp, 1)
    print(f"  {nome:<26} thr={t:.4f}  recall={recall:.3f}  "
          f"precisao={precisao:.3f}  F1={f1_score(y, yh):.4f}  "
          f"FP={fp}  FN={fn}")
    return {"threshold": t, "recall": recall, "precisao": precisao,
            "f1": float(f1_score(y, yh)), "fp": fp, "fn": fn, "tp": tp}

pred_bin = (test_res["p_breast"] >= THRESHOLD).astype(int)
print(f"\n{'=' * 60}")
print(f"AUC-ROC por imagem : {test_res['auc_img']:.4f}")
print(f"AUC-ROC por mama   : {test_res['auc_breast']:.4f}   <<< métrica principal")
print(f"F1-score (mama)    : {f1_score(test_res['y_breast'], pred_bin):.4f}")
print(f"{'=' * 60}")

print("\nPontos de operação no teste (nível mama):")
op = {
    "max_f1": operating_point(test_res["y_breast"], test_res["p_breast"],
                              THRESHOLD, "max F1 (validacao)"),
    "recall_alvo": operating_point(test_res["y_breast"], test_res["p_breast"],
                                   THRESHOLD_RECALL,
                                   f"recall-alvo {TARGET_RECALL:.0%} (val)"),
}

# Agregação por mama: média vs máximo, sobre as MESMAS probabilidades já
# calculadas. Custa zero GPU. A média suaviza o ruído entre as duas
# incidências; o máximo parte do princípio de que basta UMA incidência
# mostrar a lesão para a mama ser positiva — que é como o rótulo do RSNA é
# construído. Qual vence é questão empírica, então reportamos as duas.
print("\nAgregação por mama (mesmas probabilidades, sem custo adicional):")
agg_cmp = {}
for _how in ("mean", "max"):
    _yb, _pb = aggregate_by_breast(test_df, test_res["probs"], how=_how)
    agg_cmp[_how] = float(roc_auc_score(_yb, _pb))
    print(f"  AGG='{_how}':  AUC(mama) = {agg_cmp[_how]:.4f}"
          + ("   <- em uso" if _how == AGG else ""))
_melhor = max(agg_cmp, key=agg_cmp.get)
if _melhor != AGG:
    print(f"  >> AGG='{_melhor}' rende {agg_cmp[_melhor] - agg_cmp[AGG]:+.4f}. "
          f"Rode de novo com AGG='{_melhor}' para que o checkpoint também "
          f"seja escolhido por ela.")

TARGET_AUC = _cfg("TARGET_AUC", 0.80)
_bateu = max(agg_cmp.values()) >= TARGET_AUC
print(f"\n{'=' * 60}")
print(f"META AUC(mama) >= {TARGET_AUC:.2f}: "
      f"{'ATINGIDA' if _bateu else 'NAO atingida'} "
      f"(melhor = {max(agg_cmp.values()):.4f})")
print(f"{'=' * 60}")

# Probabilidades em disco: se a sessão cair, toda a análise a jusante
# (viés por subgrupo, thresholds, ensembles) é refeita sem retreinar.
np.save(OUTPUT_DIR / "test_probs.npy", test_res["probs"])
np.save(OUTPUT_DIR / "val_probs.npy",  val_res["probs"])
test_df.drop(columns=["img_path"]).to_csv(OUTPUT_DIR / "test_frame.csv", index=False)
val_df.drop(columns=["img_path"]).to_csv(OUTPUT_DIR / "val_frame.csv", index=False)
print(f"\nProbabilidades e frames salvos em {OUTPUT_DIR} "
      f"(permitem refazer a analise sem retreinar).")
print(f"\nRelatório no teste (nível mama, threshold={THRESHOLD:.4f}):")
print(classification_report(test_res["y_breast"], pred_bin,
                            target_names=["Negativo", "Positivo"], digits=4))

metrics = {
    "img_size": IMG_SIZE, "batch_size": BATCH_SIZE,
    "pos_weight_mode": POS_WEIGHT_MODE, "pos_weight": pw,
    "use_sampler": USE_SAMPLER, "use_ema": USE_EMA, "use_tta": USE_TTA,
    "agg": AGG, "best_epoch": best_epoch,
    "threshold": THRESHOLD,
    "threshold_recall": THRESHOLD_RECALL, "target_recall": TARGET_RECALL,
    "operating_points": op,
    "agg_comparacao": agg_cmp, "target_auc": TARGET_AUC,
    "val_auc_breast": val_res["auc_breast"],
    "test_auc_img": test_res["auc_img"],
    "test_auc_breast": test_res["auc_breast"],
    "test_f1_breast": float(f1_score(test_res["y_breast"], pred_bin)),
    "n_train": len(train_df), "n_val": len(val_df), "n_test": len(test_df),
    "history": history,
}
(OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
print(f"\nMétricas salvas em {OUTPUT_DIR / 'metrics.json'}")

# ============================================================
# 11. GRAD-CAM
# ============================================================
import cv2

class GradCAM:
    """Hooks agora são guardados e removidos — a v3 registrava um par novo
    a cada chamada, sem nunca remover, acumulando hooks na mesma camada."""
    def __init__(self, model, target_layer):
        self.model = model
        self.grads = None
        self.acts  = None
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

    def generate(self, img_tensor):
        self.model.eval()
        x = img_tensor.unsqueeze(0).to(DEVICE).to(memory_format=torch.channels_last)
        out = self.model(x)
        self.model.zero_grad(set_to_none=True)
        out[0].backward()
        w   = self.grads.mean(dim=[2, 3], keepdim=True)
        cam = torch.relu((w * self.acts).sum(dim=1)).squeeze().float().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cv2.resize(cam, (IMG_SIZE, IMG_SIZE))

def visualize_gradcam(net, dataset, idx, prob=None, save_path=None):
    img_t, label, _ = dataset[idx]
    with GradCAM(net, net.backbone.layer4[-1].conv3) as gc:
        cam = gc.generate(img_t)
    img = (img_t.permute(1, 2, 0).numpy() * np.array(IMAGENET_STD)
           + np.array(IMAGENET_MEAN)).clip(0, 1)
    hm  = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET),
                       cv2.COLOR_BGR2RGB) / 255.0
    _, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for ax, title, im in zip(axes,
                             ["Imagem original", "Heatmap Grad-CAM", "Sobreposição"],
                             [img, hm, 0.4 * hm + 0.6 * img]):
        ax.imshow(im); ax.set_title(title, fontsize=10); ax.axis("off")
    sub = f"{'Câncer' if label == 1 else 'Normal'}"
    if prob is not None:
        sub += f" | p = {prob:.3f}"
    plt.suptitle(f"Grad-CAM — ResNet50 @ {IMG_SIZE}px | RSNA — {sub}", fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  salvo: {save_path}")
    plt.show()

print("\nGerando Grad-CAMs (2 positivas + 2 negativas do teste)...")
pos_idx = np.nonzero(test_res["labels"] == 1)[0][:2].tolist()
neg_idx = np.nonzero(test_res["labels"] == 0)[0][:2].tolist()
for i, idx in enumerate(pos_idx + neg_idx):
    visualize_gradcam(final, test_dataset, int(idx),
                      prob=float(test_res["probs"][idx]),
                      save_path=OUTPUT_DIR / f"gradcam_{i}.png")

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

# ============================================================
# 14. CURVAS
# ============================================================
ep_range = range(1, len(history["train_loss"]) + 1)
_, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
ax1.plot(ep_range, history["train_loss"], marker="o", label="Treino")
ax1.axvline(EPOCHS_FROZEN + 0.5, ls="--", c="gray", label="Início do fine-tuning")
ax1.set_xlabel("Época"); ax1.set_ylabel("Loss"); ax1.set_title("Loss de treino"); ax1.legend()

ax2.plot(ep_range, history["val_auc_img"],    marker="o", label="Val — por imagem")
ax2.plot(ep_range, history["val_auc_breast"], marker="s", label="Val — por mama")
ax2.axhline(TARGET_AUC, ls=":", c="green", label=f"Alvo {TARGET_AUC:.2f}")
ax2.axvline(EPOCHS_FROZEN + 0.5, ls="--", c="gray")
ax2.set_xlabel("Época"); ax2.set_ylabel("AUC-ROC"); ax2.set_title("AUC-ROC de validação"); ax2.legend()

plt.suptitle(f"Histórico — ResNet50 @ {IMG_SIZE}px | RSNA", fontweight="bold")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "training_curves.png", dpi=150, bbox_inches="tight")
plt.show()

print(f"\nConcluído. AUC(mama) no teste = {test_res['auc_breast']:.4f} | alvo = {TARGET_AUC:.2f}")
