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
DATA_DIR   = Path("/kaggle/input/datasets/theoviel/rsna-breast-cancer-512-pngs")
CSV_PATH   = Path("/kaggle/input/competitions/rsna-breast-cancer-detection/train.csv")
OUTPUT_DIR = Path("/kaggle/working/outputs")
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
print(f"Outputs: {OUTPUT_DIR}")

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

loader_kw = dict(num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=4)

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

pred_bin = (test_res["p_breast"] >= THRESHOLD).astype(int)
print(f"\n{'=' * 60}")
print(f"AUC-ROC por imagem : {test_res['auc_img']:.4f}")
print(f"AUC-ROC por mama   : {test_res['auc_breast']:.4f}   <<< métrica principal")
print(f"F1-score (mama)    : {f1_score(test_res['y_breast'], pred_bin):.4f}")
print(f"{'=' * 60}")
print(f"\nRelatório no teste (nível mama, threshold={THRESHOLD:.4f}):")
print(classification_report(test_res["y_breast"], pred_bin,
                            target_names=["Negativo", "Positivo"], digits=4))

metrics = {
    "img_size": IMG_SIZE, "batch_size": BATCH_SIZE,
    "pos_weight_mode": POS_WEIGHT_MODE, "pos_weight": pw,
    "use_sampler": USE_SAMPLER, "use_ema": USE_EMA, "use_tta": USE_TTA,
    "agg": AGG, "best_epoch": best_epoch,
    "threshold": THRESHOLD,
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
pos_idx = np.where(test_res["labels"] == 1)[0][:2].tolist()
neg_idx = np.where(test_res["labels"] == 0)[0][:2].tolist()
for i, idx in enumerate(pos_idx + neg_idx):
    visualize_gradcam(final, test_dataset, int(idx),
                      prob=float(test_res["probs"][idx]),
                      save_path=OUTPUT_DIR / f"gradcam_{i}.png")

# ============================================================
# 12. CURVAS
# ============================================================
ep_range = range(1, len(history["train_loss"]) + 1)
_, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
ax1.plot(ep_range, history["train_loss"], marker="o", label="Treino")
ax1.axvline(EPOCHS_FROZEN + 0.5, ls="--", c="gray", label="Início do fine-tuning")
ax1.set_xlabel("Época"); ax1.set_ylabel("Loss"); ax1.set_title("Loss de treino"); ax1.legend()

ax2.plot(ep_range, history["val_auc_img"],    marker="o", label="Val — por imagem")
ax2.plot(ep_range, history["val_auc_breast"], marker="s", label="Val — por mama")
ax2.axhline(0.82, ls=":", c="green", label="Alvo 0,82")
ax2.axvline(EPOCHS_FROZEN + 0.5, ls="--", c="gray")
ax2.set_xlabel("Época"); ax2.set_ylabel("AUC-ROC"); ax2.set_title("AUC-ROC de validação"); ax2.legend()

plt.suptitle(f"Histórico — ResNet50 @ {IMG_SIZE}px | RSNA", fontweight="bold")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "training_curves.png", dpi=150, bbox_inches="tight")
plt.show()

print(f"\nConcluído. AUC(mama) no teste = {test_res['auc_breast']:.4f} | alvo = 0,82")
