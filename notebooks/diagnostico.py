# ============================================================
# DIAGNOSTICO — le o que sobreviveu ao restart do kernel.
# Nao treina, nao usa GPU, roda em 1 segundo.
# ============================================================
import json, os
from pathlib import Path

OUT = Path("/kaggle/working/outputs")
print("ARQUIVOS EM DISCO")
print("=" * 60)
if not OUT.exists():
    print("  /kaggle/working/outputs NAO existe — tudo foi perdido.")
else:
    for f in sorted(OUT.rglob("*")):
        if f.is_file():
            print(f"  {f.relative_to(OUT)!s:<34} {f.stat().st_size/1e6:8.2f} MB")

ck = OUT / "best_model.pt"
print()
print(f"CHECKPOINT: {'SOBREVIVEU' if ck.exists() else 'PERDIDO'}")

mj = OUT / "metrics.json"
if mj.exists():
    m = json.loads(mj.read_text())
    print()
    print("CONFIGURACAO DA RODADA")
    print("=" * 60)
    for k in ("img_size", "batch_size", "pos_weight_mode", "pos_weight",
              "use_sampler", "use_ema", "use_tta", "agg"):
        if k in m:
            print(f"  {k:<18} {m[k]}")

    print()
    print("RESULTADO PRINCIPAL")
    print("=" * 60)
    for k in ("best_epoch", "threshold", "val_auc_breast",
              "test_auc_img", "test_auc_breast", "test_f1_breast",
              "n_train", "n_val", "n_test"):
        if k in m:
            v = m[k]
            print(f"  {k:<18} {v:.4f}" if isinstance(v, float) else f"  {k:<18} {v}")

    h = m.get("history", {})
    if h.get("val_auc_breast"):
        print()
        print("  AUC(mama) de validacao por epoca:")
        print("   ", " ".join(f"{v:.4f}" for v in h["val_auc_breast"]))
    if h.get("train_loss"):
        print("  perda de treino por epoca:")
        print("   ", " ".join(f"{v:.4f}" for v in h["train_loss"]))
else:
    print("\n  metrics.json NAO encontrado.")
