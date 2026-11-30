import torch
import csv
import argparse
import os
import torch.nn as nn
from model import build_model
from data import test_loader, calib_loader, train_loader, evaluate
from compress import (fold_bn, make_qat_model, qat_finetune, 
                      quantize_model_weights, calibrate,
                      model_memory, fp32_memory, activation_memory,
                      add_activation_quantization, model_size_bytes)

torch.set_num_threads(16)

CONFIGS = {
        "w8a8_ptq":    dict(w=8, dw=8, a=8, qat=0),
        "w6a8_ptq":    dict(w=6, dw=6, a=8, qat=0),
        "w4a8_ptq":    dict(w=4, dw=8, a=8, qat=0),
        "w4a8_qat":    dict(w=4, dw=8, a=8, qat=2),
        "w4a6_qat":    dict(w=4, dw=8, a=6, qat=2),
        "w4dw4a6_qat": dict(w=4, dw=4, a=6, qat=2),
        "w3a8_qat":    dict(w=3, dw=6, a=8, qat=2),
        "w3a6_qat":    dict(w=3, dw=6, a=6, qat=2),
        "w3a4_qat":    dict(w=3, dw=6, a=4, qat=2),
        "w2a8_qat":    dict(w=2, dw=4, a=8, qat=3),
        "w2a6_qat":    dict(w=2, dw=4, a=6, qat=3),
        "w4a4_qat":    dict(w=4, dw=8, a=4, qat=2),
}

parser = argparse.ArgumentParser()
parser.add_argument("--only", type=str, default=None)
parser.add_argument("--ckpt", type=str, default="baseline.pt")
args = parser.parse_args()

#configs = [(8, 8), (4, 8)]
#configs = [(8, 8), (8, 4), (6, 8), (4, 8), (4, 4), (3, 8), (2, 8), (4, 6)]

base = build_model()
base.load_state_dict(torch.load(args.ckpt))
base = fold_bn(base)
fp32_bytes = fp32_memory(base)
fp32_w_bytes = sum(m.weight.numel() * 4 for m in base.modules()
                   if isinstance(m, (nn.Conv2d, nn.Linear)))

names = [args.only] if args.only else list(CONFIGS)
for name in names:
    c = CONFIGS[name]
    qat = make_qat_model(base, calib_loader, c["w"], c["dw"], c["a"])
    if c["qat"] > 0:
        qat = qat_finetune(qat, train_loader, epochs=c["qat"])
    acc = evaluate(qat, test_loader)
    w_b, s_b, o_b = model_memory(qat)
    total = w_b + s_b + o_b
    fp_a, q_a = activation_memory(base, c["a"])
    row = dict(name=name, w_bits=c["w"], dw_bits=c["dw"], a_bits=c["a"],
               qat_epochs=c["qat"], acc=acc,
               model_ratio=fp32_bytes / total,
               weight_ratio=fp32_w_bytes / (w_b + s_b),
               act_ratio=fp_a / q_a, size_mb=total / 1e6)
    print(row)
    new = not os.path.exists("sweep.csv")
    with open("sweep.csv", "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=row.keys())
        if new:
            w.writeheader()
        w.writerow(row)
