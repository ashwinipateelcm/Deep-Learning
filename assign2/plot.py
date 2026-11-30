import pandas as pd
import matplotlib.pyplot as plt


df = pd.read_csv("sweep.csv")

cols = ["w_bits", "dw_bits", "a_bits", "qat_epochs",
        "model_ratio", "weight_ratio", "act_ratio", "acc"]

names = ["weight bits", "depthwise bits", "activation bits", "QAT epochs",
         "model ratio (x)", "weight ratio (x)", "activation ratio (x)", "test acc (%)"]

lo, hi = df[cols].min(), df[cols].max()
norm = (df[cols] - lo) / (hi - lo + 1e-9)             # each column scaled to 0..1

acc_norm = plt.Normalize(df["acc"].min(), df["acc"].max())
cmap = plt.cm.viridis

fig, ax = plt.subplots(figsize=(14, 6))
for i in range(len(df)):
    ax.plot(range(len(cols)), norm.iloc[i].values, linewidth=2, alpha=0.9,
            color=cmap(acc_norm(df["acc"].iloc[i])))

ax.set_xticks(range(len(cols)))
ax.set_xticklabels([f"{n}\n[{lo[c]:.3g} – {hi[c]:.3g}]" for n, c in zip(names, cols)], fontsize=9)
ax.set_yticks([])
ax.set_title("Parallel coordinates: compression sweep (colour = test accuracy)")
fig.colorbar(plt.cm.ScalarMappable(norm=acc_norm, cmap=cmap), ax=ax, label="test acc (%)")
plt.tight_layout()
plt.savefig("parallel_coordinates.png", dpi=150)

