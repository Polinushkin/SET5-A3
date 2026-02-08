import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("hll_data.csv")

# Graph 1
one = df[df["stream_id"] == 0].copy()

plt.figure()
plt.plot(one["t"], one["exact"], label="Exact F0(t)")
plt.plot(one["t"], one["estimate"], label="HLL estimate N(t)")
plt.xlabel("t (processed items)")
plt.ylabel("unique count")
plt.title("Graph 1: Exact vs HLL (one stream)")
plt.legend()
plt.grid(True)
plt.savefig("graph1.png", dpi=200)
plt.close()


# Graph 2
grp = df.groupby("t", as_index=False).agg(
    est_mean=("estimate", "mean"),
    est_std=("estimate", "std"),
    exact_mean=("exact", "mean")
)

plt.figure()
plt.plot(grp["t"], grp["exact_mean"], label="Mean Exact F0(t)")
plt.plot(grp["t"], grp["est_mean"], label="E[N(t)]")
plt.fill_between(
    grp["t"],
    grp["est_mean"] - grp["est_std"],
    grp["est_mean"] + grp["est_std"],
    alpha=0.2,
    label="E[N(t)] ± σ"
)
plt.xlabel("t (processed items)")
plt.ylabel("unique count")
plt.title("Graph 2: Mean and uncertainty band")
plt.legend()
plt.grid(True)
plt.savefig("graph2.png", dpi=200)
plt.close()


# Relative error
df["rel_err"] = (df["estimate"] - df["exact"]) / df["exact"].replace(0, 1)

rel = df.groupby("t", as_index=False).agg(
    err_mean=("rel_err", "mean"),
    err_std=("rel_err", "std")
)

plt.figure()
plt.plot(rel["t"], rel["err_mean"], label="Mean relative error")
plt.fill_between(
    rel["t"],
    rel["err_mean"] - rel["err_std"],
    rel["err_mean"] + rel["err_std"],
    alpha=0.2,
    label="± std"
)
plt.xlabel("t")
plt.ylabel("(estimate - exact) / exact")
plt.title("Relative error over time")
plt.legend()
plt.grid(True)
plt.savefig("rel_error.png", dpi=200)
plt.close()
