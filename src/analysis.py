"""Statistics, line fitting, correlation and k-means clustering on Auto MPG.

Run from the project root or from src/:  python src/analysis.py
Writes plots to figures/ and numeric results to results.json.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy import stats
from scipy.optimize import curve_fit
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from data import FEATURES, load_clean

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)
SEED = 42

plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200})
BLUE, ORANGE, GREEN = "#2b6cb0", "#dd6b20", "#2f855a"
CLUSTER_COLOURS = [BLUE, ORANGE, GREEN, "#805ad5", "#c53030"]


def r_squared(y, y_hat):
    return 1 - np.sum((y - y_hat) ** 2) / np.sum((y - y.mean()) ** 2)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name)
    plt.close(fig)


def plot_distribution(df):
    """Plot 1: histogram of mpg with summary statistics."""
    mpg = df["mpg"]
    summary = dict(mean=mpg.mean(), median=mpg.median(), std=mpg.std(),
                   skew=stats.skew(mpg), kurt=stats.kurtosis(mpg),
                   min=mpg.min(), max=mpg.max(),
                   q1=mpg.quantile(.25), q3=mpg.quantile(.75))
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    ax.hist(mpg, bins=22, color=BLUE, edgecolor="white")
    ax.axvline(summary["mean"], color=ORANGE, lw=1.8, label=f"mean = {summary['mean']:.1f}")
    ax.axvline(summary["median"], color=GREEN, lw=1.8, ls="--",
               label=f"median = {summary['median']:.1f}")
    ax.set(xlabel="Fuel economy (miles per gallon)", ylabel="Number of cars")
    ax.legend(frameon=False)
    save(fig, "fig1_mpg_hist.png")
    return summary


def plot_fit(df):
    """Plot 2: linear and inverse fits of mpg against weight."""
    x, y = df["weight"].to_numpy(float), df["mpg"].to_numpy(float)
    linear = lambda w, a, b: a * w + b
    inverse = lambda w, a, b: 1.0 / (a * w + b)   # fuel per mile linear in weight

    p_lin, cov_lin = curve_fit(linear, x, y)
    p_inv, _ = curve_fit(inverse, x, y, p0=[1e-5, 0.0])
    grid = np.linspace(x.min(), x.max(), 300)

    # 95% band: analytic for the linear fit, bootstrap for the inverse fit
    n = len(x)
    resid = y - linear(x, *p_lin)
    s = np.sqrt(resid @ resid / (n - 2))
    band = stats.t.ppf(.975, n - 2) * s * np.sqrt(
        1 / n + (grid - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(500):
        i = rng.integers(0, n, n)
        p_b, _ = curve_fit(inverse, x[i], y[i], p0=p_inv)
        boots.append(inverse(grid, *p_b))
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)

    result = dict(
        pearson_r=stats.pearsonr(x, y)[0],
        lin_slope=p_lin[0], lin_intercept=p_lin[1], lin_slope_err=np.sqrt(cov_lin[0, 0]),
        lin_r2=r_squared(y, linear(x, *p_lin)), lin_rmse=float(np.sqrt(np.mean(resid ** 2))),
        inv_a=p_inv[0], inv_b=p_inv[1], inv_r2=r_squared(y, inverse(x, *p_inv)),
        inv_rmse=float(np.sqrt(np.mean((y - inverse(x, *p_inv)) ** 2))))

    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    ax.scatter(x, y, s=10, alpha=.45, color="grey", label="cars")
    ax.plot(grid, linear(grid, *p_lin), color=ORANGE, lw=2,
            label=f"linear: R$^2$ = {result['lin_r2']:.3f}")
    ax.fill_between(grid, linear(grid, *p_lin) - band, linear(grid, *p_lin) + band,
                    color=ORANGE, alpha=.25)
    ax.plot(grid, inverse(grid, *p_inv), color=GREEN, lw=2,
            label=f"inverse: R$^2$ = {result['inv_r2']:.3f}")
    ax.fill_between(grid, lo, hi, color=GREEN, alpha=.2)
    ax.set(xlabel="Vehicle weight (lb)", ylabel="Fuel economy (mpg)")
    ax.legend(frameon=False)
    save(fig, "fig2_weight_fit.png")
    return result


def plot_correlation(df):
    """Plot 3: correlation heatmap of the numeric features."""
    corr = df[FEATURES].corr()
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax,
                cbar_kws={"shrink": .8}, annot_kws={"size": 8})
    ax.tick_params(axis="x", rotation=30)
    save(fig, "fig3_corr_heatmap.png")
    return corr.round(3).to_dict()


def choose_k(X, k_values=range(2, 9)):
    """Plot 4: elbow and silhouette scores for a range of k."""
    inertia, silhouette = [], []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(X)
        inertia.append(km.inertia_)
        silhouette.append(silhouette_score(X, km.labels_))
    return dict(k=list(k_values), inertia=inertia, silhouette=silhouette)


def plot_k_search(search, chosen_k):
    fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.4))
    for ax, key, colour, title in [(axs[0], "inertia", BLUE, "Elbow"),
                                   (axs[1], "silhouette", GREEN, "Silhouette")]:
        ax.plot(search["k"], search[key], "o-", color=colour)
        ax.axvline(chosen_k, color=ORANGE, ls="--")
        ax.set(xlabel="k", ylabel=key.capitalize(), title=title)
    save(fig, "fig4_elbow_silhouette.png")


def cluster(df, X, k):
    """Fit k-means; label clusters 0..k-1 in order of decreasing mean mpg."""
    km = KMeans(n_clusters=k, n_init=50, random_state=SEED).fit(X)
    order = df.assign(c=km.labels_).groupby("c")["mpg"].mean().sort_values(ascending=False).index
    remap = {old: new for new, old in enumerate(order)}
    labels = np.array([remap[c] for c in km.labels_])

    out = df.assign(cluster=labels)
    profile = out.groupby("cluster")[FEATURES + ["cylinders"]].mean().round(1)
    profile["n"] = out["cluster"].value_counts().sort_index()
    profile["pct_usa"] = (out.assign(usa=out["origin"].eq("Usa"))
                          .groupby("cluster")["usa"].mean() * 100).round(0)
    return out, profile, float(silhouette_score(X, labels))


def plot_clusters(df, k):
    fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.7))
    for c in range(k):
        part = df[df["cluster"] == c]
        axs[0].scatter(part["weight"], part["mpg"], s=10, alpha=.7,
                       color=CLUSTER_COLOURS[c], label=f"Cluster {c + 1}")
        axs[1].scatter(part["horsepower"], part["acceleration"], s=10, alpha=.7,
                       color=CLUSTER_COLOURS[c])
    axs[0].set(xlabel="Weight (lb)", ylabel="mpg")
    axs[1].set(xlabel="Horsepower", ylabel="0-60 acceleration (s)")
    axs[0].legend(frameon=False, fontsize=7)
    save(fig, "fig5_clusters.png")


def main():
    df, cleaning = load_clean()
    results = {"cleaning": cleaning,
               "mpg": plot_distribution(df),
               "fit": plot_fit(df),
               "corr": plot_correlation(df)}

    X = StandardScaler().fit_transform(df[FEATURES])
    search = choose_k(X)
    chosen_k = 3  # elbow; silhouette peaks at k=2, see report discussion
    plot_k_search(search, chosen_k)
    clustered, profile, sil = cluster(df, X, chosen_k)
    plot_clusters(clustered, chosen_k)

    results.update(k_search=search, chosen_k=chosen_k,
                   best_k_by_silhouette=search["k"][int(np.argmax(search["silhouette"]))],
                   silhouette_final=sil,
                   profile=profile.reset_index().to_dict(orient="records"))
    with open(ROOT / "results.json", "w") as fh:
        json.dump(results, fh, indent=2, default=float)

    print("Cleaning:", cleaning)
    print("mpg:", {k: round(v, 3) for k, v in results["mpg"].items()})
    print("fit:", {k: round(v, 5) for k, v in results["fit"].items()})
    print("silhouette by k:", [round(s, 3) for s in search["silhouette"]])
    print(profile)


if __name__ == "__main__":
    main()
