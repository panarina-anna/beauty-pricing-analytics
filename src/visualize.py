"""Диаграммы и численные данные для раздела 2."""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import SAMPLE, FIGURES, REPORTS
from src.eda import NUM


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=220, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def main():
    df = pd.read_csv(SAMPLE)
    FIGURES.mkdir(parents=True, exist_ok=True)
    colors = ["#225170", "#3B978B", "#DA8E47", "#A5BACB"]
    seg = df.segment.fillna("Нет данных").value_counts()
    counts = seg.iloc[:3].to_dict()
    counts["Прочие"] = seg.iloc[3:].sum()
    fig, ax = plt.subplots(figsize=(8, 4))
    wedges, _ = ax.pie(list(counts.values()), startangle=90, colors=colors,
                       wedgeprops={"edgecolor": "white", "linewidth": 1.6})
    labels = [f"{k}  —  {n/len(df):.1%}".replace(".", ",") for k, n in counts.items()]
    ax.legend(wedges, labels, frameon=False, loc="center left",
              bbox_to_anchor=(0.98, 0.5), fontsize=12)
    save(fig, "01_segments.png")

    countries = df.groupby("country").agg(n=("sku", "size"), brands=("brand", "nunique"),
        median=("price_per_ml", "median"), volume=("volume_ml", "median"))
    top = countries.nlargest(10, "n", keep="all").sort_values("median")
    top.to_csv(REPORTS / "countries.csv", float_format="%.4f")
    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    bars = ax.barh(top.index, top["median"], color=colors[0], height=0.68)
    ax.bar_label(bars, labels=[f"{v:.1f}".replace(".", ",") for v in top["median"]], padding=4)
    ax.set_xlabel("Медианная цена, руб./мл")
    ax.set_xlim(0, top["median"].max()*1.14)
    sns.despine()
    save(fig, "02_countries.png")

    years = df[df.release_year.between(2000, 2026)].groupby("release_year").agg(
        n=("sku", "size"), cards=("product_id", "nunique"), median=("price_per_ml", "median"))
    years.index = years.index.astype(int)
    years.to_csv(REPORTS / "years.csv", float_format="%.6f")
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True, layout="constrained",
                             gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(years.index, years["median"], marker="o", color=colors[0])
    axes[0].set_ylabel("Медиана, руб./мл")
    axes[1].bar(years.index, years.n, color=colors[1])
    axes[1].set(xticks=range(2000, 2027, 2), xlabel="Год выпуска аромата", ylabel="Число SKU")
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    sns.despine()
    save(fig, "03_years.png")

    corr = df[NUM].corr()
    corr.to_csv(REPORTS / "correlations.csv", float_format="%.6f")
    labels = ["Цена", "Объём", "Цена за 1 мл", "Год", "Рейтинг", "Отзывы"]
    fig, ax = plt.subplots(figsize=(8, 5.5), layout="constrained")
    sns.heatmap(corr, vmin=-1, vmax=1, center=0, cmap="vlag", annot=True,
                fmt=".3f", xticklabels=labels, yticklabels=labels, linewidths=1, ax=ax)
    ax.tick_params(axis="x", labelrotation=25)
    ax.tick_params(axis="y", labelrotation=0)
    save(fig, "04_correlations.png")

    # Сопоставляем объёмы внутри одной карточки и одного типа продукции.
    full = df[df.markdown == 0]
    pairs = full.pivot_table(index=["product_id", "kind"], columns="volume_ml",
                             values="price_per_ml", aggfunc="median")
    pairs = pairs[[50, 100]].dropna()
    diff = 100 * (pairs[100] / pairs[50] - 1)
    pairs.assign(change_pct=diff).to_csv(REPORTS / "pairs.csv", float_format="%.6f")
    print("Пары 50 и 100 мл:", len(diff), "из них дешевле за мл:", (diff < 0).sum(),
          "медиана изменения, %:", round(diff.median(), 2))
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.hist(diff, bins=30, color=colors[1], edgecolor="white")
    ax.axvline(0, color=colors[0], linewidth=1.5)
    ax.axvline(diff.median(), color="#A34525", linestyle="--", label="Медиана изменения")
    ax.set(xlabel="Изменение цены за 1 мл при переходе с 50 на 100 мл, %",
           ylabel="Число пар")
    ax.legend()
    sns.despine()
    save(fig, "04b_pairs.png")


if __name__ == "__main__":
    main()
