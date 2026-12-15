"""Сравнение трёх регрессий на одном разбиении по карточкам."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder

from src.config import SAMPLE, REPORTS, FIGURES


def split_data(df):
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    a, b = next(splitter.split(df, groups=df.product_id))
    return df.iloc[a].copy(), df.iloc[b].copy()


def features(train, test):
    # Категории сравниваем с люксом, парфюмерной водой, унисекс и Францией.
    countries = train.country.value_counts().head(5).index
    cols = ["segment", "kind", "gender", "country"]
    for part in (train, test):
        part["segment"] = part.segment.where(part.segment.isin(
            ["Люкс / Элитная", "Селективная / Нишевая", "Восточная / Арабская"]), "Прочие")
        part["country"] = part.country.where(part.country.isin(countries), "Прочие")
    enc = OneHotEncoder(drop=["Люкс / Элитная", "парфюмерная вода", "Унисекс", "Франция"],
                        sparse_output=False)
    enc.fit(train[cols])

    def design(frame):
        flags = pd.DataFrame(enc.transform(frame[cols]), index=frame.index,
                             columns=enc.get_feature_names_out(cols))
        return frame[["volume_ml", "markdown"]].join(flags)

    return design(train), design(test)


def metrics(y, pred, p):
    n = len(y)
    r2 = r2_score(y, pred)
    adj = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    return [n, p, r2, adj, mean_absolute_error(y, pred),
            root_mean_squared_error(y, pred), (pred < 0).sum()]


def plot_predictions(out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), layout="constrained")
    for ax, limit in zip(axes, [np.ceil(out[["price", "log"]].max().max()/1000), 10]):
        ax.scatter(out.price / 1000, out.log / 1000, s=12, alpha=0.45, color="#146076")
        ax.plot([0, limit], [0, limit], "--", color="#bf521f", label="Точное совпадение")
        ax.set(xlim=(0, limit), ylim=(0, limit), xlabel="Цена в каталоге, тыс. руб.",
               ylabel="Прогноз, тыс. руб.")
        ax.legend(loc="upper left")
        ax.grid(alpha=0.2)
        ax.set_aspect("equal")
    fig.savefig(FIGURES / "05_predictions.png", dpi=220)
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    train, test = split_data(pd.read_csv(SAMPLE))
    a, b = features(train, test)
    out = test[["offer_id", "product_id", "price", "volume_ml"]].copy()
    results, weights = [], []
    for model in ["volume", "multiple", "log"]:
        x, z = a.copy(), b.copy()
        y = train.price
        if model == "volume":
            x, z = x[["volume_ml"]], z[["volume_ml"]]
        elif model == "log":
            x["volume_ml"] = np.log(x.volume_ml)
            z["volume_ml"] = np.log(z.volume_ml)
            y = np.log(y)

        reg = LinearRegression().fit(x, y)
        weights.append([model, "intercept", reg.intercept_])
        weights.extend([model, col, coef] for col, coef in zip(x.columns, reg.coef_))
        for label, frame, target in [("train", x, train.price), ("test", z, test.price)]:
            pred = reg.predict(frame)
            # Все ошибки сравниваем в исходных рублях.
            if model == "log":
                pred = np.exp(pred)
            results.append([model, label] + metrics(target, pred, frame.shape[1]))
            if label == "test":
                out[model] = pred

    names = ["model", "split", "n", "p", "r2", "adj_r2", "mae", "rmse", "negative"]
    scores = pd.DataFrame(results, columns=names)
    print(scores.round(4).to_string(index=False))
    scores.to_csv(REPORTS / "metrics.csv", index=False, float_format="%.8f")
    pd.DataFrame(weights, columns=["model", "term", "coef"]).to_csv(
        REPORTS / "coefficients.csv", index=False, float_format="%.9f")
    out.to_csv(REPORTS / "predictions.csv", index=False)
    # Ошибка по цене и объёму, знак отклонения — прогноз минус факт.
    out["bias"] = out.log - out.price
    out["ae"] = out.bias.abs()
    for col, bounds in [("price", [0, 1000, 5000, 10000, 30000, np.inf]),
                        ("volume_ml", [0, 10, 50, 100, np.inf])]:
        group = pd.cut(out[col], bounds)
        errors = out.groupby(group, observed=True).agg(
            n=("price", "size"), mae=("ae", "mean"), bias=("bias", "mean"),
            median_ae=("ae", "median"))
        errors.to_csv(REPORTS / f"errors_by_{col}.csv", float_format="%.4f")
    plot_predictions(out)


if __name__ == "__main__":
    main()
