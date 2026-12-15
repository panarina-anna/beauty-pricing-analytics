"""Раздел 3. Множественная линейная регрессия стоимости парфюмерии.

Запуск: python -m src.regression
Источник: data/processed/randewoo_clean.csv (создаётся src.eda_summary).
Результаты: reports/regression/.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "processed" / "randewoo_clean.csv"
OUTPUT = BASE / "reports" / "regression"
NUMERIC = ["volume_ml", "release_year", "rating", "reviews_count", "is_tester"]
CATEGORICAL = ["segment", "country", "gender"]


def load_data(path=DATA):
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Нет файла {path}. Выполните python -m src.eda_summary "
            "после создания data/randewoo.db."
        )
    df = pd.read_csv(path)
    required = {"price", "volume_ml", "product_id", "offer_name"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"В данных нет обязательных полей: {sorted(missing)}")
    for col in ["price", "volume_ml", "release_year", "rating", "reviews_count"]:
        if col not in df:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in CATEGORICAL:
        if col not in df:
            df[col] = np.nan
        df[col] = df[col].fillna("Не указано").astype(str)
    df["is_tester"] = df["offer_name"].fillna("").astype(str).str.contains(
        r"тестер|tester", regex=True, case=False
    ).astype(int)
    # Цена за миллилитр исключена: она рассчитывается через целевую price.
    df = df.loc[
        (df["price"] > 0) & np.isfinite(df["price"])
        & (df["volume_ml"] > 0) & np.isfinite(df["volume_ml"])
        & df["product_id"].notna()
    ].copy()
    if df["product_id"].nunique() < 5 or len(df) < 20:
        raise ValueError("Недостаточно наблюдений или уникальных ароматов.")
    return df


def metrics(y, pred, n_features):
    n = len(y)
    r2 = r2_score(y, pred)
    adj_r2 = np.nan if n <= n_features + 1 else (
        1 - (1 - r2) * (n - 1) / (n - n_features - 1)
    )
    return {
        "n": n, "r2": r2, "adjusted_r2": adj_r2,
        "mae_rub": mean_absolute_error(y, pred),
        "rmse_rub": np.sqrt(mean_squared_error(y, pred)),
    }


def fit_and_evaluate(name, numeric, categorical, train, test):
    transformations = [
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True))
        ]), numeric)
    ]
    if categorical:
        transformations.append(
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first"))
            ]), categorical)
        )
    prep = ColumnTransformer(transformations)
    model = Pipeline([
        ("prep", prep), ("regression", LinearRegression())
    ])
    features = numeric + categorical
    model.fit(train[features], train["price"])
    p = len(model.named_steps["prep"].get_feature_names_out())
    predictions = model.predict(test[features])
    rows = []
    for split_name, subset in [("train", train), ("test", test)]:
        row = metrics(subset["price"], model.predict(subset[features]), p)
        rows.append({"model": name, "split": split_name, **row})
    feature_names = model.named_steps["prep"].get_feature_names_out()
    coefficients = pd.DataFrame({
        "feature": feature_names,
        "coefficient_rub": model.named_steps["regression"].coef_,
    })
    intercept = model.named_steps["regression"].intercept_
    return rows, predictions, coefficients, intercept


def main():
    df = load_data()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(split.split(df, groups=df["product_id"]))
    train, test = df.iloc[train_idx].copy(), df.iloc[test_idx].copy()
    if set(train["product_id"]) & set(test["product_id"]):
        raise AssertionError("Один аромат попал в обе выборки")
    all_metrics = []
    for name, nums, cats in [
        ("baseline_volume", ["volume_ml"], []),
        ("multiple_linear", NUMERIC, CATEGORICAL)
    ]:
        rows, predicted, coefficients, intercept = fit_and_evaluate(
            name, nums, cats, train, test
        )
        all_metrics.extend(rows)
        if name == "multiple_linear":
            coefficients.to_csv(OUTPUT / "coefficients.csv", index=False, encoding="utf-8-sig")
            (OUTPUT / "intercept.txt").write_text(
                f"Свободный член модели (руб.): {intercept:.6f}\n", encoding="utf-8"
            )
            pd.DataFrame({
                "product_id": test["product_id"].to_numpy(),
                "actual_price_rub": test["price"].to_numpy(),
                "predicted_price_rub": predicted
            }).to_csv(OUTPUT / "test_predictions.csv", index=False, encoding="utf-8-sig")
            fig, ax = plt.subplots(figsize=(7, 6))
            ax.scatter(test["price"], predicted, alpha=0.35, s=12)
            upper = max(float(test["price"].max()), float(np.max(predicted)), 1.0)
            lower = min(0.0, float(np.min(predicted)))
            ax.plot([lower, upper], [lower, upper], "--", color="black", linewidth=1)
            ax.set_xlabel("Фактическая цена, руб.")
            ax.set_ylabel("Предсказанная цена, руб.")
            ax.set_title("Фактические и прогнозируемые значения на тестовой выборке")
            fig.tight_layout()
            fig.savefig(OUTPUT / "actual_vs_predicted.png", dpi=250)
            plt.close(fig)
    result = pd.DataFrame(all_metrics)
    result.to_csv(OUTPUT / "metrics.csv", index=False, encoding="utf-8-sig")
    print(f"Исходных валидных наблюдений: {len(df)}")
    print(f"Обучающих: {len(train)}, тестовых: {len(test)}")
    print(result.round(3).to_string(index=False))
    print(f"Результаты сохранены: {OUTPUT}")


if __name__ == "__main__":
    main()
