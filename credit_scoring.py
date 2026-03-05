import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier

# Пути к файлам
data_path = Path("scoring case.xlsx")
output_path = Path("scoring_case_filled.xlsx")
roc_path = Path("roc_curve.png")

# Загрузка данных
df = pd.read_excel(data_path)
print(f"Загружено {df.shape[0]} строк и {df.shape[1]} столбцов")

target_col = [c for c in df.columns if c.lower() == "target"][0]
df_known = df[df[target_col].notna()].copy()
df_missing = df[df[target_col].isna()].copy()

X = df_known.drop(columns=[target_col])
y = df_known[target_col].astype(int)

# Разделение признаков
num_features = X.select_dtypes(include=[np.number]).columns.tolist()
cat_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, num_features),
        ("cat", categorical_transformer, cat_features)
    ]
)

# Разделение на тренировочный/тестовый
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Базовые модели для ансамбля
estimators = [
    ('lr', LogisticRegression(max_iter=2000, solver='liblinear')),
    ('rf', RandomForestClassifier(random_state=42)),
    ('gb', GradientBoostingClassifier(random_state=42))
]

stack_model = StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression(max_iter=2000),
    n_jobs=-1
)

pipe = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", stack_model)
])

# Настройка гиперпараметров
param_grid = {
    "model__rf__n_estimators": [100, 200, 300],
    "model__rf__max_depth": [4, 6, 8, None],
    "model__gb__n_estimators": [100, 200],
    "model__gb__learning_rate": [0.03, 0.05, 0.1],
}

search = RandomizedSearchCV(
    pipe,
    param_distributions=param_grid,
    n_iter=10,
    scoring="roc_auc",
    cv=3,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

print("Обучение и подбор гиперпараметров...")
search.fit(X_train, y_train)

best_model = search.best_estimator_
print("\nЛучшие параметры:", search.best_params_)

# Оценка модели
y_train_proba = best_model.predict_proba(X_train)[:, 1]
y_test_proba = best_model.predict_proba(X_test)[:, 1]

roc_auc_train = roc_auc_score(y_train, y_train_proba)
roc_auc_test = roc_auc_score(y_test, y_test_proba)

print(f"\nROC-AUC на обучении: {roc_auc_train:.4f}")
print(f"ROC-AUC на тесте:     {roc_auc_test:.4f}")

# ROC Кривая
fpr, tpr, _ = roc_curve(y_test, y_test_proba)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color="blue", lw=2, label=f"ROC (AUC = {roc_auc_test:.3f})")
plt.plot([0, 1], [0, 1], color="gray", linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC-кривая ансамбля (Stacking)")
plt.legend(loc="lower right")
plt.grid(alpha=0.5)
plt.tight_layout()
plt.savefig(roc_path, dpi=150)
plt.show()

# Важность признаков
feature_names = []
if num_features:
    feature_names.extend(num_features)
if cat_features:
    ohe = best_model.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"]
    cat_names = ohe.get_feature_names_out(cat_features)
    feature_names.extend(cat_names)


rf_model = best_model.named_steps["model"].named_estimators_["rf"]
importances = rf_model.feature_importances_


feat_imp = pd.DataFrame({
    "feature": feature_names[:len(importances)],
    "importance": importances
}).sort_values("importance", ascending=False).head(20)

print("\nТоп-20 самых важных признаков:")
print(feat_imp.to_string(index=False))

# Заполнение пропусков в TARGET
if not df_missing.empty:
    preds = best_model.predict_proba(df_missing.drop(columns=[target_col]))[:, 1]
    df.loc[df[target_col].isna(), target_col] = np.round(preds * 100, 2)
    print("\nПропуски в TARGET заполнены вероятностями (в процентах).")
else:
    print("\nНет пропущенных значений TARGET.")

# Сохранение результата
df.to_excel(output_path, index=False)
print(f"\n Файл сохранён: {output_path}")
print(f"ROC-график сохранён: {roc_path}")