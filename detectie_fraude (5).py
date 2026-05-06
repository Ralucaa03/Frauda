# =============================================================
# DETECTIE FRAUDE PE TRANZACTII BANCARE
# Dataset: fraudTrain.csv (2019) + fraudTest.csv (2020)
#
# CUM FUNCTIONEAZA:
#   1. Incarcam datele din 2019 (train) si 2020 (test)
#   2. Curatam si pregatim datele
#   3. Antrenam 5 modele diferite pe datele din 2019
#   4. Testam fiecare model pe datele din 2020
#   5. Comparam rezultatele si salvam grafice
# =============================================================

# ── Biblioteci necesare ──────────────────────────────────────
import pathlib
import warnings

import joblib
import matplotlib
matplotlib.use('Agg')          # fara fereastra grafica, salvam direct pe disc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    RocCurveDisplay,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")


# =============================================================
# SECTIUNEA 0: CONFIGURARE
# Modifica doar aceasta sectiune daca vrei sa schimbi ceva
# =============================================================

CALE_TRAIN  = pathlib.Path(r"C:\Users\Asus\Desktop\fraudTrain.csv")
CALE_TEST   = pathlib.Path(r"C:\Users\Asus\Desktop\fraudTest.csv")
DIR_IESIRE  = pathlib.Path(r"C:\Users\Asus\Documents")

SEED        = 42    # pentru reproducibilitate — acelasi seed = aceleasi rezultate
RATIO_UNDER = 10    # pastram 10 tranzactii normale pentru fiecare frauda
VAL_SIZE    = 0.20  # 20% din train merge la validare (pentru MLP early stopping)

# Hiperparametri MLP
BATCH_SIZE  = 512   # cate exemple vede reteaua odata
N_EPOCI     = 50    # test rapid — mareste la 150 daca rezultatele MLP sunt bune
PATIENCE    = 10    # oprire daca nu se imbunateste 10 epoci la rand

DIR_IESIRE.mkdir(parents=True, exist_ok=True)

# Fixam seed-urile pentru reproducibilitate
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# Generator separat pentru DataLoader (garanteaza reproducibilitate la shuffle)
dl_generator = torch.Generator()
dl_generator.manual_seed(SEED)

def cale(nume_fisier):
    """Returneaza calea completa catre un fisier din folderul de iesire."""
    return str(DIR_IESIRE / nume_fisier)


# =============================================================
# SECTIUNEA 1: FUNCTII UTILITARE
# Grupam operatiile repetitive in functii ca sa nu repetam cod
# =============================================================

def salveaza_grafic(fig, nume_fisier):
    """
    Salveaza figura primita ca argument pe disc.
    Folosim figura explicita (nu plt global) ca sa evitam
    inchiderea accidentala a graficului gresit.
    """
    fig.tight_layout()
    fig.savefig(cale(nume_fisier), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [Salvat: {nume_fisier}]")


def calculeaza_metrici(y_true, y_prob, prag=0.5):
    """
    Calculeaza metricile de evaluare pentru un model.

    Parametri:
        y_true — etichetele reale (0=normal, 1=frauda)
        y_prob — probabilitatile prezise (valori intre 0 si 1)
        prag   — daca probabilitatea >= prag, zicem ca e frauda

    Returneaza:
        metrici   — dictionar cu numere (F1, AUC etc.) — pentru tabel
        artefacte — dictionar cu obiecte mari (matrice confuzie etc.) — pentru grafice
    """
    y_pred         = (y_prob >= prag).astype(int)
    report         = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    cm             = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    metrici = {
        "Accuracy" : round(report['accuracy'],                       4),
        "Precision": round(report['1']['precision'],                 4),
        "Recall"   : round(report['1']['recall'],                    4),
        "F1-Score" : round(report['1']['f1-score'],                  4),
        "AUC-ROC"  : round(roc_auc_score(y_true, y_prob),           4),
        "AUC-PR"   : round(average_precision_score(y_true, y_prob),  4),
        # FNR = fraude ratate / total fraude reale  → vrem cat mai mic
        "FNR"      : round(fn / (fn + tp) if (fn + tp) > 0 else 0,  4),
        # FPR = alarme false / total tranzactii normale → vrem cat mai mic
        "FPR"      : round(fp / (fp + tn) if (fp + tn) > 0 else 0,  4),
        "Brier"    : round(brier_score_loss(y_true, y_prob),         4),
        "LogLoss"  : round(log_loss(y_true, y_prob),                 4),
    }

    artefacte = {"cm": cm, "y_prob": y_prob, "y_pred": y_pred}
    return metrici, artefacte


def preproceseaza(df):
    """
    Curata si pregateste un DataFrame brut pentru modelare.

    Pasi:
    1. Convertim coloanele de date la tipul datetime
    2. Calculam varsta din data tranzactiei (nu dintr-o data fixa)
    3. Eliminam varste imposibile (erori in date)
    4. Extragem ora si luna din timestamp
    5. Pastram doar coloanele utile si eliminam randurile cu valori lipsa
    """
    df = df.copy()

    df['dob']                   = pd.to_datetime(df['dob'])
    df['trans_date_trans_time'] = pd.to_datetime(df['trans_date_trans_time'])

    # Varsta la momentul tranzactiei, in ani intregi
    # 365.25 in loc de 365 pentru ani bisecti
    df['varsta'] = ((df['trans_date_trans_time'] - df['dob']).dt.days / 365.25).astype(int)

    # Eliminam varste imposibile (erori in date — ex: dob din viitor)
    df = df[df['varsta'].between(18, 100)]

    df['ora']  = df['trans_date_trans_time'].dt.hour
    df['luna'] = df['trans_date_trans_time'].dt.month

    df = df.rename(columns={'is_fraud': 'isFraud'})

    cols_necesare = [
        'amt', 'category', 'gender', 'city_pop',
        'lat', 'long', 'merch_lat', 'merch_long',
        'varsta', 'ora', 'luna', 'isFraud'
    ]

    inainte = len(df)
    df      = df[cols_necesare].dropna()
    dupa    = len(df)

    if inainte - dupa > 0:
        print(f"  [dropna] Eliminate {inainte - dupa:,} randuri cu valori lipsa")

    return df


# =============================================================
# SECTIUNEA 2: INCARCARE DATE
# =============================================================
print("=" * 60)
print("SECTIUNEA 2: Incarcare date")
print("=" * 60)

train_raw = pd.read_csv(CALE_TRAIN)
test_raw  = pd.read_csv(CALE_TEST)

print(f"Train (2019): {len(train_raw):,} randuri | "
      f"Fraude: {train_raw['is_fraud'].sum():,} ({train_raw['is_fraud'].mean()*100:.3f}%)")
print(f"Test  (2020): {len(test_raw):,} randuri  | "
      f"Fraude: {test_raw['is_fraud'].sum():,} ({test_raw['is_fraud'].mean()*100:.3f}%)")


# =============================================================
# SECTIUNEA 3: PREPROCESARE
# =============================================================
print("\n" + "=" * 60)
print("SECTIUNEA 3: Preprocesare")
print("=" * 60)

train_df = preproceseaza(train_raw)
test_df  = preproceseaza(test_raw)

# ── Encodare categorica ──────────────────────────────────────
# Modelele ML nu inteleg text, doar numere.
# LabelEncoder: 'grocery_pos' -> 3, 'gas_transport' -> 2 etc.
# Fit DOAR pe train, ca sa nu "vedem" informatii din test.

le_category = LabelEncoder()
le_gender   = LabelEncoder()

le_category.fit(train_df['category'])
le_gender.fit(train_df['gender'])

train_df['category_enc'] = le_category.transform(train_df['category'])
train_df['gender_enc']   = le_gender.transform(train_df['gender'])
test_df['category_enc']  = le_category.transform(test_df['category'])
test_df['gender_enc']    = le_gender.transform(test_df['gender'])

joblib.dump(le_category, cale('le_category.pkl'))
joblib.dump(le_gender,   cale('le_gender.pkl'))
print(f"Categorii: {list(le_category.classes_)}")
print(f"Gender   : {list(le_gender.classes_)}")

# ── Features (coloanele folosite de modele) ──────────────────
FEATURES = [
    'amt',          # suma tranzactiei
    'category_enc', # tipul magazinului (encoded)
    'gender_enc',   # genul cardholderului (encoded)
    'city_pop',     # populatia orasului
    'lat', 'long',  # coordonatele cardholderului
    'merch_lat', 'merch_long',  # coordonatele merchantului
    'varsta',       # varsta la momentul tranzactiei
    'ora',          # ora din zi
    'luna',         # luna din an (sezonalitate)
]

X_train_full = train_df[FEATURES].reset_index(drop=True)
y_train_full = train_df['isFraud'].reset_index(drop=True)
X_test       = test_df[FEATURES].reset_index(drop=True)
y_test       = test_df['isFraud'].reset_index(drop=True)

print(f"\nDate inainte de undersampling:")
print(f"  Train: {len(X_train_full):,} | Fraude: {y_train_full.sum():,} "
      f"({y_train_full.mean()*100:.2f}%)")
print(f"  Test : {len(X_test):,} | Fraude: {y_test.sum():,} "
      f"({y_test.mean()*100:.2f}%)")


# =============================================================
# SECTIUNEA 4: UNDERSAMPLING + SPLIT VALIDARE
#
# PROBLEMA: 166 tranzactii normale la 1 frauda.
# La pragul 0.5, modelul zice mereu "normal" si are 99.4% accuracy
# dar prinde 0% fraude — complet inutil.
#
# SOLUTIE: Reducem normalele la 10x mai multe decat fraudele (10:1).
# IMPORTANT: facem asta NUMAI pe train, testul ramane neatins.
#
# ORDINEA CORECTA:
#   1. Split in train_cls si val INAINTE de undersampling
#   2. Undersample DOAR train_cls
#   3. val ramane cu distributia reala (pentru early stopping MLP)
# =============================================================
print("\n" + "=" * 60)
print("SECTIUNEA 4: Undersampling + Split validare")
print("=" * 60)

idx_toate    = np.arange(len(X_train_full))
fraude_mask  = y_train_full.values == 1
normale_mask = y_train_full.values == 0

rng             = np.random.default_rng(SEED)
idx_fraude_tot  = np.where(fraude_mask)[0]
idx_normale_tot = np.where(normale_mask)[0]

n_val_fraude  = int(len(idx_fraude_tot)  * VAL_SIZE)
n_val_normale = int(len(idx_normale_tot) * VAL_SIZE)

idx_val_fraude  = rng.choice(idx_fraude_tot,  n_val_fraude,  replace=False)
idx_val_normale = rng.choice(idx_normale_tot, n_val_normale, replace=False)
idx_val         = np.concatenate([idx_val_fraude, idx_val_normale])

idx_cls         = np.setdiff1d(idx_toate, idx_val)  # restul merge la antrenare

X_val = X_train_full.iloc[idx_val].reset_index(drop=True)
y_val = y_train_full.iloc[idx_val].reset_index(drop=True)

X_cls_raw = X_train_full.iloc[idx_cls].reset_index(drop=True)
y_cls_raw = y_train_full.iloc[idx_cls].reset_index(drop=True)

print(f"Inainte de undersampling:")
print(f"  Train cls : {len(X_cls_raw):,} | Fraude: {y_cls_raw.sum():,} "
      f"({y_cls_raw.mean()*100:.2f}%)")
print(f"  Validare  : {len(X_val):,} | Fraude: {y_val.sum():,} "
      f"({y_val.mean()*100:.2f}%) — distributie REALA")

# Pas 2: Undersample NUMAI pe X_cls_raw
idx_fraude_cls  = X_cls_raw.index[y_cls_raw == 1].tolist()
idx_normale_cls = X_cls_raw.index[y_cls_raw == 0].tolist()

n_normale_necesar = min(len(idx_fraude_cls) * RATIO_UNDER, len(idx_normale_cls))
idx_normale_sample = rng.choice(idx_normale_cls, n_normale_necesar, replace=False)

idx_train_bal = np.concatenate([idx_fraude_cls, idx_normale_sample])
rng.shuffle(idx_train_bal)

X_train = X_cls_raw.loc[idx_train_bal].reset_index(drop=True)
y_train = y_cls_raw.loc[idx_train_bal].reset_index(drop=True)

raport = (y_train == 0).sum() / (y_train == 1).sum()
print(f"\nDupa undersampling ({raport:.0f}:1):")
print(f"  Train bal : {len(X_train):,} | Fraude: {y_train.sum():,} "
      f"({y_train.mean()*100:.2f}%)")
print(f"  Test      : {len(X_test):,} | Fraude: {y_test.sum():,} "
      f"({y_test.mean()*100:.2f}%) — NEATINS")


# =============================================================
# SECTIUNEA 5: SCALARE
#
# StandardScaler transforma fiecare coloana: medie=0, std=1
# Necesar pentru Logistic Regression si MLP (sensibile la magnitudine).
# Tree-based (Decision Tree, Random Forest, XGBoost) nu au nevoie,
# dar nu strica sa scalezi si pentru ele.
#
# REGULA DE AUR: fit NUMAI pe train, transform pe val si test.
# Daca faci fit si pe test, "te uiti in viitor" — rezultate false.
# =============================================================
print("\n" + "=" * 60)
print("SECTIUNEA 5: Scalare")
print("=" * 60)

scaler  = StandardScaler()
X_train_sc = pd.DataFrame(scaler.fit_transform(X_train), columns=FEATURES)
X_val_sc   = pd.DataFrame(scaler.transform(X_val),       columns=FEATURES)
X_test_sc  = pd.DataFrame(scaler.transform(X_test),      columns=FEATURES)

joblib.dump(scaler, cale('scaler.pkl'))
print(f"Scaler salvat. Mean 'amt' pe train: {scaler.mean_[0]:.2f}")


# =============================================================
# SECTIUNEA 6: EDA (Analiza Exploratorie)
# Vizualizam datele ca sa intelegem ce avem.
# Facem EDA NUMAI pe train — nu ne uitam in test.
# =============================================================
print("\n" + "=" * 60)
print("SECTIUNEA 6: Analiza Exploratorie (EDA)")
print("=" * 60)

eda_df     = train_df.copy()
fraude_df  = eda_df[eda_df['isFraud'] == 1]
normale_df = eda_df[eda_df['isFraud'] == 0]

# 1. Fraude pe gen
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
gen_total  = eda_df.groupby('gender')['isFraud'].count()
gen_fraude = eda_df.groupby('gender')['isFraud'].sum()
gen_pct    = (gen_fraude / gen_total * 100).round(2)

axes[0].bar(gen_fraude.index, gen_fraude.values,
            color=['salmon', 'steelblue'], edgecolor='black')
axes[0].set_title('Numar Fraude pe Gen')
axes[0].set_xlabel('Gen')
axes[0].set_ylabel('Numar fraude')
for i, (idx, val) in enumerate(gen_fraude.items()):
    axes[0].text(i, val + 10, f'{val:,}', ha='center', fontsize=11)

axes[1].bar(gen_pct.index, gen_pct.values,
            color=['salmon', 'steelblue'], edgecolor='black')
axes[1].set_title('Rata de Frauda pe Gen (%)')
axes[1].set_xlabel('Gen')
axes[1].set_ylabel('% tranzactii frauduloase')
for i, (idx, val) in enumerate(gen_pct.items()):
    axes[1].text(i, val + 0.01, f'{val}%', ha='center', fontsize=11)

plt.suptitle('Analiza Fraude pe Gen', fontsize=14)
salveaza_grafic(fig, 'eda_gen.png')

# 2. Fraude pe categorie merchant
cat_fraude = fraude_df['category'].value_counts()
cat_total  = eda_df.groupby('category')['isFraud'].count()
cat_pct    = (fraude_df.groupby('category').size() / cat_total * 100).sort_values(ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
cat_fraude.plot(kind='barh', ax=axes[0], color='crimson', edgecolor='black')
axes[0].set_title('Numar Fraude per Categorie')
axes[0].set_xlabel('Numar fraude')
cat_pct.plot(kind='barh', ax=axes[1], color='darkorange', edgecolor='black')
axes[1].set_title('Rata Frauda per Categorie (%)')
axes[1].set_xlabel('% fraude din total tranzactii')
plt.suptitle('Analiza Fraude pe Categorie Merchant', fontsize=14)
salveaza_grafic(fig, 'eda_categorie.png')

print("\n--- FRAUDE PER CATEGORIE (numar absolut) ---")
print(cat_fraude.to_string())
print("\n--- RATA FRAUDA PER CATEGORIE (%) ---")
print(cat_pct.sort_values(ascending=False).round(3).to_string())
print("\n--- FRAUDE PER ORA (numar + rata) ---")

# 3. Distributia varstei
fig, ax = plt.subplots(figsize=(12, 5))
ax.hist(normale_df['varsta'], bins=40, alpha=0.6,
        color='steelblue', label='Normal', density=True)
ax.hist(fraude_df['varsta'],  bins=40, alpha=0.8,
        color='red', label='Frauda', density=True)
ax.set_title('Distributia Varstei: Fraude vs Normale')
ax.set_xlabel('Varsta')
ax.set_ylabel('Densitate')
ax.legend()
ax.grid(alpha=0.3)
salveaza_grafic(fig, 'eda_varsta.png')

# 4. Distributia sumei tranzactiei
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(normale_df['amt'].clip(upper=500), bins=50, alpha=0.6,
             color='steelblue', label='Normal', density=True)
axes[0].hist(fraude_df['amt'].clip(upper=500),  bins=50, alpha=0.8,
             color='red', label='Frauda', density=True)
axes[0].set_title('Distributia Sumei (max 500)')
axes[0].set_xlabel('Suma ($)')
axes[0].set_ylabel('Densitate')
axes[0].legend()
axes[0].grid(alpha=0.3)
axes[1].boxplot(
    [normale_df['amt'].clip(upper=1000).values,
     fraude_df['amt'].clip(upper=1000).values],
    tick_labels=['Normal', 'Frauda'], patch_artist=True,
    boxprops=dict(facecolor='steelblue', alpha=0.6))
axes[1].set_title('Boxplot Suma Tranzactie (max 1000)')
axes[1].set_ylabel('Suma ($)')
axes[1].grid(alpha=0.3)
plt.suptitle('Analiza Suma Tranzactionata', fontsize=14)
salveaza_grafic(fig, 'eda_suma.png')

# 5. Harta geografica SUA
fig, ax = plt.subplots(figsize=(14, 8))
ax.scatter(normale_df['long'].sample(min(5000, len(normale_df)), random_state=SEED),
           normale_df['lat'].sample(min(5000, len(normale_df)), random_state=SEED),
           alpha=0.1, s=1, color='steelblue', label='Normal')
ax.scatter(fraude_df['long'], fraude_df['lat'],
           alpha=0.4, s=3, color='red', label='Frauda')
ax.set_title('Locatia Geografica a Fraudelor (SUA)')
ax.set_xlabel('Longitudine')
ax.set_ylabel('Latitudine')
ax.legend(markerscale=5)
ax.grid(alpha=0.3)
salveaza_grafic(fig, 'eda_harta.png')

# 6. Fraude pe ora din zi
fraude_ora  = fraude_df['ora'].value_counts().sort_index()
normale_ora = normale_df['ora'].value_counts().sort_index()
pct_ora     = (fraude_ora / (fraude_ora + normale_ora) * 100).round(3)

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
fraude_ora.plot(kind='bar', ax=axes[0], color='crimson', edgecolor='black')
axes[0].set_title('Numar Fraude per Ora din Zi')
axes[0].set_xlabel('Ora')
axes[0].set_ylabel('Numar fraude')
axes[0].grid(axis='y', alpha=0.3)
pct_ora.plot(kind='bar', ax=axes[1], color='darkorange', edgecolor='black')
axes[1].set_title('Rata Frauda per Ora din Zi (%)')
axes[1].set_xlabel('Ora')
axes[1].set_ylabel('% fraude')
axes[1].grid(axis='y', alpha=0.3)
plt.suptitle('Analiza Fraude pe Ora din Zi', fontsize=14)
salveaza_grafic(fig, 'eda_ora.png')

# 7. Top 10 state cu cele mai multe fraude
top_state = (train_raw[train_raw['is_fraud'] == 1]['state']
             .value_counts().head(10))
fig, ax = plt.subplots(figsize=(12, 5))
top_state.plot(kind='bar', ax=ax, color='steelblue', edgecolor='black')
ax.set_title('Top 10 State cu Cele Mai Multe Fraude')
ax.set_xlabel('Stat')
ax.set_ylabel('Numar fraude')
ax.tick_params(axis='x', rotation=30)
ax.grid(axis='y', alpha=0.3)
for i, val in enumerate(top_state.values):
    ax.text(i, val + 2, str(val), ha='center', fontsize=9)
salveaza_grafic(fig, 'eda_state.png')

# 8. Matricea de corelatie
# Arata cat de mult sunt legate variabilele intre ele
# Rosu = corelatie pozitiva | Albastru = corelatie negativa | ~0 = nu sunt legate
cols_corr = ['amt', 'city_pop', 'lat', 'long',
             'merch_lat', 'merch_long',
             'varsta', 'ora', 'luna', 'isFraud']
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(train_df[cols_corr].corr().round(2),
            annot=True, fmt='.2f', cmap='coolwarm',
            center=0, ax=ax)
ax.set_title('Matricea de Corelatie intre Variabile', fontsize=14)
salveaza_grafic(fig, 'eda_corelatie.png')

# 9. Statistici descriptive
print("\n--- STATISTICI DESCRIPTIVE (date train, inainte de procesare) ---")

cols_stat = ['amt', 'city_pop', 'lat', 'long',
             'merch_lat', 'merch_long',
             'varsta', 'ora', 'luna']

stat = train_df[cols_stat].describe().T[['mean', 'std', 'min', '25%', '50%', '75%', 'max']]
stat.columns = ['Medie', 'Std', 'Min', 'Q1', 'Mediana', 'Q3', 'Max']
stat = stat.round(2)
print(stat.to_string())

# Distributia clasei tinta
print("\n--- DISTRIBUTIA CLASEI TINTA ---")
print(f"  Train (2019) — Normal : {(train_df['isFraud']==0).sum():>10,} ({(train_df['isFraud']==0).mean()*100:.2f}%)")
print(f"  Train (2019) — Frauda : {(train_df['isFraud']==1).sum():>10,} ({(train_df['isFraud']==1).mean()*100:.2f}%)")
print(f"  Test  (2020) — Normal : {(test_df['isFraud']==0).sum():>10,} ({(test_df['isFraud']==0).mean()*100:.2f}%)")
print(f"  Test  (2020) — Frauda : {(test_df['isFraud']==1).sum():>10,} ({(test_df['isFraud']==1).mean()*100:.2f}%)")

# Grafic vizual — boxplot pentru variabilele numerice principale
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

axes[0].boxplot(
    [normale_df['amt'].clip(upper=500).values,
     fraude_df['amt'].clip(upper=500).values],
    tick_labels=['Normal', 'Frauda'], patch_artist=True,
    boxprops=dict(facecolor='steelblue', alpha=0.6))
axes[0].set_title('Suma Tranzactiei (amt)')
axes[0].set_ylabel('USD (max 500)')
axes[0].grid(alpha=0.3)

axes[1].boxplot(
    [normale_df['varsta'].values,
     fraude_df['varsta'].values],
    tick_labels=['Normal', 'Frauda'], patch_artist=True,
    boxprops=dict(facecolor='salmon', alpha=0.6))
axes[1].set_title('Varsta Titularului')
axes[1].set_ylabel('Ani')
axes[1].grid(alpha=0.3)

axes[2].boxplot(
    [normale_df['ora'].values,
     fraude_df['ora'].values],
    tick_labels=['Normal', 'Frauda'], patch_artist=True,
    boxprops=dict(facecolor='lightgreen', alpha=0.6))
axes[2].set_title('Ora Tranzactiei')
axes[2].set_ylabel('Ora (0-23)')
axes[2].grid(alpha=0.3)

plt.suptitle('Statistici Descriptive: Normal vs Frauda', fontsize=14)
salveaza_grafic(fig, 'statistici_descriptive.png')

print("EDA completa!")


# =============================================================
# SECTIUNEA 7: ANTRENARE MODELE CLASICE
#
# Antrenam 4 modele clasice pe X_train_sc (scalat, echilibrat 10:1).
# Evaluam pe X_test_sc (scalat, distributie reala 166:1).
# Prag de decizie: 0.5 (functioneaza bine cu undersampling 10:1).
# =============================================================
print("\n" + "=" * 60)
print("SECTIUNEA 7: Antrenare Modele Clasice")
print("=" * 60)

modele = {
    # Logistic Regression: model liniar simplu, bun ca baseline
    "Logistic Regression": LogisticRegression(
        max_iter=1000, random_state=SEED),

    # Decision Tree: arbore de decizie, usor de interpretat
    "Decision Tree": DecisionTreeClassifier(
        max_depth=8, random_state=SEED),

    # Random Forest: ansamblu de 200 arbori, mai robust decat unul singur
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=20, n_jobs=-1, random_state=SEED),

    # XGBoost: gradient boosting, de obicei cel mai performant pe date tabelare
    # scale_pos_weight=1 deoarece am echilibrat deja prin undersampling
    "XGBoost": XGBClassifier(
        n_estimators=200, max_depth=8, learning_rate=0.05,
        scale_pos_weight=1, eval_metric='aucpr',
        n_jobs=-1, random_state=SEED),
}

rezultate = {}  # va contine metricile fiecarui model
artefacte = {}  # va contine matricea de confuzie, probabilitatile etc.

for i, (nume, model) in enumerate(modele.items(), 1):
    print(f"[{i}/5] Antrenez: {nume} ...")
    model.fit(X_train_sc, y_train)

    y_prob = model.predict_proba(X_test_sc)[:, 1]
    rez, art = calculeaza_metrici(y_test, y_prob, prag=0.5)

    rezultate[nume]          = rez
    artefacte[nume]          = art
    artefacte[nume]["model"] = model

    print(f"  F1={rez['F1-Score']} | Recall={rez['Recall']} | "
          f"Precision={rez['Precision']} | AUC-ROC={rez['AUC-ROC']} | "
          f"FNR={rez['FNR']}\n")


# =============================================================
# SECTIUNEA 8: MLP (RETEA NEURONALA) CU PYTORCH
#
# Arhitectura: 3 straturi ascunse (128 -> 64 -> 32 -> 2)
# OUTPUT: 2 valori per tranzactie (prob_normal, prob_frauda)
#
# Clasa FraudMLP incapsuleaza TOTUL:
#   - mlp.fit(...)             → antrenare cu early stopping
#   - mlp.predict_proba(x)     → probabilitati [P(normal), P(frauda)]
#   - mlp(x) sau mlp.forward(x) → logiti (folosit intern la training)
#
# Early stopping CORECT:
#   - Antrenam pe X_train_sc (date echilibrate 10:1, la fel ca celelalte modele)
#   - Monitorizm AUC-PR pe X_val_sc (validare cu distributie reala)
#   - Salvam checkpoint-ul cu cel mai bun AUC-PR pe VALIDARE
#   - Testul (X_test_sc) este atins O SINGURA DATA, la final
#   → Fara data leakage
# =============================================================
print("[5/5] Antrenez: MLP Neural Network ...")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"  Dispozitiv: {device}")

# Pregatire date — acelasi X_train echilibrat (10:1) ca modelele clasice
X_tr_np = X_train_sc.values.astype(np.float32)
y_tr_np = y_train.values.astype(np.int64)
X_vl_np = X_val_sc.values.astype(np.float32)
y_vl_np = y_val.values.astype(np.int64)
X_te_np = X_test_sc.values.astype(np.float32)
n_feat  = X_tr_np.shape[1]


# =============================================================
# CLASA FRAUDMLP - CONTINE ARHITECTURA + LOGICA DE ANTRENARE
# =============================================================
class FraudMLP(nn.Module):
    """
    Retea neuronala pentru clasificare binara cu output de 2 probabilitati.

    Metode disponibile:
        forward(x)          → logiti [n, 2] (folosit intern la training)
        fit(...)            → antreneaza modelul cu early stopping
        predict_proba(x)    → probabilitati [P(normal), P(frauda)]

    Atribute populate dupa fit():
        istoric_loss        → lista cu loss train per epoca
        istoric_aucpr_val   → lista cu AUC-PR validare per epoca
        best_aucpr          → cel mai bun AUC-PR pe validare
    """
    def __init__(self, n_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64),         nn.BatchNorm1d(64),  nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32),          nn.BatchNorm1d(32),  nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 2),
        )
        # Atribute populate de fit()
        self.istoric_loss      = []
        self.istoric_aucpr_val = []
        self.best_aucpr        = -np.inf

    def forward(self, x):
        """Returneaza logits - folosit la training cu CrossEntropyLoss."""
        return self.net(x)

    def predict_proba(self, x):
        """
        Returneaza probabilitatile [P(normal), P(frauda)] per esantion.
        Foloseste-l la INFERENTA (validare, testare).

        Returneaza numpy array de shape (n_samples, 2). Fiecare rand sumeaza la 1.
            output[:, 0] = P(normal)
            output[:, 1] = P(frauda)
        """
        self.eval()
        with torch.no_grad():
            logits = self.net(x)
            probs  = torch.softmax(logits, dim=1)
        return probs.cpu().numpy()

    def fit(self, X_train, y_train, X_val, y_val,
            class_weights, n_epoci=50, batch_size=512,
            learning_rate=0.001, weight_decay=1e-4,
            patience=10, cale_checkpoint='best_mlp.pt',
            device='cpu', dl_generator=None):
        """
        Antreneaza modelul cu early stopping pe AUC-PR validare.

        Parametri:
            X_train, y_train  → date de antrenare (numpy arrays)
            X_val, y_val      → date de validare (numpy arrays)
            class_weights     → tensor cu greutati per clasa, ex: [1.0, 10.0]
            n_epoci           → numar maxim de epoci
            batch_size        → marimea batch-ului
            learning_rate     → rata de invatare initiala
            weight_decay      → regularizare L2
            patience          → cate epoci fara imbunatatire pana la oprire
            cale_checkpoint   → unde salvam cel mai bun model
            device            → 'cuda' sau 'cpu'
            dl_generator      → Generator PyTorch pentru reproducibilitate

        Modifica self.istoric_loss, self.istoric_aucpr_val, self.best_aucpr.
        """
        # Pregatim DataLoader pentru training
        dataset = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
        loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                             num_workers=0, generator=dl_generator)

        # Trimitem datele de validare pe device
        X_val_t = torch.tensor(X_val).to(device)

        # Loss + optimizer + scheduler
        criteriu = nn.CrossEntropyLoss(weight=class_weights.to(device))
        optimizer = torch.optim.Adam(self.parameters(),
                                     lr=learning_rate,
                                     weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=3)

        # Reset stari interne (in caz ca fit() e apelat de mai multe ori)
        self.istoric_loss      = []
        self.istoric_aucpr_val = []
        self.best_aucpr        = -np.inf
        no_imbunatatire        = 0

        print(f"  Class weights: [normal={class_weights[0].item():.1f}, "
              f"frauda={class_weights[1].item():.1f}] | device: {device}")

        for epoca in range(1, n_epoci + 1):
            # ── Antrenare ────────────────────────────────────
            # super().train() = metoda built-in PyTorch care comuta modelul
            # in mod TRAINING (activeaza Dropout, BatchNorm)
            super().train()
            loss_total = 0.0
            for xb, yb in loader:
                xb = xb.to(device)
                yb = yb.to(device)
                optimizer.zero_grad()
                pierdere = criteriu(self(xb), yb)   # self(xb) = forward = logiti
                pierdere.backward()
                optimizer.step()
                loss_total += pierdere.item()

            loss_medie = loss_total / len(loader)
            self.istoric_loss.append(loss_medie)

            # ── Evaluare pe VALIDARE ─────────────────────────
            y_prob_val_two = self.predict_proba(X_val_t)
            y_prob_val     = y_prob_val_two[:, 1]
            aucpr_val      = average_precision_score(y_val, y_prob_val)
            self.istoric_aucpr_val.append(aucpr_val)
            scheduler.step(aucpr_val)

            lr_curent = optimizer.param_groups[0]['lr']
            print(f"  Epoca {epoca:2d}/{n_epoci} | "
                  f"Loss train: {loss_medie:.4f} | "
                  f"AUC-PR val: {aucpr_val:.4f} | "
                  f"LR: {lr_curent:.6f}")

            # Salvam checkpoint daca s-a imbunatatit
            if aucpr_val > self.best_aucpr + 0.001:
                self.best_aucpr = aucpr_val
                no_imbunatatire = 0
                torch.save(self.state_dict(), cale_checkpoint)
                print(f"  → Cel mai bun AUC-PR val: {self.best_aucpr:.4f} "
                      f"(checkpoint salvat)")
            else:
                no_imbunatatire += 1
                if no_imbunatatire >= patience:
                    print(f"  Early stopping la epoca {epoca} "
                          f"(cel mai bun AUC-PR val: {self.best_aucpr:.4f})")
                    break

        # Incarcam cel mai bun checkpoint la final
        if pathlib.Path(cale_checkpoint).exists():
            self.load_state_dict(torch.load(cale_checkpoint,
                                            weights_only=True,
                                            map_location=device))
            print("  [Incarcat: best_mlp.pt]")
        else:
            print("  [ATENTIE] Checkpoint negasit — folosim ultimele ponderi")


# =============================================================
# UTILIZARE
# =============================================================

# 1. Cream modelul
mlp = FraudMLP(n_feat).to(device)

# 2. Pregatim class weights — reflecta raportul 10:1 din undersampling
# [w_normal, w_frauda] = [1.0, 10.0]
class_weights = torch.tensor(
    [1.0, float(RATIO_UNDER)],
    dtype=torch.float32
)

# 3. Antrenam
mlp.fit(
    X_train=X_tr_np,
    y_train=y_tr_np,
    X_val=X_vl_np,
    y_val=y_val.values,
    class_weights=class_weights,
    n_epoci=N_EPOCI,
    batch_size=BATCH_SIZE,
    patience=PATIENCE,
    cale_checkpoint=cale('best_mlp.pt'),
    device=device,
    dl_generator=dl_generator,
)

# 4. Evaluare finala pe TEST — O SINGURA DATA
X_te_t     = torch.tensor(X_te_np).to(device)
y_prob_two = mlp.predict_proba(X_te_t)
# y_prob_two are shape (n_test, 2):
#   y_prob_two[i, 0] = P(normal)
#   y_prob_two[i, 1] = P(frauda)
# y_prob_two[i, 0] + y_prob_two[i, 1] = 1.0 mereu

# Verificare ca probabilitatile sumeaza la 1
print(f"\n  Verificare probabilitati (primele 3 tranzactii):")
for i in range(3):
    p0, p1 = y_prob_two[i]
    print(f"    Tranzactia {i}: P(normal)={p0:.4f}, P(frauda)={p1:.4f}, "
          f"suma={p0+p1:.4f}")

# Recuperam istoricul din model (pentru graficul de invatare din Sectiunea 10)
istoric_loss      = mlp.istoric_loss
istoric_aucpr_val = mlp.istoric_aucpr_val

# Calculam metricile (folosim coloana cu prob de frauda)
y_prob_mlp = y_prob_two[:, 1]

rez_mlp, art_mlp                   = calculeaza_metrici(y_test, y_prob_mlp, prag=0.5)
rezultate["MLP (Neural Network)"]  = rez_mlp
artefacte["MLP (Neural Network)"]  = art_mlp
artefacte["MLP (Neural Network)"]["model"]      = mlp
artefacte["MLP (Neural Network)"]["y_prob_two"] = y_prob_two

print(f"\n  F1={rez_mlp['F1-Score']} | Recall={rez_mlp['Recall']} | "
      f"Precision={rez_mlp['Precision']} | AUC-ROC={rez_mlp['AUC-ROC']} | "
      f"FNR={rez_mlp['FNR']}")


# =============================================================
# SECTIUNEA 9: TABEL COMPARATIV
# =============================================================
print("\n" + "=" * 60)
print("SECTIUNEA 9: Comparatie Modele")
print("=" * 60)

df_rez = pd.DataFrame(rezultate).T
print("\n--- METRICI PERFORMANTA ---")
print(df_rez[["Accuracy", "Precision", "Recall",
              "F1-Score", "AUC-ROC", "AUC-PR"]].to_string())
print("\n--- METRICI EROARE (mai mic = mai bine) ---")
print(df_rez[["FNR", "FPR", "Brier", "LogLoss"]].to_string())

df_rez.to_csv(cale('comparatie_modele.csv'))
print("\n[Salvat: comparatie_modele.csv]")


# =============================================================
# SECTIUNEA 9B: ANALIZA PRAGURILOR DE DECIZIE
#
# Pragul de decizie controleaza cand modelul zice "frauda":
#   - prag mic (0.1) → modelul e mai "suspicios" → prinde mai multe
#     fraude (Recall mare) dar si mai multe alarme false (FPR mare)
#   - prag mare (0.9) → modelul e mai "sigur" → prinde mai putine
#     fraude (Recall mic) dar alarme false foarte putine (Precision mare)
#   - prag 0.5 → echilibru implicit
#
# Testam 3 praguri: 0.1, 0.5, 0.9 pentru fiecare model
# =============================================================
print("\n" + "=" * 60)
print("SECTIUNEA 9B: Analiza Pragurilor de Decizie (0.1 / 0.5 / 0.9)")
print("=" * 60)

PRAGURI = [0.1, 0.5, 0.9]

rows = []
for nume, art in artefacte.items():
    y_prob = art['y_prob']
    for prag in PRAGURI:
        rez_prag, _ = calculeaza_metrici(y_test, y_prob, prag=prag)
        rows.append({
            "Model"    : nume,
            "Prag"     : prag,
            "Precision": rez_prag['Precision'],
            "Recall"   : rez_prag['Recall'],
            "F1-Score" : rez_prag['F1-Score'],
            "FNR"      : rez_prag['FNR'],
            "FPR"      : rez_prag['FPR'],
        })

df_praguri = pd.DataFrame(rows)

print("\nPrag 0.1 — modelul e mai suspicios (Recall mare, Precision mica):")
print(df_praguri[df_praguri['Prag'] == 0.1][
    ['Model', 'Precision', 'Recall', 'F1-Score', 'FNR', 'FPR']].to_string(index=False))

print("\nPrag 0.5 — echilibru implicit:")
print(df_praguri[df_praguri['Prag'] == 0.5][
    ['Model', 'Precision', 'Recall', 'F1-Score', 'FNR', 'FPR']].to_string(index=False))

print("\nPrag 0.9 — modelul e mai sigur (Precision mare, Recall mic):")
print(df_praguri[df_praguri['Prag'] == 0.9][
    ['Model', 'Precision', 'Recall', 'F1-Score', 'FNR', 'FPR']].to_string(index=False))

# Grafic comparativ
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
metrici_plot   = ['Recall', 'Precision', 'F1-Score']
culori_praguri = {0.1: 'steelblue', 0.5: 'darkorange', 0.9: 'crimson'}

for idx, metrica in enumerate(metrici_plot):
    for prag, culoare in culori_praguri.items():
        subset = df_praguri[df_praguri['Prag'] == prag]
        axes[idx].bar(
            [x + list(culori_praguri.keys()).index(prag) * 0.25
             for x in range(len(subset))],
            subset[metrica].values,
            width=0.25, label=f'Prag {prag}',
            color=culoare, alpha=0.8, edgecolor='black')
    axes[idx].set_title(f'{metrica} per Model si Prag', fontsize=11)
    axes[idx].set_ylabel(metrica)
    axes[idx].set_xticks([x + 0.25 for x in range(len(subset))])
    axes[idx].set_xticklabels(subset['Model'].values, rotation=15, ha='right', fontsize=8)
    axes[idx].set_ylim(0, 1.15)
    axes[idx].legend(fontsize=8)
    axes[idx].grid(axis='y', alpha=0.3)

plt.suptitle('Impactul Pragului de Decizie asupra Metricilor (0.1 / 0.5 / 0.9)', fontsize=13)
salveaza_grafic(fig, 'comparatie_praguri.png')


# =============================================================
# SECTIUNEA 10: GRAFICE COMPARATIVE
# =============================================================
print("\n" + "=" * 60)
print("SECTIUNEA 10: Grafice")
print("=" * 60)

# 1. Metrici principale
df_plot = df_rez[["Precision", "Recall", "F1-Score", "AUC-ROC"]].astype(float)
fig, ax = plt.subplots(figsize=(14, 6))
df_plot.plot(kind='bar', ax=ax, colormap='tab10', edgecolor='black', width=0.72)
ax.set_title('Comparatie Metrici Performanta (Prag 0.5)', fontsize=14)
ax.set_ylabel('Valoare')
ax.tick_params(axis='x', rotation=20)
ax.set_ylim(0, 1.18)
ax.legend(loc='upper right')
ax.grid(axis='y', alpha=0.3)
for container in ax.containers:
    ax.bar_label(container, fmt='%.3f', fontsize=7, padding=2)
salveaza_grafic(fig, 'comparatie_metrici.png')

# 2. Metrici eroare
df_err = df_rez[["FNR", "FPR", "Brier"]].astype(float)
fig, ax = plt.subplots(figsize=(14, 6))
df_err.plot(kind='bar', ax=ax, colormap='Set1', edgecolor='black', width=0.72)
ax.set_title('Comparatie Metrici Eroare (mai mic = mai bine)', fontsize=14)
ax.set_ylabel('Valoare')
ax.tick_params(axis='x', rotation=20)
ax.set_ylim(0, df_err.max().max() * 1.25)
ax.legend(loc='upper right')
ax.grid(axis='y', alpha=0.3)
for container in ax.containers:
    ax.bar_label(container, fmt='%.4f', fontsize=7, padding=2)
salveaza_grafic(fig, 'comparatie_erori.png')

# 3. Matrici de confuzie
# TP = fraude prinse | FP = alarme false | FN = fraude ratate | TN = normale corecte
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
axes   = axes.flatten()
culori = ['Blues', 'Greens', 'Oranges', 'Reds', 'Purples']
for idx, (nume, rez) in enumerate(rezultate.items()):
    cm_model       = artefacte[nume]['cm']
    tn, fp, fn, tp = cm_model.ravel()
    sns.heatmap(cm_model, annot=True, fmt='d', cmap=culori[idx], ax=axes[idx],
                xticklabels=['Normal', 'Frauda'],
                yticklabels=['Normal', 'Frauda'])
    axes[idx].set_title(
        f'{nume}\nTP={tp:,} | FP={fp:,} | FN={fn:,} | TN={tn:,}', fontsize=9)
    axes[idx].set_xlabel('Prezis')
    axes[idx].set_ylabel('Real')
axes[-1].set_visible(False)
plt.suptitle('Matrici de Confuzie (Prag 0.5)', fontsize=14)
salveaza_grafic(fig, 'matrici_confuzie.png')

# 4. Curbe ROC
fig, ax = plt.subplots(figsize=(10, 7))
for nume, rez in rezultate.items():
    RocCurveDisplay.from_predictions(
        y_test, artefacte[nume]['y_prob'],
        name=f"{nume} (AUC={rez['AUC-ROC']})", ax=ax)
ax.plot([0, 1], [0, 1], 'k--', label='Aleator (AUC=0.50)')
ax.set_title('Curbe ROC', fontsize=14)
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.legend(loc='lower right', fontsize=9)
ax.grid(alpha=0.3)
salveaza_grafic(fig, 'curbe_roc.png')

# 5. Curbe Precision-Recall (cate una per model)
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
axes = axes.flatten()
for idx, (nume, rez) in enumerate(rezultate.items()):
    y_prob_model             = artefacte[nume]['y_prob']
    precisii, recall_uri, _ = precision_recall_curve(y_test, y_prob_model)
    axes[idx].plot(recall_uri, precisii, color='darkorange', linewidth=2)
    axes[idx].scatter([rez['Recall']], [rez['Precision']],
                      color='black', zorder=5, s=80,
                      label=f"Prag 0.5: R={rez['Recall']}, P={rez['Precision']}")
    axes[idx].axvline(x=rez['Recall'],    color='red',  linestyle='--', alpha=0.6)
    axes[idx].axhline(y=rez['Precision'], color='blue', linestyle='--', alpha=0.6)
    axes[idx].set_title(
        f'{nume}\nAUC-PR={rez["AUC-PR"]} | F1={rez["F1-Score"]}', fontsize=10)
    axes[idx].set_xlabel('Recall')
    axes[idx].set_ylabel('Precision')
    axes[idx].set_xlim([0, 1])
    axes[idx].set_ylim([0, 1.05])
    axes[idx].legend(fontsize=7)
    axes[idx].grid(alpha=0.3)
axes[-1].set_visible(False)
plt.suptitle('Curbe Precision-Recall (punct negru = prag 0.5)', fontsize=13)
salveaza_grafic(fig, 'curbe_pr_separate.png')

# 6. Importanta variabilelor (Random Forest + Decision Tree)
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
pd.Series(artefacte["Random Forest"]["model"].feature_importances_,
          index=FEATURES).sort_values().plot(
    kind='barh', ax=axes[0], color='steelblue', edgecolor='black')
axes[0].set_title('Importanta Variabilelor — Random Forest')
axes[0].set_xlabel('Importanta')

pd.Series(artefacte["Decision Tree"]["model"].feature_importances_,
          index=FEATURES).sort_values().plot(
    kind='barh', ax=axes[1], color='green', edgecolor='black')
axes[1].set_title('Importanta Variabilelor — Decision Tree')
axes[1].set_xlabel('Importanta')

plt.suptitle('Importanta Variabilelor', fontsize=14)
salveaza_grafic(fig, 'importanta_variabile.png')

# 7. Curba de invatare MLP
fig, ax1  = plt.subplots(figsize=(10, 5))
epoci_axa = range(1, len(istoric_loss) + 1)

ax1.set_xlabel('Epoca')
ax1.set_ylabel('Train Loss', color='purple')
ax1.plot(epoci_axa, istoric_loss, 'o-', color='purple',
         linewidth=2, markersize=5, label='Train Loss')
ax1.tick_params(axis='y', labelcolor='purple')
ax1.grid(alpha=0.3)

ax2 = ax1.twinx()
ax2.set_ylabel('AUC-PR Validare', color='darkorange')
ax2.plot(epoci_axa, istoric_aucpr_val, 's--', color='darkorange',
         linewidth=2, markersize=5, label='AUC-PR Validare')
ax2.tick_params(axis='y', labelcolor='darkorange')

best_ep = int(np.argmax(istoric_aucpr_val)) + 1
ax2.axvline(x=best_ep, color='red', linestyle=':', alpha=0.7,
            label=f'Best epoca={best_ep}')

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right', fontsize=9)
plt.title('Curba de Invatare MLP\n(Train Loss + AUC-PR Validare)', fontsize=13)
salveaza_grafic(fig, 'mlp_curba_invatare.png')

# 8. Distributia probabilitatilor (cat de sigur e fiecare model)
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()
for idx, (nume, rez) in enumerate(rezultate.items()):
    yp = artefacte[nume]['y_prob']
    axes[idx].hist(yp[y_test == 0], bins=50, alpha=0.6,
                   color='steelblue', label='Normal', density=True)
    axes[idx].hist(yp[y_test == 1], bins=50, alpha=0.8,
                   color='red', label='Frauda', density=True)
    axes[idx].axvline(x=0.5, color='black', linestyle='--', label='Prag 0.5')
    axes[idx].set_title(f'{nume}', fontsize=11)
    axes[idx].set_xlabel('Probabilitate frauda')
    axes[idx].set_ylabel('Densitate')
    axes[idx].legend(fontsize=7)
    axes[idx].grid(alpha=0.3)
axes[-1].set_visible(False)
plt.suptitle('Distributia Probabilitatilor (prag 0.5 marcat)', fontsize=13)
salveaza_grafic(fig, 'distributie_probabilitati.png')


# =============================================================
# SECTIUNEA 11: CONCLUZIE
# =============================================================
print("\n" + "=" * 60)
print("SECTIUNEA 11: Concluzie")
print("=" * 60)

cel_mai_bun_f1  = max(rezultate, key=lambda x: rezultate[x]['F1-Score'])
cel_mai_bun_rec = max(rezultate, key=lambda x: rezultate[x]['Recall'])
cel_mai_mic_fnr = min(rezultate, key=lambda x: rezultate[x]['FNR'])

print(f"\n  Cel mai bun F1-Score          : {cel_mai_bun_f1}")
print(f"  Cel mai bun Recall            : {cel_mai_bun_rec}")
print(f"  Cele mai putine fraude ratate : {cel_mai_mic_fnr}")

print(f"\n  Clasament dupa F1-Score:")
for nume in sorted(rezultate, key=lambda x: rezultate[x]['F1-Score'], reverse=True):
    print(f"    {nume:<25}: F1={rezultate[nume]['F1-Score']} | "
          f"Recall={rezultate[nume]['Recall']} | "
          f"AUC-PR={rezultate[nume]['AUC-PR']} | "
          f"FNR={rezultate[nume]['FNR']}")

print("\n" + "=" * 60)
print(f"Toate fisierele salvate in: {DIR_IESIRE}")
print("=" * 60)
print("Gata!")