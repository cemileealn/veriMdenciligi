"""
VERİ MADENCİLİĞİ PROJESİ: Öğrenci Başarısının Tahmini

Soru    : Bir öğrencinin dersten kalma riski dönem başında ya da ilk notundan
          sonra tahmin edilebilir mi? Riskli öğrencilerin ortak özellikleri neler?
Veri    : UCI Student Performance, Portekizce dersi (649 öğrenci, 33 değişken)
Kaynak  : Caner Erden, "Python ile Veri Madenciliği" (bölüm numaraları aşağıda)

Çalıştırma: python veri_madenciligi_proje.py
Grafikler "grafikler", tablolar "sonuclar" klasörüne kaydedilir.
"""

# %% Kütüphaneler ve ayarlar
import sys
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")  # normal çalıştırmada pencere açmadan dosyaya kaydet
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    mean_absolute_error, precision_score, r2_score, recall_score, silhouette_score,
)
from sklearn.model_selection import (
    GridSearchCV, StratifiedKFold, cross_val_score, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # Windows'ta Türkçe karakterler için

KLASOR = Path(__file__).resolve().parent
GRAFIK = KLASOR / "grafikler"
SONUC = KLASOR / "sonuclar"
GRAFIK.mkdir(exist_ok=True)
SONUC.mkdir(exist_ok=True)

TOHUM = 42          # her çalıştırmada aynı sonuç çıksın diye
GECME_NOTU = 10     # 20 üzerinden 10 ve üstü geçer

MAVI, TURUNCU, GRI = "#257de0", "#f47230", "#666666"
MAVI_TONLARI = LinearSegmentedColormap.from_list("mavi", ["#ffffff", "#84b9f3", "#0e3d7e"])
IKI_YONLU = LinearSegmentedColormap.from_list("iki_yonlu", ["#dc3c3d", "#efefef", "#257de0"])

plt.rcParams.update({
    "figure.dpi": 130, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cccccc",
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#ececec", "axes.axisbelow": True,
})

# Grafiklerde ve tablolarda görünecek Türkçe adlar
TURKCE = {
    "age": "Yaş", "Medu": "Anne eğitimi", "Fedu": "Baba eğitimi",
    "traveltime": "Yol süresi", "studytime": "Çalışma süresi",
    "failures": "Önceki kalma sayısı", "famrel": "Aile ilişkisi",
    "freetime": "Boş zaman", "goout": "Arkadaşla dışarı çıkma",
    "Dalc": "Hafta içi alkol", "Walc": "Hafta sonu alkol", "health": "Sağlık",
    "absences": "Devamsızlık", "G1": "1. dönem notu", "G2": "2. dönem notu",
    "G3": "Final notu",
}


def baslik(metin):
    print(f"\n{'=' * 72}\n{metin}\n{'=' * 72}")


def kaydet(ad):
    plt.tight_layout()
    plt.savefig(GRAFIK / ad, bbox_inches="tight")
    if "ipykernel" in sys.modules:
        plt.show()
    plt.close()


# %% 1. Veriyi yükleme ve tanıma (Bölüm 3 ve 5)
baslik("1. VERİYİ TANIMA")
df = pd.read_csv(KLASOR / "veri" / "student-por.csv", sep=";")

print(f"Satır: {df.shape[0]}, Sütun: {df.shape[1]}")
print(f"Eksik değer: {df.isna().sum().sum()}, Tekrarlanan satır: {df.duplicated().sum()}")
print(f"Final notu 0 olan öğrenci: {(df['G3'] == 0).sum()}")
print("\nTanımlayıcı istatistikler:")
print(df[["age", "studytime", "failures", "absences", "G1", "G2", "G3"]]
      .describe().T.round(2).to_string())

# %% 2. Veri hazırlama (Bölüm 3)
baslik("2. VERİ HAZIRLAMA")
# Hedef değişken: 1 = kaldı, 0 = geçti. Yakalamak istediğimiz durum "kaldı".
df["kaldi"] = (df["G3"] < GECME_NOTU).astype(int)
print(f"Kalan: {df['kaldi'].sum()}, Geçen: {(df['kaldi'] == 0).sum()}, "
      f"kalma oranı: %{df['kaldi'].mean() * 100:.1f}")
print("Sınıflar dengesiz: herkese 'geçti' demek bile "
      f"%{(1 - df['kaldi'].mean()) * 100:.1f} doğruluk verir.")

# %% 3. Görselleştirme (Bölüm 6)
baslik("3. GÖRSELLEŞTİRME")

# 3a. Final notlarının dağılımı
fig, ax = plt.subplots(figsize=(7.5, 4))
sayim = df["G3"].value_counts().reindex(range(0, 21), fill_value=0)
renkler = [TURUNCU if n < GECME_NOTU else MAVI for n in sayim.index]
ax.bar(sayim.index, sayim.values, color=renkler, width=0.8)
ax.set(title="Final notlarının dağılımı", xlabel="Final notu (0-20)", ylabel="Öğrenci sayısı")
ax.set_xticks(range(0, 21, 2))
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=TURUNCU),
                   plt.Rectangle((0, 0), 1, 1, color=MAVI)],
          labels=[f"Kaldı ({df['kaldi'].sum()})", f"Geçti ({(df['kaldi'] == 0).sum()})"],
          frameon=False)
kaydet("01_not_dagilimi.png")

# 3b. Gruplara göre kalma oranı
gruplar = [
    ("failures", "Önceki kalma sayısı", {0: "0", 1: "1", 2: "2", 3: "3+"}),
    ("studytime", "Haftalık çalışma", {1: "<2 sa", 2: "2-5 sa", 3: "5-10 sa", 4: ">10 sa"}),
    ("higher", "Üniversite isteği", {"yes": "Var", "no": "Yok"}),
]
fig, eksenler = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
for ax, (sutun, ad, etiketler) in zip(eksenler, gruplar):
    ozet = df.groupby(sutun)["kaldi"].agg(["mean", "count"]).reindex(list(etiketler))
    x = [f"{etiketler[i]}\n(n={int(n)})" for i, n in ozet["count"].items()]
    cubuklar = ax.bar(x, ozet["mean"] * 100, color=MAVI, width=0.6)
    ax.bar_label(cubuklar, fmt="%%%.0f", padding=3)
    ax.set_title(ad)
eksenler[0].set_ylabel("Kalma oranı (%)")
kaydet("02_gruplara_gore_kalma.png")

# 3c. Korelasyon matrisi
korelasyon = df[list(TURKCE)].rename(columns=TURKCE).corr()
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(korelasyon, mask=np.triu(np.ones_like(korelasyon, dtype=bool)), cmap=IKI_YONLU,
            vmin=-1, vmax=1, center=0, annot=True, fmt=".2f", annot_kws={"size": 7},
            linewidths=1, linecolor="white", cbar_kws={"label": "Korelasyon"}, ax=ax)
ax.grid(False)
ax.set_title("Sayısal değişkenler arasındaki korelasyon")
kaydet("03_korelasyon.png")
print("Final notuyla en ilişkili değişkenler:")
print(korelasyon["Final notu"].drop("Final notu")
      .sort_values(key=abs, ascending=False).head(6).round(2).to_string())

# %% 4. Eğitim ve test ayrımı (Bölüm 7)
baslik("4. MODELLEME HAZIRLIĞI")
# İki senaryo kuruyoruz:
#   A: dönem başı, hiç not yok       B: ilk not (G1) belli olduktan sonra
# Veri sızıntısını önlemek için modele VERİLMEYENLER:
#   G3       : hedefin kendisi
#   G2       : finale çok yakın, erken uyarı için geç kalmış bilgi
#   absences : yıl sonu toplamı, tahmin anında henüz bilinmiyor
X_notsuz = df.drop(columns=["G1", "G2", "G3", "absences", "kaldi"])
X_notlu = X_notsuz.assign(G1=df["G1"])
y = df["kaldi"]

# stratify: kalma oranı eğitim ve test setlerinde aynı kalsın
egitim_i, test_i = train_test_split(df.index, test_size=0.20, stratify=y, random_state=TOHUM)
y_egitim, y_test = y.loc[egitim_i], y.loc[test_i]
print(f"Eğitim: {len(egitim_i)} öğrenci, Test: {len(test_i)} öğrenci "
      f"(testte {y_test.sum()} kalan var)")

capraz = StratifiedKFold(n_splits=5, shuffle=True, random_state=TOHUM)


def on_isleme(X):
    """Sayısalları ölçeklendirir, kategorikleri 0/1 sütunlarına çevirir."""
    sayisal = X.select_dtypes(include="number").columns.tolist()
    kategorik = [s for s in X.columns if s not in sayisal]
    return ColumnTransformer([
        ("sayisal", StandardScaler(), sayisal),
        ("kategorik", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), kategorik),
    ], verbose_feature_names_out=False)


# %% 5. Sınıflandırma: lojistik regresyon ve karar ağacı (Bölüm 9 ve 10)
baslik("5. SINIFLANDIRMA: KALDI MI, GEÇTİ Mİ?")
# class_weight="balanced": az sayıdaki "kaldı" sınıfının hatalarını ağırlaştırır.
# Ayarlar yalnızca eğitim setinde, çapraz doğrulamayla seçilir; test seti en sona kalır.
algoritmalar = {
    "Temel model (herkes geçer)": (DummyClassifier(strategy="most_frequent"), {}),
    "Lojistik regresyon": (
        LogisticRegression(class_weight="balanced", max_iter=2000),
        {"model__alpha": [0.1, 1, 10, 100]},  # büyük alpha = güçlü regülarizasyon
    ),
    "Karar ağacı": (
        DecisionTreeClassifier(class_weight="balanced", random_state=TOHUM),
        {"model__max_depth": [2, 3, 4, 5], "model__min_samples_leaf": [5, 10, 20]},
    ),
}
senaryolar = {"A: notlar yok": X_notsuz, "B: ilk not var": X_notlu}

satirlar, modeller, tahminler = [], {}, {}
for senaryo, X in senaryolar.items():
    for ad, (algoritma, izgara) in algoritmalar.items():
        boru = Pipeline([("on_isleme", on_isleme(X)), ("model", algoritma)])
        arama = GridSearchCV(boru, izgara, cv=capraz, scoring="f1")
        arama.fit(X.loc[egitim_i], y_egitim)
        tahmin = arama.predict(X.loc[test_i])
        modeller[senaryo, ad], tahminler[senaryo, ad] = arama.best_estimator_, tahmin
        i = arama.best_index_
        satirlar.append({
            "Senaryo": senaryo, "Model": ad,
            "ÇD F1": arama.cv_results_["mean_test_score"][i],
            "ÇD F1 std": arama.cv_results_["std_test_score"][i],
            "Doğruluk": accuracy_score(y_test, tahmin),
            "Dengeli doğruluk": balanced_accuracy_score(y_test, tahmin),
            "Kesinlik": precision_score(y_test, tahmin, zero_division=0),
            "Duyarlılık": recall_score(y_test, tahmin),
            "F1": f1_score(y_test, tahmin),
        })
        if arama.best_params_:
            ayar = {k.replace("model__", ""): v for k, v in arama.best_params_.items()}
            print(f"{senaryo} | {ad}: en iyi ayar {ayar}")

siniflandirma = pd.DataFrame(satirlar)
siniflandirma.round(3).to_csv(SONUC / "siniflandirma.csv", index=False, encoding="utf-8-sig")
print("\n(ÇD = eğitim setinde 5 katlı çapraz doğrulama, diğer sütunlar test seti)")
print(siniflandirma.round(2).to_string(index=False))

# 5a. Karmaşıklık matrisleri
fig, eksenler = plt.subplots(2, 2, figsize=(8, 7))
for ax, (senaryo, ad) in zip(eksenler.ravel(),
                             [a for a in tahminler if "Temel" not in a[1]]):
    sns.heatmap(confusion_matrix(y_test, tahminler[senaryo, ad]), annot=True, fmt="d",
                cmap=MAVI_TONLARI, vmin=0, vmax=len(y_test), cbar=False, linewidths=2,
                xticklabels=["Geçti", "Kaldı"], yticklabels=["Geçti", "Kaldı"], ax=ax)
    ax.grid(False)
    ax.set(title=f"{ad}\n{senaryo}", xlabel="Tahmin", ylabel="Gerçek")
kaydet("04_karmasiklik_matrisleri.png")

# 5b. Lojistik regresyon katsayıları (notsuz senaryo)
lojistik = modeller["A: notlar yok", "Lojistik regresyon"]
katsayi = pd.Series(lojistik["model"].coef_[0],
                    index=lojistik["on_isleme"].get_feature_names_out())
secilen = katsayi[katsayi.abs().nlargest(12).index].sort_values()
etiket = {
    **TURKCE, "school_MS": "Okul: MS", "sex_M": "Cinsiyet: erkek", "higher_yes": "Üniversite isteği var",
    "schoolsup_yes": "Okul desteği alıyor", "famsup_yes": "Aile desteği alıyor",
    "address_U": "Şehirde yaşıyor", "internet_yes": "Evde internet var",
    "romantic_yes": "İlişkisi var", "activities_yes": "Etkinliklere katılıyor",
    "nursery_yes": "Anaokuluna gitti", "paid_yes": "Ücretli ders alıyor",
    "famsize_LE3": "Aile 3 kişi veya az", "Pstatus_T": "Anne baba birlikte",
}
onek = {"Mjob": "Anne işi", "Fjob": "Baba işi", "reason": "Okul seçimi", "guardian": "Veli"}
deger = {"at_home": "evde", "health": "sağlık", "services": "kamu", "teacher": "öğretmen",
         "other": "diğer", "home": "eve yakın", "reputation": "itibar", "course": "ders tercihi",
         "mother": "anne", "father": "baba"}


def turkce_ad(sutun):
    if sutun in etiket:
        return etiket[sutun]
    on, _, son = sutun.partition("_")
    return f"{onek.get(on, on)}: {deger.get(son, son)}"


fig, ax = plt.subplots(figsize=(8, 4.8))
ax.barh([turkce_ad(s) for s in secilen.index], secilen.values, height=0.6,
        color=[TURUNCU if k > 0 else MAVI for k in secilen])
ax.axvline(0, color=GRI, linewidth=0.8)
ax.grid(axis="y", visible=False)
ax.grid(axis="x", visible=True)
ax.set(title="Kalma riskiyle ilişkili özellikler (lojistik regresyon, notlar yok)",
       xlabel="Katsayı  (← riski azaltan  |  riski artıran →)")
kaydet("05_lojistik_katsayilar.png")

# 5c. Karar ağacı (en fazla ilk 3 seviye çizilir)
agac = modeller["B: ilk not var", "Karar ağacı"]
# Ağaçta kuralların okunabilmesi için ölçeklendirmesiz, aynı ayarlarla yeniden kuruyoruz.
# Ölçeklendirme sıralamayı değiştirmediği için ağacın bölünmeleri değişmez.
X_kodlu = pd.get_dummies(X_notlu, drop_first=False, dtype=int)
ikili = [s for s in X_notlu.select_dtypes(exclude="number") if X_notlu[s].nunique() == 2]
X_kodlu = X_kodlu.drop(columns=[f"{s}_{sorted(X_notlu[s].unique())[0]}" for s in ikili])
cizim_agaci = DecisionTreeClassifier(**agac["model"].get_params())
cizim_agaci.fit(X_kodlu.loc[egitim_i], y_egitim)
fig, ax = plt.subplots(figsize=(11, 5.5))
kutular = plot_tree(cizim_agaci, feature_names=[turkce_ad(s) for s in X_kodlu.columns],
                    class_names=["Geçti", "Kaldı"], filled=True, rounded=True,
                    impurity=False, proportion=True, max_depth=3, fontsize=9, ax=ax)
for kutu in kutular:  # yazıları Türkçeleştir, renkleri diğer grafiklerle eşitle
    metin = kutu.get_text()
    for eski, yeni in [("samples", "öğrenci payı"), ("value", "ağırlıklı oran"),
                       ("class", "tahmin"), ("True", "Evet"), ("False", "Hayır")]:
        metin = metin.replace(eski, yeni)
    kutu.set_text(metin)
    if kutu.get_bbox_patch() is not None and "tahmin" in metin:
        kutu.get_bbox_patch().set_facecolor("#fbd0b8" if "Kaldı" in metin else "#cce3fd")
ax.set_title("Karar ağacı (ilk not var)")
kaydet("06_karar_agaci.png")

# %% 6. Regresyon: final notunun tahmini (Bölüm 8)
baslik("6. DOĞRUSAL REGRESYON: FİNAL NOTU KAÇ OLUR?")
satirlar, reg_tahmin = [], {}
for senaryo, X in senaryolar.items():
    boru = Pipeline([("on_isleme", on_isleme(X)), ("model", LinearRegression())])
    cd = cross_val_score(boru, X.loc[egitim_i], df.loc[egitim_i, "G3"], cv=5, scoring="r2")
    boru.fit(X.loc[egitim_i], df.loc[egitim_i, "G3"])
    reg_tahmin[senaryo] = boru.predict(X.loc[test_i])
    satirlar.append({"Senaryo": senaryo, "ÇD R2": cd.mean(),
                     "Test R2": r2_score(df.loc[test_i, "G3"], reg_tahmin[senaryo]),
                     "Ortalama mutlak hata": mean_absolute_error(df.loc[test_i, "G3"],
                                                                 reg_tahmin[senaryo])})
regresyon = pd.DataFrame(satirlar)
regresyon.round(3).to_csv(SONUC / "regresyon.csv", index=False, encoding="utf-8-sig")
print(regresyon.round(2).to_string(index=False))

fig, eksenler = plt.subplots(1, 2, figsize=(9.5, 4.5), sharex=True, sharey=True)
for ax, (senaryo, tahmin), r2 in zip(eksenler, reg_tahmin.items(), regresyon["Test R2"]):
    ax.scatter(df.loc[test_i, "G3"], tahmin, s=36, color=MAVI, alpha=0.6, edgecolor="white")
    ax.plot([0, 20], [0, 20], color=GRI, linewidth=1)
    ax.set(title=f"{senaryo} (R² = {r2:.2f})", xlabel="Gerçek final notu")
eksenler[0].set_ylabel("Tahmin edilen not")
eksenler[0].text(16.5, 18.2, "kusursuz tahmin", ha="right", color=GRI, fontsize=8)
kaydet("07_regresyon.png")

# %% 7. K-Means ile öğrenci grupları (Bölüm 11)
baslik("7. K-MEANS KÜMELEME: ÖĞRENCİ PROFİLLERİ")
# Notları kümelemeye KATMIYORUZ; sonradan grupların notlarını karşılaştıracağız.
davranis = ["studytime", "freetime", "goout", "Dalc", "Walc", "absences"]
X_kume = StandardScaler().fit_transform(df[davranis])

k_degerleri = range(2, 9)
atalet, siluet = [], []
for k in k_degerleri:
    km = KMeans(n_clusters=k, n_init=10, random_state=TOHUM).fit(X_kume)
    atalet.append(km.inertia_)
    siluet.append(silhouette_score(X_kume, km.labels_))
en_iyi_k = k_degerleri[int(np.argmax(siluet))]
print("Siluet skorları:", {k: round(float(s), 3) for k, s in zip(k_degerleri, siluet)})
print(f"Seçilen küme sayısı: {en_iyi_k} (en yüksek siluet)")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
a1.plot(k_degerleri, atalet, marker="o", color=MAVI, linewidth=2)
a1.set(title="Dirsek yöntemi", xlabel="Küme sayısı (k)", ylabel="Küme içi kareler toplamı")
a2.plot(k_degerleri, siluet, marker="o", color=MAVI, linewidth=2)
a2.scatter([en_iyi_k], [max(siluet)], s=90, color=TURUNCU, zorder=3)
a2.annotate(f"seçilen k = {en_iyi_k}", (en_iyi_k, max(siluet)), xytext=(10, -3),
            textcoords="offset points", color=GRI)
a2.set(title="Siluet skoru", xlabel="Küme sayısı (k)", ylabel="Skor")
kaydet("08_kume_sayisi.png")

df["kume"] = KMeans(n_clusters=en_iyi_k, n_init=10, random_state=TOHUM).fit_predict(X_kume) + 1
profil = df.groupby("kume")[davranis + ["G3"]].mean().rename(columns=TURKCE)
profil.insert(0, "Öğrenci", df["kume"].value_counts().sort_index())
profil["Kalma oranı (%)"] = df.groupby("kume")["kaldi"].mean() * 100
profil.index.name = "Küme"
profil.round(2).to_csv(SONUC / "kume_profilleri.csv", encoding="utf-8-sig")
print("\nKüme profilleri (ortalamalar):")
print(profil.round(2).T.to_string())

z = pd.DataFrame(X_kume, columns=[TURKCE[s] for s in davranis]).groupby(df["kume"]).mean()
z.index = [f"Küme {k} (n={n})" for k, n in df["kume"].value_counts().sort_index().items()]
fig, ax = plt.subplots(figsize=(9, 1.8 + 0.6 * en_iyi_k))
sns.heatmap(z, cmap=IKI_YONLU.reversed(), center=0, vmin=-1.5, vmax=1.5, annot=True, fmt="+.2f",
            linewidths=2, linecolor="white", cbar_kws={"label": "Ortalamadan fark (std)"}, ax=ax)
ax.grid(False)
ax.tick_params(axis="x", rotation=20)
ax.tick_params(axis="y", rotation=0)
ax.set_title("Kümelerin davranış profili")
kaydet("09_kume_profilleri.png")

# %% 8. Birliktelik kuralları: Apriori (Bölüm 12)
baslik("8. BİRLİKTELİK KURALLARI: KALANLARIN ORTAK ÖZELLİKLERİ")
# Her öğrenciyi bir "alışveriş sepeti", özelliklerini de "ürün" gibi düşünüyoruz.
sepet = pd.DataFrame({
    "daha önce kalmış": df["failures"] >= 1,
    "az çalışıyor (<2 sa)": df["studytime"] == 1,
    "üniversite istemiyor": df["higher"] == "no",
    "sık dışarı çıkıyor": df["goout"] >= 4,
    "hafta sonu alkol yüksek": df["Walc"] >= 4,
    "devamsızlık 10+": df["absences"] >= 10,
    "evde internet yok": df["internet"] == "no",
    "anne eğitimi düşük": df["Medu"] <= 1,
    "MS okulunda": df["school"] == "MS",
    "KALDI": df["kaldi"] == 1,
})
sik = apriori(sepet, min_support=0.04, use_colnames=True, max_len=4)
kurallar = association_rules(sik, metric="lift", min_threshold=1.2)
kurallar = kurallar[kurallar["consequents"] == frozenset({"KALDI"})].copy()
kurallar["Kural"] = kurallar["antecedents"].map(lambda k: " + ".join(sorted(k)))
kurallar["Öğrenci"] = (kurallar["antecedent support"] * len(df)).round().astype(int)
kurallar = (kurallar.sort_values("lift", ascending=False)
            .rename(columns={"support": "Destek", "confidence": "Güven", "lift": "Lift"})
            [["Kural", "Öğrenci", "Destek", "Güven", "Lift"]])
kurallar.round(3).to_csv(SONUC / "birliktelik_kurallari.csv", index=False, encoding="utf-8-sig")
print(f"'KALDI' sonucuna götüren {len(kurallar)} kural bulundu. En güçlü 8 tanesi:")
print(kurallar.head(8).round(2).to_string(index=False))

# %% Bitiş
baslik("TAMAMLANDI")
print(f"Grafikler: {GRAFIK.name}/   Tablolar: {SONUC.name}/")
