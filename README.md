# Öğrenci Başarısının Veri Madenciliği ile Tahmini

Bir öğrencinin dersten kalma riski erkenden tahmin edilebilir mi? Bu proje, 649 lise öğrencisinin verisiyle bu soruya yanıt arar ve kalan öğrencilerin ortak özelliklerini inceler.

## Veri seti

[UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance), Portekizce dersi: 649 öğrenci, 33 değişken (aile, çalışma alışkanlığı, sosyal hayat, notlar). Final notu (`G3`) 20 üzerindendir; 10'un altı **kaldı** sayılır. 100 öğrenci (%15,4) kalmıştır.

## Çalıştırma

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python veri_madenciligi_proje.py
```

Grafikler `grafikler/`, tablolar `sonuclar/` klasörüne kaydedilir.

## Yöntem

| Adım | Teknik | Kitap bölümü |
|---|---|---|
| Veriyi tanıma ve hazırlama | pandas, ölçeklendirme, kategorik kodlama | 3, 5 |
| Görselleştirme | matplotlib, seaborn | 6 |
| Eğitim/test ayrımı, çapraz doğrulama | scikit-learn | 7 |
| Final notu tahmini | Doğrusal regresyon | 8 |
| Kaldı/geçti tahmini | Lojistik regresyon, karar ağacı | 9, 10 |
| Öğrenci grupları | K-Means | 11 |
| Kalanların ortak özellikleri | Apriori | 12 |

Tahminler iki senaryoda yapıldı: **A)** dönem başı, hiç not yok; **B)** ilk dönem notu (`G1`) belli. İkinci dönem notu ve yıl sonu devamsızlığı, tahmin anında bilinmeyecekleri için modellere verilmedi.

## Sonuçlar

### Kaldı mı, geçti mi? (test seti: 130 öğrenci, 20'si kaldı)

| Senaryo | Model | Doğruluk | Kesinlik | Duyarlılık | F1 |
|---|---|---|---|---|---|
| | Temel model (herkes geçer) | 0,85 | 0,00 | 0,00 | 0,00 |
| A: notlar yok | Lojistik regresyon | 0,78 | 0,34 | 0,50 | 0,41 |
| A: notlar yok | Karar ağacı | 0,69 | 0,28 | 0,65 | 0,39 |
| B: ilk not var | **Lojistik regresyon** | 0,85 | 0,52 | 0,85 | **0,64** |
| B: ilk not var | Karar ağacı | 0,82 | 0,45 | 0,85 | 0,59 |

- Doğruluk burada yanıltıcıdır: herkese "geçti" demek de %85 doğruluk verir ama kalan hiç kimseyi bulamaz. Bu yüzden F1 ve duyarlılığa bakıldı.
- İlk not bilindiğinde lojistik regresyon kalan 20 öğrencinin 17'sini yakaladı; 16 öğrenciye de yanlış alarm verdi.
- Karar ağacı, B senaryosunda yalnızca ilk dönem notunu kullandı: notu 10'un altında olana "kalır" dedi.

![Karmaşıklık matrisleri](grafikler/04_karmasiklik_matrisleri.png)

### Final notu kaç olur?

Doğrusal regresyonun test R² değeri notlar olmadan 0,24, ilk notla 0,67'dir. Ortalama hata sırasıyla 2,23 ve 1,33 puandır.

### Riskle ilişkili özellikler

![Lojistik regresyon katsayıları](grafikler/05_lojistik_katsayilar.png)

En güçlü risk göstergesi daha önce kalmış olmaktır. Apriori kuralları da aynı yöne işaret eder: genel kalma oranı %15 iken daha önce kalanlarda %49, üniversite istemeyenlerde %48, hem MS okulunda okuyup hem daha önce kalmış olanlarda %62'dir.

### Öğrenci grupları

K-Means öğrencileri davranışlarına göre iki gruba ayırdı. Notlar kümelemeye katılmadı, gruplar sonradan karşılaştırıldı:

| | Küme 1 (454 öğrenci) | Küme 2 (195 öğrenci) |
|---|---|---|
| Davranış | Daha çok çalışıyor, az alkol | Sık dışarı çıkıyor, alkol ve devamsızlık yüksek |
| Ortalama final notu | 12,4 | 10,8 |
| Kalma oranı | %11,9 | %23,6 |

## Sınırlılıklar

- Test setinde yalnızca 20 kalan öğrenci var; sonuçlar birkaç öğrenciyle bile belirgin değişebilir.
- Kümeler keskin ayrılmıyor (siluet skoru 0,27).
- Bulgular ilişki gösterir, neden-sonuç değil. Veri iki Portekiz okulundan geldiği için başka okullara genellenemez.

## Kaynaklar

- Caner Erden, *Python ile Veri Madenciliği*.
- Cortez, P. (2008). *Student Performance* [Veri seti]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T (CC BY 4.0)
