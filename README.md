# Boston Housing — Ev Qiymətinin Proqnozlaşdırılması (Regression)

## 📌 Data haqqında

**Mənbə:** [Boston House Prices Dataset — Kaggle](https://www.kaggle.com/datasets/vikrishnan/boston-house-prices) *(linkə klik et, birbaşa Kaggle səhifəsi açılır)*

Klassik Boston Housing dataset-i — 506 sətir, 14 dəyişən. Hər sətir Boston ətrafındakı bir məhəlləni təmsil edir, sütunlar məhəllənin sosial-iqtisadi və ekoloji göstəricilərini, hədəf dəyişən isə ev qiymətini əks etdirir.

**Əsas dəyişənlər:**
- `CRIM` — məhəllədə cinayət səviyyəsi (nəfər başına)
- `ZN`, `INDUS` — torpaq istifadəsi (yaşayış/sənaye sahəsinin payı)
- `CHAS` — Charles çayına yaxınlıq (binar: 0/1)
- `NOX` — hava çirkliliyi göstəricisi
- `RM` — orta otaq sayı
- `AGE` — 1940-cı ildən əvvəl tikilmiş evlərin payı
- `DIS` — iş mərkəzlərinə məsafə
- `RAD` — magistrala çıxış əlçatanlığı
- `TAX` — əmlak vergisi dərəcəsi
- `PTRATIO` — məktəbdə şagird/müəllim nisbəti
- `B` — irqi tərkiblə bağlı tarixi demoqrafik göstərici
- `LSTAT` — aşağı statuslu əhalinin faizi
- **Hədəf dəyişən:** `MEDV` — evin median qiyməti (min $)

> Qeyd: Bu, 1970-ci illərdən qalma klassik akademik dataset-dir və `B` sütunu tarixi kontekstə görə həssas hesab olunur — layihədə yalnız texniki/statistik məqsədlə istifadə edilib.

## 🎯 Niyə bu analiz aparılır?

Məqsəd — məhəllənin sosial-iqtisadi və ekoloji xüsusiyyətlərinə əsaslanaraq **ev qiymətini (MEDV) əvvəlcədən proqnozlaşdıran** regression modeli qurmaqdır.

**Data-dan nə istəyirik:**
1. Hansı faktorlar ev qiymətinə ən çox təsir edir?
2. Bu faktorlar əsasında qiyməti hansı dəqiqliklə proqnozlaşdırmaq olar?
3. Xətti (linear) və qeyri-xətti (tree-based) modellər arasında hansı daha yaxşı işləyir?

---

## 🔍 Kəşfiyyat Analizi (EDA)

**Korrelyasiya matrisi (heatmap)** — Nə göstərir: bütün 14 dəyişən arasında xətti əlaqə gücü.
**Nəticə:** `RAD` (magistrala çıxış) və `TAX` (vergi) arasında çox güclü korrelyasiya aşkarlandı (0.91) — multikollinearlıq problemi.

**Bütün dəyişənlərin paylanması (histogramlar)** — Nə göstərir: hər dəyişənin tezlik paylanması (transformasiyadan əvvəl).
**Nəticə:** `CRIM`, `ZN`, `DIS`, `LSTAT` sütunları güclü sağa-çarpıq paylanmaya malikdir.

**Transformasiyadan sonra paylanma (histogramlar)** — Nə göstərir: log-transformasiyadan sonra həmin 4 sütunun yeni görünüşü.
**Nəticə:** Paylanmalar normal formaya xeyli yaxınlaşdı.

**Outlier-lər — bütün dəyişənlər üzrə (boxplot grid)** — Nə göstərir: hər sütunda kənar dəyərlərin mövcudluğu.
**Nəticə:** `RM`, `LSTAT`, `PTRATIO` sütunlarında 1.5×IQR sərhədindən kənar dəyərlər aşkarlandı.

**RM, LSTAT, PTRATIO — clip-dən sonra (boxplot)** — Nə göstərir: outlier təmizləməsindən sonrakı vəziyyət.
**Nəticə:** Kənar dəyərlər sərhədə çəkildi, sütunlar daha stabil oldu.

**MEDV vs Otaq sayı (RM) — trend xətti** — Nə göstərir: orta otaq sayı artdıqca ev qiymətinin necə dəyişdiyi.
**Nəticə:** Güclü müsbət xətti əlaqə.

**MEDV vs LSTAT — trend xətti** — Nə göstərir: aşağı statuslu əhali faizi ilə ev qiyməti arasındakı əlaqə.
**Nəticə:** Aydın mənfi əlaqə.

**B, ZN, DIS vs MEDV (boxplot-lar)** — Nə göstərir: bu üç dəyişənin qiymətlə əlaqəsinin vizual forması.
**Nəticə:** Paylanmalar mürəkkəb, qeyri-xətti və "səs-küylü" idi, aydın nümunə tapılmadı.

**Korrelyasiya bar chart** — Nə göstərir: qalan dəyişənlərin hədəflə əlaqə gücünü sıralı göstərir.
**Nəticə:** `RM` ən güclü müsbət, `LSTAT` ən güclü mənfi əlaqəyə malikdir.

---

## 🧹 Data Cleaning (Təmizləmə)

- Fayl orijinalda header-siz, boşluqla ayrılmış formatda idi — sütun adları əl ilə təyin edilərək düzgün oxundu
- `df.isnull().sum()` — **heç bir boş dəyər tapılmadı**
- **Multikollinearlığa görə `RAD` sütunu silindi** — `TAX` ilə 0.91 korrelyasiyaya görə
- **Log-transformasiya:** `CRIM`, `ZN`, `DIS`, `LSTAT` sütunlarına `np.log1p()` tətbiq edildi
- `CHAS` və `B` transformasiyadan **istisna edildi**
- **Outlier clip (IQR metodu):** `RM`, `LSTAT`, `PTRATIO` sütunlarında sərhədə çəkildi
- **`B`, `ZN`, `DIS` sütunları tam silindi** — hədəflə aydın nümunə tapılmadığı üçün
- **`CHAS` silindi** — sadələşdirmə üçün

---

## ⚙️ Feature Engineering (Encoding və hazırlıq)

- Bütün qalan dəyişənlər artıq numerik idi, əlavə encoding tələb olunmadı
- **StandardScaler** tətbiq edildi (bütün X dəyişənlərinə)
- **Train/test bölgüsü:** 80/20 (`random_state=42`)

---

## 🤖 Modellər və nəticələr

| Model | R² | MSE |
|---|---|---|
| Linear Regression | 0.71 | 21.06 |
| Random Forest | 0.86 | 10.03 |
| **XGBoost** | **0.91** | **6.76** |

**Feature Importance (XGBoost, horizontal bar chart)** — Nə göstərir: modelin qərar verərkən hansı dəyişənlərə üstünlük verdiyi.
**Nəticə:** `RM` və `LSTAT` ən təsirli iki dəyişən oldu.

**Residual Plot (XGBoost)** — Nə göstərir: proqnoz və real xəta arasındakı əlaqə.
**Nəticə:** Xətalar sıfır xəttinin ətrafında təsadüfi səpələnib — model sistemli qərəzə malik deyil.

### Nəyə görə XGBoost seçildi?
- Ən yüksək R² (0.91)
- Ən aşağı MSE (6.76)
- Qeyri-xətti əlaqələri digər modellərdən daha yaxşı tuta bildi

**Linear Regression seçilmədi:** R² yalnız 0.71 — qeyri-xətti əlaqələr üçün kifayət qədər güclü deyil.
**Random Forest seçilmədi:** XGBoost-a yaxın olsa da geridə qaldı.

---

## 💡 Business Insight-lar

1. **Otaq sayı (RM) qiymətə ən güclü müsbət təsir edən amildir** — tikinti şirkətləri üçün əsas investisiya istiqaməti.
2. **LSTAT qiymətə ən güclü mənfi təsir göstərir** — sosial-iqtisadi tərkib şəhər planlaşdırmasında nəzərə alınmalıdır.
3. **RAD və TAX arasındakı yüksək korrelyasiya** — hər ikisini modeldə saxlamaq artıq (redundant) məlumat yaradır.
4. **Model 91% dəqiqliklə qiyməti izah edir** — real estate alətlərində baseline qiymət təxmini üçün etibarlı əsasdır.

## 🛠️ Texnologiyalar
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, XGBoost

## 📁 Fayllar
- `House_prediction.ipynb` — bütün analiz, vizuallaşdırma və model kodları
