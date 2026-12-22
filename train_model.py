import json, os, random
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVC
from fitur import gambar_ke_vektor

random.seed(42)
os.makedirs("model", exist_ok=True)
skor = {}

df = pd.read_csv("dataset/student-mat.csv", sep=";")
X, y = df.drop("G3", axis=1), df["G3"]

def pipeline(data, estimator):
    kategori = data.select_dtypes(exclude="number").columns
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), kategori)],
                            remainder="passthrough")
    return Pipeline([("preprocessor", pre), ("model", estimator)])

def regresi(menu, data, estimator, file):
    a, b, c, d = train_test_split(data, y, test_size=0.2, random_state=42)
    m = pipeline(data, estimator).fit(a, c)
    p = m.predict(b)
    skor[menu] = f"R² {r2_score(d, p):.2f}, MAE {mean_absolute_error(d, p):.2f}"
    joblib.dump(m, f"model/{file}.pkl")

def klasifikasi(menu, data, label, m, file):
    a, b, c, d = train_test_split(data, label, test_size=0.2, random_state=42, stratify=label)
    m.fit(a, c)
    skor[menu] = f"Akurasi {accuracy_score(d, m.predict(b)):.1%}"
    joblib.dump(m, f"model/{file}.pkl")

# 1. Regresi nilai akhir
regresi("nilai", X, RandomForestRegressor(n_estimators=100, random_state=42), "student_model")

# 2. Klasifikasi performa
kategori = pd.cut(y, [-1, 9, 13, 20], labels=["Kurang", "Cukup", "Baik"]).astype(str)
klasifikasi("klasifikasi", X, kategori,
            pipeline(X, RandomForestClassifier(n_estimators=200, random_state=42)), "klasifikasi")

# 3. Extra model: prediksi dini tanpa G1 dan G2
regresi("dini", X.drop(columns=["G1", "G2"]),
        GradientBoostingRegressor(n_estimators=60, max_depth=2, random_state=42), "extra")

# 4. Teks (data contoh buatan)
os.makedirs("dataset", exist_ok=True)
if not Path("dataset/teks.csv").exists():
    frasa = {
        "Positif": ["rajin mengulang materi", "paham penjelasan dosen", "semangat kuliah",
                    "mengerjakan tugas tepat waktu", "aktif berdiskusi", "membuat jadwal belajar"],
        "Negatif": ["sering menunda tugas", "tidak paham materi", "malas masuk kuliah",
                    "begadang main game", "sulit fokus belajar", "sering bolos kelas"]}
    awalan = ["saya", "minggu ini saya", "akhir-akhir ini saya"]
    baris = [(f"{a} {f}", label) for label, daftar in frasa.items() for f in daftar for a in awalan]
    pd.DataFrame(baris, columns=["teks", "label"]).to_csv("dataset/teks.csv", index=False)
teks = pd.read_csv("dataset/teks.csv")
klasifikasi("teks", teks.teks, teks.label,
            make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(C=10)), "teks")

# 5. Gambar catatan (data contoh buatan)
for kelas in ("rapi", "berantakan"):
    folder = Path("dataset") / kelas
    folder.mkdir(exist_ok=True)
    if any(folder.iterdir()):
        continue
    for i in range(150):
        im = Image.new("L", (128, 128), 255)
        g = ImageDraw.Draw(im)
        if kelas == "rapi":
            for t in range(15, 118, random.randint(13, 18)):
                g.line((10, t, random.randint(80, 118), t), fill=30, width=3)
        else:
            for _ in range(random.randint(10, 18)):
                g.line([random.randint(0, 127) for _ in range(4)], fill=30, width=3)
        im.save(folder / f"{i}.png")

gambar, label = [], []
for kelas in ("rapi", "berantakan"):
    for p in Path("dataset", kelas).iterdir():
        gambar.append(gambar_ke_vektor(p))
        label.append(kelas.capitalize())
klasifikasi("gambar", np.array(gambar), label, SVC(probability=True), "gambar")

# 6. Model tambahan: K-Means (tanpa label nilai)
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

kolom = ["studytime", "failures", "absences", "goout", "Dalc", "Walc"]
km = make_pipeline(StandardScaler(), KMeans(n_clusters=3, n_init=10, random_state=42)).fit(X[kolom])
grup = km.predict(X[kolom])
skor["kelompok"] = f"Silhouette {silhouette_score(km[0].transform(X[kolom]), grup):.2f}"
profil = df.groupby(grup)[kolom + ["G3"]].mean().round(1).to_dict("index")
joblib.dump(km, "model/kmeans.pkl")
Path("model/profil.json").write_text(json.dumps(profil))

Path("model/skor.json").write_text(json.dumps(skor))
print(skor)
print("Semua model berhasil disimpan!")
