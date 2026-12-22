import json
from pathlib import Path
from flask import Flask, render_template, request
import pandas as pd
import joblib
from fitur import gambar_ke_vektor

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

df = pd.read_csv("dataset/student-mat.csv", sep=";")
skor = json.loads(Path("model/skor.json").read_text())

MENU = {"nilai": ("Prediksi Nilai", "student_model"),
        "klasifikasi": ("Klasifikasi Performa", "klasifikasi"),
        "dini": ("Prediksi Dini (Extra)", "extra"),
        "kelompok": ("K-Means (Model Tambahan)", "kmeans"),
        "teks": ("Analisis Teks", "teks"),
        "gambar": ("Analisis Gambar", "gambar")}
models = {k: joblib.load(f"model/{v[1]}.pkl") for k, v in MENU.items()}

LABEL = {"school": "Sekolah", "sex": "Jenis Kelamin", "age": "Usia", "address": "Alamat",
         "famsize": "Ukuran Keluarga", "Pstatus": "Status Orang Tua", "Medu": "Pendidikan Ibu",
         "Fedu": "Pendidikan Ayah", "Mjob": "Pekerjaan Ibu", "Fjob": "Pekerjaan Ayah",
         "reason": "Alasan Memilih Sekolah", "guardian": "Wali", "traveltime": "Waktu Perjalanan",
         "studytime": "Waktu Belajar", "failures": "Jumlah Kegagalan Kelas",
         "schoolsup": "Dukungan Sekolah", "famsup": "Dukungan Keluarga", "paid": "Les Berbayar",
         "activities": "Ekstrakurikuler", "nursery": "Pernah TK", "higher": "Ingin Kuliah",
         "internet": "Akses Internet", "romantic": "Berpacaran", "famrel": "Hubungan Keluarga",
         "freetime": "Waktu Luang", "goout": "Frekuensi Keluar", "Dalc": "Alkohol Hari Kerja",
         "Walc": "Alkohol Akhir Pekan", "health": "Kesehatan", "absences": "Ketidakhadiran",
         "G1": "Nilai Periode 1", "G2": "Nilai Periode 2"}
KOLOM_KM = ["studytime", "failures", "absences", "goout", "Dalc", "Walc"]
profil = json.loads(Path("model/profil.json").read_text())
RENTANG = {"age": (15, 22), "absences": (0, 93), "G1": (0, 20), "G2": (0, 20)}

fields = []
for nama in df.columns.drop("G3"):
    f = {"name": nama, "label": LABEL.get(nama, nama)}
    if pd.api.types.is_numeric_dtype(df[nama]):
        f["min"], f["max"] = RENTANG.get(nama, (int(df[nama].min()), int(df[nama].max())))
        f.update(type="number", value=int(df[nama].median()),
                 label=f"{f['label']} ({f['min']}-{f['max']})")
    else:
        f.update(type="select", options=sorted(df[nama].unique()), value=df[nama].mode()[0])
    fields.append(f)

stats = {"total": len(df), "average": round(df["G3"].mean(), 2),
         "highest": int(df["G3"].max()), "lowest": int(df["G3"].min())}


def baca_form(dipakai):
    data = {}
    for f in dipakai:
        nilai = request.form.get(f["name"], "")
        if f["type"] == "number":
            nilai = float(nilai)
            if not f["min"] <= nilai <= f["max"]:
                raise ValueError
        elif nilai not in f["options"]:
            raise ValueError
        data[f["name"]] = nilai
    return pd.DataFrame([data])


@app.route("/", methods=["GET", "POST"])
def index():
    menu = request.args.get("menu", "nilai")
    if menu not in MENU:
        menu = "nilai"
    dipakai = [f for f in fields if not (menu == "dini" and f["name"] in ("G1", "G2"))]
    if menu == "kelompok":
        dipakai = [f for f in fields if f["name"] in KOLOM_KM]
    hasil = error = None

    if request.method == "POST":
        try:
            model = models[menu]
            if menu in ("nilai", "dini"):
                hasil = f"{model.predict(baca_form(dipakai))[0]:.2f} / 20"
            elif menu == "klasifikasi":
                hasil = model.predict(baca_form(dipakai))[0]
            elif menu == "kelompok":
                k = int(model.predict(baca_form(dipakai)[KOLOM_KM])[0])
                ciri = ", ".join(f"{LABEL[n]} {profil[str(k)][n]}" for n in KOLOM_KM)
                hasil = f"Kelompok {k + 1}. Rata-rata kelompok: {ciri}, nilai akhir {profil[str(k)]['G3']}"
            elif menu == "teks":
                teks = request.form.get("teks", "").strip()
                if not teks:
                    raise ValueError
                hasil = model.predict([teks])[0]
            else:
                vektor = gambar_ke_vektor(request.files["gambar"].stream)
                hasil = model.predict([vektor])[0]
        except (ValueError, KeyError, OSError):
            error = "Input tidak valid. Periksa kembali isian atau file gambar."

    return render_template("index.html", menu=menu, daftar_menu=MENU, fields=dipakai,
                           isian=request.form, hasil=hasil, error=error,
                           stats=stats, skor=skor[menu])


if __name__ == "__main__":
    app.run(debug=True)
