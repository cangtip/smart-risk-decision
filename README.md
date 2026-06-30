# Smart Risk Decision

Aplikasi final UAS Pemodelan dan Simulasi.

## Fitur

- Input kondisi What-If
- Prediksi risiko menggunakan model Machine Learning
- Monitoring drift
- Rekomendasi keputusan menggunakan SAW
- Kontribusi fitur menggunakan SHAP

## Struktur Folder

```text
app.py
requirements.txt
README.md
models/
├── model_risiko_v1.joblib
└── scaler_risiko_v1.joblib
```

## Cara Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```
