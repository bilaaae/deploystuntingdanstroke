from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# ── Load model Stunting ─────────────────────────────────────────
try:
    model_stunting = joblib.load('model_knn_stunting.pkl')
    scaler_stunting = joblib.load('scaler_stunting.pkl')   # ganti nama jika perlu
    print("Model Stunting berhasil dimuat.")
except Exception as e:
    model_stunting = None
    scaler_stunting = None
    print(f"Error memuat model stunting: {e}")

# ── Load model Stroke ───────────────────────────────────────────
try:
    model_stroke = joblib.load('model_knn_stroke.pkl')
    scaler_stroke = joblib.load('scaler_stroke.pkl')       # ganti nama jika perlu
    print("Model Stroke berhasil dimuat.")
except Exception as e:
    model_stroke = None
    scaler_stroke = None
    print(f"Error memuat model stroke: {e}")

# ── Routes ──────────────────────────────────────────────────────

@app.route('/')
def home():
    return render_template('index.html')

# ---------- STUNTING ----------
@app.route('/stunting')
def stunting_page():
    return render_template('stunting.html')

@app.route('/stunting/predict', methods=['POST'])
def stunting_predict():
    try:
        umur   = float(request.form['umur'])
        jk_in  = request.form['jenis_kelamin']
        tinggi = float(request.form['tinggi'])

        if umur < 0 or umur > 36:
            return render_template('stunting.html', error="Umur harus antara 0–36 bulan.")
        if tinggi < 45 or tinggi > 110:
            return render_template('stunting.html', error="Tinggi harus antara 45–110 cm.")

        jk = 1 if jk_in == 'laki-laki' else 0
        fitur_raw    = np.array([[umur, jk, tinggi]])
        fitur_scaled = scaler_stunting.transform(fitur_raw)
        prediksi     = model_stunting.predict(fitur_scaled)
        angka        = int(prediksi[0])

        label_map = {0: 'Normal', 1: 'Pendek', 2: 'Sangat Pendek', 3: 'Tinggi'}
        hasil = label_map.get(angka, 'Tidak diketahui')

        return render_template('stunting.html',
                               prediction_text=hasil,
                               umur=umur, jk=jk_in, tinggi=tinggi)
    except Exception as e:
        return render_template('stunting.html', error=str(e))

# ---------- STROKE ----------
@app.route('/stroke')
def stroke_page():
    return render_template('stroke.html')

@app.route('/stroke/predict', methods=['POST'])
def stroke_predict():
    try:
        gender         = int(request.form.get('gender', 0))
        age            = float(request.form.get('age', 0))
        hypertension   = int(request.form.get('hypertension', 0))
        heart_disease  = int(request.form.get('heart_disease', 0))
        ever_married   = int(request.form.get('ever_married', 0))
        work_type      = int(request.form.get('work_type', 0))
        residence_type = int(request.form.get('residence_type', 0))
        glucose        = float(request.form.get('glucose', 0))
        bmi            = float(request.form.get('bmi', 0))
        smoking_status = int(request.form.get('smoking_status', 0))

        fitur = np.array([[gender, age, hypertension, heart_disease,
                           ever_married, work_type, residence_type,
                           glucose, bmi, smoking_status]])

        fitur_scaled   = scaler_stroke.transform(fitur)
        prob           = model_stroke.predict_proba(fitur_scaled)
        peluang_stroke = prob[0][1]
        peluang_sehat  = prob[0][0]
        persen_stroke  = peluang_stroke * 100
        persen_sehat   = peluang_sehat  * 100

        AMBANG_BATAS = 0.20
        hasil = "BERISIKO STROKE" if peluang_stroke > AMBANG_BATAS else "TIDAK BERISIKO"

        return render_template('stroke.html',
                               hasil=hasil,
                               stroke=persen_stroke,
                               sehat=persen_sehat)
    except Exception as e:
        return render_template('stroke.html', error=str(e))

if __name__ == '__main__':
    app.run(debug=True)