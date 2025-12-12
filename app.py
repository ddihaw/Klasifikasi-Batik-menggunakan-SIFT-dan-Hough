import os
import cv2
import numpy as np
import pickle
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# ==========================================
# 1. KONFIGURASI & LOAD MODEL
# ==========================================
# Pastikan nama file ini sesuai dengan model hasil training terakhir Anda
MODEL_PATH = 'svm_fusion_model_final.pkl' 

KMEANS = None
SCALER = None
SVM = None

print("⏳ Loading Model...")
if os.path.exists(MODEL_PATH):
    try:
        with open(MODEL_PATH, 'rb') as f:
            # Load paket 3-in-1: (KMeans, Scaler, SVM)
            KMEANS, SCALER, SVM = pickle.load(f)
        print("✅ Model Berhasil Dimuat!")
    except Exception as e:
        print(f"❌ Error saat load pickle: {e}")
        print("Pastikan file .pkl berisi tuple (kmeans, scaler, svm)")
else:
    print(f"❌ File model '{MODEL_PATH}' tidak ditemukan!")

# ==========================================
# 2. FUNGSI PREPROCESSING (KHUSUS WEB)
# ==========================================
def preprocess_image_from_memory(file_stream):
    """
    Membaca gambar langsung dari memori (buffer upload Flask)
    tanpa menyimpannya ke disk, lalu resize cerdas.
    """
    try:
        # Baca stream file ke array numpy byte
        file_bytes = np.frombuffer(file_stream.read(), np.uint8)
        # Decode gambar dari byte ke format OpenCV
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        if img is None: return None

        # Convert ke Grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Logic Resize Cerdas (Harus sama persis dengan training)
        h, w = gray.shape[:2]
        max_dim = 800; min_dim = 300
        scale = 1.0
        
        if max(h, w) > max_dim: 
            scale = max_dim / max(h, w)
        elif min(h, w) < min_dim: 
            scale = min_dim / min(h, w)

        if scale != 1.0:
            new_w, new_h = int(w * scale), int(h * scale)
            interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
            gray = cv2.resize(gray, (new_w, new_h), interpolation=interp)
            
        return gray
    except Exception as e:
        print(f"Error processing image: {e}")
        return None

# ==========================================
# 3. FUNGSI EKSTRAKSI FITUR
# ==========================================
def extract_features(gray_img, use_hough=True):
    """
    Ekstraksi fitur SIFT + Hough dari gambar grayscale
    """
    # Pastikan model sudah terload
    if KMEANS is None: raise Exception("Model KMeans belum dimuat.")
    
    # --- A. SIFT (BoVW) ---
    sift = cv2.SIFT_create()
    kp, des = sift.detectAndCompute(gray_img, None)
    
    n_clusters = KMEANS.n_clusters
    
    if des is None:
        hist = np.zeros(n_clusters, dtype='float32')
    else:
        # Prediksi visual words (Wajib float64 untuk sklearn terbaru)
        visual_words = KMEANS.predict(des.astype(np.float64))
        hist, _ = np.histogram(visual_words, bins=range(n_clusters + 1))
        hist = hist.astype("float32")
        hist /= (hist.sum() + 1e-7) # Normalisasi

    # Jika hanya SIFT
    if not use_hough:
        return hist.reshape(1, -1)

    # --- B. Hough Transform ---
    edges = cv2.Canny(gray_img, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, minLineLength=30, maxLineGap=10)
    
    if lines is not None:
        lengths = [np.sqrt((l[0][2]-l[0][0])**2 + (l[0][3]-l[0][1])**2) for l in lines]
        angles = [np.arctan2(l[0][3]-l[0][1], l[0][2]-l[0][0]) for l in lines]
        hough_feats = [len(lines), np.mean(lengths), np.mean(angles)]
    else:
        hough_feats = [0, 0, 0]
        
    hough_feats = np.array(hough_feats, dtype='float32')
    
    # --- C. Fusion ---
    combined_features = np.hstack([hist, hough_feats])
    return combined_features.reshape(1, -1)

# ==========================================
# 4. ROUTES FLASK
# ==========================================
@app.route('/', methods=['GET'])
def index():
    # Pastikan ada file 'templates/index.html'
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Cek ketersediaan model
    if SVM is None or SCALER is None:
        return jsonify({'error': 'Model belum siap/gagal dimuat di server.'}), 500

    # Cek file upload
    if 'file' not in request.files:
        return jsonify({'error': 'Tidak ada file yang diunggah'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Nama file kosong'}), 400

    try:
        # 1. Preprocessing (Dari Memory)
        gray_img = preprocess_image_from_memory(file)
        if gray_img is None:
            return jsonify({'error': 'Gagal memproses gambar (format tidak didukung/rusak)'}), 400

        # 2. Ekstraksi Fitur (Fusion SIFT + Hough)
        # Gunakan use_hough=True sesuai model fusion Anda
        features = extract_features(gray_img, use_hough=True)
        
        # 3. Scaling (Wajib!)
        features_scaled = SCALER.transform(features)
        
        # 4. Prediksi
        prediction = SVM.predict(features_scaled)[0]
        
        return jsonify({
            'status': 'success',
            'prediction': prediction,
            'message': f'Terdeteksi: {prediction}'
        })

    except Exception as e:
        print(f"Error di route predict: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)