# 1. Gunakan base image Python yang ringan
FROM python:3.10-slim

# 2. Set environment variable agar Python output langsung tampil di log (tanpa buffer)
ENV PYTHONUNBUFFERED=1

# 3. Set direktori kerja di dalam container
WORKDIR /app

# 4. Install dependensi sistem yang dibutuhkan oleh OpenCV
# (OpenCV butuh libGL dan libglib meskipun versi headless kadang masih mencarinya)
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 5. Copy file requirements terlebih dahulu (untuk memanfaatkan cache Docker layer)
COPY requirements.txt .

# 6. Install library Python
RUN pip install --no-cache-dir -r requirements.txt

# 7. Copy seluruh sisa kode aplikasi ke dalam container
COPY . .

# 8. Expose port 5000 (Port default Flask)
EXPOSE 5000

# 9. Perintah untuk menjalankan aplikasi
# Host 0.0.0.0 penting agar bisa diakses dari luar container
CMD ["python", "app.py"]