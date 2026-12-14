# Skrining Dini Disleksia dari Tulisan Tangan

Klasifikasi gambar huruf tulisan tangan anak ke dalam tiga kelas, **Normal**, **Reversal** (huruf terbalik), dan **Corrected** (huruf yang dikoreksi), dengan transfer learning **MobileNetV2** dan **EfficientNetB0** (pretrained ImageNet). Hasilnya ditampilkan dalam demo Streamlit.

> Alat bantu skrining per huruf, **bukan alat diagnosis**. Diagnosis disleksia tetap oleh tenaga profesional.

## Dataset
[Dyslexia Handwriting Dataset (Kaggle)](https://www.kaggle.com/datasets/drizasazanitaisa/dyslexia-handwriting-dataset). Gambar huruf 28×28 grayscale, huruf putih di latar hitam.

Repo ini sudah menyertakan `data_cache.npz` (dataset yang sudah dibaca ke array), jadi dataset mentah tidak perlu diunduh. Kalau cache dihapus, unduh dataset dari Kaggle lalu ekstrak ke `archive/Gambo/{Train,Test}/<kelas>/`.

Dataset asli berisi banyak gambar identik, termasuk 11.234 gambar test yang sama persis dengan gambar train. Notebook membuang duplikat dan gambar berlabel ambigu sebelum training:

| Split | Corrected | Normal | Reversal | Total |
|---|---|---|---|---|
| Train | 44.452 | 34.903 | 39.828 | 119.183 |
| Validasi | 4.939 | 3.878 | 4.426 | 13.243 |
| Test | 11.599 | 19.398 | 13.386 | 44.383 |

## Isi repo
| File | Keterangan |
|---|---|
| `finetune.ipynb` | Pipeline: data, pembersihan duplikat, augmentasi, training, evaluasi kedua model |
| `app.py` | Demo Streamlit: prediksi kedua model berdampingan |
| `model_mobilenet_v2.pt`, `model_efficientnet_b0.pt` | Model hasil training (TorchScript, CPU) |
| `data_cache.npz` | Cache dataset |
| `hasil/` | Tabel perbandingan (`perbandingan.csv`) dan log training (`history.json`) |
| `figures/` | Contoh augmentasi, kurva training, confusion matrix |
| `referensi/` | Paper rujukan |

## Hasil (data test)
| Metrik | MobileNetV2 | EfficientNetB0 |
|---|---|---|
| Parameter | 2,23 juta | 4,01 juta |
| Akurasi | 73,56% | **77,69%** |
| Macro-F1 | 0,7249 | **0,7718** |
| Recall Reversal | 0,4824 | **0,5460** |
| Sensitivitas* | 0,6219 | **0,6758** |
| Spesifisitas* | 0,9080 | **0,9277** |
| Inferensi CPU | **5,0 ms/gambar** | 6,4 ms/gambar |

\* Reversal dan Corrected dianggap "terindikasi", Normal "tidak terindikasi".

## Menjalankan
```bash
pip install torch torchvision numpy pandas scikit-learn matplotlib pillow streamlit
```
Untuk training dengan GPU NVIDIA, pasang PyTorch versi CUDA (lihat [pytorch.org](https://pytorch.org/get-started/locally/)). Notebook otomatis memakai GPU bila tersedia.

1. **Training dan evaluasi:** jalankan semua sel `finetune.ipynb`.
2. **Demo:** `streamlit run app.py`, lalu upload gambar satu huruf.

## Keterbatasan
- Klasifikasi per huruf, bukan per anak. Huruf terbalik juga wajar pada anak usia dini tanpa disleksia.
- Dataset tidak punya ID penulis, jadi gambar yang hampir sama dari penulis yang sama masih bisa muncul di train dan test.
- Huruf simetris (mis. `n`, `u`, `m`, `w`) tidak bisa dibedakan antara Normal dan Reversal.
