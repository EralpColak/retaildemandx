# RetailDemandX — End-to-End Perakende Talep Tahmini (MLOps)

Saatlik mağaza×SKU satışları için uçtan uca bir tahmin pipeline’ı:
**veri → validasyon → özellik mühendisliği → çok-ufuklu eğitim → değerlendirme → model kayıt → servis & batch**  
MLOps: **DVC** (pipeline & veri/model izleme), **MLflow** (deney takip), **GitHub Actions** (CI), **Docker** (taşınabilir runtime).

> **Veri sentetiktir.** `src/data/ingest_synthetic.py` 2024 yılı için saatlik mağaza×SKU satışları üretir (İtalya resmi tatilleri, gün/saat ve yıl içi mevsimsellik dahil). Gerçek bir perakendecinin verisi kullanılmamıştır.

## Sonuçlar

Model: LightGBM, her ufuk için ayrı model (doğrudan çok-ufuklu tahmin, 1–24 saat). Özellikler: 1, 2, 3, 6, 12, 24 saatlik gecikmeler; 3, 6, 12, 24 saatlik kayan ortalamalar; takvim özellikleri. Doğrulama: zamana göre ayrılmış son 7 gün.

| Metrik (1–24 saat ortalaması) | Değer |
|---|---|
| RMSE | 1.58 |
| WAPE | 0.51 |
| sMAPE | %63.1 |

Hata ufuk boyunca neredeyse sabit (RMSE 1.56–1.59).

**Sınırlar:** Bu sonuçlar henüz basit bir referansla (ör. "geçen haftanın aynı saati" tahmini) karşılaştırılmadı; modelin ne kadar katkı sağladığını göstermek için sıradaki adım bu. Saatlik SKU satışları seyrek olduğundan sMAPE sıfıra yakın değerlerde şişer; WAPE bu veri için daha anlamlı ölçüttür.

## Hızlı Başlangıç
```bash
# 1) Ortam
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2) Pipeline (DVC)
dvc repro     # ingest → validate → features → train → evaluate → register

# 3) MLflow UI
mlflow ui --backend-store-uri "file:artifacts/mlflow"  # http://127.0.0.1:5000

# 4) API (lokal)
python -m uvicorn src.serving.app:app --reload --port 8000
# Test:
curl "http://127.0.0.1:8000/health"
curl "http://127.0.0.1:8000/predict?store_id=S1&sku=SKU1&horizons=24"

# 5) Docker
docker build -t retaildemandx:latest .
docker run --rm -it -p 8000:8000 \
  -e MODE=api \
  -v "$(pwd)/artifacts/registry/staging/current:/app/artifacts/registry/staging/current:ro" \
  -v "$(pwd)/data/processed:/app/data/processed:ro" \
  retaildemandx:latest