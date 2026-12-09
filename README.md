# Road Traffic Fines · NSAI + Graph-RAG

Hệ thống sinh ràng buộc DECLARE từ văn bản luật tiếng Ý rồi kiểm trên nhật ký xử lý phạt giao thông. Hai cohort dùng chung 53 khoản luật.

| Dataset | Hồ sơ | Phạm vi |
|---|---:|---|
| `traffic_appeals` | 322 | Hồ sơ có bước ghi ngày kháng nghị, gồm 2.062 sự kiện và 10 activity |
| `traffic` | 13.125 | Mọi hồ sơ có toàn bộ sự kiện quan sát được trong 2007–2008 |

## Chạy từ gốc repo

```powershell
python -m pip install -r requirements-dev.txt
python scripts/run_pipeline.py pre --dataset traffic_appeals
python scripts/run_cap_generation.py --dataset traffic_appeals --provider groq --config Y
```

Cấu hình key trong `.env`. Kết quả nằm trong `results/<dataset>/`. Quy trình dựng lại dữ liệu, duyệt ontology, gán nhãn, sinh sáu cấu hình và chấm với gold của đúng cohort nằm trong [hướng dẫn Traffic](docs/TRAFFIC_GAN_NHAN_BO_SUNG.md).
