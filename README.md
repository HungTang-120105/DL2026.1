# Xếp hạng gene cho các bệnh có ít liên kết đã biết

Đồ án Deep Learning IT4653, nhóm 3, Đại học Bách khoa Hà Nội.

[Báo cáo](report.pdf) · [Slide trình bày](slides.pdf) · [Kết quả theo seed](results/per_seed.csv)

Với mỗi bệnh có 1–3 gene đã biết, nhóm xếp hạng các gene ứng viên bằng thông tin từ mạng bệnh–gene, bản thể bệnh và mạng tương tác gene. CET học cách lan truyền bằng chứng trên đồ thị. Path Ranker dùng MLP để kết hợp các đường đi, quan hệ bệnh và chức năng gene, sau đó điều chỉnh điểm dựa trên kiểu hình.

## Kết quả

Trung bình trên 580 bệnh với năm seed 111, 222, 333, 444 và 555. Các liên kết đã biết được loại khỏi danh sách ứng viên khi đánh giá.

| Mô hình | Tham số | NDCG@50 | Recall@50 |
|---|---:|---:|---:|
| CET | 227 | 0,3182 | 57,24% |
| Path Ranker | 5.886 | 0,3633 | 61,69% |

Path Ranker tăng Recall@50 thêm 4,45 điểm phần trăm so với CET. Bảng [tổng hợp](results/summary.csv) dùng tên `reduced` cho Path Ranker trong báo cáo. Xem thêm [chênh lệch theo cặp](results/paired_ci.csv), [so sánh đồ thị có trọng số](results/weighted.csv) và [validation trên seed 0–2](results/validation.csv).

## Chạy ví dụ CET

Dùng Python 3.11 hoặc 3.12 trong môi trường ảo. Chạy từ thư mục gốc trên Linux. Lệnh chuẩn bị dữ liệu tải các tệp từ [GDAs-OT](https://github.com/RuhaoLiu/GDAs-OT) và kiểm tra mã SHA-256 theo [danh mục nguồn](data/SOURCES.json).

```bash
python -m pip install -e ".[dev]"
python scripts/project_data.py
python scripts/predict_project.py --disease 0 --topk 20
python -m pytest
```

Thay `0` bằng chỉ số bệnh hoặc mã DOID trong `data/processed/gdas_ot_01/diseases.csv`. Ví dụ dùng checkpoint CET seed 111, loại các gene đã biết trong tập train và validation. Điểm xếp hạng phản ánh bằng chứng trên đồ thị, không phải xác suất lâm sàng.

## Mã mô hình

- [CET](src/dga/evidence_transport.py) và [checkpoint mẫu](checkpoints/cet_seed111.json).
- [Path Ranker](src/dga/reduced.py) nhận tensor đặc trưng theo thứ tự bệnh, gene, 68 kênh và mặt nạ các liên kết đã biết. Huấn luyện phần cơ sở bằng `base_scores` trước khi học phần hiệu chỉnh kiểu hình. Bản này cung cấp kiến trúc và kết quả tổng hợp. Quy trình tạo đủ 68 kênh và checkpoint Path Ranker nằm ngoài phạm vi bản phát hành.
