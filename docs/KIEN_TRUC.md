# Kiến trúc thực nghiệm Traffic

1. `build_traffic_process.py` lọc các trace từ XES theo cohort và thời gian Europe/Rome. Hai bảng parquet lưu sự kiện và hồ sơ. Đồ thị tiến trình cung cấp tên activity và kiểu thuộc tính cho Γ.
2. `build_traffic_legal.py` tách các khoản và dẫn chiếu trong 10 tài liệu Normattiva. Hai cohort dùng chung đồ thị luật và phiếu, mỗi cohort có ontology và đồ thị tiến trình riêng.
3. `build_mapping_graph.py` dùng ontology đã duyệt để nối khoản luật với các loại sự kiện. Cấu hình quyết định ngữ cảnh mà bộ sinh nhận được.
4. `run_cap_generation.py` kiểm JSON và kiểu của AST, bằng chứng trên log và bản diễn giải ngược theo cấu hình. File dự đoán lưu lịch sử từng vòng, dấu dữ liệu và phiên bản mã.
5. `score_cap.py` đối chiếu từng khoản với gold. `run_cap_conformance.py` so phán quyết từng hồ sơ cho các khoản có ràng buộc đã duyệt.

[Cấu hình và lệnh chạy](TRAFFIC_GAN_NHAN_BO_SUNG.md)
