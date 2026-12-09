# Thực nghiệm Road Traffic Fines

[Các lệnh dựng và kiểm dữ liệu, sinh dự đoán, chấm điểm và kiểm conformance](TRAFFIC_GAN_NHAN_BO_SUNG.md) dùng cùng tên cohort từ đầu đến cuối. Dự đoán mỗi cấu hình được lưu sau từng khoản trong `results/<dataset>/predictions_<config>.json`. Chạy lại cùng lệnh để tiếp tục các khoản còn thiếu hoặc có lỗi API.

`RULE` là một ứng viên qua được các bước kiểm của cấu hình. `BASELESS` gồm trường hợp mô hình từ chối và trường hợp tầng kiểm ngữ nghĩa bác ứng viên. Xem trường `trajectory` để phân biệt hai trường hợp. Dùng gold đã duyệt riêng cho mỗi cohort để chấm độ chính xác.
