# Auto PDF Unlocker + OCR Watermark Cleaner

Công cụ tự động gỡ bỏ hạn chế, quyền bảo vệ PDF và làm sạch Watermark dạng chữ/ảnh trên tài liệu PDF.

## Tính năng nổi bật
- **GPU Accelerated OCR**: Hỗ trợ tăng tốc phần cứng thông qua DirectML / CUDA (tối ưu hóa cho các GPU như NVIDIA CMP 30HX, GTX/RTX hoặc card đồ họa rời khác).
- **Tự động cài đặt thư viện**: Tự động phát hiện thiếu package và tải cài đặt qua `pip`, tự khởi động lại tiến trình mà không cần setup thủ công phức tạp.
- **Xóa watermark thông minh**: Nhận diện watermark văn bản và hình ảnh theo header, footer, full-page và các góc nghiêng xoay.
- **Bảo toàn bố cục**: Giữ nguyên định dạng chữ gốc và hình công thức.

## Cài đặt thủ công (tùy chọn)
Chương trình sẽ tự động cài nếu thiếu, hoặc bạn có thể cài trước:
```bash
pip install -r requirements.txt
```

## Cách chạy
```bash
# Xử lý toàn bộ file PDF trong thư mục
python auto_pdf_unlocker.py

# Chỉ định file cụ thể
python auto_pdf_unlocker.py file.pdf

# Chọn thiết bị OCR (mặc định: auto - ưu tiên GPU rời)
python auto_pdf_unlocker.py --ocr-device auto file.pdf
python auto_pdf_unlocker.py --ocr-device cpu file.pdf

# Chạy kiểm thử hệ thống
python auto_pdf_unlocker.py --self-test
```
