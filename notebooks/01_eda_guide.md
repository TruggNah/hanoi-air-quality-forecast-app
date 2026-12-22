# Hướng dẫn EDA (Exploratory Data Analysis) cho dự án

Bạn có thể tạo notebook `notebooks/01_eda.ipynb` và thực hiện các phân tích sau để hiểu sâu dữ liệu trước khi phỏng vấn Intern Data Scientist:

1. **Missing values & Outliers**
   - Kiểm tra tỉ lệ thiếu dữ liệu theo từng cảm biến (`pm2_5`, `pm10`, `no2`, `wind_speed_10m`).
   - Xem xét các đỉnh ô nhiễm đột biến (thường rơi vào tháng 11–2 tại Hà Nội).
2. **Tính mùa vụ (Seasonality)**
   - Boxplot `pm2_5` theo **tháng (1–12)**: chứng minh mùa đông ô nhiễm hơn mùa hè.
   - Line plot `pm2_5` theo **giờ (0–23)**: thấy rõ 2 đỉnh giờ cao điểm giao thông (7–9h sáng, 18–21h tối).
   - So sánh ngày thường vs cuối tuần (`is_weekend`).
3. **Tương quan khí tượng (Meteorology Correlation)**
   - Correlation heatmap giữa `pm2_5` với `wind_speed_10m`, `relative_humidity_2m`, `precipitation`, `temperature_2m`, `surface_pressure`.
   - Kiểm chứng giả thuyết: gió yếu + độ ẩm cao + không mưa → PM2.5 tăng mạnh.
4. **Autocorrelation (ACF / PACF)**
   - Vẽ `plot_acf` cho chuỗi `pm2_5` hàng ngày để giải thích vì sao chọn các lag `1, 2, 3, 7, 14`.
5. **Phân phối AQI**
   - Thống kê bao nhiêu % số ngày trong năm Hà Nội ở mức `Unhealthy` (PM2.5 ≥ 55.5 µg/m³) theo chuẩn US EPA 2024.
