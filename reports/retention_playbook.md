# Retention Playbook

> Tài liệu này được tạo tự động từ `notebooks/05_model_interpretation.ipynb`.
> **Các giả định về tiền:** `contact_cost`=8.0, `save_rate`=0.2, `discount_pct`=0.15, `nonchurner_take_rate`=0.4, `horizon_months`=12.
> Mọi con số đo trên 20.000 khách. Nguy cơ của mỗi khách được tính bởi mô hình chưa từng thấy kết quả của chính khách đó.

## 🔴 Ưu tiên 1 – chăm sóc cá nhân: High-Value · High-Risk

- **Quy mô:** 4,508 khách (22%); cước TB $118.0; churn thực tế **49.3%** (dự đoán 50.4%); chiếm **39%** MRR bị mất.
- **Hồ sơ:** tenure trung vị 17 tháng; 89% month-to-month; 90% Fiber; 45% thanh toán e-check.
- **Yếu tố làm tăng nguy cơ nhiều nhất (số trong ngoặc là mức đóng góp của mô hình):** **Contract** (+0.283), **InternetService** (+0.157), **tenure** (+0.104).
- **Giá trị kỳ vọng mỗi lần liên hệ (theo giả định):** $71.1.
- **Hành động chính:** Ưu đãi khóa hợp đồng 12 tháng; kiểm tra chất lượng kết nối Fiber chủ động; đề nghị chuyển sang thanh toán tự động nếu đang dùng e-check.
- **Hành động theo yếu tố nổi bật nhất:** Đề xuất gói 12 tháng kèm ưu đãi trung thành nhỏ (hợp đồng theo tháng có rủi ro cao nhất). / Kiểm tra chủ động chất lượng kết nối (đặc biệt Fiber) và rà soát gói cước cho phù hợp.
- **Kênh & thời điểm:** Gọi trực tiếp (agent có kinh nghiệm) trong vòng 7 ngày kể từ khi điểm rủi ro vượt ngưỡng.
- **Phương án dự phòng:** Email/SMS cá nhân hóa nếu không bắt máy
- **KPI:** Tỷ lệ giữ chân so với holdout (incremental retention); chi phí trên mỗi khách được giữ.

## 🟠 Tự động hóa chi phí thấp: Low-Value · High-Risk

- **Quy mô:** 1,905 khách (10%); cước TB $88.1; churn thực tế **45.8%** (dự đoán 47.9%); chiếm **12%** MRR bị mất.
- **Hồ sơ:** tenure trung vị 10 tháng; 94% month-to-month; 22% Fiber; 56% thanh toán e-check.
- **Yếu tố làm tăng nguy cơ nhiều nhất (số trong ngoặc là mức đóng góp của mô hình):** **Contract** (+0.324), **tenure** (+0.214), **PaymentMethod** (+0.088).
- **Giá trị kỳ vọng mỗi lần liên hệ (theo giả định):** $45.83.
- **Hành động chính:** Gợi ý tự phục vụ: đổi sang gói rẻ hơn / bỏ add-on không dùng; voucher số nhỏ nếu chấp nhận hợp đồng dài hơn.
- **Hành động theo yếu tố nổi bật nhất:** Đề xuất gói 12 tháng kèm ưu đãi trung thành nhỏ (hợp đồng theo tháng có rủi ro cao nhất). / Chuỗi onboarding năm đầu: gọi chào mừng ở tháng 1, chăm sóc lại ở tháng 3 và tháng 6.
- **Kênh & thời điểm:** Chuỗi email/SMS tự động; không dùng nhân sự trực tiếp.
- **Phương án dự phòng:** Nếu không phản hồi sau 2 lần: chấp nhận rủi ro, không tăng chi phí
- **KPI:** Tỷ lệ phản hồi; net value/khách phải > 0 (nếu âm thì dừng nhóm này).

## 🔵 Giữ nguyên trải nghiệm – KHÔNG giảm giá: High-Value · Low-Risk

- **Quy mô:** 5,495 khách (28%); cước TB $117.6; churn thực tế **29.9%** (dự đoán 28.7%); chiếm **29%** MRR bị mất.
- **Hồ sơ:** tenure trung vị 36 tháng; 27% month-to-month; 73% Fiber; 25% thanh toán e-check.
- **Yếu tố làm tăng nguy cơ nhiều nhất (số trong ngoặc là mức đóng góp của mô hình):** **InternetService** (+0.09), **TotalCharges** (+0.045), **StreamingMovies** (+0.021).
- **Giá trị kỳ vọng mỗi lần liên hệ (theo giả định):** $0.45.
- **Hành động chính:** Đặc quyền tri ân nhẹ (không giảm giá trực tiếp), giới thiệu tính năng/gói nâng cao; theo dõi tín hiệu rủi ro tăng.
- **Hành động theo yếu tố nổi bật nhất:** Kiểm tra chủ động chất lượng kết nối (đặc biệt Fiber) và rà soát gói cước cho phù hợp.
- **Kênh & thời điểm:** Chăm sóc định kỳ (theo mốc 6/12 tháng), không gửi khuyến mãi dồn dập.
- **Phương án dự phòng:** Chỉ chuyển sang chăm sóc nếu P(churn) vượt ngưỡng ở lần chấm điểm kế tiếp
- **KPI:** Điểm rủi ro hằng tháng; tỷ lệ chuyển nhóm.

## ⚪ Không can thiệp: Low-Value · Low-Risk

- **Quy mô:** 8,092 khách (40%); cước TB $65.9; churn thực tế **24.7%** (dự đoán 24.3%); chiếm **21%** MRR bị mất.
- **Hồ sơ:** tenure trung vị 32 tháng; 46% month-to-month; 4% Fiber; 28% thanh toán e-check.
- **Yếu tố làm tăng nguy cơ nhiều nhất (số trong ngoặc là mức đóng góp của mô hình):** không có động lực nổi bật.
- **Giá trị kỳ vọng mỗi lần liên hệ (theo giả định):** $-9.33.
- **Hành động chính:** Không ưu đãi (giá trị kỳ vọng của việc liên hệ < 0).
- **Hành động theo yếu tố nổi bật nhất:** Giao agent chăm sóc gọi một cuộc đánh giá nhu cầu ngắn.
- **Kênh & thời điểm:** Truyền thông chuẩn.
- **Phương án dự phòng:** -
- **KPI:** Giữ nguyên chi phí phục vụ.

## Từ rủi ro đến uplift: lộ trình thực nghiệm

Điểm rủi ro cho biết **ai có thể rời đi**, không cho biết **ưu đãi có giữ được họ không**. Bước tiếp theo bắt buộc là thực nghiệm:

1. **A/B test ngẫu nhiên** trên khách rủi ro cao–trung bình; giữ lại **holdout 10–20%** không nhận can thiệp.
2. Đo **incremental retention** = churn(holdout) − churn(treatment) → đây là `save_rate` thật. Cỡ mẫu: để phát hiện mức giảm 5 điểm % (vd. 40% → 35%) với power 80%, α = 5% cần ≈ 1.500 khách mỗi nhánh.
3. Đo thêm **chi phí ưu đãi thực tế** (tỷ lệ khách vốn ở lại nhưng vẫn nhận ưu đãi) và churn *sau khi hết ưu đãi* (tránh chỉ trì hoãn churn).
4. Khi đã có dữ liệu treatment: huấn luyện T-/X-Learner hoặc Causal Forest, đánh giá bằng **đường cong Qini**; xếp hạng theo τ̂(x) thay vì P(churn); chủ động loại nhóm τ̂ < 0 (Sleeping Dogs).
5. Theo dõi hằng tháng: độ chính xác của mô hình trên dữ liệu mới, phân bố điểm nguy cơ, và tỷ lệ giữ được khách thực tế.

## Giới hạn

- Dữ liệu synthetic dạng snapshot; `MonthlyCharges` bị clip ở 118,75 → không kết luận về độ nhạy giá.
- Các yếu tố nêu ở trên cho biết mô hình dựa vào đâu, chưa chắc là nguyên nhân thật. Hành động gợi ý là **giả thuyết cần thử nghiệm A/B**.
- Mô hình có lift ≈ 1,5× ở top 20% – hữu ích để xếp hạng, không phải dự đoán chính xác từng khách.