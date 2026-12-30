# Campaign Playbook: Cross-sell / Upsell / Retention

> Sinh tự động từ `notebooks/07_ab_test_and_campaign_impact.ipynb`. Số liệu đối tượng/churn là **thật** (dữ liệu synthetic); **chi phí là giả định minh họa**; chênh lệch quan sát là *tương quan*, không phải hiệu ứng nhân quả.

## 1. Danh mục chiến dịch & điều kiện hòa vốn

| chiến dịch | loại | đối tượng | chênh lệch quan sát (pp) | chi phí giả định ($/khách) | hòa vốn: giảm churn tối thiểu (pp) | causal share cần thiết | n/nhánh để phát hiện mức hòa vốn | n/nhánh tối đa có | kiểm chứng hòa vốn bằng 1 A/B? | lưu ý |
|---|---|---|---|---|---|---|---|---|---|---|
| Nâng cấp hợp đồng 12 tháng | Retention / upsell | 10954 | 13.9 | 60 | 5.3 | 38% | 1306 | 5477 | CÓ | tự chọn hợp đồng dài là tự chọn -> chênh lệch dễ bị thổi phồng |
| Dùng thử TechSupport + OnlineSecurity 3 tháng | Cross-sell | 6630 | 5.8 | 25 | 2.0 | 34% | 9670 | 3315 | KHÔNG | chi phí = 3 tháng miễn phí; chuyển đổi trả phí là doanh thu cộng thêm (chưa tính) |
| Chuyển sang thanh toán tự động (tín dụng hóa đơn) | Retention | 6739 | 8.0 | 10 | 0.9 | 11% | 47698 | 3369 | KHÔNG |  |
| Onboarding năm đầu (gọi tháng 1/3/6) | Retention | 3316 | 14.5 | 15 | 1.3 | 9% | 21342 | 1658 | KHÔNG | so với khách lâu năm: khác biệt nhóm rất lớn, nhưng một phần là *sàng lọc sống sót* |

Cách đọc: *causal share cần thiết* = tỷ lệ của chênh lệch quan sát phải là nhân quả để chiến dịch hòa vốn. Càng thấp càng đáng thử nghiệm.

## 2. Thứ tự đề xuất (cân nhắc cả khả năng kiểm chứng, không chỉ chi phí)

1. **Nâng cấp hợp đồng 12 tháng** cho nhóm *Giá trị cao · Rủi ro cao* (xem `retention_playbook.md`): chênh lệch quan sát lớn và là chiến dịch **duy nhất đủ khách để kiểm chứng hòa vốn bằng một A/B** → chạy A/B trước.
2. **Chuyển sang thanh toán tự động**: chi phí thấp nhất, causal share cần thiết ≈ 11%, nhưng *không thể* chứng minh hòa vốn bằng một A/B → triển khai với holdout nhỏ, gộp dữ liệu nhiều tháng, theo dõi liên tục.
3. **Dùng thử TechSupport/OnlineSecurity**: vừa giữ chân vừa mở đường tăng ARPU; một A/B không đủ sức → chạy nhiều đợt, đo thêm tỷ lệ chuyển sang trả phí (doanh thu cộng thêm có thể quyết định hòa vốn).
4. **Onboarding năm đầu**: đo trong cohort khách mới theo thời gian để loại hiệu ứng sống sót; mẫu tích lũy dần theo tháng.
5. **Upsell DSL → Fiber**: *chỉ pilot*, guardrail là churn 90 ngày (Fiber churn cao hơn DSL ở mọi loại hợp đồng).

## 3. Kế hoạch đo lường

- Mọi chiến dịch chạy với **holdout ngẫu nhiên 10–20%**; primary = incremental retention; chốt cỡ mẫu trước (bảng trên cho cỡ mẫu/nhánh tại mức hòa vốn).
- Kiểm tra **SRM** và cân bằng đồng biến trước khi đọc kết quả; không dừng sớm khi thấy p < 0,05 (peeking).
- Guardrail: khiếu nại/NPS và **churn sau khi hết ưu đãi**. Báo cáo kèm khoảng tin cậy và so với điểm hòa vốn, không chỉ p-value.
- Khi đã có dữ liệu thử nghiệm: huấn luyện mô hình uplift (T-/X-learner), đánh giá bằng Qini trên tập giữ lại, loại nhóm uplift âm (Sleeping Dogs).