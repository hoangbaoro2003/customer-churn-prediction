# Ghi chú đối chiếu các tài liệu tham khảo

Tài liệu này ghi lại cách các nguồn tham khảo ảnh hưởng đến project. Các notebook và ZIP gốc thuộc về tác giả khác; project này học cách tổ chức phân tích và kiểm chứng, không nhập nguyên mã nguồn, kết quả hay số liệu của họ.

## Phạm vi đã xem

- `telco-customer-churn-analysis-and-prediction.ipynb`: đặt câu hỏi kinh doanh cho EDA, làm sạch `TotalCharges`, xem churn theo nhóm, so sánh nhiều mô hình và trình bày precision, recall, F1, ROC-AUC, PR-AUC cùng confusion matrix.
- `telco-churn-eda-cv-score-85-f1-score-80.ipynb`: EDA theo từng biến, xử lý dữ liệu, cross-validation và thử nhiều thuật toán. Các con số trong tiêu đề/phần kết quả là của lần chạy và dữ liệu trong notebook đó, không phải chuẩn để so trực tiếp với dữ liệu tổng hợp của project này.
- `telco-churn-eda-model-voting-boosting.ipynb`: thử Random Forest, boosting, voting và tuning; có confusion matrix và precision/recall/F1. Một số đoạn dùng nhãn dự đoán cứng để tính ROC-AUC, nên không dùng cách đó làm chuẩn đánh giá xác suất.
- `Customer-Churn-main-jaimetaratola.zip`: project tập trung notebook EDA/modeling và tài liệu hướng dẫn. Điểm tham khảo là cách trình bày kết quả phân tích cùng hình ảnh; không nhập mô hình hay metric của project này.
- `telco-churn-project-main-temakiselevv.zip`: có các bước SQL riêng cho schema, bảng raw, kiểm tra import, làm sạch, thống kê, churn theo phân khúc và view tổng hợp. Đây là nguồn ý tưởng cho cách chia nhỏ SQL theo luồng dữ liệu.

## Bài học được áp dụng

| Bài học | Nơi áp dụng trong project này |
| --- | --- |
| Bắt đầu EDA từ câu hỏi kinh doanh, giải thích ý nghĩa biểu đồ | `notebooks/02_eda_business_analysis.ipynb`, dashboard |
| Làm rõ dữ liệu thiếu, biến mục tiêu và feature trước khi train | notebook 01 và 03; `src/` |
| Báo cáo cả ROC-AUC lẫn PR-AUC, precision, recall, F1, accuracy và confusion matrix | `notebooks/04_modeling.ipynb`, `models/metrics.json`, dashboard |
| Dùng xác suất để tính ROC/PR-AUC; chọn ngưỡng bằng validation/OOF, không tối ưu trên test | notebook 04 và `src/train_model.py` |
| Kiểm tra feature engineering, leakage và khả năng cải thiện qua ablation | notebook 03 và 04 |
| Giải thích yếu tố liên quan đến dự đoán rồi chuyển thành hành động có điều kiện | notebook 05, reports và dashboard |
| Tổ chức SQL theo bước để người đọc chạy và hiểu từng kết quả | `sql/01` đến `sql/04` (DuckDB; bổ sung trong project này) |
| Ghi rõ giả định khi đề xuất retention hoặc ROI | notebook 05/07 và `reports/`; chưa diễn giải giả định thành hiệu quả đã chứng minh |

## Những điểm không sao chép

1. Không đưa các notebook tham khảo nguyên bản vào thư mục notebook của project. Bảy notebook hiện tại đã có các phần tương ứng và dùng dữ liệu, pipeline, cách chia tập cùng model artifacts nhất quán với nhau.
2. Không lấy các điểm số được quảng bá trong notebook tham khảo làm mục tiêu. Các phiên bản dữ liệu và quy trình đánh giá khác nhau; một số cách đánh giá có thể tạo kết quả lạc quan hoặc không nhất quán.
3. Không dùng SMOTE trước khi tách tập, không chọn threshold dựa trên test, và không tính ROC-AUC từ nhãn 0/1 đã cắt ngưỡng.
4. Không đưa giả định tiết kiệm/giữ chân thành kết quả nhân quả. Cần thử nghiệm có nhóm đối chứng mới đo được tác động thực.
5. SQL được viết lại bằng DuckDB và tên cột của bộ dữ liệu project này, không bê nguyên schema/dialect từ project khác.

## Cách đọc kết quả hiện tại

Project dùng bộ dữ liệu tổng hợp 20.000 khách hàng. Model hiện tại đạt test ROC-AUC khoảng 0,662; PR-AUC khoảng 0,473; tại threshold 0,245, precision khoảng 0,400, recall khoảng 0,840, F1 khoảng 0,541 và accuracy khoảng 0,521. Top 20% theo điểm rủi ro có precision khoảng 0,511 và lift khoảng 1,52 lần so với tỷ lệ churn nền. Đây là kết quả trên snapshot tổng hợp, chưa phải hiệu quả triển khai thực tế.

Để tăng giá trị portfolio, bước kế tiếp có giá trị hơn việc thêm thuật toán là dùng dữ liệu theo thời gian, xác thực trên kỳ tương lai, đo drift/calibration, và chạy thử nghiệm retention có đối chứng.
