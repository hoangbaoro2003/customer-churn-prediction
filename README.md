# ChurnScope | Phân tích và dự đoán khách hàng rời bỏ

[Mở dashboard ChurnScope](https://churnscope-bao-analytics.c-ng-ty-tnhh-5345.chatgpt.site/) · Xem trực tiếp trên trình duyệt, không cần đăng nhập.

**Nếu đội chăm sóc chỉ đủ thời gian liên hệ 1 trong 5 khách hàng, nên ưu tiên ai?**

Trên tập kiểm tra gồm 4.000 khách hàng mô phỏng, Logistic Regression chọn ra 800 khách có rủi ro cao nhất. Trong số đó, **409 người có nhãn rời bỏ**. Tỷ lệ này đạt **51,1%**, cao gấp **1,52 lần** mức chung. Đội chăm sóc có thể dùng danh sách này để ưu tiên liên hệ. Muốn biết có giữ được khách hay không, cần đo kết quả sau can thiệp.

## Khám phá ChurnScope

1. Chọn bộ dữ liệu và lọc theo hợp đồng, thời gian sử dụng hoặc dịch vụ. Theo dõi tỷ lệ rời bỏ và tỷ lệ duy trì trong nhóm đã chọn.
2. Mở phần dự đoán, thay đổi thời hạn hợp đồng và so sánh điểm rủi ro của cùng một khách hàng trên năm mô hình.
3. Đổi bộ dữ liệu để xem kết quả từ các mô hình được huấn luyện riêng cho bộ đó.

| Dữ liệu trên web | Khách hàng | Rời bỏ | Tỷ lệ rời bỏ | Duy trì |
|---|---:|---:|---:|---:|
| Telco mô phỏng | 20.000 | 6.738 | 33,7% | 66,3% |
| [IBM Telco](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) | 7.032 | 1.869 | 26,6% | 73,4% |

Bản web loại 11 dòng IBM thiếu tổng tiền cước. Tỷ lệ duy trì là phần khách chưa rời dịch vụ trong mẫu đang xem. Dữ liệu chỉ phản ánh một thời điểm. Cách tạo và quyền phân phối bộ mô phỏng 20.000 dòng chưa được xác minh.

## Nhóm nào cần ưu tiên?

Trên bộ Telco mô phỏng, **41,0%** khách ký theo tháng rời dịch vụ, so với **27,1%** ở hợp đồng một năm và **22,8%** ở hợp đồng hai năm.

![Tỷ lệ rời bỏ theo thời hạn hợp đồng](figures/02_contract.png)

**Đề xuất thử nghiệm** — Chia ngẫu nhiên khách hợp đồng tháng có rủi ro cao thành hai nhóm. Một nhóm được tư vấn gói cước phù hợp, nhóm còn lại nhận chăm sóc như thường lệ. Sau 30 ngày, so sánh tỷ lệ rời bỏ và chi phí cho mỗi khách giữ thêm được. Chênh lệch trên biểu đồ chưa chứng minh đổi hợp đồng sẽ giữ được khách.

## Mô hình và cách đánh giá

**Dự án Python trong repo** so sánh bốn mô hình trên cùng năm phần chia của dữ liệu huấn luyện Telco mô phỏng. Do kết quả gần nhau, tôi chọn Logistic Regression để dễ giải thích. Mô hình đạt ROC-AUC **0,6616** trên tập kiểm tra. Đây là thước đo xếp hạng rủi ro, không phải tỷ lệ dự đoán đúng.

![So sánh bốn mô hình qua kiểm định chéo](figures/04_cv_comparison.png)

**Bản web ChurnScope** bổ sung mô hình thứ năm kết hợp dự đoán của Logistic Regression, XGBoost, LightGBM và CatBoost. Mô hình kết hợp đạt ROC-AUC **0,6614** trên Telco mô phỏng và **0,8377** trên IBM. Hai tập kiểm tra khác nhau nên không thể dùng chênh lệch này để kết luận thuật toán đã tốt hơn.

<details>
<summary>Chạy bản Python và Streamlit trên máy</summary>

Dùng Python 3.11 trở lên. Mở PowerShell tại thư mục dự án và chạy các lệnh sau.

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run dashboard/app.py
~~~

Để xử lý lại dữ liệu, huấn luyện và kiểm thử, chạy lần lượt các lệnh sau.

~~~powershell
python -m src.pipeline
python -m src.train_model
python -m pytest tests -q
~~~

Xem phân tích trong [notebooks](notebooks/) theo thứ tự 01–07 và các truy vấn kiểm tra dữ liệu, phân khúc và đánh giá mô hình trong [sql](sql/).

</details>

## Tài liệu

- [Tóm tắt cho quản lý](reports/executive_summary.md)
- [Chi tiết kỹ thuật](docs/TECHNICAL.md)
- [Thử nghiệm SMOTENC](reports/smote_experiment_summary.md)
- [Kế hoạch giữ chân](reports/retention_playbook.md)
- [Kế hoạch thử nghiệm chiến dịch](reports/campaign_playbook.md)
