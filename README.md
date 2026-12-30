# Customer Churn Prediction and Retention Strategy

**Dự án cá nhân về phân tích dữ liệu và machine learning**

Tôi dùng dữ liệu viễn thông mô phỏng để tìm hiểu nhóm khách hàng nào thường rời bỏ dịch vụ, xây mô hình xếp hạng rủi ro và trình bày kết quả trong dashboard. Mục tiêu là minh họa một quy trình phân tích có thể kiểm tra lại, từ dữ liệu thô đến gợi ý hành động.

**Kết quả cần biết:** mô hình tốt nhất đạt ROC-AUC **0,662** trên tập kiểm tra. Trong 20% khách được xếp rủi ro cao nhất, **51,1%** có nhãn rời bỏ trong dữ liệu, so với mức chung **33,7%**. Đây là dữ liệu mô phỏng tại một thời điểm; kết quả chưa chứng minh rằng một chiến dịch giữ chân có hiệu quả ngoài đời.

**Quy trình:** 20.000 khách hàng mô phỏng → kiểm tra và làm sạch → phân tích, tạo đặc trưng → so sánh mô hình bằng 5-fold CV và tập test → xếp hạng rủi ro → dashboard mô phỏng.

**Dữ liệu:** Hướng dẫn đi kèm mô tả bộ 20.000 dòng là bản mô phỏng mở rộng từ IBM Telco Customer Churn; xem [bản tham khảo trên Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn). Cách tạo và quyền phân phối bản 20.000 dòng chưa được xác minh.

**Đọc nhanh:** [Kết quả chính](#kết-quả-chính) · [Dashboard](#dashboard) · [Cài đặt và chạy lại](#cài-đặt-và-chạy-lại) · [Tài liệu kỹ thuật](docs/TECHNICAL.md) · [Tài liệu tham khảo](docs/REFERENCE_REVIEW.md)

## Câu hỏi dự án

- Những đặc điểm nào thường xuất hiện cùng với việc khách rời bỏ?
- Mô hình nào xếp nhóm rủi ro tốt hơn trên dữ liệu chưa dùng để huấn luyện?
- Nếu đội chăm sóc chỉ liên hệ được một phần khách hàng, danh sách ưu tiên trông ra sao?
- Cần thử nghiệm nào để biết ưu đãi có thật sự giữ được khách?

## Kết quả chính

### Bức tranh khách hàng

Trong bộ dữ liệu này, tỷ lệ rời bỏ là **41,0%** ở nhóm hợp đồng theo tháng, **27,1%** ở nhóm một năm và **22,8%** ở nhóm hai năm. Đây là quan hệ quan sát được trong dữ liệu, không chứng minh loại hợp đồng là nguyên nhân khiến khách ở lại hay rời đi.

![Tỷ lệ rời bỏ theo thời hạn hợp đồng](figures/02_contract.png)

### So sánh mô hình

Bốn mô hình được so sánh bằng stratified 5-fold cross-validation trên tập train. Logistic Regression được chọn theo quy tắc trong cấu hình: khi điểm gần nhau trong mức chênh lệch đặt trước, ưu tiên mô hình đơn giản hơn.

| Mô hình | ROC-AUC CV trung bình | Độ lệch giữa 5 fold | PR-AUC CV | Brier CV | ROC-AUC test |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** | **0,6660** | 0,0057 | **0,485** | **0,2065** | **0,6616** |
| XGBoost | 0,6640 | 0,0053 | 0,481 | 0,2068 | 0,6540 |
| LightGBM | 0,6626 | 0,0054 | 0,480 | 0,2071 | 0,6535 |
| CatBoost | 0,6647 | 0,0049 | 0,483 | 0,2066 | 0,6560 |

ROC-AUC test của Logistic Regression là **0,662** với khoảng tin cậy 95% **0,644–0,679**. Các điểm CV nằm gần nhau, nên kết quả không cho thấy mô hình phức tạp hơn có lợi thế ổn định trên dữ liệu này.

#### Kiểm tra thêm với SMOTENC

Mình đã chạy bốn model với preprocessing và SMOTENC nằm trong từng fold train. ROC-AUC CV cao nhất là **0,664**; model được chọn vẫn là Logistic Regression. Trên test, ROC-AUC **0,658**, PR-AUC **0,466**, F1 **0,541**, accuracy **52,5%**. Brier **0,228** và ECE **0,128** kém baseline hiện tại, nên model SMOTENC chưa thay model dashboard. Chi tiết, confusion matrix và cách chạy: [reports/smote_experiment_summary.md](reports/smote_experiment_summary.md).

![So sánh hiệu năng mô hình](figures/04_cv_comparison.png)

### Precision recall và ngưỡng phân loại

Các chỉ số dưới đây dùng ngưỡng **0,245**, được chọn bằng dự đoán out-of-fold trên train để tối đa F1. Ngưỡng này tạo recall cao nhưng cũng gắn cờ nhiều khách sẽ ở lại.

| Chỉ số trên tập test | Kết quả | Cách đọc |
|---|---:|---|
| Precision | 40,0% | Trong số khách bị gắn cờ, 40% có nhãn rời bỏ. |
| Recall | 84,0% | Mô hình tìm được 84% số khách có nhãn rời bỏ. |
| F1 | 0,541 | Tóm tắt precision và recall tại ngưỡng 0,245. |
| Accuracy | 52,1% | Tỷ lệ dự đoán đúng tại ngưỡng này; không nên dùng riêng để chọn mô hình. |

Ma trận nhầm lẫn trên 4.000 khách test:

| Kết quả trong dữ liệu | Dự đoán ở lại | Dự đoán rời bỏ |
|---|---:|---:|
| Ở lại | 951 | 1.701 |
| Đã rời bỏ | 216 | 1.132 |

Nếu chỉ liên hệ **20%** khách có điểm rủi ro cao nhất, precision là **51,1%**, recall là **30,3%** và lift là **1,52×** so với chọn ngẫu nhiên. Danh sách này chỉ thu được 30,3% tổng số churn. Mô hình có thể giúp xếp thứ tự, nhưng không nhận diện chắc chắn từng khách.

### Giải thích mô hình

SHAP cho biết những biến nào làm điểm dự đoán của mô hình tăng hoặc giảm. Sáu biến có tỷ trọng mean absolute SHAP cao nhất là loại hợp đồng (**23,8%**), thời gian sử dụng (**17,0%**), cách thanh toán (**10,5%**), dịch vụ Internet (**10,4%**), hỗ trợ kỹ thuật (**7,8%**) và bảo mật trực tuyến (**6,0%**). SHAP mô tả cách mô hình tính điểm, không chứng minh nguyên nhân churn.

![Mức độ quan trọng của biến theo SHAP](figures/05_shap_bar_parent.png)

### Ước tính chiến dịch

Dashboard có phần mô phỏng danh sách liên hệ và giá trị ròng theo giả định: 8 USD chi phí liên hệ, 20% save rate, giảm giá 15%, 40% khách vốn sẽ ở lại vẫn nhận ưu đãi và thời hạn tính 12 tháng. Với các giả định đó, báo cáo mô phỏng khoảng 92,7 nghìn USD khi liên hệ top 61% khách trên tập test, so với 65,8 nghìn USD nếu liên hệ tất cả.

Đây **không phải** lợi nhuận đã thu được hay kết quả của một chiến dịch thật. Dữ liệu không ghi nhận ai được ưu đãi và ai được giữ lại nhờ ưu đãi. Cần thử nghiệm A/B có nhóm đối chứng để đo tác động.

![Mô phỏng giá trị theo tỷ lệ khách được liên hệ](figures/04_targeting_value_curves.png)

## Dữ liệu và giới hạn

- Có **20.000** hồ sơ khách hàng và tỷ lệ churn **33,69%**. Dữ liệu là synthetic, không đại diện cho công ty thật.
- Có 35 giá trị `TotalCharges` bị thiếu (**0,175%**); pipeline điền theo quy tắc dựa trên tenure và cước tháng.
- Không có ID khách hàng trùng trong báo cáo kiểm tra chất lượng.
- **39,6%** giá trị `MonthlyCharges` nằm đúng mức trần **118,75 USD**. Vì vậy không thể kết luận khách nhạy cảm với giá ra sao ở phía trên mức này.
- Dữ liệu chỉ là snapshot, không có lịch sử sử dụng, ngày giao dịch, ticket hỗ trợ hay ngày khách rời bỏ. Mô hình chưa phải dự báo churn trước một thời hạn cụ thể.
- Chi phí liên hệ, mức giảm giá và save rate là giả định. Chưa có kết quả A/B test thật.
- Phân khúc hiện tại là bốn nhóm theo ngưỡng cước và điểm rủi ro; đây không phải kết quả K-Means.

## Dashboard

Chạy dashboard trên dữ liệu và model artifacts đã lưu:

```powershell
python -m streamlit run dashboard/app.py
```

Dashboard có năm khu vực; bộ lọc dùng chung gồm hợp đồng, dịch vụ Internet, cách thanh toán, thời gian sử dụng và mức rủi ro:

1. **Tình hình rời bỏ:** tỷ lệ churn theo hợp đồng, thời gian sử dụng, dịch vụ Internet và cách thanh toán.
2. **Ưu tiên liên hệ:** điều chỉnh giả định chi phí, xem danh sách theo điểm rủi ro và tải CSV mở bằng Excel.
3. **Xem một khách hàng:** nhập hồ sơ minh họa, xem điểm rủi ro và các yếu tố liên quan.
4. **Nhóm khách hàng:** so sánh bốn nhóm theo cước và rủi ro.
5. **Đánh giá mô hình:** xem CV, test metrics, confusion matrix, giải thích ngưỡng và giới hạn.

Trong tab **Ưu tiên liên hệ**, đường giá trị là backtest hồi cứu trên cả hai nhãn để tính precision/recall. Bảng và CSV minh họa chỉ lấy hồ sơ có `Churn = 0`, tránh đưa khách đã rời đi trong snapshot vào danh sách. Vì dữ liệu không có ngày chấm điểm, danh sách này vẫn không phải danh sách chiến dịch dùng ngoài thực tế.

Mọi con số chiến dịch trên dashboard đều được ghi là mô phỏng hoặc giả định. Mô hình hiện không gửi email và không kết nối nguồn dữ liệu real-time.

## Cài đặt và chạy lại

Cần Python 3.11 trở lên. Trong PowerShell, tại thư mục project:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run dashboard/app.py
```

Artifacts hiện có trong repository giúp dashboard mở được sau khi cài thư viện. Để chạy lại ETL và huấn luyện mô hình:

```powershell
python -m src.pipeline
python -m src.train_model
```

Chạy thí nghiệm SMOTENC riêng mà không ghi đè model dashboard: `python -m src.smote_comparison`.

Notebook 01–07 phụ thuộc vào kết quả các bước trước. Có thể mở và chạy lần lượt từ 01 đến 07 trong Jupyter. Nếu đã cài GNU Make, `make notebooks` cũng thực thi chúng theo thứ tự.

Các truy vấn SQL DuckDB được chia theo mục đích trong thư mục `sql/`. Chạy từ thư mục gốc project; ví dụ:

```powershell
python -m src.run_sql sql/01_data_quality.sql
python -m src.run_sql sql/02_business_segments.sql
python -m src.run_sql sql/03_model_scorecard.sql
python -m src.run_sql sql/04_retention_segments.sql
```

Chạy test suite bằng: `python -m pytest tests -q`. Các đường dẫn dữ liệu, ngưỡng và tham số mô hình nằm trong `config.yaml`. `models/run_manifest.json` lưu cấu hình, hash dữ liệu và phiên bản thư viện của lần train đã ghi nhận.

## Nội dung notebook

| Notebook | Nội dung |
|---|---|
| `01_data_understanding.ipynb` | Cấu trúc dữ liệu, missing values, kiểm tra schema và chất lượng. |
| `02_eda_business_analysis.ipynb` | Tỷ lệ churn, doanh thu, phân tích theo từng nhóm khách hàng. |
| `03_feature_engineering.ipynb` | Feature engineering, ablation, mất cân bằng và kiểm tra leakage. |
| `04_modeling.ipynb` | So sánh 4 mô hình, chọn ngưỡng, calibration, confusion matrix và chẩn đoán mô hình. |
| `05_model_interpretation.ipynb` | SHAP, giải thích từng khách, phân khúc và kế hoạch giữ chân. |
| `06_sql_joins_and_warehouse.ipynb` | JOIN, lỗi nhân dòng, SQL ETL và star schema. |
| `sql/01`–`sql/04` | Các truy vấn DuckDB riêng cho chất lượng dữ liệu, phân khúc, scorecard và nhóm retention. |
| `07_ab_test_and_campaign_impact.ipynb` | Cỡ mẫu, MDE, mô phỏng A/B, Qini và cách đánh giá chiến dịch. |

## Cấu trúc repository

```text
config.yaml                 Cấu hình dữ liệu và mô hình
dashboard/app.py            Dashboard Streamlit
data/raw/                   Dataset mô phỏng đầu vào
data/processed/             Dữ liệu sạch, feature và score khách hàng
figures/                    Hình sinh từ notebook
models/                     Model và metrics đã lưu
notebooks/                  Phân tích từ bước 01 đến 07
reports/                    Tóm tắt quản lý và playbook
sql/                        Truy vấn DuckDB theo từng bước
src/                        ETL, feature, huấn luyện, chẩn đoán và thử nghiệm
tests/                      Kiểm thử schema, pipeline, model, SQL và phép tính
docs/TECHNICAL.md           Chi tiết kỹ thuật và kết quả đo
docs/REFERENCE_REVIEW.md   Bài học đối chiếu từ 3 notebook và 2 ZIP tham khảo
```

## Tóm tắt dùng trong Featured Projects

**Customer Churn Prediction and Retention Strategy** · Dự án cá nhân · Python, SQL, scikit-learn, XGBoost, LightGBM, CatBoost, SHAP, DuckDB, Streamlit.

> Tôi xây dựng pipeline phân tích churn trên 20.000 hồ sơ viễn thông mô phỏng, so sánh bốn mô hình bằng cross-validation và đánh giá trên tập test giữ riêng. Logistic Regression đạt ROC-AUC 0,662; danh sách top 20% đạt precision 51,1%. Project còn có giải thích SHAP, dashboard, SQL warehouse demo và công cụ mô phỏng thiết kế A/B test. Dữ liệu là snapshot mô phỏng; tác động giữ chân và ROI chưa được kiểm chứng bằng chiến dịch thật.

Type gợi ý trong portfolio: **BI Dashboard**. Status: **Completed**. GitHub URL có thể thêm sau khi repository được publish.

## Tài liệu trong repository

- [Tóm tắt cho quản lý](reports/executive_summary.md)
- [Chi tiết kỹ thuật](docs/TECHNICAL.md)
- [Kế hoạch giữ chân](reports/retention_playbook.md)
- [Kế hoạch thử nghiệm chiến dịch](reports/campaign_playbook.md)
