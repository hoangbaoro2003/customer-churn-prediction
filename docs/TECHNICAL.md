# Tài liệu kỹ thuật

Dành cho người muốn kiểm tra cách làm. Bản đọc nhanh nằm ở [`README.md`](../README.md). Mọi con số dưới đây được sinh ra từ mã nguồn và notebook trong repo, và có thể chạy lại.

## 1. Luồng xử lý

```
data/raw ─► extract ─► kiểm tra schema (pandera) ─► làm sạch ─► data/processed/cleaned_data.csv
                                                              └► data_quality_report.json
cleaned_data ─► tạo feature ─► tách train/test ─► CV 5 fold cho 4 mô hình ─► chọn mô hình
             ─► chấm điểm test (một lần) ─► models/ và scored_customers.csv
scored_customers ─► SHAP, phân khúc Giá trị × Rủi ro, kế hoạch giữ chân ─► dashboard
```

Chạy: `make etl` (dữ liệu), `make train` (mô hình), `make test` (110 test), `make notebooks`, `make dashboard`. Mọi thông số nằm trong `config.yaml`, kể cả siêu tham số từng mô hình (`model.params`). Mỗi lần train ghi `models/run_manifest.json` gồm mã băm dữ liệu, cấu hình và phiên bản thư viện.

## 2. Chất lượng dữ liệu

Bước kiểm tra schema (`src/data_preprocessing.py`) chạy đầu tiên và dừng pipeline nếu dữ liệu sai:

- Mọi cột phân loại có tập giá trị đóng, kể cả 6 cột dịch vụ cộng thêm. `tenure` và `MonthlyCharges` có khoảng hợp lệ (đặt trong `config.yaml`).
- Ràng buộc giữa các cột, kiểm tra hai chiều: `PhoneService = No` khi và chỉ khi `MultipleLines = "No phone service"`; `InternetService = No` khi và chỉ khi mỗi dịch vụ cộng thêm là `"No internet service"`.
- Kiểm tra theo từng dòng, nên báo lỗi nêu đúng dòng và mã khách hàng vi phạm; thu thập mọi lỗi trong một lần chạy.
- Ngưỡng chất lượng: dừng nếu quá 1% `TotalCharges` bị thiếu.

Bảng đánh giá chất lượng theo 6 tiêu chí (`quality_scorecard`, ghi vào `data_quality_report.json`):

| Tiêu chí | Kết quả |
|---|---|
| Đầy đủ | Thiếu 0,175% `TotalCharges` (35 dòng): cảnh báo, đã xử lý |
| Không trùng lặp | Không có `customerID` trùng |
| Hợp lệ + nhất quán | Không có dòng nào vi phạm |
| Hợp lý (độ chính xác) | `TotalCharges` khớp `tenure × cước` trong ±10%; **39,6% cước nằm đúng mức trần 118,75** (cảnh báo: dữ liệu bị cắt) |
| Kịp thời | Không đánh giá được (chỉ có một thời điểm, không có ngày) |

`TotalCharges` thiếu được điền bằng `max(tenure, 1) × MonthlyCharges` thay vì xóa dòng. Với khách `tenure = 0`, `TotalCharges` luôn bằng đúng `MonthlyCharges` nên cần `max(tenure, 1)`. So sánh 5 cách điền trên các giá trị đã biết (che 10%): quy tắc này sai số RMSE 147 USD, điền trung bình hoặc trung vị sai khoảng 2.400 USD, hồi quy tuyến tính chỉ giảm còn 710 USD vì quan hệ là phép nhân. AUC của mô hình gần như không đổi dù chọn cách nào vì cột này dư thừa (Notebook 01).

## 3. Tạo feature và xử lý mất cân bằng

- Đã thử 5 nhóm feature bổ sung bằng so sánh ghép cặp trên 5 fold. Chỉ nhóm `lifecycle` (chia tenure thành 0–12, 13–24, 25–48, 49–72 tháng) cải thiện Logistic Regression (+0,0025 AUC, khoảng 2,5 sai số chuẩn, mức bằng chứng vừa phải). Các nhóm còn lại không vượt nhiễu (Δ ≲ 0,001), nên chỉ giữ `lifecycle`.
- Không dùng `class_weight` hay SMOTE. Cả hai không cải thiện thứ hạng (AUC giữ nguyên) nhưng làm xác suất sai: Brier 0,229 so với 0,207, tệ hơn cả dự đoán hằng số (0,223). Vì ta cần xác suất thật để tính giá trị kỳ vọng, mô hình được huấn luyện không trọng số, và mất cân bằng (34% / 66%) được xử lý ở bước chọn mức cắt theo chi phí–lợi ích.

### Chia dữ liệu và tiền xử lý (`src/preprocessing.py`, Notebook 03 mục 4)

**Chia dữ liệu:** chia 80/20 có phân tầng theo nhãn (giữ tỷ lệ churn 33,7% ở cả hai tập) và StratifiedKFold 5 fold khi so sánh mô hình. Không dùng chia theo nhóm vì mỗi khách đúng một dòng (`customerID` duy nhất); không dùng chia theo thời gian vì dữ liệu là một ảnh chụp tại một thời điểm.

**Năm bước tiền xử lý.** Bộ tiền xử lý (`ChurnPreprocessor`) là một transformer của scikit-learn đặt bên trong Pipeline, nên khi cross-validation nó được fit lại trên phần train của từng fold; không thống kê nào đến từ fold validation hay tập test. Mỗi bước được đo trên dữ liệu này:

| Bước | Quyết định | Số đo |
|---|---|---|
| Giá trị thiếu | Điền ở ETL bằng quy tắc nghiệp vụ; trong bộ tiền xử lý, median/mode chỉ là lưới an toàn cho giá trị thiếu xuất hiện về sau | Quy tắc sai số 147 USD, median sai khoảng 2.400 USD |
| Ngoại lai (IQR) | Có sẵn nhưng **tắt** (`preprocessing.clip_outliers`) | Cắt 0 dòng ở `tenure`, `TotalCharges`; ở `MonthlyCharges` chỉ đổi 340 khách đều đúng 18,50 USD (gói rẻ nhất hợp lệ). AUC đổi −0,00001. Vấn đề thật là giá bị cắt trần, IQR không xử lý được |
| Mã hóa | One-hot cho Logistic Regression; cột phân loại gốc cho mô hình cây | One-hot cho mọi mô hình: CatBoost giảm 0,0036 AUC và kém hơn ở cả 5/5 fold; XGBoost/LightGBM không khác biệt |
| Chuẩn hóa | StandardScaler chỉ cho mô hình tuyến tính | AUC không đổi khi bỏ; giữ để hội tụ ổn định và hệ số so sánh được |
| Cân bằng lớp | Không làm | Xem mục trên: làm hỏng xác suất |

Fit bộ tiền xử lý trên toàn bộ train trước khi chia fold thay vì theo từng fold chỉ làm AUC đổi −0,00001 với bộ biến đổi đơn giản này. Cách đặt trong Pipeline không tốn thêm gì và an toàn hơn nhiều với các biến đổi nặng hơn, nên được dùng.

## 4. So sánh mô hình

Cross-validation 5 fold trên tập train (16.000 khách), sau đó chấm tập test (4.000 khách) đúng một lần.

| Mô hình | CV ROC-AUC (± độ lệch giữa fold) | CV PR-AUC | CV Brier | Test ROC-AUC (khoảng tin cậy 95%) |
|---|---|---|---|---|
| **Logistic Regression** | 0,6660 ± 0,0057 | 0,485 | 0,2065 | **0,6616** [0,644; 0,679] |
| XGBoost | 0,6640 ± 0,0053 | 0,481 | 0,2068 | 0,6540 [0,636; 0,672] |
| LightGBM | 0,6626 ± 0,0054 | 0,480 | 0,2071 | 0,6535 [0,636; 0,671] |
| CatBoost | 0,6647 ± 0,0049 | 0,483 | 0,2066 | 0,6560 [0,639; 0,674] |

Mốc so sánh: Brier của dự đoán hằng số 0,2234; PR-AUC của đoán ngẫu nhiên 0,337. Quy tắc chọn mô hình định trước: lấy AUC CV cao nhất; nếu nhiều mô hình chênh nhau dưới 0,002 thì chọn mô hình đơn giản nhất (Logistic Regression). Trên tập test, Logistic Regression cao hơn ba mô hình cây 0,006–0,008 AUC; khoảng tin cậy ghép cặp không chứa 0, nhưng đây chỉ là một lần chia dữ liệu và chênh lệch trong CV nhỏ hơn nhiều.

Chất lượng của chính các con số xác suất (Notebook 04 mục 4): Brier skill 0,07 (tương đương R²: xác suất tốt hơn dự đoán hằng số 7%) và sai số hiệu chuẩn kỳ vọng ECE 0,015 trên tập test. Các chỉ số kiểu hồi quy tương ứng là Brier ≈ MSE, √Brier ≈ RMSE, Brier skill ≈ R²; MAPE không dùng được vì nhãn là 0/1. Xác suất của mô hình khớp với thực tế: nhóm Thấp / Trung bình / Cao (cắt tại 0,30 và 0,45) có tỷ lệ rời bỏ thực tế 22% / 38% / 51% (dự đoán: 21% / 37% / 53%).

### Confusion matrix (tập test, Notebook 04 mục 6)

Ở cùng một mức cắt, ma trận của 4 mô hình gần như giống nhau. Với Logistic Regression ở nhóm 20% nguy cơ cao nhất (800 khách): precision 51%, tức khoảng một nửa số khách bị gọi thật sự định rời đi; recall 30%, tức mới bắt được 30% tổng số khách rời đi. Mô hình không phân loại sắc nét, nên dùng để xếp thứ tự chứ không để kết luận từng khách.

### Vì sao 4 mô hình bằng nhau? Bốn phép kiểm tra (Notebook 04 mục 9, `src/diagnostics.py`)

| Phép kiểm tra | Kết quả |
|---|---|
| **Gắn tín hiệu đã biết** vào chính các feature này, chạy cùng pipeline | Quy tắc tương tác: mức tốt nhất có thể 0,826; cây 0,821–0,824; Logistic Regression 0,616. Quy tắc cộng: mức tốt nhất 0,722; cả bốn 0,718–0,721. Mô hình cây hoạt động đúng và tìm được tín hiệu phi tuyến khi nó tồn tại |
| **Đường cong học** (AUC theo số vòng boosting) | Validation đạt đỉnh ở 150–200 vòng (0,664–0,666) rồi giảm, trong khi train vẫn tăng (0,70–0,73 ở 800 vòng): thêm vòng lặp gây overfit |
| **Tăng độ linh hoạt** | Logistic Regression + mọi tương tác bậc hai: 0,653. LightGBM random search 20 cấu hình: tốt nhất 0,666, và cấu hình thắng chọn `num_leaves = 4` (gần như cộng tính). Mạng nơ-ron: 0,659, dừng sau khoảng 18 epoch |
| **Kết luận** | Mọi họ mô hình, ở mọi mức linh hoạt, đều dừng quanh 0,666: giới hạn nằm ở thông tin trong dữ liệu, không nằm ở code hay siêu tham số |

Muốn thử tham số khác: sửa `model.params` trong `config.yaml`, rồi `make train`.

## 5. Giá trị kinh doanh

Mô hình chi phí–lợi ích (`src/utils.py`), tham số trong `config.yaml` (đều là giả định minh họa): chi phí liên hệ 8 USD, tỷ lệ giữ được khách (`save_rate`) 20%, giảm giá 15%, 40% khách vốn ở lại cũng nhận ưu đãi, tính doanh thu 12 tháng. Giá trị kỳ vọng khi liên hệ một khách có xác suất rời bỏ `p`, cước `M`:

`−chi phí + p × save_rate × M × 12 × (1 − giảm giá) − (1 − p) × tỷ lệ nhận × giảm giá × M × 12`

Trên tập test, liên hệ top 61% theo xác suất cho giá trị ròng 92,7 nghìn USD, so với 65,8 nghìn nếu gọi tất cả (+41%) và 40,2 nghìn nếu chọn ngẫu nhiên cùng quy mô. Số khách tối ưu phụ thuộc mạnh vào `save_rate` (5% → gọi tất cả bị lỗ; 40% → nên gọi gần hết). Giả định sai làm mất từ khoảng 30 nghìn đến 347 nghìn USD trên 20.000 khách (Notebook 07 mục 2).

## 6. Giải thích mô hình

SHAP chính xác cho Logistic Regression, nền là tập train, kiểm tra chéo bằng SHAP của CatBoost (top-5 biến giống hệt, Spearman 0,85). Sáu biến chiếm khoảng 75% tác động: loại hợp đồng 23,8%, tenure 17,0%, cách thanh toán 10,5%, loại Internet 10,4%, TechSupport 7,8%, OnlineSecurity 6,0%. Khách được chia thành 4 nhóm theo giá trị (cước cao/thấp hơn trung vị) và rủi ro (xác suất ≥ 0,40). Nhóm Giá trị cao + Rủi ro cao chiếm 22,5% khách và 39% doanh thu bị mất.

SHAP mô tả cách *mô hình* dùng biến, không phải nguyên nhân thật. Cước gần như không có thông tin riêng sau khi đã biết loại Internet và tenure (các biến này tương quan mạnh), nên không nên diễn giải "tác động của giá".

## 7. Thử nghiệm A/B và chiến dịch (Notebook 07)

Cỡ mẫu, kiểm tra tỷ lệ chia mẫu (SRM), khoảng tin cậy, và hai lỗi hay gặp (xem kết quả giữa chừng làm dương tính giả tăng từ 5% lên 19%; so sánh nhiều nhóm làm dương tính giả tăng lên khoảng 36% với 10 nhóm) được kiểm chứng bằng mô phỏng. Phần mô phỏng và mô hình uplift dùng hiệu ứng do ta tự đặt, chỉ để kiểm tra phương pháp, không phải bằng chứng về khách hàng thật. Với bốn chiến dịch bán thêm/giữ chân, tính mức giảm churn tối thiểu để hòa vốn: chỉ chiến dịch nâng cấp hợp đồng đủ khách để kiểm chứng hòa vốn bằng một thử nghiệm (cần khoảng 1.300 khách mỗi nhóm, có khoảng 5.500). Chi tiết ở `reports/campaign_playbook.md`.

## 8. SQL (Notebook 06, `src/sql_demo.py`, `sql/`)

Dữ liệu được tách thành các bảng vận hành (khách hàng, dịch vụ, hóa đơn, nhãn), thực hành INNER / LEFT / RIGHT / FULL JOIN, anti-join và các lỗi hay gặp (lọc bảng phải trong `WHERE`, nhân bản dòng khi join bảng một-nhiều, `NULL` trong khóa), rồi dựng bảng phân tích dạng star schema bằng SQL và kiểm tra kết quả trùng với pipeline Python. Đo thực tế trên 1 triệu dòng: DuckDB (lưu theo cột) nhanh hơn SQLite (lưu theo hàng) cỡ 15 lần ở phép tổng hợp, nhưng chậm hơn cỡ 90 lần ở tra cứu một dòng theo khóa.

## 9. Kiểm thử

110 test tự động (`make test`): schema và các lỗi dữ liệu, tạo feature, phép tính giá trị kinh doanh (đối chiếu tính tay), thống kê A/B (đối chiếu công thức độc lập và mô phỏng), SQL (số dòng mọi loại JOIN khớp pandas; SQL ETL trùng Python ETL), pipeline chạy trong thư mục tạm, chạy dòng lệnh huấn luyện end-to-end rồi nạp mô hình ở một tiến trình mới (đúng cách dashboard làm), và phép kiểm tra tín hiệu đã biết ở mục 4.

## 10. Giới hạn

1. Dữ liệu mô phỏng, chụp một thời điểm: mô hình học "khách trông giống người đã rời bỏ", chưa phải dự báo theo thời gian.
2. Cước bị cắt ở 118,75: không kết luận được về độ nhạy giá.
3. Tín hiệu yếu (ROC-AUC khoảng 0,66).
4. Không có dữ liệu thử nghiệm can thiệp: không ước lượng được hiệu quả thật của ưu đãi hay mô hình uplift từ dữ liệu này.
5. Các số về tiền là giả định minh họa.
6. Kế hoạch giữ chân có thể sinh bằng mô hình ngôn ngữ nếu đặt `ANTHROPIC_API_KEY`; nhánh này chưa được chạy thử với API thật. Bản mặc định dùng mẫu theo luật.


Các truy vấn mô tả trực tiếp trên dữ liệu project nằm trong `sql/01_data_quality.sql` đến `sql/04_retention_segments.sql`. Chạy từng file bằng `python -m src.run_sql <đường-dẫn-file>` để xem toàn bộ bảng kết quả; các script dùng DuckDB và đường dẫn tương đối tính từ thư mục gốc.

### SMOTENC kiểm tra bổ sung (2026-11-10)

`src/smote_comparison.py` đặt imputation, scaling, encoding và SMOTENC bên trong từng fold train. Threshold lấy từ OOF train; chỉ model được chọn bằng CV mới được chấm test. Logistic Regression tiếp tục thắng theo rule CV (ROC-AUC 0,6644); test ROC-AUC 0,6575, PR-AUC 0,4660, precision 0,4012, recall 0,8301, F1 0,5410 và accuracy 0,5253. Brier 0,2284 và ECE 0,1282 kém baseline không resample, nên giữ model hiện tại cho dashboard. Xem `reports/smote_experiment_summary.md`. Tập test này đã dùng để đối chiếu thí nghiệm; lần phát triển tiếp theo cần holdout theo thời gian mới hoặc dữ liệu ngoài.
