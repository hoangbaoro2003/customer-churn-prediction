# Tóm tắt cho quản lý: giữ chân khách hàng

*Dữ liệu: 20.000 khách hàng viễn thông (dữ liệu mô phỏng, chụp tại một thời điểm). Các con số về tiền dựa trên giả định, nêu rõ ở mục 4.*

## 1. Tóm tắt trong một phút

- Cứ 3 khách thì 1 người rời bỏ (33,7%). Nhóm này chiếm khoảng 36% doanh thu hàng tháng, tương đương khoảng 670 nghìn USD mỗi tháng.
- Có thể dự đoán tương đối ai có nguy cơ cao, nhưng chỉ ở mức "xếp thứ tự ưu tiên". Trong 20% khách có nguy cơ cao nhất, khoảng một nửa (51%) thật sự rời bỏ, so với 34% nếu chọn ngẫu nhiên.
- Không nên liên hệ tất cả mọi người. Theo giả định hiện tại, liên hệ khoảng 61% khách có nguy cơ cao nhất cho lợi ích ròng cao hơn khoảng 41% so với liên hệ tất cả.
- Chưa ai biết ưu đãi có thật sự giữ được khách hay không, và dữ liệu này không trả lời được. **Việc nên làm đầu tiên là một thử nghiệm A/B nhỏ.**

## 2. Khách nào rời bỏ nhiều nhất

| Nhóm khách | Tỷ lệ rời bỏ | So sánh |
|---|---|---|
| Hợp đồng theo tháng | 41% | Hợp đồng 2 năm: 23% |
| Mới dùng dưới 6 tháng | 44% | Dùng trên 2 năm: khoảng 29% |
| Dùng Internet cáp quang (Fiber) | 40,5% | DSL: 31,8% |
| Trả tiền bằng séc điện tử | 39% | Các cách khác: 30–32% |
| Không dùng hỗ trợ kỹ thuật hoặc bảo mật | cao hơn 4–6 điểm % | So với khách có dùng |

Khách dùng hợp đồng theo tháng chiếm 55% số khách nhưng chiếm 66% doanh thu bị mất. Giới tính, việc có dùng điện thoại và việc nhận hóa đơn điện tử gần như không ảnh hưởng. Lưu ý: đây là những đặc điểm đi cùng với việc rời bỏ, chưa chắc là nguyên nhân.

## 3. Bốn nhóm khách và cách xử lý

| Nhóm | Tỷ lệ khách | Thực tế rời bỏ | Cách xử lý |
|---|---|---|---|
| **Cước cao, nguy cơ cao** | 22,5% | 49% | **Ưu tiên số 1.** Gọi điện chăm sóc, đề xuất hợp đồng 12 tháng, kiểm tra chất lượng Fiber. Nhóm này chiếm 39% doanh thu bị mất |
| Cước thấp hơn, nguy cơ cao | 9,5% | 46% | Chăm sóc tự động chi phí thấp (email, tin nhắn, gợi ý đổi gói) |
| Cước cao, nguy cơ thấp | 27,5% | 30% | **Không giảm giá.** Giảm giá cho khách vốn sẽ ở lại là lãng phí |
| Cước thấp hơn, nguy cơ thấp | 40,5% | 25% | Không cần can thiệp |

("Cước cao" nghĩa là cao hơn mức trung vị, khoảng 110 USD/tháng.)

## 4. Giả định về tiền và vì sao con số có thể thay đổi

Các tính toán dùng giả định: mỗi lần liên hệ tốn 8 USD, ưu đãi giữ được 20% số khách định rời đi, giảm giá 15%, và tính doanh thu trong 12 tháng. Trong đó con số quan trọng nhất là tỷ lệ ưu đãi giữ được khách, vì nó quyết định nên liên hệ bao nhiêu người:

| Nếu ưu đãi thật sự giữ được | Nên liên hệ khoảng | Nếu gọi cho tất cả |
|---|---|---|
| 10% khách định đi | 14–32% khách | lỗ 54–98 nghìn USD |
| 20% (giả định hiện tại) | 49–70% khách | có lãi nhưng kém hơn chọn lọc |
| 30% | 76–86% khách | có lãi |

(Khoảng giá trị phụ thuộc chi phí mỗi lần liên hệ, từ 15 USD xuống 4 USD.) Đoán sai tỷ lệ này có thể làm mất từ khoảng 30 nghìn đến 347 nghìn USD trên 20.000 khách.

## 5. Đề nghị

1. **Chạy thử nghiệm A/B cho chiến dịch "nâng cấp lên hợp đồng 12 tháng"** với nhóm "cước cao, nguy cơ cao". Chia ngẫu nhiên khách thành hai nhóm, một nhóm nhận ưu đãi, nhóm còn lại (khoảng 10–20%) không nhận gì để làm mốc so sánh. Cần khoảng 1.300 khách mỗi nhóm, hiện có khoảng 5.500. Quyết định số khách cần thử *trước khi* bắt đầu, và không dừng sớm chỉ vì thấy kết quả đẹp ở giữa chừng.
2. **Các chiến dịch rẻ** (chuyển sang thanh toán tự động, chương trình chào mừng khách mới, dùng thử dịch vụ hỗ trợ) rất khó chứng minh bằng một thử nghiệm riêng lẻ, vì lợi ích mỗi người nhỏ nên cần hàng chục nghìn khách. Nên triển khai quy mô nhỏ, vẫn giữ một nhóm đối chứng, và gộp kết quả qua nhiều tháng.
3. **Cẩn thận với việc bán nâng cấp từ DSL lên Fiber:** khách Fiber rời bỏ nhiều hơn khách DSL ở mọi loại hợp đồng (cao hơn 8–10 điểm %). Chỉ nên làm thử nghiệm nhỏ và theo dõi tỷ lệ rời bỏ trong 90 ngày.
4. Khi đã có kết quả thử nghiệm, nên xây mô hình dự đoán *ai sẽ được thuyết phục bởi ưu đãi*, thay vì chỉ dự đoán ai sẽ rời đi.

## 6. Giới hạn

- Dữ liệu mô phỏng, chụp tại một thời điểm nên chưa thể coi là kết luận cho một nhà mạng thật.
- Mô hình không mạnh. Thử nhiều loại mô hình phức tạp hơn cũng cho kết quả tương đương, nên giới hạn nằm ở lượng thông tin trong dữ liệu. Muốn dự đoán tốt hơn cần dữ liệu về mức sử dụng theo tháng, khiếu nại và chất lượng dịch vụ.
- Mức cước bị cắt ở 118,75 USD, nên chưa thể biết khách nhạy cảm với giá đến đâu và doanh thu bị mất có thể thực tế cao hơn.
- Mọi đề xuất hành động là giả thuyết cần được kiểm chứng.
