# VI.5. So sánh phương pháp trên dữ liệu giả lập

Tài liệu này là phần **TV5**. Nó gồm ba phần:

- **Phần A** là nội dung so sánh để dán vào notebook, thuộc ý **4. Thực nghiệm** của Mục VI.
- **Phần B** là bàn giao cho TV6 và TV7.
- **Phần C** là các giới hạn cần ghi trong báo cáo.

Ký hiệu dùng chung với [README](../README.md) (Mục VI.1–2), [VI.3](VI3_thuat_toan_toi_uu.md) và [VI.4](VI4_chon_tham_so.md). Code nằm ở `comparison/compare_methods.py`, kết quả ở `comparison/out/`. Mọi con số là của bộ đề `20260084` (MSSV đại diện 2670383, n = 32).

> **Mọi RMSE trong tài liệu này là RMSE trên dữ liệu giả lập của nhóm, không phải RMSE trên đề thật.** Tín hiệu thật của đề do giảng viên giữ kín.

**Tóm tắt kết quả**

| Tình huống | Kết quả của Huber–Laplacian |
| --- | --- |
| Dữ liệu giống y thật, phần lớn không có outlier (bank báo cáo) | Giảm RMSE 42% so với y thô và tốt hơn L2 1,5%. Tuy vậy, Huber–Laplacian **kém trung bình láng giềng 3,1%**, và điều này lặp lại trên cả 11 seed. |
| Có outlier lớn (bank thử độ bền) | **Tốt nhất.** RMSE thấp hơn 23% so với L2, 20% so với trung bình láng giềng và 7% so với trung vị láng giềng. Thắng 9/12 ô kịch bản. Ở 3 ô còn lại, RMSE chỉ cao hơn phương pháp tốt nhất tối đa 9%. |

---

## Phần A — Nội dung so sánh

### 1. Nguyên tắc so sánh

1. **Cùng dữ liệu, so sánh ghép cặp.** Mọi phương pháp được chạy trên đúng cùng cặp $(x^{\mathrm{true}},y)$ của từng case. Hiệu RMSE vì vậy được tính theo từng case, không phải giữa hai tập dữ liệu khác nhau.
2. **Tham số chọn trước, trên dữ liệu khác.** L2 và Huber–Laplacian dùng tham số TV4 đã chọn trên bank seed 2026. Cả hai được dò trên cùng một lưới λ gồm 41 điểm từ $10^{-3}$ đến $10^{2}$. Không phương pháp nào được chỉnh tham số trên bank dùng để báo cáo. Tham số được đọc từ `simulation/out/chosen_params.json`, không ghi cứng trong code.
3. **Hai bank đánh giá do TV4 giữ riêng:**

| Bank | Seed | Số case | Đặc điểm |
| --- | --- | --- | --- |
| Báo cáo | 2027 | 144 | Chỉ giữ case có thống kê khớp y thật. 96 case không có outlier, 28 case có 1 outlier, 20 case có từ 2 outlier. Độ lớn outlier là 2,5–10σ. |
| Thử độ bền | 2028 | 144 | Lưới cố định: 3 kiểu tín hiệu × 3 mức nhiễu (0,7; 1,0; 1,3 lần σ = 0,876) × 0–3 outlier lớn 4–10σ, mỗi ô 4 case. |

4. **Thước đo.** Với mỗi case, $\mathrm{RMSE}=\sqrt{\tfrac1n\sum_i(\hat x_i-x_i^{\mathrm{true}})^2}$. Các bảng báo cáo trung bình của RMSE trên các case.

### 2. Các phương pháp: quy tắc và tham số

Đặt $d_i=\sum_jw_{ij}$ và $N(i)=\lbrace j:w_{ij}>0\rbrace$. Mọi phương pháp dùng trọng số cạnh gốc, sắp theo `node_id`.

| Phương pháp | Quy tắc | Tham số | Nguồn tham số |
| --- | --- | --- | --- |
| y thô | $\hat x=y$ | không có | — |
| Trung bình láng giềng | $\hat x_i=\dfrac{y_i+\sum_{j}w_{ij}y_j}{1+d_i}$ | không có | Trọng số của chính đỉnh cố định bằng 1, giống TV4 |
| Trung vị láng giềng (bổ sung) | $\hat x_i=\operatorname{median}\lbrace y_i\rbrace\cup\lbrace y_j:j\in N(i)\rbrace$, không trọng số | không có | — |
| Làm mượt L2 (Tikhonov) | $\hat x=(I+\lambda L)^{-1}y$ | $\lambda=0{,}5623$ | Chọn trên bank seed 2026 |
| Huber–Laplacian | $\hat x=\arg\min_x\sum_i\rho_\delta(x_i-y_i)+\tfrac\lambda2x^\top Lx$, giải bằng IRLS (VI.3), tol $10^{-10}$, tối đa 1000 vòng | $\lambda=0{,}4217$, $\delta=0{,}75\hat\sigma=0{,}8592$ | Chọn trên bank seed 2026 |

README chỉ yêu cầu bốn phương pháp. Trung vị láng giềng là phương pháp bổ sung. Đây là phiên bản bền với outlier của trung bình láng giềng, được thêm vào để kiểm tra xem một quy tắc bền vững đơn giản, không cần tối ưu, có đủ dùng hay không.

**Quan hệ giữa các phương pháp.**

- Trung bình láng giềng đúng bằng **một bước Jacobi** của hệ $(I+L)x=y$ khi khởi tạo $x=y$. Nói cách khác, đó là làm mượt L2 với λ = 1 nhưng dừng sau một bước, nên chỉ trộn với láng giềng trực tiếp.
- Làm mượt L2 là vòng lặp đầu tiên của IRLS (VI.3). Huber–Laplacian xuất phát từ nghiệm này, rồi giảm trọng số của các đỉnh có phần dư lớn.

**Ví dụ trong README.** Ví dụ có y = [20, 21, 50, 22, 19], các cạnh đều có trọng số 1, λ = 1 và δ = 2. Đây là tham số minh họa của README, không phải tham số đã chọn. Đỉnh 2 có số đo bất thường bằng 50.

| Phương pháp | Đỉnh 0 | Đỉnh 1 | Đỉnh 2 | Đỉnh 3 | Đỉnh 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| y | 20 | 21 | 50 | 22 | 19 |
| Trung bình láng giềng | 30,33 | 28,25 | 27,50 | 20,67 | 30,33 |
| Trung vị láng giềng | 21,00 | 21,50 | 20,50 | 21,00 | 22,00 |
| Làm mượt L2 | 25,73 | 25,62 | 31,56 | 24,18 | 24,91 |
| Huber–Laplacian | 20,92 | 21,19 | 21,58 | 21,27 | 20,62 |

Trung bình láng giềng và L2 **lan** outlier sang đỉnh 0, 1 và 4, đẩy các đỉnh này lên 25–30. Trung vị láng giềng và Huber–Laplacian giữ outlier tại chỗ.

### 3. Cách đánh giá thống kê

- **Khoảng tin cậy (KTC) 95%** cho RMSE trung bình được tính bằng bootstrap: lấy mẫu lại 10.000 lần theo case, với seed 5005.
- **So sánh ghép cặp.** Với mỗi case $c$, đặt $\Delta_c=\mathrm{RMSE}_c(\text{Huber})-\mathrm{RMSE}_c(\text{đối chứng})$, với $\Delta_c<0$ nghĩa là Huber tốt hơn. Báo cáo trung bình và KTC 95% (bootstrap) của $\Delta$, trung vị của $\Delta$, tỉ lệ case Huber thắng, và p-value của **kiểm định dấu** hai phía (nhị thức chính xác, bỏ case hòa). Có 8 phép so sánh (4 đối chứng × 2 bank), nên nếu cần kết luận chặt thì dùng ngưỡng Bonferroni 0,05/8 ≈ 0,006.
- **Lặp lại theo seed.** Dùng nguyên các hàm sinh dữ liệu của TV4 để tạo thêm 10 bank kiểu báo cáo (seed 5001–5010) và 10 bank kiểu thử độ bền (seed 6001–6010). Các seed này không trùng với seed 2026–2028 của TV4.

### 4. Kết quả trên bank báo cáo (seed 2027)

| Phương pháp | RMSE TB ± ĐLC | Trung vị | KTC 95% của TB | TB của $\max_i\lvert\hat x_i-x_i\rvert$ |
| --- | --- | ---: | --- | ---: |
| y thô | 0,9371 ± 0,1515 | 0,9490 | [0,9117; 0,9615] | 2,510 |
| Trung bình láng giềng | **0,5292** ± 0,1410 | 0,5191 | [0,5062; 0,5522] | 1,331 |
| Trung vị láng giềng | 0,5689 ± 0,1362 | 0,5676 | [0,5472; 0,5911] | 1,502 |
| Làm mượt L2 (λ = 0,562) | 0,5536 ± 0,1251 | 0,5373 | [0,5332; 0,5742] | 1,414 |
| Huber–Laplacian (λ = 0,422; δ = 0,75σ̂) | 0,5455 ± 0,1260 | 0,5432 | [0,5252; 0,5663] | 1,380 |

So sánh ghép cặp, với hiệu bằng Huber trừ đối chứng:

| Đối chứng | TB của Δ | KTC 95% | Trung vị của Δ | Thay đổi | Huber thắng | p (kiểm định dấu) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| y thô | −0,3916 | [−0,4225; −0,3587] | −0,4192 | −41,8% | 94% | 3,6·10⁻³¹ |
| Trung bình láng giềng | +0,0163 | [+0,0051; +0,0274] | +0,0116 | +3,1% | 44% | 0,16 |
| Trung vị láng giềng | −0,0235 | [−0,0362; −0,0105] | −0,0273 | −4,1% | 67% | 3,8·10⁻⁵ |
| Làm mượt L2 | −0,0081 | [−0,0150; −0,0016] | +0,0012 | −1,5% | 48% | 0,68 |

**Nhận xét.**

- Mọi phương pháp dùng đồ thị đều tốt hơn hẳn y thô. Huber–Laplacian giảm RMSE 42% và thắng y thô ở 94% số case.
- **Trung bình láng giềng tốt hơn Huber–Laplacian 3,1%.** KTC 95% của hiệu không chứa 0, nên chênh lệch trung bình là có thật trên bank này. Tuy nhiên, Huber vẫn thắng ở 44% số case, nên đây không phải ưu thế áp đảo trên từng case.
- So với L2, Huber–Laplacian tốt hơn trung bình 1,5%, nhưng chỉ thắng 48% số case và trung vị của hiệu gần như bằng 0. Lợi thế này đến từ một số ít case có outlier (mục 5). Trên case sạch, Huber hơi kém L2.
- Huber–Laplacian tốt hơn trung vị láng giềng ở cả trung bình và số case thắng (67%, p = 4·10⁻⁵).

### 5. Theo kịch bản trên bank báo cáo

RMSE trung bình. Chữ đậm là phương pháp tốt nhất của dòng. Mức nhiễu chia 144 case thành ba nhóm bằng nhau theo σ, tại 0,785 và 0,983.

| Yếu tố | Mức | Số case | y thô | TB láng giềng | Trung vị láng giềng | L2 | Huber |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kiểu tín hiệu | `heat` | 48 | 0,9379 | **0,4906** | 0,5151 | 0,5567 | 0,5373 |
| | `spatial` | 48 | 0,9545 | **0,5324** | 0,5858 | 0,5506 | 0,5434 |
| | `piecewise` | 48 | 0,9187 | 0,5645 | 0,6059 | **0,5535** | 0,5557 |
| Số outlier | 0 | 96 | 0,9174 | **0,5149** | 0,5702 | 0,5389 | 0,5470 |
| | 1 | 28 | 0,9493 | 0,5351 | 0,5742 | 0,5571 | **0,5337** |
| | ≥ 2 | 20 | 1,0143 | 0,5893 | 0,5555 | 0,6195 | **0,5547** |
| Mức nhiễu | thấp | 48 | 0,8356 | **0,5495** | 0,5676 | 0,5698 | 0,5497 |
| | vừa | 48 | 0,9547 | **0,5102** | 0,5690 | 0,5333 | 0,5260 |
| | cao | 48 | 1,0209 | **0,5279** | 0,5702 | 0,5577 | 0,5606 |

- Ưu thế của trung bình láng giềng nằm ở **case không có outlier** (96/144 case). Đó là phần lớn bank báo cáo, vì bank này được làm cho giống y thật.
- Khi có ít nhất một outlier, Huber–Laplacian tốt nhất. Ở nhóm từ 2 outlier, Huber tốt hơn L2 10% và tốt hơn trung bình láng giềng 6%.
- Với tín hiệu `piecewise` (có bước nhảy), L2 và Huber ngang nhau và tốt hơn trung bình láng giềng.

### 6. Kết quả trên bank thử độ bền (seed 2028)

| Phương pháp | RMSE TB ± ĐLC | KTC 95% | TB của $\max_i\lvert\hat x_i-x_i\rvert$ | Huber thắng | TB của Δ (KTC 95%) | p (kiểm định dấu) |
| --- | --- | --- | ---: | ---: | --- | ---: |
| y thô | 1,5505 ± 0,6380 | [1,4473; 1,6550] | 5,809 | 98% | −0,943 [−1,038; −0,848] | 4,5·10⁻³⁸ |
| Trung bình láng giềng | 0,7640 ± 0,3117 | [0,7141; 0,8150] | 1,970 | 73% | −0,156 [−0,193; −0,121] | 3,5·10⁻⁸ |
| Trung vị láng giềng | 0,6554 ± 0,2101 | [0,6213; 0,6898] | 1,853 | 63% | −0,047 [−0,065; −0,030] | 0,0019 |
| Làm mượt L2 | 0,7868 ± 0,2892 | [0,7399; 0,8348] | 2,462 | 83% | −0,179 [−0,213; −0,146] | 7,2·10⁻¹⁶ |
| Huber–Laplacian | **0,6080** ± 0,1731 | [0,5796; 0,6365] | **1,640** | — | — | — |

Trên bank này, Huber–Laplacian thắng cả bốn đối chứng. Mọi p-value đều dưới ngưỡng Bonferroni 0,006. Độ lệch chuẩn của RMSE Huber cũng nhỏ nhất, nghĩa là kết quả ổn định hơn giữa các case.

**Theo số outlier, mức nhiễu và kiểu tín hiệu** (RMSE trung bình, 36 hoặc 48 case mỗi dòng):

| Yếu tố | Mức | y thô | TB láng giềng | Trung vị láng giềng | L2 | Huber |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Số outlier | 0 | 0,8534 | **0,4874** | 0,5676 | 0,5012 | 0,5187 |
| | 1 | 1,4201 | 0,7090 | 0,6639 | 0,7357 | **0,6173** |
| | 2 | 1,8557 | 0,8991 | 0,6749 | 0,9222 | **0,6236** |
| | 3 | 2,0727 | 0,9606 | 0,7151 | 0,9880 | **0,6725** |
| Hệ số nhiễu | 0,7 | 1,0961 | 0,6058 | 0,5668 | 0,6426 | **0,5463** |
| | 1,0 | 1,5649 | 0,7537 | 0,6465 | 0,7784 | **0,6036** |
| | 1,3 | 1,9904 | 0,9326 | 0,7528 | 0,9393 | **0,6741** |
| Kiểu tín hiệu | `heat` | 1,5540 | 0,6755 | **0,5556** | 0,7448 | 0,5593 |
| | `spatial` | 1,5377 | 0,7676 | 0,7004 | 0,7815 | **0,6186** |
| | `piecewise` | 1,5597 | 0,8490 | 0,7101 | 0,8339 | **0,6462** |

Từ 0 đến 3 outlier, RMSE của L2 và trung bình láng giềng gần gấp đôi (0,50 → 0,99 và 0,49 → 0,96). RMSE của Huber chỉ tăng từ 0,52 lên 0,67.

**Phương pháp tốt nhất ở từng ô** (mức nhiễu × số outlier, 12 case mỗi ô):

| Hệ số nhiễu \ Số outlier | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| 0,7 | L2 (Huber hạng 3, +2,7%) | **Huber** | **Huber** | **Huber** |
| 1,0 | TB láng giềng (Huber hạng 3, +7,9%) | **Huber** | **Huber** | **Huber** |
| 1,3 | TB láng giềng (Huber hạng 3, +9,2%) | **Huber** | **Huber** | **Huber** |

**RMSE cao hơn phương pháp tốt nhất của ô bao nhiêu phần trăm** (tính trên 12 ô):

| Phương pháp | Số ô thắng | Trung bình | Lớn nhất |
| --- | ---: | ---: | ---: |
| y thô | 0 | 151,0% | 275,3% |
| Trung bình láng giềng | 2 | 25,1% | 70,6% |
| Trung vị láng giềng | 0 | 9,6% | 23,7% |
| Làm mượt L2 | 1 | 29,0% | 72,6% |
| **Huber–Laplacian** | **9** | **1,6%** | **9,2%** |

Đây là ưu điểm chính của Huber–Laplacian. Ở ô tệ nhất, Huber chỉ kém phương pháp tốt nhất 9,2%. Ở ô tệ nhất của mình, trung bình láng giềng và L2 kém tới hơn 70%.

![So sánh phương pháp](../comparison/out/comparison.png)

*Hình. (a) RMSE trung bình và KTC 95% trên hai bank. (b) Bank thử độ bền: RMSE theo số outlier. (c) Bank báo cáo: hiệu RMSE ghép cặp của từng case. y thô nằm ngoài khung (a) và (b); giá trị của nó được ghi ở góc mỗi khung.*

### 7. Sai số nằm ở đâu: phân theo nhóm đỉnh

Trong các case có outlier, đỉnh được chia thành ba nhóm: chính đỉnh outlier, láng giềng trực tiếp của outlier, và các đỉnh còn lại. Mỗi ô dưới đây là RMSE gộp trên mọi đỉnh của nhóm.

| Bank | Nhóm đỉnh | Số đỉnh | y thô | TB láng giềng | Trung vị láng giềng | L2 | Huber |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Báo cáo | Đỉnh outlier | 75 | 2,963 | 0,868 | **0,717** | 1,316 | 1,039 |
| | Láng giềng của outlier | 345 | 0,720 | 0,722 | 0,637 | 0,613 | **0,569** |
| | Đỉnh còn lại | 1116 | 0,768 | **0,496** | 0,558 | 0,512 | 0,509 |
| | Mọi đỉnh của case không outlier | 3072 | 0,930 | **0,533** | 0,585 | 0,551 | 0,560 |
| Thử độ bền | Đỉnh outlier | 216 | 6,584 | 1,621 | **0,882** | 2,581 | 1,123 |
| | Láng giềng của outlier | 923 | 0,923 | 1,286 | 0,811 | 0,880 | **0,662** |
| | Đỉnh còn lại | 2317 | 0,906 | **0,563** | 0,652 | 0,577 | 0,595 |
| | Mọi đỉnh của case không outlier | 1152 | 0,884 | **0,518** | 0,606 | 0,521 | 0,547 |

Điều kiện tối ưu của từng phương pháp giải thích bảng trên. Gọi $m_i=\sum_jw_{ij}\hat x_j/d_i$ là trung bình của nghiệm trên các láng giềng.

- **L2** thỏa $\hat x_i-m_i=(y_i-m_i)/(1+\lambda d_i)$. Độ lệch tại đỉnh outlier **tỉ lệ thuận với độ lớn outlier**, rồi lan qua $L$ sang các láng giềng.
- **Trung bình láng giềng** cộng $w_{ij}y_j/(1+d_i)$ vào mọi láng giềng $i$ của outlier $j$. Vì vậy sai số ở láng giềng của outlier là lớn nhất trong các phương pháp dùng đồ thị (1,286 trên bank thử độ bền, cao hơn cả y thô).
- **Huber–Laplacian**: tại đỉnh bị cắt, tức $\lvert\hat x_i-y_i\rvert>\delta$, điều kiện $\nabla J=0$ cho
  $$\hat x_i=m_i+\operatorname{sign}(y_i-\hat x_i)\,\frac{\delta}{\lambda d_i}.$$
  Ảnh hưởng của outlier **bị chặn** bởi $\delta/(\lambda d_i)$, dù outlier lớn đến đâu. Trên đồ thị này, giá trị đó nằm trong khoảng 0,32–0,76, trung vị 0,53. Script kiểm tra đẳng thức này trên mọi đỉnh bị cắt, với sai khác không quá 2,3·10⁻⁹. Đây cũng là lý do Huber còn sai số khoảng 1 tại chính đỉnh outlier, nhưng có sai số nhỏ nhất ở láng giềng của outlier.
- **Trung vị láng giềng** bỏ qua hoàn toàn giá trị outlier, nên chính xác nhất tại đỉnh outlier. Đổi lại, trung vị của 5–8 giá trị nhiễu kém hiệu quả hơn trung bình khi nhiễu là Gauss, nên phương pháp này kém nhất trên các đỉnh sạch.

### 8. Vì sao trung bình láng giềng thắng khi không có outlier

**Nguyên nhân không phải do chọn tham số.** Thử chọn tham số tốt nhất ngay trên bank báo cáo. Đây là cách lạc quan, chỉ dùng để chẩn đoán, không dùng để chọn tham số.

| Phương pháp | Tham số TV4 | RMSE | Tham số tốt nhất trên bank báo cáo | RMSE |
| --- | --- | ---: | --- | ---: |
| Làm mượt L2 | λ = 0,562 | 0,5536 | λ = 0,562 | 0,5536 |
| Huber–Laplacian | λ = 0,422; δ = 0,75σ̂ | 0,5455 | λ = 0,422; δ = 1,0σ̂ | 0,5445 |
| Trung bình láng giềng | không có | 0,5292 | không có | 0,5292 |

Ngay cả với tham số tốt nhất trên chính bank báo cáo, L2 và Huber vẫn kém trung bình láng giềng. Tham số TV4 chọn đã gần tối ưu, nên khoảng cách này đến từ **dạng của thành phần làm mượt** $x^\top Lx$.

**Phân tích bias và phương sai.** Trên 96 case không có outlier, cả ba phương pháp tuyến tính đều có dạng $\hat x=Hy$. Khi đó sai số kỳ vọng tách thành
$$\tfrac1n\mathbb E\lVert Hy-x\rVert^2=\underbrace{\tfrac1n\lVert(H-I)x\rVert^2}_{\text{bias}^2}+\underbrace{\sigma^2\,\tfrac1n\operatorname{tr}(H^\top H)}_{\text{phương sai}}.$$

| Phương pháp | bias² | Phương sai | MSE kỳ vọng |
| --- | ---: | ---: | ---: |
| y thô | 0 | 0,959 | 0,959 |
| Trung bình láng giềng | 0,134 | **0,171** | **0,305** |
| Làm mượt L2 (λ = 0,562) | 0,132 | 0,183 | 0,316 |

Hai phương pháp có bias như nhau, nhưng trung bình láng giềng lọc được nhiều nhiễu hơn.

**Nhìn theo tần số đồ thị.** Dưới đây là hệ số khuếch đại theo các vector riêng của $L$ (giá trị riêng μ). Với L2, hệ số này đúng bằng $1/(1+\lambda\mu)$. Với trung bình láng giềng, $H$ không đối xứng nên đây là giá trị xấp xỉ.

| μ | % năng lượng tín hiệu | TB láng giềng | L2 |
| ---: | ---: | ---: | ---: |
| 0,11 | 41,7 | 0,98 | 0,94 |
| 0,21 | 24,7 | 0,96 | 0,90 |
| 0,67 | 11,6 | 0,86 | 0,73 |
| 0,87 | 11,6 | 0,81 | 0,67 |
| 3,03 | 0,4 | 0,28 | 0,37 |
| 4,66 | 0,4 | 0,05 | 0,28 |
| 5,35 | 0,2 | 0,00 | 0,25 |
| 7,73 | 0,0 | −0,12 | 0,19 |

90% năng lượng của tín hiệu giả lập nằm ở 4 tần số thấp nhất, còn nhiễu trắng trải đều trên mọi tần số. Bộ lọc lý tưởng phải giữ nguyên tần số thấp và chặn mạnh tần số giữa và cao. Với hàm $1/(1+\lambda\mu)$, L2 không làm được cả hai cùng lúc. Tăng λ thì chặn nhiễu tốt hơn nhưng làm méo tín hiệu ở tần số thấp; giảm λ thì ngược lại. Trên đồ thị này, trung bình láng giềng tình cờ có dạng tốt hơn: gần 1 ở tần số thấp và gần 0 quanh μ ≈ 4–5.

Khi không có outlier, Huber–Laplacian có cùng giới hạn với L2 vì dùng chung $x^\top Lx$. Ngoài ra, với δ = 0,75σ̂ ≈ σ, Huber cắt cả những phần dư do nhiễu thường, nên trên case sạch còn hơi kém L2 (0,5470 so với 0,5389). Đây là cái giá phải trả để bền với outlier.

Phân tích này khớp với hướng mở rộng TV4 đã nêu: thay $x^\top Lx$ bằng $x^\top L^2x$. Hệ số khuếch đại khi đó là $1/(1+\lambda\mu^2)$, phẳng hơn ở tần số thấp và dốc hơn ở tần số cao. TV5 chưa đo hướng này trên bank báo cáo hay bank thử độ bền.

### 9. Lặp lại trên các seed khác

Kết quả ở mục 4–6 lặp lại trên 10 bank mới cho mỗi loại, cùng phân phối với TV4. Bảng dưới gộp 11 bank mỗi loại (1 của TV4 và 10 bank mới), mỗi bank 144 case. Mỗi ô ghi RMSE trung bình của 11 bank, kèm giá trị nhỏ nhất và lớn nhất.

| Phương pháp | Kiểu báo cáo: TB (min–max) | Số seed Huber tốt hơn | Kiểu thử độ bền: TB (min–max) | Số seed Huber tốt hơn |
| --- | --- | ---: | --- | ---: |
| y thô | 0,930 (0,909–0,949) | 11/11 | 1,543 (1,507–1,570) | 11/11 |
| Trung bình láng giềng | **0,547** (0,529–0,563) | **0/11** | 0,762 (0,738–0,778) | 11/11 |
| Trung vị láng giềng | 0,601 (0,569–0,622) | 11/11 | 0,648 (0,631–0,666) | 11/11 |
| Làm mượt L2 | 0,568 (0,554–0,582) | 8/11 | 0,781 (0,759–0,796) | 11/11 |
| Huber–Laplacian | 0,566 (0,546–0,579) | — | **0,601** (0,582–0,619) | — |

- Trên bank kiểu báo cáo, Huber–Laplacian luôn đứng thứ 2 hoặc 3. Huber kém trung bình láng giềng 2,3–4,8% ở mọi seed. So với L2, chênh lệch nằm trong khoảng −1,5% đến +0,4%, tức gần như ngang nhau.
- Trên bank kiểu thử độ bền, Huber–Laplacian đứng thứ nhất ở cả 11 seed: tốt hơn trung bình láng giềng 20–23% và tốt hơn L2 22–25%.
- Bảng đầy đủ theo từng seed nằm ở `comparison/out/seeds.csv`.

### 10. Kết luận

1. Mọi phương pháp dùng đồ thị giảm RMSE khoảng 40% so với y thô. Như vậy giả thiết tín hiệu mượt trên đồ thị (VI.1) có ích trên dữ liệu giả lập.
2. **Khi có outlier lớn,** Huber–Laplacian là phương pháp tốt nhất, và lợi thế rõ, ổn định qua mọi seed. Nguyên nhân là ảnh hưởng của mỗi outlier bị chặn bởi $\delta/(\lambda d_i)$ và không lan sang láng giềng.
3. **Khi không có outlier,** trung bình láng giềng tốt hơn Huber–Laplacian khoảng 3%, và L2 tốt hơn Huber khoảng 1,5%. Đây là giới hạn của thành phần làm mượt $x^\top Lx$ (mục 8), không phải lỗi chọn tham số.
4. **Đề xuất của TV5:** giữ Huber–Laplacian làm mô hình nộp, vì nó không bao giờ kém phương pháp tốt nhất quá 9,2% trên mọi kịch bản, trong khi các đối chứng có thể kém trên 70% khi gặp outlier. Báo cáo cần nói rõ rằng trên dữ liệu giống y thật, trung bình láng giềng nhỉnh hơn khoảng 3%. Theo TV4, trên y thật không có đỉnh nào lệch quá 3σ̂, nên không có bằng chứng về outlier lớn. Chính vì vậy, việc có đổi mô hình hay không (ví dụ thử $x^\top L^2x$) là quyết định chung của nhóm, không nên quyết dựa riêng vào bảng này.

---

## Phần B — Bàn giao

| File trong `comparison/out/` | Nội dung | Dùng bởi |
| --- | --- | --- |
| `summary.csv` | RMSE trung bình, ĐLC, trung vị, KTC 95%, sai số lớn nhất trung bình; theo bank và phương pháp, kèm tham số | TV7 (bảng mục 4, 6) |
| `paired_vs_huber.csv` | So sánh ghép cặp Huber với từng đối chứng | TV7 |
| `scenarios.csv` | RMSE theo kiểu tín hiệu, số outlier, mức nhiễu | TV7 (mục 5, 6) |
| `stress_grid.csv`, `stress_regret.csv` | Phương pháp tốt nhất ở từng ô; mức kém hơn phương pháp tốt nhất | TV7 (mục 6) |
| `node_groups.csv` | RMSE theo nhóm đỉnh | TV6 (nhận xét về phần dư) |
| `bias_variance.csv`, `frequency_response.csv`, `oracle.csv` | Chẩn đoán ở mục 8 | TV6, TV7 |
| `seeds.csv` | RMSE trung bình theo từng seed | TV7 (mục 9) |
| `per_case_rmse.csv` | RMSE của từng case, từng phương pháp, trên hai bank của TV4 | kiểm tra lại |
| `comparison.png` | Hình ở mục 6 | báo cáo |

**Chạy lại:**

```bash
python comparison/compare_methods.py                       # chỉ dùng file TV4 bàn giao, khoảng 20 giây
python comparison/compare_methods.py --no-oracle           # bỏ chẩn đoán oracle (mục 8), khoảng 1 giây
python comparison/compare_methods.py --cases <đường dẫn>/public_cases.json --mssv <MSSV_DAI_DIEN>   # thêm mục 9, khoảng 35 giây
```

- Script cần `numpy`, `networkx`, `matplotlib`, và dùng các file của TV4 trong `simulation/out/`: `chosen_params.json`, `test_bank_<case>.npz`, `stress_bank_<case>.npz`, `rmse_table.csv`.
- Các phương pháp đối chứng được gọi thẳng từ `simulation/simulate.py`, và Huber–Laplacian từ `optimization/huber_laplacian_irls.py`. Không có bản sao code nào có thể lệch nhau.
- Khi TV4 đổi tham số hoặc bank, chỉ cần chạy lại script; mọi bảng ở Phần A sẽ được tạo lại.

**Script tự kiểm tra trước khi in kết quả**, và trả mã lỗi khác 0 nếu có kiểm tra không đạt:

1. RMSE trung bình khớp `simulation/out/rmse_table.csv` của TV4 đến 4 chữ số thập phân, cho cả 5 phương pháp và cả 2 bank.
2. Trung bình láng giềng đúng bằng một bước Jacobi cho $(I+L)x=y$.
3. Huber–IRLS hội tụ ở mọi case, và mỗi nghiệm có ít nhất 18 đỉnh với $\lvert r_i\rvert<\delta$, nên nghiệm duy nhất (VI.3, mục 5).
4. Mọi $\hat x$ hữu hạn và đúng kích thước.
5. Ví dụ README cho đúng nghiệm $(544, 551, 561, 553, 536)/26$.
6. Đẳng thức ảnh hưởng bị chặn ở mục 7 đúng trên mọi đỉnh bị cắt.

Khi chạy với `--cases`, script còn kiểm tra rằng bank sinh lại từ seed 2027 và 2028 khớp với file `.npz` của TV4, sai khác không quá $10^{-9}$. Trên cùng máy và cùng phiên bản numpy, sai khác bằng 0; trên máy khác có thể lệch cỡ $10^{-13}$ do làm tròn số thực, và mọi bảng kết quả vẫn giữ nguyên.

**Lưu ý cho TV6.** Hình ở đây so sánh các phương pháp, không thay cho hình $y$, $\hat x$ và phần dư trên đồ thị mà TV6 phụ trách. Mục 7 cho sẵn lý do nên dùng chung thang màu khi vẽ $y$ và $\hat x$: nghiệm Huber kéo đỉnh bất thường về gần láng giềng, nhưng vẫn lệch về phía số đo một khoảng $\delta/(\lambda d_i)$.

---

## Phần C — Giới hạn

- RMSE ở đây là trên dữ liệu giả lập, **không phải điểm trên đề thật**. Thứ hạng giữa các phương pháp phụ thuộc vào ba kiểu tín hiệu và các khoảng rút của TV4. Cụ thể, 90% năng lượng tín hiệu nằm ở tần số thấp là do cách sinh tín hiệu.
- Chỉ có một đồ thị (bộ đề `20260084`). Hệ số khuếch đại ở mục 8 phụ thuộc vào bậc của các đỉnh, nên với đồ thị khác, trung bình láng giềng có thể không còn lợi thế.
- Bank báo cáo chỉ có 48 case có outlier, trong đó 20 case có từ 2 outlier, nên KTC của các nhóm này rộng. Bank thử độ bền cố ý dùng outlier lớn (4–10σ), nặng hơn những gì quan sát được trên y thật.
- Trung bình và trung vị láng giềng được dùng đúng như định nghĩa, không chỉnh tham số. Một biến thể có tham số, ví dụ trọng số riêng cho chính đỉnh, có thể còn tốt hơn. TV5 không dò thêm để giữ đúng định nghĩa đã thống nhất.
- Phân tích bias và phương sai dùng σ và $x^{\mathrm{true}}$ thật, nên chỉ làm được trên dữ liệu giả lập. Hệ số khuếch đại của trung bình láng giềng là giá trị xấp xỉ vì ma trận của nó không đối xứng.
- Kiểm định dấu chỉ xét dấu của hiệu, nên thận trọng hơn so với KTC bootstrap của hiệu trung bình. Hai cách có thể cho kết luận khác nhau, như ở cặp Huber và trung bình láng giềng trên bank báo cáo; mục 4 nêu cả hai.
