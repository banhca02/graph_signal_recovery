# Graph Signal Recovery — Mô hình toán và bàn giao nhóm

> **Bộ đề của nhóm: MSSV đại diện `2670383` → mã đề `20260084`.** Mọi phần đều dùng bộ đề này (xem [Bộ đề của nhóm](#bộ-đề-của-nhóm)). Kết quả kiểm tra tổng thể trước khi bàn giao TV6 nằm ở [docs/KIEM_TRA_TRUOC_TV6.md](docs/KIEM_TRA_TRUOC_TV6.md).

README này trình bày phần **TV1 (Mục VI.1–2)** và thống nhất đầu vào, đầu ra cho TV2–TV7. Mô hình nhóm đề xuất là **Huber Loss + Graph Laplacian Regularization**. Thuật toán tối ưu (IRLS) được trình bày ở [Mục VI.3](docs/VI3_thuat_toan_toi_uu.md); bộ đề, tham số và kết quả của nhóm được tóm tắt ở [Bộ đề của nhóm](#bộ-đề-của-nhóm).

## Bắt đầu từ đâu?

1. Mở `notebooks/Student_Graph_Signal_Assignment_MSSV_MODULO.ipynb`. File `public_cases.json` đã nằm cùng thư mục với notebook.
2. Ở **Mục III**, điền MSSV dưới dạng chuỗi để giữ số 0 đầu nếu có. Phần tử đầu tiên là MSSV đại diện. Cả nhóm dùng cùng một MSSV đại diện để làm việc trên cùng bộ dữ liệu: **2670383**.
3. Chạy **Mục IV–V** để lấy và xem đồ thị `G`, tín hiệu quan sát `y` và tọa độ `positions`. Tín hiệu thật của đề do giảng viên giữ kín; chỉ tính được RMSE khi có tín hiệu thật, chẳng hạn trên dữ liệu giả lập của nhóm.

## Bộ đề của nhóm

Mọi phần từ TV1 đến TV7 dùng chung bộ đề dưới đây.

| Mục | Giá trị |
| --- | --- |
| MSSV đại diện | `2670383`, phần tử đầu tiên của `NHOM_MSSV` |
| Bộ đề | `20260084`: 2670383 chia 100 dư 83, ứng với mã thứ 84 khi xếp 100 mã đề tăng dần |
| Đồ thị | 32 đỉnh, 78 cạnh, liên thông; trọng số cạnh từ 0,520 đến 1,000 |
| Quan sát `y` | Từ 16,77 đến 24,17, trung bình 20,77 |
| Tham số (TV4) | $\lambda\approx0{,}4217$, $\delta=0{,}75\,\hat\sigma\approx0{,}8592$ với $\hat\sigma\approx1{,}1456$, lưu ở `simulation/out/chosen_params.json` |
| Nghiệm (TV3) | IRLS hội tụ sau 27 vòng; 6 đỉnh nghi bất thường: 1, 4, 10, 15, 23, 31; kết quả ở `notebooks/submission_2670383.csv` |

Nếu đổi MSSV đại diện thì bộ đề đổi theo, và phải chạy lại theo thứ tự TV4 → TV3 → TV5. Kiểm tra nhanh thuật toán trên đúng bộ đề và tham số này:

```bash
python optimization/verify_convergence.py --cases notebooks/public_cases.json --params simulation/out/chosen_params.json
```

## VI.1. Giả thiết và ký hiệu

Mạng cảm biến là đồ thị vô hướng, liên thông, có trọng số $G=(V,E,W)$. Mỗi đỉnh là một cảm biến. Nhóm cần ước lượng một giá trị tín hiệu thật cho mỗi đỉnh từ số đo có nhiễu. Với bộ đề 20260084 của nhóm, $n=32$, $\lvert E\rvert=78$ và `node_id` chạy từ `0` đến `31`.

- **Tín hiệu mượt trên đồ thị:** Các đỉnh nối với nhau bằng cạnh có trọng số lớn có xu hướng mang giá trị thật gần nhau, nhưng không bắt buộc bằng nhau.
- **Nhiễu đo lường:** Phần lớn quan sát chỉ sai lệch nhỏ so với tín hiệu thật; nghiệm vẫn cần bám sát các quan sát đáng tin cậy.
- **Outlier:** Một số ít đỉnh có thể có sai số lớn. Không giả định biết trước vị trí các đỉnh đó và không để các số đo này chi phối nghiệm.

Mô hình quan sát:

```math
y_i=x_i^{\mathrm{true}}+\epsilon_i+o_i,\qquad i=0,\ldots,n-1.
```

| Ký hiệu | Ý nghĩa |
| --- | --- |
| $V,E,n$ | Tập đỉnh, tập cạnh vô hướng và số đỉnh. |
| $p_i=(a_i,b_i)$ | Tọa độ hai chiều của đỉnh $i$. |
| $w_{ij},W$ | Trọng số cạnh và ma trận trọng số đối xứng. |
| $D,L$ | Ma trận bậc có trọng số và ma trận Laplacian. |
| $y,x^{\mathrm{true}}$ | Tín hiệu quan sát và tín hiệu thật (giảng viên giữ kín). |
| $x,\hat{x}$ | Vector cần tối ưu và nghiệm khôi phục (`x_hat`). |
| $\epsilon_i,o_i,r_i$ | Nhiễu thường, sai số bất thường và phần dư $r_i=x_i-y_i$. Giả định $o_i$ khác 0 tại một số ít đỉnh. |
| $\lambda,\delta$ | Hệ số làm mượt và ngưỡng chuyển tiếp Huber. |

## VI.2. Hàm mục tiêu đề xuất

### 1. Dùng trực tiếp trọng số cạnh được cấp

Trong `public_cases.json`, nếu đặt $d_{ij}=\lVert p_i-p_j\rVert_2$, công thức sau tái tạo trọng số cạnh của các bộ dữ liệu, kể cả bộ đề 20260084 của nhóm:

```math
w_{ij}=\exp\!\left(-\frac{d_{ij}^2}{2(0.27)^2}\right)
=\exp\!\left(-\frac{d_{ij}^2}{0.1458}\right),\qquad \lbrace i,j\rbrace\in E.
```

Kiểm tra trên 100 bộ dữ liệu cho thấy **7.945/7.945 cạnh** khớp sau khi làm tròn đến 6 chữ số thập phân; riêng bộ đề 20260084 là 78/78 cạnh, sai lệch lớn nhất $4{,}8\cdot10^{-7}$. Đây là quan sát thực nghiệm, không phải công thức giảng viên công bố. Khi dữ liệu thay đổi, cần kiểm tra lại nếu muốn đưa ra nhận định về công thức sinh trọng số. Trong code khôi phục, luôn dùng trọng số được cấp, không nhân thêm Gaussian kernel. Giá trị `0.27` không phải tham số cần dò của mô hình.

### 2. Bám sát dữ liệu bằng Huber Loss

Với $r=x_i-y_i$ và $\delta>0$:

```math
\rho_\delta(r)=
\begin{cases}
\tfrac{1}{2}r^2, & \lvert r\rvert\le\delta,\\
\delta\left(\lvert r\rvert-\tfrac{1}{2}\delta\right), & \lvert r\rvert>\delta.
\end{cases}
```

Huber phạt theo bình phương khi phần dư nhỏ và theo tuyến tính khi phần dư lớn, nên số đo bất thường có ít ảnh hưởng hơn so với khi dùng bình phương sai số. Vượt ngưỡng $\delta$ không đồng nghĩa với việc đỉnh đó chắc chắn là outlier. Nếu chỉ tối thiểu hóa tổng Huber $\sum_i\rho_\delta(x_i-y_i)$, nghiệm là $x=y$, tức chưa khử nhiễu.

### 3. Làm mượt bằng Laplacian đồ thị

Đặt $W_{ij}=w_{ij}$ nếu có cạnh nối và bằng 0 nếu không có cạnh. Đặt $D_{ii}=\sum_jW_{ij}$, với $D$ là ma trận đường chéo, và $L=D-W$. Vì đồ thị vô hướng có trọng số không âm, $L$ đối xứng và nửa xác định dương. Khi **mỗi cạnh vô hướng được đếm đúng một lần**:

```math
x^\top Lx=\tfrac{1}{2}\sum_{i,j}W_{ij}(x_i-x_j)^2
=\sum_{\lbrace i,j\rbrace\in E}w_{ij}(x_i-x_j)^2.
```

Thành phần làm mượt là $R(x,G)=\tfrac12x^\top Lx$. Với cùng độ chênh lệch tín hiệu, cạnh có trọng số lớn bị phạt nhiều hơn.

### 4. Hàm mục tiêu đầy đủ

```math
J(\hat{x})=\min_{x\in\mathbb{R}^n}J(x),\qquad
J(x)=\sum_{i=0}^{n-1}\rho_\delta(x_i-y_i)+\frac{\lambda}{2}x^\top Lx.
```

Tương đương, thành phần thứ hai là $`\tfrac{\lambda}{2}\sum_{\lbrace i,j\rbrace\in E}w_{ij}(x_i-x_j)^2`$. Hàm mục tiêu lồi và khả vi với $\lambda,\delta>0$.

| Thành phần | Vai trò |
| --- | --- |
| Huber Loss | Giữ nghiệm gần các quan sát đáng tin cậy và hạn chế ảnh hưởng của phần dư lớn. |
| Graph Laplacian | Khuyến khích các đỉnh nối mạnh có tín hiệu gần nhau. |
| $\lambda>0$ | Càng lớn thì càng làm mượt, nhưng có thể làm mất biến thiên thật. |
| $\delta>0$ | Càng nhỏ thì Huber chuyển sang vùng tuyến tính càng sớm; càng lớn thì vùng phạt bình phương càng rộng. |

### 5. Ví dụ kiểm tra cách tính loss

Xét `y = [20, 21, 50, 22, 19]` và các cạnh `(0,1), (0,2), (1,2), (1,3), (2,4), (3,4)`, tất cả có trọng số 1. Đặt $\lambda=1$, $\delta=2$. Giữ các đỉnh khác bằng quan sát và chỉ thay đổi $x_2$. Ba láng giềng của đỉnh 2 có tín hiệu 20, 21 và 19.

| Thành phần thay đổi theo $x_2$ | Giữ $x_2=50$ | Thử $x_2=20$ |
| --- | ---: | ---: |
| Huber tại đỉnh 2 | 0 | 58 |
| Làm mượt trên 3 cạnh kề | 1351 | 1 |
| Tổng phần thay đổi | 1351 | 59 |
| Tổng loss toàn đồ thị | 1356,5 | 64,5 |

Ví dụ, khi $x_2=20$, phần dư bằng $-30$ nên Huber là $2(30-1)=58$, còn phần làm mượt là $\tfrac12(0^2+1^2+1^2)=1$. Trong hai phương án này, mô hình ưu tiên $x_2=20$. Đây chỉ là ví dụ tính loss, không phải nghiệm tối ưu toàn đồ thị hay bộ tham số được chọn.

## VI.3. Phương pháp tối ưu

$J(x)$ được cực tiểu hóa bằng **IRLS** (Iteratively Reweighted Least Squares). Khởi tạo $x^{(0)}=y$; ở mỗi vòng, tính trọng số và giải hệ:

```math
\begin{aligned}
\omega_i &= \frac{\delta}{\max\lbrace \lvert x_i-y_i\rvert,\delta\rbrace},\\
(\Omega_k+\lambda L)x^{(k+1)} &= \Omega_k y.
\end{aligned}
```

Chứng minh hội tụ, tiêu chí dừng, độ phức tạp, giới hạn và đặc tả cho TV3 nằm trong [docs/VI3_thuat_toan_toi_uu.md](docs/VI3_thuat_toan_toi_uu.md). Bộ giải tham chiếu và script kiểm chứng nằm trong `optimization/`:

```bash
python optimization/verify_convergence.py --cases <đường dẫn>/public_cases.json --mssv <MSSV_DAI_DIEN>
```

## VI.4. Chọn tham số

λ và δ được chọn bằng dữ liệu giả lập trên chính đồ thị của bộ đề 20260084, vì không có tín hiệu thật để tính RMSE. Kết quả: $\lambda=0{,}4217$, $\delta=0{,}75\,\hat\sigma=0{,}8592$, lưu trong `simulation/out/chosen_params.json`, và notebook đọc thẳng từ file này. Cách giả lập, bảng dò và giới hạn nằm trong [docs/VI4_chon_tham_so.md](docs/VI4_chon_tham_so.md):

```bash
python simulation/simulate.py --cases notebooks/public_cases.json --mssv 2670383
```

## VI.5. So sánh phương pháp

Trên dữ liệu giả lập giữ riêng của TV4, nhóm so sánh y thô, trung bình láng giềng, trung vị láng giềng (bổ sung), làm mượt L2 và Huber–Laplacian. Tham số của L2 và Huber–Laplacian được chọn trên một bank khác. Kết quả chính: khi có outlier lớn, Huber–Laplacian tốt nhất (thấp hơn khoảng 20% RMSE so với L2 và trung bình láng giềng). Khi không có outlier, trung bình láng giềng tốt hơn Huber–Laplacian khoảng 3%. Đây là RMSE giả lập, không phải RMSE trên đề thật. Quy tắc, tham số, bảng theo kịch bản và theo seed, cùng phần phân tích nằm trong [docs/VI5_so_sanh_phuong_phap.md](docs/VI5_so_sanh_phuong_phap.md):

```bash
python comparison/compare_methods.py --cases <đường dẫn>/public_cases.json --mssv <MSSV_DAI_DIEN>
```

## Bàn giao TV2–TV7

| Thành viên | Việc cần làm | Đầu ra bàn giao |
| --- | --- | --- |
| **TV2 — Tối ưu** | Chọn thuật toán (ví dụ IRLS hoặc gradient) đúng với $J(x)$ ở trên. Mô tả khởi tạo, các bước cập nhật, điều kiện và lý do hội tụ, tiêu chí dừng và giới hạn số vòng lặp. | Nội dung Mục VI.3 và đặc tả đủ để TV3 cài đặt. |
| **TV3 — Code lời giải** | Cài thuật toán ở Mục VII. Dùng trọng số gốc và sắp hàng/cột của $L$ theo `node_id`. Không ghi cứng tham số minh họa. | Hàm nhận `G`, `y`, `lam`, `delta`; trả `x_hat` có một giá trị hữu hạn cho mỗi đỉnh theo thứ tự của `y`. Lưu lịch sử loss hoặc thông tin dừng nếu dùng để kiểm tra. |
| **TV4 — Chọn tham số** | Tạo tín hiệu thật giả lập trên chính đồ thị nhóm, thêm nhiễu và outlier, lưu seed và mô tả kịch bản. Dò $\lambda,\delta$ theo RMSE giả lập; giữ các seed/kịch bản đánh giá riêng với các seed/kịch bản dùng để dò tham số. | Bảng dò, cặp tham số được chọn và lý do chọn; chuyển bộ đánh giá riêng cho TV5. |
| **TV5 — So sánh** | So sánh `y` thô, trung bình láng giềng, làm mượt L2 và mô hình Huber–Laplacian trên cùng dữ liệu giả lập của TV4. Ghi quy tắc và tham số của từng phương pháp. | Bảng RMSE theo kịch bản hoặc seed và nhận xét. Không gọi đây là RMSE trên đề thật. |
| **TV6 — Trực quan hóa** | Vẽ `y` và `x_hat` với cùng thang màu khi so sánh trên đồ thị; vẽ phần dư `x_hat - y`. Nếu đánh dấu đỉnh có phần dư vượt ngưỡng, gọi đó là đỉnh nghi bất thường, không phải nhãn thật. | Hình, nhận xét và giới hạn ở ý 4 của Mục VI trong notebook (xem bảng bên dưới), chẳng hạn khả năng làm mượt quá mức tại các vùng có biến thiên thật. Đầu vào và các con số để đối chiếu nằm ở [docs/KIEM_TRA_TRUOC_TV6.md](docs/KIEM_TRA_TRUOC_TV6.md). |
| **TV7 — Tổng hợp & nộp** | Thu đủ MSSV, ghép các phần vào notebook, chạy lại từ đầu, dùng `save_submission` ở Mục VIII và kiểm tra đầu ra. | Notebook, CSV đúng định dạng và file thuyết minh riêng nếu cần; đóng gói và nộp LMS theo yêu cầu giảng viên. |

**Thứ tự phối hợp:** TV2 chốt đặc tả với TV3; TV4 có thể chuẩn bị mô phỏng song song. Khi TV3 có hàm khôi phục, TV4 dò tham số, TV5 đánh giá trên dữ liệu giữ riêng, TV6 dùng nghiệm cuối để vẽ, và TV7 tích hợp rồi chạy lại notebook.

### Tài liệu trong repo ứng với phần nào của notebook

Số mục VI.3, VI.4, VI.5 trong repo là số tài liệu, không phải số ý trong Mục VI của notebook. Khi ghép notebook, TV7 dán theo bảng sau:

| Phần trong notebook | Nguồn trong repo |
| --- | --- |
| Mục VI, ý 1: giả thiết | README, VI.1 (TV1) |
| Mục VI, ý 2: hàm mục tiêu | README, VI.2 (TV1) |
| Mục VI, ý 3: phương pháp tối ưu, chọn tham số, tiêu chí dừng | `docs/VI3_thuat_toan_toi_uu.md` Phần A (TV2) và `docs/VI4_chon_tham_so.md` Phần A (TV4) |
| Mục VI, ý 4: thực nghiệm, trực quan hóa, giới hạn | `docs/VI5_so_sanh_phuong_phap.md` Phần A (TV5), hình và nhận xét của TV6, các mục giới hạn trong VI.3, VI.4, VI.5 |
| Mục VII: code | Đã có trong `notebooks/Student_Graph_Signal_Assignment_MSSV_MODULO.ipynb` (TV3) |
| Mục VIII: file nộp | `notebooks/submission_2670383.csv` |

### Quy ước kiểm tra trước khi nộp

- `x_hat[i]` và `y[i]` phải cùng chỉ đỉnh `i`. Không thay đầu ra bằng `y` thô; `y` thô chỉ là phương pháp đối chứng.
- CSV tên `submission_<MSSV_DAI_DIEN>.csv`, đúng tiêu đề `representative_mssv,group_mssvs,node_id,x_hat`. Tất cả MSSV nhóm nối bằng `|` trong cột `group_mssvs`; hai cột MSSV lặp lại ở mọi dòng. Không thiếu/trùng đỉnh và không có `NaN` hay `Inf`.
- Notebook trong gói có hậu tố `_MSSV_MODULO`; tên notebook nộp được hướng dẫn trong đề là `Student_Graph_Signal_Assignment.ipynb`. Nộp thêm file thuyết minh nếu notebook chưa trình bày đầy đủ phương pháp.

Nguồn nội bộ: tài liệu Word của TV1, notebook đề bài, `README_for_Students.md` và `public_cases.json`. Mô hình và ví dụ trên là đề xuất của nhóm, không phải lời giải bắt buộc của đề.
