# Kiểm tra tổng thể trước khi bàn giao TV6

Ngày kiểm tra: 08/12/2026, trên `main` tại commit `4067288` (sau khi merge #2 TV4, #5 TV5, #6 TV3, #7 TV1/TV2).

## Bộ đề và MSSV của nhóm

> - **MSSV đại diện: `2670383`** (phần tử đầu tiên của `NHOM_MSSV`)
> - **Mã đề: `20260084`** (2670383 chia 100 dư 83, ứng với mã thứ 84 khi xếp 100 mã đề trong `public_cases.json` tăng dần)

| Mục | Giá trị |
| --- | --- |
| Đồ thị | 32 đỉnh, 78 cạnh, liên thông |
| Tham số (TV4) | $\lambda=0{,}4217$; $\delta=0{,}75\,\hat\sigma=0{,}8592$ với $\hat\sigma=1{,}1456$ (`simulation/out/chosen_params.json`) |
| File nộp | `notebooks/submission_2670383.csv` |
| Danh sách MSSV trong notebook | 2670383, 2670304, 2670293, 2570747, 2570068, 2670302, 2670334 |

Mọi file trong repo đều dùng đúng MSSV và mã đề này: `chosen_params.json`, hai bank `*_20260084.npz`, notebook, file CSV, README và các tài liệu VI.3, VI.4, VI.5. Không còn file hay tài liệu nào nhắc tới 2670304 → 20260005. Nếu đổi MSSV đại diện thì mã đề đổi theo, và phải chạy lại theo thứ tự TV4 → TV3 → TV5.

## Kết quả kiểm tra

| Hạng mục | Cách kiểm tra | Kết quả |
| --- | --- | --- |
| Notebook (TV3) | Chạy lại toàn bộ notebook từ đầu | Chạy hết không lỗi; in đúng `MSSV đại diện: 2670383`, `Mã bộ dữ liệu đã gán: 20260084`, 32 đỉnh, 78 cạnh; 6/6 kiểm tra OK; CSV sinh lại **trùng từng byte** với file trong repo |
| File CSV | Đối chiếu với Mục VIII của đề | Đúng 4 cột `representative_mssv,group_mssvs,node_id,x_hat`; 32 dòng; `node_id` từ 0 đến 31, không thiếu hay trùng; mọi `x_hat` hữu hạn; MSSV đại diện nằm trong danh sách nhóm, không trùng MSSV; `x_hat` khác `y` (lệch lớn nhất 2,02) |
| Nghiệm | So `x_hat` trong CSV với bộ giải tham chiếu của TV2 | Sai khác ≤ 4,3·10⁻¹¹ |
| Thuật toán (TV2) | `verify_convergence.py --params ...` và `--all` | PASS trên bộ đề nhóm (27 vòng, nghiệm duy nhất) và PASS trên 1.200 lần chạy của 100 bộ đề |
| Chọn tham số (TV4) | Chạy lại `simulation/simulate.py` từ đầu | Tham số, bảng RMSE và bảng dò trùng khớp; bank sinh lại lệch ≤ 1,3·10⁻¹³ do khác phiên bản numpy |
| So sánh (TV5) | Chạy lại `comparison/compare_methods.py --cases ... --mssv 2670383` | Mọi bảng trong `comparison/out/` trùng khớp với file trong repo |
| Tài liệu | Kiểm tra liên kết, đường dẫn file, MSSV, mã đề, tham số | Không có liên kết hỏng; các con số λ, δ, σ̂, số vòng, đỉnh nghi bất thường khớp nhau giữa README, VI.3, VI.4, VI.5 và notebook |

## Đã sửa trong lần kiểm tra này

- **TV5:** `compare_methods.py` so bank sinh lại với file của TV4 bằng phép so sánh tuyệt đối (`== 0`), nên trên máy khác báo `[LỖI]` và trả mã lỗi 1 chỉ vì lệch 10⁻¹³ do làm tròn. Đã đổi sang ngưỡng 10⁻⁹ và cập nhật câu tương ứng trong VI.5. Không có kết quả nào thay đổi.
- **README:** ghi MSSV và mã đề ngay đầu file, thêm mục VI.4, và thêm bảng cho biết tài liệu nào trong repo ứng với ý nào của Mục VI trong notebook.

## Đầu vào cho TV6

Chạy notebook tới hết Mục VII là có sẵn các biến sau:

| Biến | Nguồn | Ý nghĩa |
| --- | --- | --- |
| `G`, `y`, `positions` | Mục IV | Đồ thị, quan sát và tọa độ để vẽ |
| `x_hat` | Mục VII | Nghiệm cuối, cùng thứ tự `node_id` với `y` |
| `DELTA`, `LAM` | Mục VII | δ ≈ 0,8592 và λ ≈ 0,4217 |
| `info["clipped"]` | Mục VII | Mặt nạ các đỉnh có $\lvert\hat x_i-y_i\rvert>\delta$ |
| `info["J"]`, `info["grad"]` | Mục VII | Lịch sử hàm mục tiêu và gradient, dùng để vẽ hội tụ |

Các con số chính để đối chiếu hình:

- `y` nằm trong khoảng 16,77 đến 24,17; `x_hat` nằm trong khoảng 18,79 đến 22,75. Độ hiệu chỉnh trung bình bình phương là 0,72.
- 6 đỉnh nghi bất thường:

| Đỉnh | $y_i$ | $\hat x_i$ | $\hat x_i-y_i$ | Giới hạn $\delta/(\lambda d_i)$ |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 19,366 | 20,292 | +0,926 | 0,748 |
| 4 | 22,911 | 22,035 | −0,876 | 0,435 |
| 10 | 19,023 | 20,637 | +1,614 | 0,538 |
| 15 | 22,515 | 21,491 | −1,024 | 0,538 |
| 23 | 24,172 | 22,434 | −1,738 | 0,558 |
| 31 | 16,772 | 18,791 | +2,019 | 0,572 |

Cột cuối là khoảng cách mà nghiệm Huber vẫn còn lệch về phía số đo so với trung bình láng giềng của $\hat x$ (VI.5, mục 7).

**Yêu cầu khi vẽ** (theo bảng bàn giao trong README và VI.5, Phần B):
- vẽ `y` và `x_hat` trên đồ thị với **cùng thang màu**;
- vẽ phần dư `x_hat - y`;
- gọi các đỉnh trên là **đỉnh nghi bất thường**, không gọi là outlier thật;
- hình so sánh phương pháp đã có ở `comparison/out/comparison.png`, không cần vẽ lại.

## Việc còn lại (không phải lỗi)

- **TV6:** phần giải thích Mục VII trong notebook (cell markdown ngay trước code) có nhắc tới "bảng cuối" và "các đồ thị", nhưng cell code chỉ in kết quả. Khi thêm hình, TV6 cập nhật câu này cho khớp.
- **TV7:**
  - Cell Mục VI trong notebook vẫn là phần hướng dẫn mẫu, chưa có nội dung. TV7 dán vào theo bảng ánh xạ trong README.
  - Kiểm tra lại danh sách MSSV thật của nhóm, giữ 2670383 đứng đầu.
  - Đổi tên notebook nộp thành `Student_Graph_Signal_Assignment.ipynb`.
  - Nếu thầy phát lại `public_cases.json` thì chạy lại theo thứ tự TV4 → TV3 → TV5.
