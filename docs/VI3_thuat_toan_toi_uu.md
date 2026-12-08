# VI.3. Phương pháp tối ưu — IRLS cho Huber–Laplacian

Tài liệu này là phần **TV2**. Nó gồm ba phần:

- **Phần A** là nội dung Mục VI.3 để dán vào notebook.
- **Phần B** là đặc tả bàn giao để TV3 cài đặt ở Mục VII.
- **Phần C** là kết quả kiểm chứng số.

Ký hiệu dùng chung với [README](../README.md) (Mục VI.1–2). Bài toán cần giải là

$$
\hat{x}=\operatorname*{arg\,min}_{x\in\mathbb R^n}J(x),\qquad
J(x)=\sum_{i=0}^{n-1}\rho_\delta(x_i-y_i)+\frac{\lambda}{2}x^\top Lx,\qquad \lambda,\delta>0.
$$

Code tham chiếu nằm ở `optimization/huber_laplacian_irls.py`, script kiểm chứng ở `optimization/verify_convergence.py`.

Bộ đề của nhóm là **20260084** (MSSV đại diện 2670383; 32 đỉnh, 78 cạnh). Tham số do TV4 chốt là $\lambda\approx0{,}4217$ và $\delta\approx0{,}8592$ (`simulation/out/chosen_params.json`). Kết quả chạy IRLS trên đúng bộ đề và tham số này nằm ở Phần C.

---

## Phần A — Nội dung Mục VI.3

### 1. Tính chất của bài toán

**Gradient.** Đặt $r=x-y$. Định nghĩa hàm ảnh hưởng của Huber là $\psi_\delta(r)=\rho_\delta'(r)=\min\lbrace \delta,\max\lbrace -\delta,r\rbrace\rbrace$, tức là cắt $r$ vào đoạn $[-\delta,\delta]$. Khi đó

$$
\nabla J(x)=\psi_\delta(x-y)+\lambda Lx .
$$

$\psi_\delta$ liên tục và Lipschitz với hằng số 1, nên $\nabla J$ Lipschitz với hằng số $1+\lambda\,\lambda_{\max}(L)$. Hàm $J$ khả vi liên tục nhưng **không khả vi cấp hai** tại các điểm $|r_i|=\delta$.

**Lồi và tồn tại nghiệm.** $\rho_\delta$ lồi và $L$ nửa xác định dương, nên $J$ lồi. Vì $\rho_\delta(r)\ge\delta|r|-\tfrac12\delta^2$, ta có $J(x)\ge\delta\lVert x-y\rVert_1-\tfrac12n\delta^2\to\infty$ khi $\lVert x\rVert\to\infty$. Do đó $J$ có cực tiểu toàn cục. Vì $J$ lồi và khả vi, mọi điểm thỏa $\nabla J(x)=0$ đều là cực tiểu toàn cục.

**Tính duy nhất.** Giả sử $x\ne z$ đều là nghiệm. Khi đó $J$ không đổi trên đoạn nối $x$ và $z$, nên cả hai thành phần của $J$ phải tuyến tính trên đoạn đó.

- Thành phần Laplacian cho $(x-z)^\top L(x-z)=0$. Vì đồ thị liên thông, suy ra $x-z=c\mathbf 1$, tức hai nghiệm chỉ lệch nhau một hằng số.
- Thành phần Huber chỉ tuyến tính dọc hướng $\mathbf 1$ khi **mọi** phần dư đều nằm trong vùng tuyến tính, tức $|r_i|\ge\delta$ với mọi $i$.

Vậy **nếu tại nghiệm có ít nhất một đỉnh với $|\hat r_i|<\delta$ thì nghiệm là duy nhất**. Ngược lại, khi $\delta$ quá nhỏ so với mức nhiễu và gần như mọi phần dư đều bị cắt, tập nghiệm có thể là một đoạn $\hat x+c\mathbf 1$. Mọi điểm trên đoạn đó có cùng giá trị $J$ tối ưu. Phần C cho thấy trường hợp này xảy ra thật khi $\delta=0{,}1$.

### 2. Lựa chọn thuật toán

| Phương pháp | Ưu điểm | Nhược điểm |
| --- | --- | --- |
| Gradient descent, bước $1/(1+\lambda\lambda_{\max}(L))$ | Đơn giản, mỗi bước chỉ nhân ma trận–vector | Phải chọn bước đi; hội tụ chậm khi $\lambda$ lớn (bài toán điều kiện xấu) |
| Newton | Hội tụ nhanh gần nghiệm | Cần đạo hàm cấp hai, mà $J$ không khả vi cấp hai tại $\lvert r_i\rvert=\delta$ |
| **IRLS** (Iteratively Reweighted Least Squares) | Không cần chọn bước; mỗi vòng $J$ chắc chắn giảm; mỗi vòng là một bài toán bình phương tối thiểu có nghiệm đóng | Mỗi vòng phải giải một hệ tuyến tính $n\times n$ |

Nhóm chọn **IRLS**. Với $n=32$, giải hệ tuyến tính gần như tức thời. Mỗi vòng có nghiệm chính xác và có chứng minh hội tụ. Ngoài ra, vòng lặp đầu tiên chính là nghiệm làm mượt L2, nên dễ đối chiếu với các phương pháp so sánh của TV5.

### 3. Thuật toán IRLS

**Trọng số.** Với mỗi phần dư $r$, đặt

$$
\omega_\delta(r)=\frac{\psi_\delta(r)}{r}=\min\Bigl\lbrace 1,\frac{\delta}{|r|}\Bigr\rbrace=\frac{\delta}{\max\lbrace |r|,\delta\rbrace}\in(0,1].
$$

Như vậy $\omega=1$ khi phần dư nhỏ ($|r|\le\delta$), và $\omega$ giảm dần khi phần dư lớn. Dạng $\delta/\max\lbrace |r|,\delta\rbrace$ tránh được phép chia cho 0 khi $r=0$.

**Bổ đề (hàm chặn trên bậc hai).** Với mọi $r$ và $r_0$:

$$
\rho_\delta(r)\le\rho_\delta(r_0)+\tfrac12\,\omega_\delta(r_0)\,(r^2-r_0^2),
$$

và dấu bằng xảy ra khi $r=r_0$.

*Chứng minh.* Đặt $g(s)=\rho_\delta(\sqrt s)$ với $s\ge0$. Khi $s\le\delta^2$ thì $g(s)=s/2$; khi $s>\delta^2$ thì $g(s)=\delta\sqrt s-\delta^2/2$. Đạo hàm $g'(s)=\tfrac12\omega_\delta(\sqrt s)$ không tăng theo $s$, nên $g$ lõm. Một hàm lõm luôn nằm dưới tiếp tuyến của nó: $g(s)\le g(s_0)+g'(s_0)(s-s_0)$. Thay $s=r^2$ và $s_0=r_0^2$ ta được bất đẳng thức cần chứng minh. $\square$

**Bước cập nhật.** Tại vòng $k$, đặt $\Omega_k=\operatorname{diag}\bigl(\omega_\delta(x^{(k)}-y)\bigr)$. Áp dụng bổ đề cho từng đỉnh, ta được hàm chặn trên của $J$:

$$
Q(x\mid x^{(k)})=\tfrac12(x-y)^\top\Omega_k(x-y)+\tfrac{\lambda}{2}x^\top Lx+\text{hằng số},
$$

với $Q(x\mid x^{(k)})\ge J(x)$ mọi $x$ và $Q(x^{(k)}\mid x^{(k)})=J(x^{(k)})$. Vòng tiếp theo lấy điểm cực tiểu của $Q$, tức là nghiệm của hệ

$$
\boxed{(\Omega_k+\lambda L)\,x^{(k+1)}=\Omega_k\,y}
$$

Ma trận $A_k=\Omega_k+\lambda L$ đối xứng xác định dương, vì $A_k\succeq\omega_{\min}I$ với $\omega_{\min}=\min_i\omega_i>0$. Do đó hệ luôn có nghiệm duy nhất.

**Diễn giải.** Viết hệ trên cho từng đỉnh $i$, với $d_i=\sum_jw_{ij}$:

$$
x_i^{(k+1)}=\frac{\omega_i\,y_i+\lambda\sum_jw_{ij}\,x_j^{(k+1)}}{\omega_i+\lambda d_i}.
$$

Mỗi giá trị mới là trung bình có trọng số giữa quan sát $y_i$ và các láng giềng. Đỉnh có phần dư lớn (nghi bất thường) nhận $\omega_i$ nhỏ, nên giá trị của nó chủ yếu được suy ra từ láng giềng thay vì từ số đo $y_i$.

**Thuật toán.**

```text
Đầu vào: L (sắp theo node_id), y, λ > 0, δ > 0, tol = 1e-10, max_iter = 1000
x ← y
lặp k = 1, 2, …, max_iter:
    ω_i ← δ / max(|x_i − y_i|, δ)               với mọi i
    giải (diag(ω) + λL) x_new = ω ⊙ y
    nếu ‖x_new − x‖_∞ ≤ tol · (1 + ‖y‖_∞):  x ← x_new, dừng (đã hội tụ)
    x ← x_new
nếu chạy hết max_iter mà chưa dừng: báo chưa hội tụ
Đầu ra: x̂ = x, lịch sử J và ‖∇J‖_∞, số vòng, cờ hội tụ
```

**Khởi tạo $x^{(0)}=y$.** Khi đó mọi phần dư bằng 0 nên $\Omega_0=I$, và vòng đầu cho $x^{(1)}=(I+\lambda L)^{-1}y$. Đây chính là nghiệm của bài toán làm mượt L2 (Tikhonov), một phương pháp đối chứng của TV5. Các vòng sau giảm dần trọng số của những đỉnh lệch nhiều.

### 4. Chứng minh hội tụ

IRLS ở trên là một thuật toán *majorize–minimize* (MM): mỗi vòng cực tiểu hóa một hàm chặn trên của $J$.

1. **$J$ giảm đơn điệu:** $J(x^{(k+1)})\le Q(x^{(k+1)}\mid x^{(k)})\le Q(x^{(k)}\mid x^{(k)})=J(x^{(k)})$.
2. **Lượng giảm bị chặn dưới.** $Q(\cdot\mid x^{(k)})$ là hàm bậc hai có ma trận Hessian $A_k$, và $x^{(k+1)}$ là điểm cực tiểu của nó. Đặt $\Delta_k=x^{(k+1)}-x^{(k)}$. Khi đó
   $$J(x^{(k)})-J(x^{(k+1)})\ge Q(x^{(k)}\mid x^{(k)})-Q(x^{(k+1)}\mid x^{(k)})=\tfrac12\Delta_k^\top A_k\Delta_k\ge\tfrac12\,\omega_{\min}^{(k)}\lVert\Delta_k\rVert_2^2 .$$
   Vì $J$ giảm, mọi $x^{(k)}$ nằm trong tập mức $\lbrace J\le J(y)\rbrace$, mà tập này bị chặn (do $J$ tiến ra vô cùng khi $\lVert x\rVert\to\infty$). Do đó tồn tại $R$ với $|x_i^{(k)}-y_i|\le R$ mọi $i,k$, suy ra $\omega_{\min}^{(k)}\ge\delta/\max\lbrace R,\delta\rbrace>0$. Vì $J$ bị chặn dưới, tổng các lượng giảm hữu hạn, nên $\lVert\Delta_k\rVert\to0$.
3. **Điểm tụ là nghiệm.** Ánh xạ $T(x)=(\Omega(x)+\lambda L)^{-1}\Omega(x)y$ liên tục. Vì $\lVert\Delta_k\rVert\to0$, mọi điểm tụ $x^\ast$ của dãy thỏa $x^\ast=T(x^\ast)$, tức $\Omega(x^\ast)(x^\ast-y)+\lambda Lx^\ast=0$. Do $\omega_\delta(r)\,r=\psi_\delta(r)$, đẳng thức này chính là $\nabla J(x^\ast)=0$. Vì $J$ lồi, $x^\ast$ là cực tiểu toàn cục.
4. **Kết luận.** Khi nghiệm duy nhất (có ít nhất một $|\hat r_i|<\delta$), toàn bộ dãy hội tụ về $\hat x$. Trong mọi trường hợp, $J(x^{(k)})$ hội tụ về giá trị tối ưu $J^\ast$.

Trong thực nghiệm, tốc độ hội tụ là **tuyến tính**. Ở ví dụ README, giai đoạn cuối mỗi vòng làm $\lVert\nabla J\rVert_\infty$ giảm khoảng 24 lần (Phần C). Thuật toán chậm hơn khi $\delta$ nhỏ, vì khi đó nhiều trọng số $\omega_i$ nhỏ.

### 5. Tiêu chí dừng và kiểm tra nghiệm

- **Dừng** khi $\lVert x^{(k+1)}-x^{(k)}\rVert_\infty\le\text{tol}\cdot(1+\lVert y\rVert_\infty)$ với $\text{tol}=10^{-10}$. Hệ số $1+\lVert y\rVert_\infty$ làm cho tiêu chí không phụ thuộc vào thang đo của $y$.
- **Giới hạn** $\text{max\_iter}=1000$ vòng. Nếu chạm giới hạn mà chưa thỏa điều kiện dừng thì trả về cờ `converged = False`, không âm thầm dùng kết quả đó.
- **Kiểm tra sau khi dừng** (lưu lại để đưa vào báo cáo):
  1. $J(x^{(k)})$ không tăng qua các vòng, cho phép sai số làm tròn của máy;
  2. $\lVert\nabla J(\hat x)\rVert_\infty\approx0$. Vì $J$ lồi, điều này **chứng nhận** $\hat x$ là cực tiểu toàn cục;
  3. có ít nhất một đỉnh với $|\hat x_i-y_i|<\delta$, để chứng nhận nghiệm duy nhất;
  4. $\hat x$ có đúng $n$ giá trị hữu hạn, sắp theo `node_id`.

### 6. Độ phức tạp

Mỗi vòng cần giải một hệ $n\times n$ đối xứng xác định dương. Với ma trận đặc, chi phí là $O(n^3)$; với $n=32$ thì chưa tới 1 ms. Trên đồ thị lớn, $L$ thưa với $O(|E|)$ phần tử khác 0, nên nên dùng phân tích Cholesky thưa hoặc phương pháp gradient liên hợp (CG) có khởi tạo nóng từ vòng trước. Số vòng đo được là 2–212 (Phần C). Toàn bộ 1.200 lần chạy kiểm chứng mất khoảng 10 giây, nên TV4 có thể dò lưới tham số dày.

### 7. Giới hạn và lưu ý

- **$\delta$ quá nhỏ:** thuật toán hội tụ chậm, ma trận $A_k$ điều kiện xấu (số điều kiện không vượt quá $(1+\lambda\lambda_{\max}(L))/\omega_{\min}$), và nghiệm có thể không duy nhất (lệch một hằng số). Khi dò tham số, nên loại các giá trị $\delta$ khiến điều kiện kiểm tra 3 ở mục 5 không thỏa.
- IRLS chỉ bảo đảm tìm đúng cực tiểu của $J$. Độ chính xác khôi phục (RMSE so với tín hiệu thật) phụ thuộc vào việc mô hình có phù hợp với dữ liệu và vào $\lambda,\delta$. Đó là phần việc của TV4 và TV5.
- Đỉnh có $|\hat r_i|>\delta$ chỉ là **đỉnh nghi bất thường** theo mô hình, không phải nhãn outlier thật.

---

## Phần B — Đặc tả bàn giao cho TV3

**Hàm cần cài ở Mục VII:**

```python
x_hat, info = recover_signal(G, y, lam, delta, tol=1e-10, max_iter=1000)
```

| Thành phần | Yêu cầu |
| --- | --- |
| `L` | `W = nx.to_numpy_array(G, nodelist=range(n), weight="weight")` rồi `L = np.diag(W.sum(axis=1)) - W`. Hàng/cột theo `node_id` từ 0 đến n−1. Dùng trọng số gốc, không nhân thêm kernel. Không dùng `nx.laplacian_matrix` vì hàm này cần cài thêm SciPy. |
| Khởi tạo | `x = y.copy()` |
| Trọng số | `omega = delta / np.maximum(np.abs(x - y), delta)` |
| Cập nhật | `x_new = np.linalg.solve(np.diag(omega) + lam * L, omega * y)` |
| Dừng | `np.max(np.abs(x_new - x)) <= tol * (1 + np.max(np.abs(y)))`, tối đa `max_iter` vòng |
| `info` | `n_iter`, `converged`, lịch sử `J` và `‖∇J‖_∞` theo vòng, mặt nạ `clipped` (các đỉnh có $\lvert\hat x_i-y_i\rvert>\delta$) |
| Kiểm tra lỗi đầu vào | `lam > 0`, `delta > 0`, `y` hữu hạn, `len(y) == G.number_of_nodes()` |
| Tham số | Truyền vào hàm, không ghi cứng. Giá trị cuối cùng do TV4 chốt. |

**Bộ test để TV3 đối chiếu.** Lấy ví dụ trong README: `y = [20, 21, 50, 22, 19]`, các cạnh `(0,1), (0,2), (1,2), (1,3), (2,4), (3,4)` đều có trọng số 1, với $\lambda=1$ và $\delta=2$. Kết quả đúng phải là:

- hội tụ sau **10 vòng**;
- $J$ giảm từ $1356{,}5$ xuống $J^\ast=3009/52\approx57{,}865385$;
- $\hat x=(544,\ 551,\ 561,\ 553,\ 536)/26\approx(20{,}923077;\ 21{,}192308;\ 21{,}576923;\ 21{,}269231;\ 20{,}615385)$;
- chỉ đỉnh 2 có $|\hat r|>\delta$: số đo 50 bị kéo về khoảng 21,58.

Ngoài bộ test này, TV3 so kết quả với `optimization/huber_laplacian_irls.py` trên dữ liệu của nhóm. Yêu cầu $\max_i|\hat x_i^{\text{TV3}}-\hat x_i^{\text{ref}}|\le10^{-8}$. Trên bộ đề 20260084 với tham số của TV4, nghiệm trong notebook của TV3 và nghiệm tham chiếu sai khác không quá $5\cdot10^{-11}$, cả hai cùng dừng sau 27 vòng.

**Gợi ý cho TV4.** $\delta$ có cùng đơn vị với $y$. Mỗi lần giải chỉ mất vài mili giây nên có thể dò lưới dày. Sau mỗi lần giải, ghi lại `converged` và số đỉnh có $|\hat r_i|<\delta$ (phải ít nhất là 1).

---

## Phần C — Kiểm chứng số

Chạy lại các kết quả dưới đây bằng:

```bash
python optimization/verify_convergence.py                                    # ví dụ README
python optimization/verify_convergence.py --cases <đường dẫn>/public_cases.json --mssv <MSSV_DAI_DIEN> --lam 1 --delta 1
python optimization/verify_convergence.py --cases <đường dẫn>/public_cases.json --all
python optimization/verify_convergence.py --cases notebooks/public_cases.json --params simulation/out/chosen_params.json   # bộ đề của nhóm
```

Script so nghiệm IRLS với một **nghiệm tham chiếu tính độc lập**. Nghiệm tham chiếu được tìm bằng gradient tăng tốc (Nesterov, có khởi động lại khi cần), rồi chính xác hóa bằng cách giải trực tiếp điều kiện tối ưu $\psi_\delta(x-y)+\lambda Lx=0$. Điều kiện này tuyến tính từng khúc, nên khi đã biết những đỉnh nào bị cắt thì chỉ cần giải một hệ tuyến tính. Script cũng kiểm tra $J$ giảm đơn điệu, $\lVert\nabla J\rVert_\infty\approx0$, và vòng đầu trùng với nghiệm Tikhonov.

**Ví dụ README** ($\lambda=1$, $\delta=2$):

| $k$ | $J(x^{(k)})$ | $\lVert\nabla J\rVert_\infty$ |
| ---: | ---: | ---: |
| 0 | 1356,500000 | 9,0·10¹ |
| 1 (Tikhonov) | 121,895000 | 1,6·10¹ |
| 2 | 61,399069 | 1,1 |
| 3 | 58,100848 | 7,3·10⁻¹ |
| 4 | 57,866813 | 6,1·10⁻² |
| 5 | 57,865386 | 2,0·10⁻³ |
| 6 | 57,865385 | 8,2·10⁻⁵ |
| 8 | 57,865385 | 1,4·10⁻⁷ |
| 10 | 57,865385 | 2,3·10⁻¹⁰ |

Sai khác so với nghiệm tham chiếu là $1{,}4\cdot10^{-10}$.

**Bộ đề của nhóm (20260084), tham số của TV4** ($\lambda\approx0{,}4217$, $\delta\approx0{,}8592$):

| $k$ | $J(x^{(k)})$ | $\lVert\nabla J\rVert_\infty$ |
| ---: | ---: | ---: |
| 0 | 30,163973 | 3,9 |
| 1 (Tikhonov) | 11,068883 | 6,4·10⁻¹ |
| 2 | 10,774837 | 2,0·10⁻¹ |
| 3 | 10,743364 | 5,6·10⁻² |
| 5 | 10,740098 | 5,3·10⁻³ |
| 10 | 10,740029 | 2,1·10⁻⁴ |
| 15 | 10,740028 | 7,3·10⁻⁶ |
| 20 | 10,740028 | 2,5·10⁻⁷ |
| 27 | 10,740028 | 2,2·10⁻⁹ |

- Hội tụ sau 27 vòng, $J$ giảm đơn điệu. Sai khác so với nghiệm tham chiếu độc lập là $2{,}4\cdot10^{-9}$, chênh lệch $J$ là $4\cdot10^{-14}$.
- Có 26/32 đỉnh với $|\hat r_i|<\delta$, nên nghiệm được chứng nhận là duy nhất (mục A.1).
- 6 đỉnh có $|\hat r_i|>\delta$: 1, 4, 10, 15, 23, 31. Phần dư $\hat x_i-y_i$ lần lượt là $+0{,}93$; $-0{,}88$; $+1{,}61$; $-1{,}02$; $-1{,}74$; $+2{,}02$. Đây là các đỉnh nghi bất thường theo mô hình, không phải nhãn outlier thật.
- Nếu dùng nhầm tham số cho một MSSV khác bộ đề (ví dụ 2670304 → 20260005), script báo lỗi và dừng.

**Toàn bộ 100 bộ đề trong `public_cases.json`, lưới $\lambda\in\lbrace 0{,}1;1;10\rbrace$ và $\delta\in\lbrace 0{,}1;0{,}5;1;2\rbrace$, tổng cộng 1.200 lần chạy.** Lưới này chỉ để kiểm tra thuật toán, không phải bộ tham số được chọn.

| $\lambda$ | $\delta$ | Số vòng (trung vị) | Số vòng (lớn nhất) | $\max\lVert\nabla J\rVert_\infty$ | Sai khác so với tham chiếu* | Nghiệm không duy nhất |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0,1 | 0,1 | 72 | 212 | 2,4·10⁻⁹ | 3,0·10⁻⁸ | 0 |
| 0,1 | 0,5 | 38 | 70 | 2,1·10⁻⁹ | 8,4·10⁻⁹ | 0 |
| 0,1 | 1 | 2 | 47 | 1,8·10⁻⁹ | 4,3·10⁻⁹ | 0 |
| 0,1 | 2 | 2 | 2 | 1,8·10⁻¹⁴ | 0 | 0 |
| 1 | 0,1 | 50 | 180 | 2,4·10⁻⁹ | 2,0·10⁻⁸ | 5 |
| 1 | 0,5 | 26 | 100 | 2,1·10⁻⁹ | 1,2·10⁻⁸ | 0 |
| 1 | 1 | 18 | 29 | 2,0·10⁻⁹ | 1,8·10⁻⁹ | 0 |
| 1 | 2 | 2 | 19 | 2,3·10⁻⁹ | 9,9·10⁻¹⁰ | 0 |
| 10 | 0,1 | 44 | 117 | 2,4·10⁻⁹ | 9,2·10⁻⁹ | 21 |
| 10 | 0,5 | 28 | 79 | 2,5·10⁻⁹ | 8,9·10⁻⁹ | 0 |
| 10 | 1 | 17 | 40 | 2,3·10⁻⁹ | 3,6·10⁻⁹ | 0 |
| 10 | 2 | 10 | 14 | 2,1·10⁻⁹ | 6,8·10⁻¹⁰ | 0 |

\* Chỉ tính trên các lần chạy có nghiệm duy nhất được chứng nhận.

**Nhận xét.**

- Cả 1.200 lần chạy đều hội tụ, $J$ giảm đơn điệu, và $\lVert\nabla J(\hat x)\rVert_\infty\le2{,}5\cdot10^{-9}$.
- Chênh lệch $J$ so với nghiệm tham chiếu không quá $1{,}6\cdot10^{-11}$.
- Có 26 lần chạy, tất cả đều với $\delta=0{,}1$, mà nghiệm không duy nhất: nghiệm IRLS và nghiệm tham chiếu lệch nhau đúng một hằng số nhưng cho cùng $J^\ast$. Điều này khớp với phân tích ở mục A.1 và là lý do nên tránh $\delta$ quá nhỏ.
- Khi $\delta=2$ và $\lambda$ nhỏ, mọi phần dư của nghiệm Tikhonov đã nằm trong vùng bình phương, nên IRLS dừng sau 2 vòng.
