# Direction 1 Pilot trên Colab

Chọn GPU trong **Runtime → Change runtime type** rồi chạy 5 cell dưới đây trong notebook hiện có.

## Cell 1 · Mount Drive và lấy code

```python
from pathlib import Path
import subprocess
import sys
from google.colab import drive

drive.mount("/content/drive")

REPO = Path("/content/ttc-direction1")
DRIVE = Path("/content/drive/MyDrive/TTC_STGCNN_IJCAI2027")
ETH = Path("/content/ttc-pilot-eth")
BRANCH = "pilot-direction1"

def run(*command, cwd=None):
    subprocess.run([str(arg) for arg in command], check=True, cwd=cwd)

def pilot(script, *args):
    run(sys.executable, "-u", REPO / "colab/pilot" / script, *args, cwd=REPO)

if not REPO.exists():
    run("git", "clone", "--depth", "1", "--branch", BRANCH,
        "https://github.com/Thanh-2312/TTC-STGCNN.git", REPO)
else:
    run("git", "fetch", "--depth", "1", "origin", BRANCH, cwd=REPO)
    run("git", "checkout", "--detach", "FETCH_HEAD", cwd=REPO)

run("nvidia-smi")
```

## Cell 2 · Cài phụ thuộc, tải weight và dữ liệu

```python
run(sys.executable, "-m", "pip", "install", "-q", "einops", "easydict", "python-box")
pilot("setup_pilot.py", "--cache", DRIVE / "pilot_weights", "--eth-root", ETH)
```

Setup ghi cache vào Drive và chép checkpoint sang ổ local của Colab để chạy. Nguồn gồm checkpoint công bố của [Resonance](https://github.com/cocoon2wong/Project-Monandaeg/tree/42d88ba95e45f441f72318d673c5effd5ef356ec), [MART](https://github.com/gist-ailab/MART/tree/fa043648aad41f12f9c15109d53679fcb0113e60/checkpoints) và [MoFlow](https://huggingface.co/fyxfelixfu/moflow/tree/3ac8fbcce015b17e6bb8a5a983e5cd8ced13eace/eth_ucy). MoFlow dùng các giá trị chuẩn hóa đo từ train split chính thức.

## Cell 3 · Smoke test trên Zara1

```python
pilot("pilot_direction1.py", "--eth-root", ETH, "--out", "/content/ttc-pilot-smoke",
      "--splits", "zara1", "--max-scenes", "12", "--resume")
```

## Cell 4 · Pilot đầy đủ trên 5 split

```python
OUT = DRIVE / "pilot_results"
pilot("pilot_direction1.py", "--eth-root", ETH, "--out", OUT, "--resume")
```

Nếu runtime ngắt, chạy lại cell 1, 2 và 4. Pilot tiếp tục sau nhóm model/split đã hoàn tất. Nếu đổi commit hoặc tham số, chọn thư mục `OUT` mới.

Để bổ sung checkpoint retrain seed 0, đặt thư mục `sota2025_retrain` lên Drive, giữ cấu trúc `.../out/<split>_<model>_<mode>_s0/val_best.pt`. Đổi `OUT` thành `DRIVE / "pilot_results_retrained"` và thêm hai đối số `"--retrained-root", DRIVE / "sota2025_retrain"` vào lệnh cell 4. Bộ checkpoint này gồm MART và Resonance với raw, rad3, cone.

## Cell 5 · Xem bảng và tải ZIP

```python
from IPython.display import Markdown, display
from google.colab import files
from zipfile import ZipFile, ZIP_DEFLATED

report = OUT / "pilot_results.md"
display(Markdown(report.read_text(encoding="utf-8")))

archive = OUT / "pilot_results.zip"
with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
    for name in ("pilot_results.json", "pilot_results.md"):
        z.write(OUT / name, arcname=name)
files.download(str(archive))
```

## Cách đọc kết quả

- Part A dùng một agent mục tiêu được chọn bằng seed cố định trong mỗi window. Mọi clean/corrupted pair được so với cùng GT. Ghost song song hoặc đứng yên có jitter ở ngoài 6 m. S2 thêm ID-jump vào 1 track × 1 m hoặc 2 track × 3 m, cách agent trên 6 m trước nhiễu. S3 bỏ mọi track đủ điều kiện ngoài 5 m. Chỉ tác động track ngoài kinematic interaction neighborhood của agent mục tiêu trước và sau nhiễu. S2 và S3 báo độ phủ theo từng điều kiện.
- Ngưỡng thăm dò Part A dùng mức tăng lớn nhất trên lưới nhiễu giữa raw MART và raw Resonance, gộp 5 split theo số agent-window. Dưới 5% là NO-GO, từ 5% đến dưới 15% cần thêm bằng chứng, từ 15% là GO và từ 30% là GO mạnh nếu mode cone dưới 5% ở cùng điều kiện và các kiểm tra locality dưới 0,1 mm.
- Part B dùng K=20 dự đoán trên clean. GT-oracle ghép các sample cùng hạng ADE riêng của từng agent. Mốc thăm dò bổ sung là oracle gần GT hơn raw và cách GT tối đa 0,5 điểm phần trăm ở cả hai model tương tác. Báo cáo giữ Col-S của cả sáu cách ghép và khoảng cách theo từng model.
- Resonance dùng giới hạn số agent của checkpoint. Khi scene chạm giới hạn này, một số ghost thêm cuối danh sách có thể nằm ngoài đầu vào thực tế của model.

Mã nguồn kèm theo lấy từ [Resonance/QPID](https://github.com/cocoon2wong/Re/tree/7358b3d4fd3fcf160c18be9425445a67ee8211ee), [MART](https://github.com/gist-ailab/MART/tree/fa043648aad41f12f9c15109d53679fcb0113e60) và [MoFlow](https://github.com/DSL-Lab/MoFlow/tree/f1b89b0e80ce95646214923e271e3c280d305cfa). Các file LICENSE đi kèm nằm trong thư mục từng model.
