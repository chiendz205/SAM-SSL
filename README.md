DINO to SAM: Self-Supervised Segmentation Pipeline

Pipeline này thực hiện semantic segmentation tự giám sát sử dụng DINO (ViT) để sinh pseudo masks và fine-tune Segment Anything Model (SAM), kèm giao diện Streamlit so sánh kết quả SAM gốc và SAM fine-tuned.

Tổng quan ý tưởng:

- DINO (Self-Supervised ViT) học đặc trưng từ ảnh không cần label.
- Trích xuất ViT features hoặc self-attention để tạo pseudo segmentation masks.
- Sử dụng pseudo masks để fine-tune SAM.
- So sánh kết quả SAM gốc và SAM fine-tuned bằng giao diện Streamlit.

Pipeline tổng quát:

Images
  |
  v
[DINO Self-Supervised Training]
  |
  v
[ViT Features / Attention Maps]
  |
  v
[Pseudo Masks Generation]
  |
  v
[SAM Fine-tuning]
  |
  v
[Streamlit Demo: SAM vs Fine-tuned SAM]

Project Structure
---------------
testSAM/
├── train/                     # Training images (class folders)
│   ├── class1/
│   └── class2/
├── pseudo_masks/              # Masks generated from DINO
├── models/
│   └── sam_vit_b_01ec64.pth   # Pretrained SAM checkpoint
├── assets/                    # Streamlit output images
├── dino_train.py              # PHASE 1: DINO training
├── phase2_generate_masks.py   # PHASE 2: Pseudo mask generation
├── phase3_finetune_sam.py     # PHASE 3: Fine-tune SAM
├── app.py                     # Streamlit demo
├── requirements.txt
├── .gitignore
└── README.md

Installation
------------
1. Tạo môi trường ảo:
   ```
   python -m venv venv
   venv\Scripts\activate        # Windows
   # source venv/bin/activate   # Linux / macOS
   ```
2. Cài đặt các thư viện phụ thuộc:
   ```
   pip install -r requirements.txt
   ```
3. Cài đặt Segment Anything:
   ```
   pip install git+https://github.com/facebookresearch/segment-anything.git
   ```
   mkdir -p models
   ```
   wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth \
     -O models/sam_vit_b_01ec64.pth


Yêu cầu thư viện:
-----------------
- torch
- timm
- opencv-python
- numpy
- scikit-learn
- streamlit
- segment-anything

Hướng dẫn sử dụng
-----------------

PHASE 1: Train DINO (Self-Supervised)
-------------------------------------
```
python dino_train.py
```
Kết quả: thư mục dino_checkpoints/ chứa các file checkpoint.

PHASE 2: Generate Pseudo Masks
------------------------------
```
python phase2_generate_masks.py \
  --dino_checkpoint dino_final.pth \
  --image_dir train \
  --output_dir pseudo_masks \
  --method kmeans \
  --visualize
```
Các phương pháp hỗ trợ: kmeans (mặc định), pca, threshold.

PHASE 3: Fine-tune SAM
----------------------
```
python phase3_finetune_sam.py \
  --sam_checkpoint models/sam_vit_b_01ec64.pth \
  --image_dir train \
  --mask_dir pseudo_masks \
  --num_epochs 10 \
  --batch_size 2 \
  --lr 1e-5
```
Kết quả: file sam_finetuned_best.pth

Chạy giao diện Streamlit để so sánh SAM:
----------------------------------------
```
streamlit run app.py
```

Tính năng giao diện:
- Upload ảnh
- Chạy SAM gốc
- Chạy SAM fine-tuned
- So sánh song song kết quả
- Lưu lịch sử ảnh đã xử lý

Loss Functions
--------------
Fine-tune SAM sử dụng Combined Loss:
- Focal Loss: xử lý mất cân bằng foreground/background
- Dice Loss: tối ưu IoU và shape
- Tổng loss = Focal Loss + Dice Loss

Lưu ý và giới hạn
-----------------
- Fine-tune SAM cần GPU mạnh
- Training trên CPU rất chậm
- Pseudo masks chỉ mang tính chất tham khảo, phù hợp cho domain adaptation hoặc weakly-supervised segmentation
- Pipeline phù hợp cho các bài toán như ảnh y tế, kiểm tra công nghiệp, hoặc segmentation tuỳ chỉnh

Định hướng phát triển
--------------------
- Multi-scale ViT features
- CRF / GrabCut refinement
- Lặp lại DINO → SAM nhiều vòng
- Prompt-aware fine-tuning
- LoRA / Adapter-based SAM tuning

Bản quyền
---------
Dùng cho mục đích nghiên cứu và giáo dục.
Bản quyền gốc của SAM và DINO thuộc về Meta.

Cảm ơn
------
DINO – Facebook Research
Segment Anything – Meta
timm – Ross Wightman