# ==============================================================================
# CHƯƠNG TRÌNH CHUẨN HÓA VÀ VECTOR HÓA ẢNH CUSTOM
# ==============================================================================

import os
import glob
import numpy as np
from tqdm import tqdm
from deepface import DeepFace

# --- 1. CẤU HÌNH ---
INPUT_FOLDER = input("📂 Nhập đường dẫn folder chứa ảnh: ").strip()
LABEL_NAME = input("🏷️  Nhập tên label cho các ảnh này: ").strip()
SAVE_DIR = input("💾 Nhập đường dẫn thư mục lưu kết quả: ").strip()

# Tạo thư mục nếu chưa có
if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)
    print(f"✅ Đã tạo thư mục: {SAVE_DIR}")

# Kiểm tra folder input
if not os.path.exists(INPUT_FOLDER):
    raise ValueError(f"❌ Không tìm thấy folder: {INPUT_FOLDER}")

# --- 2. LẤY DANH SÁCH ẢNH ---
image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.gif']
image_paths = []

for ext in image_extensions:
    image_paths.extend(glob.glob(os.path.join(INPUT_FOLDER, ext)))
    image_paths.extend(glob.glob(os.path.join(INPUT_FOLDER, ext.upper())))

if len(image_paths) == 0:
    raise ValueError(f"❌ Không tìm thấy ảnh nào trong folder: {INPUT_FOLDER}")

print(f"\n📊 Tìm thấy {len(image_paths)} ảnh")

# --- 3. HÀM L2 NORMALIZE ---
def l2_normalize(x):
    """Chuẩn hóa vector theo chuẩn L2"""
    norm = np.linalg.norm(x)
    return x / norm if norm != 0 else x

# --- 4. XỬ LÝ VÀ VECTOR HÓA ---
print("\n🚀 Bắt đầu xử lý ảnh...")
vectors = []
labels = []
failed_images = []

for img_path in tqdm(image_paths, desc="Đang xử lý"):
    try:
        # Sử dụng DeepFace để:
        # 1. Tự động phát hiện khuôn mặt (detector_backend='retinaface' cho độ chính xác cao)
        # 2. Chuẩn hóa khuôn mặt về 112x112 (align=True)
        # 3. Trích xuất vector embedding bằng ArcFace
        obj = DeepFace.represent(
            img_path=img_path,
            model_name="ArcFace",
            enforce_detection=True,  # Bắt buộc phải phát hiện được khuôn mặt
            detector_backend="retinaface",  # Detector tốt nhất
            align=True  # Căn chỉnh khuôn mặt
        )
        
        # Lấy embedding vector
        vec = obj[0]["embedding"]
        
        # L2 normalize (giống như trong code gốc)
        normalized_vec = l2_normalize(np.array(vec))
        
        vectors.append(normalized_vec)
        labels.append(LABEL_NAME)
        
    except Exception as e:
        # Nếu không phát hiện được khuôn mặt hoặc lỗi khác
        failed_images.append(os.path.basename(img_path))
        continue

# --- 5. THỐNG KÊ KẾT QUẢ ---
print(f"\n📈 KẾT QUẢ XỬ LÝ:")
print(f"   ✅ Thành công: {len(vectors)}/{len(image_paths)} ảnh")
print(f"   ❌ Thất bại: {len(failed_images)} ảnh")

if len(failed_images) > 0:
    print(f"\n⚠️  Các ảnh không xử lý được:")
    for img_name in failed_images[:10]:  # Hiển thị tối đa 10 ảnh
        print(f"      - {img_name}")
    if len(failed_images) > 10:
        print(f"      ... và {len(failed_images) - 10} ảnh khác")

# --- 6. LƯU DỮ LIỆU ---
if len(vectors) > 0:
    # Tạo tên file với label
    safe_label = "".join(c if c.isalnum() or c in (' ', '-', '_') else '_' for c in LABEL_NAME)
    
    vec_filename = f'custom_{safe_label}_vectors.npy'
    lbl_filename = f'custom_{safe_label}_labels.npy'
    
    vec_path = os.path.join(SAVE_DIR, vec_filename)
    lbl_path = os.path.join(SAVE_DIR, lbl_filename)
    
    np.save(vec_path, np.array(vectors))
    np.save(lbl_path, np.array(labels))
    
    print(f"\n🎉 ĐÃ LƯU THÀNH CÔNG!")
    print(f"   📁 Vectors: {vec_path}")
    print(f"   📁 Labels:  {lbl_path}")
    print(f"\n💡 Sử dụng các file này trong chương trình nhận dạng khuôn mặt.")
else:
    print(f"\n❌ Không có ảnh nào được xử lý thành công. Vui lòng kiểm tra lại ảnh đầu vào.")

# --- 7. HƯỚNG DẪN SỬ DỤNG ---
print("\n" + "="*70)
print("📋 HƯỚNG DẪN:")
print("="*70)
print("1. Ảnh đầu vào nên:")
print("   - Có khuôn mặt rõ ràng, không bị che khuất")
print("   - Đủ độ sáng, không quá tối hoặc quá sáng")
print("   - Khuôn mặt không bị nghiêng quá nhiều")
print("\n2. Nếu nhiều ảnh bị lỗi:")
print("   - Thử chụp lại với điều kiện ánh sáng tốt hơn")
print("   - Đảm bảo khuôn mặt chiếm ít nhất 1/3 khung hình")
print("\n3. Để tăng độ chính xác khi nhận dạng:")
print("   - Chụp nhiều ảnh của cùng 1 người (5-10 ảnh)")
print("   - Chụp ở nhiều góc độ và biểu cảm khác nhau")
print("="*70)