# ==============================================================================
# CHƯƠNG TRÌNH CHUẨN HÓA, TRÍCH XUẤT VÀ VECTOR HÓA ẢNH CUSTOM
# ==============================================================================

import os
import glob
import cv2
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

# Tạo thư mục con để lưu ảnh khuôn mặt đã trích xuất
FACE_DIR = os.path.join(SAVE_DIR, f'faces_{LABEL_NAME.replace(" ", "_")}')
if not os.path.exists(FACE_DIR):
    os.makedirs(FACE_DIR)
    print(f"✅ Đã tạo thư mục lưu ảnh khuôn mặt: {FACE_DIR}")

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

# --- 4. HÀM TRÍCH XUẤT VÀ LƯU ẢNH KHUÔN MẶT 112x112 ---
def extract_and_save_face(img_path, output_path, target_size=(112, 112)):
    """
    Phát hiện, căn chỉnh và lưu ảnh khuôn mặt 112x112 pixel
    
    Args:
        img_path: Đường dẫn ảnh gốc
        output_path: Đường dẫn lưu ảnh khuôn mặt
        target_size: Kích thước đầu ra (112, 112)
    
    Returns:
        bool: True nếu thành công, False nếu thất bại
    """
    try:
        # Đọc ảnh gốc
        img = cv2.imread(img_path)
        if img is None:
            return False
        
        # Sử dụng RetinaFace để phát hiện khuôn mặt
        from retinaface import RetinaFace
        
        # Phát hiện khuôn mặt
        faces = RetinaFace.detect_faces(img_path)
        
        if not isinstance(faces, dict) or len(faces) == 0:
            return False
        
        # Lấy khuôn mặt đầu tiên
        face_key = list(faces.keys())[0]
        face_info = faces[face_key]
        
        # Lấy tọa độ vùng khuôn mặt
        facial_area = face_info['facial_area']
        x1, y1, x2, y2 = facial_area
        
        # Mở rộng vùng khuôn mặt một chút (thêm 20% padding)
        height, width = img.shape[:2]
        face_width = x2 - x1
        face_height = y2 - y1
        
        padding_w = int(face_width * 0.2)
        padding_h = int(face_height * 0.2)
        
        x1 = max(0, x1 - padding_w)
        y1 = max(0, y1 - padding_h)
        x2 = min(width, x2 + padding_w)
        y2 = min(height, y2 + padding_h)
        
        # Cắt vùng khuôn mặt
        face_img = img[y1:y2, x1:x2]
        
        if face_img.size == 0:
            return False
        
        # Resize về 112x112 pixel
        face_resized = cv2.resize(face_img, target_size, interpolation=cv2.INTER_AREA)
        
        # Lưu ảnh khuôn mặt
        cv2.imwrite(output_path, face_resized)
        
        return True
        
    except Exception as e:
        return False

# --- 5. XỬ LÝ: TRÍCH XUẤT KHUÔN MẶT VÀ VECTOR HÓA ---
print("\n🚀 Bắt đầu xử lý ảnh...")
print("   Bước 1: Trích xuất và lưu ảnh khuôn mặt 112x112")
print("   Bước 2: Vector hóa bằng ArcFace\n")

vectors = []
labels = []
failed_images = []
extracted_face_paths = []

for idx, img_path in enumerate(tqdm(image_paths, desc="Đang xử lý")):
    try:
        # Tên file đầu ra cho ảnh khuôn mặt
        img_basename = os.path.splitext(os.path.basename(img_path))[0]
        face_output_path = os.path.join(FACE_DIR, f'{img_basename}_face_{idx:04d}.jpg')
        
        # BƯỚC 1: Trích xuất và lưu ảnh khuôn mặt 112x112
        success = extract_and_save_face(img_path, face_output_path)
        
        if not success:
            failed_images.append(os.path.basename(img_path))
            continue
        
        extracted_face_paths.append(face_output_path)
        
        # BƯỚC 2: Vector hóa ảnh khuôn mặt đã lưu
        # Sử dụng ảnh đã trích xuất để đảm bảo nhất quán
        obj = DeepFace.represent(
            img_path=face_output_path,
            model_name="ArcFace",
            enforce_detection=False,  # Đã có khuôn mặt chuẩn rồi, không cần detect lại
            detector_backend="skip",  # Bỏ qua detection để tăng tốc
            align=True
        )
        
        # Lấy embedding vector
        vec = obj[0]["embedding"]
        
        # L2 normalize (giống như trong code gốc)
        normalized_vec = l2_normalize(np.array(vec))
        
        vectors.append(normalized_vec)
        labels.append(LABEL_NAME)
        
    except Exception as e:
        # Xóa ảnh khuôn mặt nếu vector hóa thất bại
        if os.path.exists(face_output_path):
            os.remove(face_output_path)
        failed_images.append(os.path.basename(img_path))
        continue

# --- 6. THỐNG KÊ KẾT QUẢ ---
print(f"\n📈 KẾT QUẢ XỬ LÝ:")
print(f"   ✅ Thành công: {len(vectors)}/{len(image_paths)} ảnh")
print(f"   ❌ Thất bại: {len(failed_images)} ảnh")
print(f"   📁 Đã lưu {len(extracted_face_paths)} ảnh khuôn mặt 112x112 tại:")
print(f"      {FACE_DIR}")

if len(failed_images) > 0:
    print(f"\n⚠️  Các ảnh không xử lý được:")
    for img_name in failed_images[:10]:  # Hiển thị tối đa 10 ảnh
        print(f"      - {img_name}")
    if len(failed_images) > 10:
        print(f"      ... và {len(failed_images) - 10} ảnh khác")

# --- 7. LƯU DỮ LIỆU VECTOR ---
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
    print(f"   📁 Ảnh khuôn mặt 112x112: {FACE_DIR}/ ({len(extracted_face_paths)} file)")
    print(f"   📁 Vectors: {vec_path}")
    print(f"   📁 Labels:  {lbl_path}")
    print(f"\n💡 Sử dụng các file vectors/labels trong chương trình nhận dạng khuôn mặt.")
    print(f"💡 Ảnh khuôn mặt 112x112 có thể dùng để kiểm tra trực quan hoặc huấn luyện lại.")
else:
    print(f"\n❌ Không có ảnh nào được xử lý thành công. Vui lòng kiểm tra lại ảnh đầu vào.")

# --- 8. HƯỚNG DẪN SỬ DỤNG ---
print("\n" + "="*70)
print("📋 HƯỚNG DẪN:")
print("="*70)
print("1. Ảnh đầu vào nên:")
print("   - Có khuôn mặt rõ ràng, không bị che khuất")
print("   - Đủ độ sáng, không quá tối hoặc quá sáng")
print("   - Khuôn mặt không bị nghiêng quá nhiều")
print("\n2. Cấu trúc file đầu ra:")
print(f"   - Ảnh khuôn mặt 112x112: {FACE_DIR}/")
print(f"   - File vectors: {SAVE_DIR}/custom_*_vectors.npy")
print(f"   - File labels: {SAVE_DIR}/custom_*_labels.npy")
print("\n3. Nếu nhiều ảnh bị lỗi:")
print("   - Thử chụp lại với điều kiện ánh sáng tốt hơn")
print("   - Đảm bảo khuôn mặt chiếm ít nhất 1/3 khung hình")
print("\n4. Để tăng độ chính xác khi nhận dạng:")
print("   - Chụp nhiều ảnh của cùng 1 người (5-10 ảnh)")
print("   - Chụp ở nhiều góc độ và biểu cảm khác nhau")
print("="*70)