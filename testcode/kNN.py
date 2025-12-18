import os
import glob
import numpy as np
from collections import Counter
from deepface import DeepFace
from sklearn.neighbors import KNeighborsClassifier

# DATA_DIR = input("\n📂 Nhập đường dẫn thư mục chứa các file .npy: ").strip()

DATA_DIR = "models\\"

if not os.path.exists(DATA_DIR):
    raise ValueError(f"Cant find {DATA_DIR}")

# Tìm tất cả file vectors và labels
vector_files = glob.glob(os.path.join(DATA_DIR, "*vectors*.npy"))
label_files = glob.glob(os.path.join(DATA_DIR, "*labels*.npy"))

if len(vector_files) == 0:
    raise ValueError(f"Folder {DATA_DIR} is empty!")

print(f"Found {len(vector_files)} file vectors!")

# Load và gộp tất cả dữ liệu
all_vectors = []
all_labels = []

for vec_file in vector_files:
    # Tìm file label tương ứng
    base_name = os.path.basename(vec_file).replace("vectors", "labels")
    lbl_file = os.path.join(DATA_DIR, base_name)
    
    if not os.path.exists(lbl_file):
        print(f"Cant find label file for vector file: {os.path.basename(vec_file)}")
        continue
    
    try:
        vectors = np.load(vec_file)
        labels = np.load(lbl_file)
        
        if len(vectors) != len(labels):
            print(f"Length of label and vector file is not match! Skip to load: {os.path.basename(vec_file)}  and {os.path.basename(lbl_file)} ")
            continue
        
        #all_vectors = all_vectors + vectors
        #all_labels = all_labels + labels
        
        all_vectors.append(vectors)
        all_labels.append(labels)

        print(f"Loaded {os.path.basename(vec_file)}: {len(vectors)} vectors with label")
    except Exception as e:
        print(f"Error when read {os.path.basename(vec_file)}: {e}")

# Gộp tất cả dữ liệu
if len(all_vectors) == 0:
    raise ValueError("No vectors loaded!")


all_vectors_arr = np.concatenate(all_vectors, axis=0)
all_labels_arr = np.concatenate(all_labels, axis=0)

X_train = all_vectors_arr
y_train = all_labels_arr

print(f"\n SUMMARY DATASET:")
print(f"   - Number of vectors: {len(X_train)}")
print(f"   - Vector dimensity: {X_train.shape[1]}")
print(f"   - Number of labels (people): {len(np.unique(y_train))}")


# --- 3. HUẤN LUYỆN MÔ HÌNH kNN ---
print("\n Creating kNN")

# Hỏi người dùng về k
while True:
    try:
        k_value = int(input(f"\nk = ").strip())
        if k_value < 1:
            print("k must bigger than 0")
            continue
        if k_value > len(X_train):
            print(f"k must smaller than number of vectors: ({len(X_train)})!")
            continue
        break
    except ValueError:
        print("k must is integer number")

# Khởi tạo và huấn luyện kNN
# metric='cosine' phù hợp với vector đã L2-normalized
knn = KNeighborsClassifier(
    n_neighbors=k_value,
    metric='cosine',  # Sử dụng cosine similarity
    weights='distance'  # Trọng số theo khoảng cách
)

knn.fit(X_train, y_train)
print(f"knn fitted with k={k_value}")

# --- 4. HÀM L2 NORMALIZE ---
def l2_normalize(x):
    """
    L2 vector normalize
    """
    norm = np.linalg.norm(x)
    return x / norm if norm != 0 else x

# --- 5. HÀM NHẬN DẠNG ---
def recognize_face(image_path, knn_model, threshold=0.5):
    """
    Nhận dạng khuôn mặt từ ảnh
    
    Args:
        image_path: Đường dẫn đến ảnh
        knn_model: Mô hình kNN đã huấn luyện
        threshold: Ngưỡng quyết định (0.0 - 1.0)
    
    Returns:
        tuple: (label, confidence, distances)
    """
    try:
        # Trích xuất embedding
        obj = DeepFace.represent(
            img_path=image_path,
            model_name="ArcFace",
            enforce_detection=True,
            detector_backend="retinaface",
            align=True
        )
        
        vec = obj[0]["embedding"]
        normalized_vec = l2_normalize(np.array(vec)).reshape(1, -1)
        
        # Dự đoán với kNN
        # distances: khoảng cách đến k hàng xóm gần nhất
        # indices: chỉ số của k hàng xóm gần nhất
        distances, indices = knn_model.kneighbors(normalized_vec)
        
        # Lấy nhãn của k hàng xóm
        neighbor_labels = y_train[indices[0]]
        
        # Đếm số lượng mỗi nhãn
        label_counts = Counter(neighbor_labels)
        predicted_label, count = label_counts.most_common(1)[0]
        
        # Tính confidence (tỷ lệ hàng xóm cùng nhãn)
        confidence = count / k_value
        
        # Khoảng cách trung bình đến các hàng xóm cùng nhãn
        avg_distance = np.mean(distances[0])
        
        # Quyết định có chấp nhận hay không
        if confidence >= threshold:
            return predicted_label, confidence, avg_distance, True
        else:
            return "Unknown", confidence, avg_distance, False
            
    except Exception as e:
        return None, 0.0, float('inf'), False




while True:
    print("\n📷 Chọn chế độ:")
    print("   1. Nhận dạng từ 1 ảnh")
    print("   2. Nhận dạng từ thư mục ảnh")
    print("   3. Thoát")
    
    choice = input("\n👉 Lựa chọn của bạn (1/2/3): ").strip()
    
    if choice == "3":
        print("\n👋 Tạm biệt!")
        break
    
    elif choice == "1":
        # Nhận dạng 1 ảnh
        img_path = input("\n📂 Nhập đường dẫn ảnh: ").strip()
        
        if not os.path.exists(img_path):
            print(f"❌ Không tìm thấy ảnh: {img_path}")
            continue
        
        print(f"\n⏳ Đang nhận dạng...")
        label, conf, dist, accepted = recognize_face(img_path, knn, threshold=0.4)
        
        if label is None:
            print("❌ Không phát hiện được khuôn mặt trong ảnh!")
        else:
            print(f"\n🎯 KẾT QUẢ:")
            print(f"   - Nhãn: {label}")
            print(f"   - Độ tin cậy: {conf*100:.1f}%")
            print(f"   - Khoảng cách: {dist:.4f}")
            print(f"   - Trạng thái: {'✅ Chấp nhận' if accepted else '❌ Không chắc chắn'}")
    
    elif choice == "2":
        # Nhận dạng thư mục
        folder_path = input("\n📂 Nhập đường dẫn thư mục: ").strip()
        
        if not os.path.exists(folder_path):
            print(f"❌ Không tìm thấy thư mục: {folder_path}")
            continue
        
        # Lấy danh sách ảnh
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
        test_images = []
        for ext in image_extensions:
            test_images.extend(glob.glob(os.path.join(folder_path, ext)))
            test_images.extend(glob.glob(os.path.join(folder_path, ext.upper())))
        
        if len(test_images) == 0:
            print(f"❌ Không tìm thấy ảnh nào trong thư mục!")
            continue
        
        print(f"\n📊 Tìm thấy {len(test_images)} ảnh")
        print(f"⏳ Đang nhận dạng...\n")
        
        results = []
        for img_path in test_images:
            label, conf, dist, accepted = recognize_face(img_path, knn, threshold=0.4)
            results.append({
                'file': os.path.basename(img_path),
                'label': label if label else "Error",
                'confidence': conf,
                'distance': dist,
                'accepted': accepted
            })
        
        # Hiển thị kết quả
        print("\n" + "="*70)
        print("📋 KẾT QUẢ NHẬN DẠNG")
        print("="*70)
        
        for i, res in enumerate(results, 1):
            status = "✅" if res['accepted'] else "❌"
            print(f"\n{i}. {res['file']}")
            print(f"   {status} Nhãn: {res['label']}")
            print(f"   📊 Độ tin cậy: {res['confidence']*100:.1f}%")
            print(f"   📏 Khoảng cách: {res['distance']:.4f}")
        
        # Thống kê
        accepted_count = sum(1 for r in results if r['accepted'])
        print(f"\n📈 TỔNG KẾT:")
        print(f"   - Tổng số ảnh: {len(results)}")
        print(f"   - Nhận dạng thành công: {accepted_count}")
        print(f"   - Không chắc chắn: {len(results) - accepted_count}")
    
    else:
        print("❌ Lựa chọn không hợp lệ!")

print("\n" + "="*70)