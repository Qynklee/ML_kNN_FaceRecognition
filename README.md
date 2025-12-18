# Evaluating the kNN and its optimization variants for the face recognition problem 

Đánh giá kNN và các biến thể tối ưu hóa của nó cho bài toán nhận dạng khuôn mặt

```text
Use a pretrained face recognition model, e.g. ArcFace, to obtain the embedding vector of each face image:

Datasets for evaluation:
- MegaFace (4.7M face images of 672.057 identities): hitp://megaface.cs.washington.edu
- MS-Celeb-1M (more than 10M face images of approximately 100.000 identities): https://exposing.ai/msceleb/
- Other comparable face datasets containing a similar number of images and identities 

Trans:
Sử dụng mô hình nhận dạng khuôn mặt được đào tạo trước, ví dụ: ArcFace, để thu được vectơ nhúng của từng hình ảnh khuôn mặt với các datase đã cho.



```



## Công việc cần làm

- Chuẩn bị dataset
- Sử dụng model có sẵn như DeepFace để vector hoá dữ liệu, kèm theo nhãn
- Triển khai kNN:
  - Xây dựng database: Sử dụng tập train để tạo tập neighbors của KNN
  - Query: Lấy từ tập test, tìm k lân cận gần nhất => xác định danh tính
- Triển khai các biến thể kNN:
  - Do kNN tìm kiếm tuyến tính => có thể dùng:
    - KD-Tree
    - FAISS, Annoy, 
  - So sánh
- Đánh giá kết quả



## Setup environment
- python 3.12 x64
- `pip install -r requirements.txt`
- Place all gallery .npy files in models folder, probe .npy file in test

## repo structure
- `kNN.ipynb`: Code create kNN and test using test data in test\ folder
- `process_dataset_2vector.ipynb`: Code vectorization dataset