import streamlit as st
import os
import pandas as pd
import faiss
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import torch
import torchvision.transforms as transforms
from tqdm import tqdm
from facenet_pytorch import InceptionResnetV1

# Tiêu đề ứng dụng
st.title("Hệ Thống Tìm Kiếm Khuôn Mặt Tương Tự Với FAISS")

# Sidebar cho cấu hình
st.sidebar.header("Cấu Hình")
dataset_path = './Dataset/Datasets'
build_index = st.sidebar.button("Xây Dựng Index Từ Dataset")

# Khởi tạo model
face_recognition_model = InceptionResnetV1(pretrained='vggface2').eval()

transform = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# Hàm extract feature
def extract_feature(image_path, model):
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        features = model(img_tensor)
    return features.squeeze().numpy()

# Xây dựng index nếu nhấn button
if build_index:
    if os.path.exists(dataset_path):
        image_paths = []
        labels = []
        for filename in os.listdir(dataset_path):
            if filename.endswith(('.jpg', '.JPG', '.png', '.jpeg')):
                image_paths.append(os.path.join(dataset_path, filename))
                file_name = filename.split('.')[0]
                label = file_name[7:]  # Giả định như code gốc
                labels.append(label)

        VECTOR_DIM = 512
        index = faiss.IndexFlatIP(VECTOR_DIM)
        label_map = []

        df = pd.DataFrame({'image_path': image_paths, 'label': labels})

        for idx, row in tqdm(df.iterrows(), total=len(df)):
            features = extract_feature(row['image_path'], face_recognition_model)
            index.add(np.array([features]))
            label_map.append(row['label'])

        # Lưu index và label_map
        faiss.write_index(index, "facenet_features.index")  # Sửa tên để khớp với code đọc
        np.save("facenet_label_map.npy", np.array(label_map))  # Sửa tên để khớp
        st.sidebar.success("Index đã được xây dựng thành công!")
    else:
        st.sidebar.error("Thư mục dataset không tồn tại!")

# Hàm chuyển image to feature
def image_to_feature(image_path, model):
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        embedding = model(img_tensor)
    return embedding.squeeze().numpy()

# Hàm search
def search_similar_images(query_image_path, k=5):
    index = faiss.read_index("facenet_features.index")
    label_map = np.load("facenet_label_map.npy")

    query_vector = image_to_feature(query_image_path, face_recognition_model)

    similarities, indices = index.search(np.array([query_vector]), k)

    results = []
    for i in range(len(indices[0])):
        employee_name = label_map[indices[0][i]]
        similarity = similarities[0][i]
        results.append((employee_name, similarity))

    return results

# Phần chính: Upload query image
st.header("Chấm công nhân viên")
uploaded_query = st.file_uploader("Tải lên ảnh query", type=["jpg", "png", "jpeg"])

if uploaded_query:
    # Lưu tạm ảnh query
    query_path = "query_image.jpg"
    with open(query_path, "wb") as f:
        f.write(uploaded_query.getbuffer())

    # Hiển thị query image
    st.image(Image.open(query_path), caption="Ảnh Query", use_column_width=True)

    # Tìm kiếm
    matches = search_similar_images(query_path)

    # Hiển thị kết quả
    st.subheader("Kết Quả Tương Tự")
    cols = st.columns(5)  # Giả sử k=5
    for i, (name, similarity) in enumerate(matches):
        # Tìm image path từ label (giả định df tồn tại, hoặc rebuild df)
        df = pd.DataFrame()  # Nếu không có df, cần load lại từ dataset
        image_paths = [os.path.join(dataset_path, f) for f in os.listdir(dataset_path) if f.endswith(('.jpg', '.JPG', '.png', '.jpeg'))]
        labels = [f.split('.')[0][7:] for f in os.listdir(dataset_path) if f.endswith(('.jpg', '.JPG', '.png', '.jpeg'))]
        df = pd.DataFrame({'image_path': image_paths, 'label': labels})

        img_path = df[df['label'] == name]['image_path'].values[0]
        img = Image.open(img_path)
        with cols[i]:
            st.image(img, use_column_width=True)
            st.write(f"{name}\nSimilarity: {similarity:.2f}")

# Xóa file tạm nếu cần
if os.path.exists("query_image.jpg"):
    os.remove("query_image.jpg")