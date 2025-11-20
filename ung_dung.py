import streamlit as st
import numpy as np
import cv2
import pandas as pd
from tensorflow.keras.models import load_model
from streamlit_drawable_canvas import st_canvas
from scipy import ndimage
import matplotlib.pyplot as plt

# Cấu hình trang
st.set_page_config(
    page_title="Hệ Thống Nhận Diện Chữ Số Viết Tay",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

def load_ai_model():
    try:
        model = load_model('model_mnist.h5')
        return model
    except Exception as e:
        return None

# Hàm tính trọng tâm để căn giữa ảnh
def get_best_shift(img):
    cy, cx = ndimage.center_of_mass(img)
    rows, cols = img.shape
    shiftx = np.round(cols/2.0-cx).astype(int)
    shifty = np.round(rows/2.0-cy).astype(int)
    return shiftx, shifty

# Hàm dịch chuyển ảnh
def shift(img, sx, sy):
    rows, cols = img.shape
    M = np.float32([[1, 0, sx], [0, 1, sy]])
    shifted = cv2.warpAffine(img, M, (cols, rows))
    return shifted

# Hàm xử lý ảnh đầu vào
def process_image(img_data):
    # Chuyển sang ảnh xám
    img_gray = cv2.cvtColor(img_data, cv2.COLOR_RGBA2GRAY)
    # Resize về 28x28
    img_resized = cv2.resize(img_gray, (28, 28), interpolation=cv2.INTER_LINEAR)
    # Đảo ngược màu (nếu cần) - nhưng canvas nền đen vẽ trắng thì ok
    # img_inverted = cv2.bitwise_not(img_resized) 
    
    # Cắt bỏ vùng trống thừa thãi (Crop bounding box)
    (thresh, img_binary) = cv2.threshold(img_resized, 128, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    while np.sum(img_binary[0]) == 0:
        img_binary = img_binary[1:]
    while np.sum(img_binary[:, 0]) == 0:
        img_binary = img_binary[:, 1:]
    while np.sum(img_binary[-1]) == 0:
        img_binary = img_binary[:-1]
    while np.sum(img_binary[:, -1]) == 0:
        img_binary = img_binary[:, :-1]

    rows, cols = img_binary.shape
    if rows > cols:
        factor = 20.0 / rows
        rows = 20
        cols = int(round(cols * factor))
        img_binary = cv2.resize(img_binary, (cols, rows))
    else:
        factor = 20.0 / cols
        cols = 20
        rows = int(round(rows * factor))
        img_binary = cv2.resize(img_binary, (cols, rows))

    colsPadding = (int(np.ceil((28 - cols) / 2.0)), int(np.floor((28 - cols) / 2.0)))
    rowsPadding = (int(np.ceil((28 - rows) / 2.0)), int(np.floor((28 - rows) / 2.0)))
    
    # ĐÃ SỬA LỖI np.lib.pad TẠI ĐÂY
    img_binary = np.pad(img_binary, (rowsPadding, colsPadding), 'constant')
    
    # Căn giữa trọng tâm (Center of Mass)
    shiftx, shifty = get_best_shift(img_binary)
    shifted = shift(img_binary, shiftx, shifty)
    img_final = shifted
    
    # Chuẩn hóa về 0-1 và reshape cho model
    img_final = img_final.astype("float32") / 255.0
    img_final = np.expand_dims(img_final, axis=0)
    img_final = np.expand_dims(img_final, axis=-1)
    
    return img_final, shifted

def main():
    # CSS tùy chỉnh cho đẹp
    st.markdown("""
    <style>
    .main {
        background-color: #f0f2f6;
    }
    .block-container {
        padding-top: 2rem;
    }
    h1 {
        color: #2c3e50;
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

    st.title("Hệ Thống Nhận Diện Chữ Số Viết Tay Nhóm 10")
    st.markdown("---")

    model = load_ai_model()
    
    if model is None:
        st.error("Lỗi: Không tìm thấy file model. Hãy chạy file huan_luyen.py trước.")
        st.stop()

    if 'history' not in st.session_state:
        st.session_state['history'] = []

    # --- SIDEBAR (THANH BÊN TRÁI) ---
    with st.sidebar:
        st.header("⚙️ Cấu hình")
        stroke_width = st.slider("Độ dày nét bút", 10, 30, 20)
        stroke_color = st.color_picker("Màu bút", "#FFFFFF")
        bg_color = st.color_picker("Màu nền", "#000000")
        real_time_update = st.checkbox("Cập nhật thời gian thực", True)
        
        st.write("---")
        st.header("📊 Thống kê")
        if len(st.session_state['history']) > 0:
            # Đổi tên cột hiển thị
            history_display = []
            for item in st.session_state['history']:
                history_display.append({
                    'Số dự đoán': item['Prediction'],
                    'Độ tin cậy (%)': f"{item['Confidence']:.2f}"
                })
            
            df = pd.DataFrame(history_display)
            st.dataframe(df)
            
            st.write("Phân phối các số đã nhận diện:")
            # Đếm tần suất xuất hiện
            counts = pd.DataFrame(st.session_state['history'])['Prediction'].value_counts()
            st.bar_chart(counts)
        
        if st.button("Xóa lịch sử"):
            st.session_state['history'] = []
            st.rerun()

    # --- GIAO DIỆN CHÍNH ---
    col_draw, col_result = st.columns([1, 1])

    with col_draw:
        st.subheader("✍️ Bảng vẽ")
        st.write("Vẽ một chữ số từ 0 đến 9 vào ô dưới:")
        
        canvas_result = st_canvas(
            fill_color="rgba(255, 165, 0, 0.3)",
            stroke_width=stroke_width,
            stroke_color=stroke_color,
            background_color=bg_color,
            update_streamlit=real_time_update,
            height=350,
            width=350,
            drawing_mode="freedraw",
            key="canvas",
        )
        
        st.info("Mẹo: Vẽ số to và nằm chính giữa khung để có kết quả tốt nhất.")

    with col_result:
        st.subheader("🧠 Phân tích của AI")
        
        if canvas_result.image_data is not None and np.sum(canvas_result.image_data) > 0:
            try:
                input_image, processed_image = process_image(canvas_result.image_data)
                
                prediction = model.predict(input_image)
                pred_label = np.argmax(prediction)
                confidence = np.max(prediction) * 100
                
                # Hiển thị kết quả đẹp mắt
                st.markdown(f"""
                <div style="background-color: white; padding: 20px; border-radius: 10px; text-align: center; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
                    <h3 style="margin:0; color: #7f8c8d;">Kết quả dự đoán</h3>
                    <h1 style="font-size: 80px; color: #e74c3c; margin: 0;">{pred_label}</h1>
                    <p style="font-size: 20px; color: #27ae60;">Độ tin cậy: <b>{confidence:.2f}%</b></p>
                </div>
                """, unsafe_allow_html=True)
                
                st.write("### Các bước xử lý ảnh")
                col_p1, col_p2 = st.columns(2)
                with col_p1:
                    st.image(processed_image, caption="Ảnh đầu vào (Đã căn chỉnh)", width=120)
                with col_p2:
                    st.image(cv2.resize(canvas_result.image_data.astype('uint8'), (100, 100)), caption="Nét vẽ gốc", width=120)
                
                st.write("### Biểu đồ xác suất")
                chart_data = pd.DataFrame(
                    prediction[0],
                    index=[str(i) for i in range(10)],
                    columns=['Xác suất']
                )
                st.bar_chart(chart_data)
                
                # Lưu vào lịch sử
                current_pred = {'Prediction': pred_label, 'Confidence': confidence}
                if len(st.session_state['history']) == 0 or st.session_state['history'][-1] != current_pred:
                    st.session_state['history'].append(current_pred)
                    
            except Exception as e:
                st.error(f"Lỗi khi xử lý ảnh: {str(e)}")
        else:
            st.info("Đang chờ bạn vẽ...")
            st.markdown("""
            <div style="text-align: center; padding: 50px; opacity: 0.5;">
                <h2>Waiting...</h2>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("Phát triển bởi Nhóm 10 - Môn Lập trình Python")

if __name__ == "__main__":
    main()