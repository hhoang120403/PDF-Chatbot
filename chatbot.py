import os
import re
import gradio as gr
import PyPDF2
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import google.generativeai as genai
from typing import List, Dict, Tuple
import logging
import json
from datetime import datetime

# Cấu hình logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PDFChatbot:
    def __init__(self, google_api_key: str):
        """Khởi tạo chatbot với API key"""
        self.google_api_key = google_api_key
        self.setup_models()
        self.documents = []
        self.embeddings = []
        self.document_metadata = []

    def setup_models(self):
        """Thiết lập các model cần thiết"""
        try:
            # Cấu hình Gemini API
            genai.configure(api_key=self.google_api_key)
            self.llm = genai.GenerativeModel('gemini-1.5-flash')

            # Load embedding model (sử dụng model đa ngôn ngữ hỗ trợ tiếng Việt)
            self.embedding_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

            logger.info("Đã khởi tạo thành công các model")
        except Exception as e:
            logger.error(f"Lỗi khởi tạo model: {str(e)}")
            raise

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Trích xuất text từ file PDF, giữ lại các dấu xuống dòng"""
        try:
            text = ""
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            logger.info(f"Đã trích xuất {len(pdf_reader.pages)} trang từ PDF")
            return text
        except Exception as e:
            logger.error(f"Lỗi đọc PDF: {str(e)}")
            raise

    def clean_text(self, text: str) -> str:
        """Làm sạch text, loại bỏ các khoảng trắng thừa nhưng giữ lại cấu trúc đoạn văn"""
        text = re.sub(r' +', ' ', text) # Thay thế nhiều khoảng trắng bằng một
        text = re.sub(r'\n\s*\n', '\n\n', text) # Chuẩn hóa các dòng trống
        return text.strip()

    def powerful_chunking_strategy(self, text: str, max_chunk_size: int = 1000, overlap: int = 100) -> List[Dict]:
        """
        Chiến lược chunking mạnh mẽ kết hợp phân tích cấu trúc và chia nhỏ đệ quy.
        """
        logger.info("Bắt đầu chiến lược chunking nâng cao...")

        # 1. Tách tài liệu theo các tiêu đề lớn (Phần, Chương, Mục lục, các mục La Mã)
        # Regex này tìm các tiêu đề viết hoa, hoặc các cấu trúc phổ biến
        major_sections = re.split(r'\n(?=MỤC LỤC|Phần \d+|Chương \d+|[A-Z\s]{5,}\n|[IVX]+\.\s)', text)

        all_chunks = []
        current_heading = "Mở đầu"

        for section_text in major_sections:
            if not section_text.strip():
                continue

            # Tìm tiêu đề trong phần này
            heading_match = re.match(r'([A-Z\s]{5,}|Phần \d+.*|Chương \d+.*|[IVX]+\..*)\n', section_text)
            if heading_match:
                current_heading = heading_match.group(1).strip()
                content_text = section_text[len(heading_match.group(0)):].strip()
            else:
                content_text = section_text.strip()

            # 2. Chia nhỏ đệ quy (Recursive Splitting) cho nội dung của mỗi phần

            # Cố gắng chia theo đoạn văn trước
            paragraphs = content_text.split('\n\n')
            current_chunk = ""

            for p in paragraphs:
                p = p.strip()
                if not p:
                    continue

                # Nếu ghép đoạn này vào chunk hiện tại vẫn ổn
                if len(current_chunk) + len(p) + 1 <= max_chunk_size:
                    current_chunk += "\n" + p
                # Nếu không, lưu chunk cũ và bắt đầu chunk mới
                else:
                    if current_chunk.strip():
                        all_chunks.append({
                            "heading": current_heading,
                            "content": current_chunk.strip()
                        })
                    current_chunk = p

            # Đừng quên chunk cuối cùng
            if current_chunk.strip():
                all_chunks.append({
                    "heading": current_heading,
                    "content": current_chunk.strip()
                })

        logger.info(f"Chunking hoàn tất. Tổng số chunks: {len(all_chunks)}")
        return all_chunks

    def create_embeddings(self, texts: List[str]) -> np.ndarray:
        """Tạo embeddings cho danh sách các đoạn text"""
        try:
            embeddings = self.embedding_model.encode(texts, show_progress_bar=True)
            logger.info(f"Đã tạo embeddings cho {len(texts)} đoạn text")
            return embeddings
        except Exception as e:
            logger.error(f"Lỗi tạo embeddings: {str(e)}")
            raise

    def process_pdf(self, pdf_path: str) -> str:
        """Xử lý file PDF hoàn chỉnh bằng chiến lược chunking mới"""
        try:
            if not pdf_path:
                return "Vui lòng chọn một file PDF."
            # 1. Trích xuất text
            raw_text = self.extract_text_from_pdf(pdf_path)

            # 2. Làm sạch text
            clean_text = self.clean_text(raw_text)

            # 3. Áp dụng chiến lược chunking mạnh mẽ
            structured_chunks = self.powerful_chunking_strategy(clean_text)

            if not structured_chunks:
                return "Không thể chia nhỏ tài liệu. File có thể không có nội dung text."

            # 4. Chuẩn bị dữ liệu để embedding
            self.documents = []
            self.document_metadata = []
            for i, chunk_data in enumerate(structured_chunks):
                # Kết hợp tiêu đề và nội dung để có ngữ cảnh tốt nhất
                combined_text = f"Tiêu đề: {chunk_data['heading']}\nNội dung: {chunk_data['content']}"
                self.documents.append(combined_text)

                # Tạo metadata
                self.document_metadata.append({
                    'chunk_id': i,
                    'heading': chunk_data['heading'],
                    'length': len(chunk_data['content']),
                    'preview': chunk_data['content'][:150] + "..."
                })

            # 5. Tạo embeddings
            self.embeddings = self.create_embeddings(self.documents)

            total_chars = sum(len(doc) for doc in self.documents)
            return f"Xử lý PDF thành công!\n\nThống kê:\n- Số chunks: {len(self.documents)}\n- Tổng ký tự đã xử lý: {total_chars:,}"

        except Exception as e:
            error_msg = f"Lỗi xử lý PDF: {str(e)}"
            logger.error(error_msg)
            return error_msg

    def search_relevant_documents(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """Tìm kiếm các đoạn văn liên quan nhất đến câu hỏi (tăng top_k để có context rộng hơn)"""
        try:
            if not self.documents:
                return []

            query_embedding = self.embedding_model.encode([query])
            similarities = cosine_similarity(query_embedding, self.embeddings)[0]
            top_indices = np.argsort(similarities)[::-1][:top_k]

            results = [(self.documents[idx], similarities[idx]) for idx in top_indices]
            return results

        except Exception as e:
            logger.error(f"Lỗi tìm kiếm: {str(e)}")
            return []

    def generate_answer(self, query: str, chat_history: List) -> Tuple[str, List]:
        """Tạo câu trả lời dựa trên tài liệu và lịch sử chat"""
        try:
            if not self.documents:
                return "Vui lòng tải lên và xử lý file PDF trước khi đặt câu hỏi!", chat_history

            relevant_docs = self.search_relevant_documents(query, top_k=5)

            if not relevant_docs or relevant_docs[0][1] < 0.3: # Thêm ngưỡng tin cậy
                return "Tôi không tìm thấy thông tin đủ liên quan trong tài liệu để trả lời câu hỏi này.", chat_history

            context = ""
            for i, (doc, score) in enumerate(relevant_docs, 1):
                context += f"\n--- Trích dẫn {i} (Độ liên quan: {score:.2f}) ---\n{doc}\n"

            prompt = f"""
            Bạn là một trợ lý AI chuyên nghiệp, trả lời câu hỏi dựa trên các trích dẫn từ một tài liệu được cung cấp.

            HƯỚNG DẪN BẮT BUỘC:
            1.  **CHỈ DÙNG THÔNG TIN CÓ SẴN:** Chỉ trả lời dựa vào nội dung trong các "Trích dẫn" dưới đây. Không tự bịa đặt hoặc dùng kiến thức bên ngoài.
            2.  **TRẢ LỜI THẲNG VÀO VẤN ĐỀ:** Tổng hợp thông tin từ các trích dẫn để đưa ra câu trả lời đầy đủ, chính xác và mạch lạc cho câu hỏi.
            3.  **NẾU KHÔNG CÓ THÔNG TIN:** Nếu các trích dẫn không chứa thông tin để trả lời câu hỏi, hãy nói rõ: "Dựa trên các thông tin được cung cấp, tôi không tìm thấy câu trả lời cho câu hỏi này."

            --- BỐI CẢNH TỪ TÀI LIỆU ---
            {context}
            
            --- CÂU HỎI CỦA NGƯỜI DÙNG ---
            {query}
            
            --- CÂU TRẢ LỜI CÔ ĐỌNG VÀ CHÍNH XÁC ---
            """

            response = self.llm.generate_content(prompt)
            answer = response.text

            confidence_score = relevant_docs[0][1]
            confidence_info = f"\n\n---\n*Độ tin cậy của nguồn chính: {confidence_score:.2%}*"
            if confidence_score < 0.4:
                confidence_info += " (Thấp - Câu trả lời có thể không liên quan chặt chẽ)"
            elif confidence_score < 0.65:
                confidence_info += " (Trung bình)"
            else:
                confidence_info += " (Cao)"

            final_answer = answer + confidence_info

            chat_history.append((query, final_answer))
            return "", chat_history

        except Exception as e:
            error_msg = f"Lỗi tạo câu trả lời: {str(e)}"
            logger.error(error_msg)
            chat_history.append((query, error_msg))
            return "", chat_history



def create_interface(chatbot: PDFChatbot):
    """Tạo giao diện Gradio"""

    # CSS tùy chỉnh cho giao diện đẹp
    custom_css = """
    .gradio-container {
        font-family: 'Arial', sans-serif !important;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    }
    .gr-interface {
        border-radius: 15px !important;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3) !important;
    }
    .gr-panel {
        background: rgba(255,255,255,0.95) !important;
        border-radius: 10px !important;
        backdrop-filter: blur(10px) !important;
    }
    .gr-button {
        background: linear-gradient(45deg, #FF6B6B, #4ECDC4) !important;
        border: none !important;
        border-radius: 8px !important;
        color: white !important;
        font-weight: bold !important;
        transition: all 0.3s ease !important;
    }
    .gr-button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 4px 12px rgba(0,0,0,0.2) !important;
    }
    .gr-textbox {
        border-radius: 8px !important;
        border: 2px solid #e0e0e0 !important;
        transition: border-color 0.3s ease !important;
    }
    .gr-textbox:focus {
        border-color: #4ECDC4 !important;
        box-shadow: 0 0 0 3px rgba(78, 205, 196, 0.1) !important;
    }
    """

    with gr.Blocks(css=custom_css, title="PDF Chatbot AI", theme=gr.themes.Soft()) as interface:
        gr.HTML("""
        <div style="text-align: center; margin-bottom: 30px;">
            <h1 style="color: #2C3E50; font-size: 2.5em; margin-bottom: 10px;">
                PDF Chatbot AI 
            </h1>
            <p style="color: #7F8C8D; font-size: 1.2em;">
                Trò chuyện thông minh với tài liệu PDF của bạn
            </p>
        </div>
        """)

        with gr.Row():
            with gr.Column(scale=1):
                gr.HTML("<h3 style='color: #34495E;'>1. Tải lên & Xử lý</h3>")

                pdf_input = gr.File(
                    label="Chọn file PDF",
                    file_types=[".pdf"],
                    type="filepath"
                )

                process_btn = gr.Button(
                    "Xử lý PDF",
                    variant="primary",
                    size="lg"
                )

                status_output = gr.Textbox(
                    label="Trạng thái xử lý",
                    lines=8,
                    interactive=False,
                    placeholder="Chờ tải lên file PDF..."
                )

            with gr.Column(scale=2):
                gr.HTML("<h3 style='color: #34495E;'>2. Trò chuyện với tài liệu</h3>")

                chatbot_interface = gr.Chatbot(
                    label="Cuộc trò chuyện",
                    height=400,
                    show_label=True,
                    elem_id="chatbot"
                )

                with gr.Row():
                    query_input = gr.Textbox(
                        label="",
                        placeholder="Nhập câu hỏi của bạn về tài liệu...",
                        lines=2,
                        scale=4
                    )
                    send_btn = gr.Button(
                        "Gửi",
                        variant="primary",
                        scale=1
                    )

                with gr.Row():
                    clear_btn = gr.Button("Xóa lịch sử", variant="secondary")

        # Xử lý sự kiện
        process_btn.click(
            fn=chatbot.process_pdf,
            inputs=[pdf_input],
            outputs=[status_output]
        )

        send_btn.click(
            fn=chatbot.generate_answer,
            inputs=[query_input, chatbot_interface],
            outputs=[query_input, chatbot_interface]
        )

        query_input.submit(
            fn=chatbot.generate_answer,
            inputs=[query_input, chatbot_interface],
            outputs=[query_input, chatbot_interface]
        )

        clear_btn.click(
            fn=lambda: ([], ""),
            inputs=[],
            outputs=[chatbot_interface, query_input]
        )

        # Thông tin hướng dẫn
        gr.HTML("""
        <div style="margin-top: 30px; padding: 20px; background: rgba(255,255,255,0.1); border-radius: 10px;">
            <h4 style="color: #2C3E50;">Hướng dẫn sử dụng:</h4>
            <ol style="color: #34495E;">
                <li>Tải lên file PDF của bạn ở cột bên trái.</li>
                <li>Nhấn nút "Xử lý PDF" và đợi thông báo thành công.</li>
                <li>Đặt câu hỏi về nội dung tài liệu ở khung chat bên phải.</li>
                <li>AI sẽ trả lời dựa trên thông tin đã được xử lý từ PDF.</li>
            </ol>
            <p style="color: #7F8C8D; font-style: italic;">
                Mẹo: Với chiến lược xử lý mới, bạn có thể hỏi những câu rất chi tiết về các quy định, điều khoản nhỏ trong tài liệu!
            </p>
        </div>
        """)

    return interface

def main():
    """Hàm chính để chạy ứng dụng"""
    print("Khởi động PDF Chatbot AI...")

    # Cấu hình API key (thay thế bằng key thực của bạn)
    # Lấy API key tại: https://makersuite.google.com/app/apikey
    GOOGLE_API_KEY = "AIzaSyABczFjqP_eQIV2ZS-9xkUGAsdAbelmZAM"  # Thay bằng API key thực của bạn

    # if GOOGLE_API_KEY == "AIzaSyABczFjqP_eQIV2ZS-9xkUGAsdAbelmZAM": # Placeholder check
    #     print("🔴 CẢNH BÁO: Bạn đang sử dụng API key mặc định.")
    #     print("Vui lòng cập nhật biến GOOGLE_API_KEY trong file chatbot.py bằng API key của riêng bạn.")
    #     # return # Bỏ comment dòng này nếu muốn dừng chương trình khi chưa có key

    try:
        # Khởi tạo chatbot
        chatbot = PDFChatbot(GOOGLE_API_KEY)

        # Tạo và chạy giao diện
        interface = create_interface(chatbot)

        print("✅ Ứng dụng đã sẵn sàng!")
        print("🌐 Mở trình duyệt và truy cập địa chỉ được hiển thị (thường là http://127.0.0.1:7860)")

        interface.launch(
            server_name="0.0.0.0", # Cho phép truy cập từ mạng LAN
            server_port=7860,
            share=False,
            show_error=True,
            show_api=False
        )

    except Exception as e:
        print(f"❌ Lỗi nghiêm trọng khi khởi động ứng dụng: {str(e)}")

if __name__ == "__main__":
    main()