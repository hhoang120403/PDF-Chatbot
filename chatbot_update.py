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
from pathlib import Path

# Cấu hình logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PDFChatbot:
    def __init__(self, google_api_key: str):
        """Khởi tạo chatbot với API key"""
        self.google_api_key = google_api_key
        self.setup_models()
        self.clear_memory()

    def setup_models(self):
        """Thiết lập các model cần thiết"""
        try:
            genai.configure(api_key=self.google_api_key)
            self.llm = genai.GenerativeModel('gemini-1.5-flash')
            self.embedding_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
            logger.info("Đã khởi tạo thành công các model")
        except Exception as e:
            logger.error(f"Lỗi khởi tạo model: {str(e)}")
            raise

    def clear_memory(self):
        """Xóa tất cả tài liệu, embeddings và lịch sử file đã xử lý."""
        logger.info("Đã xóa bộ nhớ của chatbot.")
        self.documents = []
        self.embeddings = None
        self.document_metadata = []
        self.processed_files = set()
        return (
            [], # Xóa lịch sử chat
            "", # Xóa text box câu hỏi
            "Sẵn sàng xử lý file mới...", # Reset status
            "Chưa có tài liệu nào được xử lý." # Reset danh sách file
        )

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
        text = re.sub(r' +', ' ', text)
        text = re.sub(r'\n\s*\n', '\n\n', text)
        return text.strip()

    def powerful_chunking_strategy(self, text: str, max_chunk_size: int = 1000, overlap: int = 100) -> List[Dict]:
        """Chiến lược chunking mạnh mẽ kết hợp phân tích cấu trúc và chia nhỏ đệ quy."""
        logger.info("Bắt đầu chiến lược chunking nâng cao...")
        major_sections = re.split(r'\n(?=MỤC LỤC|Phần \d+|Chương \d+|[A-Z\s]{5,}\n|[IVX]+\.\s)', text)
        all_chunks = []
        current_heading = "Mở đầu"
        for section_text in major_sections:
            if not section_text.strip():
                continue
            heading_match = re.match(r'([A-Z\s]{5,}|Phần \d+.*|Chương \d+.*|[IVX]+\..*)\n', section_text)
            if heading_match:
                current_heading = heading_match.group(1).strip()
                content_text = section_text[len(heading_match.group(0)):].strip()
            else:
                content_text = section_text.strip()
            paragraphs = content_text.split('\n\n')
            current_chunk = ""
            for p in paragraphs:
                p = p.strip()
                if not p:
                    continue
                if len(current_chunk) + len(p) + 1 <= max_chunk_size:
                    current_chunk += "\n" + p
                else:
                    if current_chunk.strip():
                        all_chunks.append({"heading": current_heading, "content": current_chunk.strip()})
                    current_chunk = p
            if current_chunk.strip():
                all_chunks.append({"heading": current_heading, "content": current_chunk.strip()})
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

    def process_pdf(self, pdf_path: str) -> Tuple[str, str]:
        """Xử lý file PDF và thêm vào 'bộ nhớ' của chatbot."""
        try:
            if not pdf_path:
                return "Vui lòng chọn một file PDF.", self._get_processed_files_markdown()

            file_name = Path(pdf_path).name
            if file_name in self.processed_files:
                logger.warning(f"Tệp '{file_name}' đã được xử lý trước đó. Bỏ qua.")
                return f"Tệp '{file_name}' đã được xử lý. Sẵn sàng nhận câu hỏi.", self._get_processed_files_markdown()

            raw_text = self.extract_text_from_pdf(pdf_path)
            clean_text = self.clean_text(raw_text)

            structured_chunks = self.powerful_chunking_strategy(clean_text)
            if not structured_chunks:
                return f"Không thể chia nhỏ tài liệu '{file_name}'. File có thể không có nội dung text.", self._get_processed_files_markdown()

            new_documents = []
            new_metadata = []
            chunk_id_offset = len(self.documents)

            for i, chunk_data in enumerate(structured_chunks):
                combined_text = f"Tiêu đề: {chunk_data['heading']}\nNội dung: {chunk_data['content']}"
                new_documents.append(combined_text)
                new_metadata.append({
                    'chunk_id': chunk_id_offset + i,
                    'source_file': file_name,
                    'heading': chunk_data['heading'],
                    'length': len(chunk_data['content']),
                    'preview': chunk_data['content'][:150] + "..."
                })

            new_embeddings = self.create_embeddings(new_documents)

            self.documents.extend(new_documents)
            self.document_metadata.extend(new_metadata)
            if self.embeddings is None:
                self.embeddings = new_embeddings
            else:
                self.embeddings = np.vstack([self.embeddings, new_embeddings])

            self.processed_files.add(file_name)

            total_chunks = len(self.documents)
            status_message = (
                f"Xử lý thành công '{file_name}'!\n"
                f"- Số chunks mới: {len(new_documents)}\n"
                f"- Tổng số chunks trong bộ nhớ: {total_chunks:,}"
            )
            return status_message, self._get_processed_files_markdown()

        except Exception as e:
            error_msg = f"Lỗi xử lý PDF: {str(e)}"
            logger.error(error_msg)
            return error_msg, self._get_processed_files_markdown()

    def _get_processed_files_markdown(self) -> str:
        """Tạo chuỗi markdown hiển thị danh sách các file đã xử lý."""
        if not self.processed_files:
            return "Chưa có tài liệu nào được xử lý."
        
        md_string = "**Các tài liệu trong bộ nhớ:**\n"
        for i, file_name in enumerate(self.processed_files, 1):
            md_string += f"{i}. {file_name}\n"
        return md_string

    def search_relevant_documents(self, query: str, top_k: int = 5) -> List[Tuple[str, float, dict]]:
        """Tìm kiếm các đoạn văn liên quan, trả về cả metadata."""
        try:
            if self.embeddings is None or len(self.documents) == 0:
                return []

            query_embedding = self.embedding_model.encode([query])
            similarities = cosine_similarity(query_embedding, self.embeddings)[0]
            top_indices = np.argsort(similarities)[::-1][:top_k]

            results = [
                (self.documents[idx], similarities[idx], self.document_metadata[idx])
                for idx in top_indices
            ]
            return results
        except Exception as e:
            logger.error(f"Lỗi tìm kiếm: {str(e)}")
            return []

    def generate_answer(self, query: str, chat_history: List) -> Tuple[str, List]:
        """Tạo câu trả lời dựa trên tài liệu và lịch sử chat, không bao gồm độ tin cậy hoặc nguồn."""
        try:
            if not self.documents:
                return "Vui lòng tải lên và xử lý ít nhất một file PDF trước khi đặt câu hỏi!", chat_history

            relevant_docs = self.search_relevant_documents(query, top_k=5)

            if not relevant_docs or relevant_docs[0][1] < 0.3:
                return "Tôi không tìm thấy thông tin đủ liên quan trong các tài liệu đã cung cấp để trả lời câu hỏi này.", chat_history

            context = ""
            for i, (doc, _, _) in enumerate(relevant_docs, 1):
                context += f"\n--- Trích dẫn {i} ---\n{doc}\n"

            prompt = f"""
            Bạn là một trợ lý AI chuyên nghiệp, trả lời câu hỏi dựa trên các trích dẫn từ các tài liệu được cung cấp.

            HƯỚNG DẪN BẮT BUỘC:
            1. **CHỈ DÙNG THÔNG TIN CÓ SẴN:** Chỉ trả lời dựa vào nội dung trong các "Trích dẫn" dưới đây. Không tự bịa đặt hoặc dùng kiến thức bên ngoài.
            2. **KHÔNG TRÍCH DẪN NGUỒN:** Không đề cập đến tên file hoặc nguồn cụ thể trong câu trả lời.
            3. **TỔNG HỢP THÔNG TIN:** Tổng hợp thông tin từ các trích dẫn để đưa ra câu trả lời đầy đủ, chính xác và mạch lạc cho câu hỏi.
            4. **NẾU KHÔNG CÓ THÔNG TIN:** Nếu các trích dẫn không chứa thông tin để trả lời câu hỏi, hãy nói rõ: "Dựa trên các thông tin được cung cấp, tôi không tìm thấy câu trả lời cho câu hỏi này."

            --- BỐI CẢNH TỪ TÀI LIỆU ---
            {context}
            
            --- CÂU HỎI CỦA NGƯỜI DÙNG ---
            {query}
            
            --- CÂU TRẢ LỜI CÔ ĐỌNG VÀ CHÍNH XÁC ---
            """

            response = self.llm.generate_content(prompt)
            answer = response.text

            chat_history.append((query, answer))
            return "", chat_history

        except Exception as e:
            error_msg = f"Lỗi tạo câu trả lời: {str(e)}"
            logger.error(error_msg)
            chat_history.append((query, error_msg))
            return "", chat_history

def create_interface(chatbot: PDFChatbot):
    """Tạo giao diện Gradio với thiết kế trắng, tối giản giống Grok"""
    custom_css = """
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    .gradio-container {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        background: #ffffff !important;
        color: #111827 !important;
        padding: 0 !important;
    }
    
    .gr-interface {
        max-width: 1200px !important;
        margin: 0 auto !important;
        border-radius: 0 !important;
        box-shadow: none !important;
        background: #ffffff !important;
    }
    
    .gr-panel {
        background: transparent !important;
        border: none !important;
        border-radius: 0 !important;
        padding: 0 !important;
        margin: 0 !important;
    }
    
    .gr-button {
        background: #f9fafb !important;
        border: 1px solid #d1d5db !important;
        border-radius: 6px !important;
        color: #374151 !important;
        font-weight: 500 !important;
        padding: 8px 16px !important;
        font-size: 14px !important;
        transition: all 0.15s ease !important;
        min-height: 40px !important;
    }
    
    .gr-button:hover {
        background: #f3f4f6 !important;
        border-color: #9ca3af !important;
        transform: none !important;
        box-shadow: none !important;
    }
    
    .gr-button[variant="primary"] {
        background: #1f2937 !important;
        border-color: #1f2937 !important;
        color: #ffffff !important;
    }
    
    .gr-button[variant="primary"]:hover {
        background: #111827 !important;
        border-color: #111827 !important;
    }
    
    .gr-button[variant="stop"] {
        background: #fef2f2 !important;
        border-color: #fca5a5 !important;
        color: #dc2626 !important;
    }
    
    .gr-button[variant="stop"]:hover {
        background: #fee2e2 !important;
        border-color: #f87171 !important;
    }
    
    .gr-textbox {
        border-radius: 6px !important;
        border: 1px solid #d1d5db !important;
        padding: 10px 12px !important;
        font-size: 16px !important;
        background: #ffffff !important;
        color: #111827 !important;
        transition: all 0.15s ease !important;
    }
    
    .gr-textbox:focus {
        border-color: #3b82f6 !important;
        box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.1) !important;
        outline: none !important;
    }
    
    .gr-textbox::placeholder {
        color: #9ca3af !important;
    }
    
    .gr-chatbot {
        border-radius: 8px !important;
        background: #f9fafb !important;
        border: 1px solid #e5e7eb !important;
        box-shadow: none !important;
        padding: 12px !important;
        margin-bottom: 12px !important;
    }
    
    .gr-chatbot .message {
        background: transparent !important;
        border-radius: 0 !important;
        padding: 0 !important;
        margin: 8px 0 !important;
    }
    
    .gr-chatbot .user {
        background: #f3f4f6 !important;
        color: #111827 !important;
        border-radius: 6px 6px 18px 6px !important;
        padding: 12px 16px !important;
        margin-left: 20% !important;
        max-width: 80% !important;
    }
    
    .gr-chatbot .assistant {
        background: #ffffff !important;
        color: #111827 !important;
        border-radius: 6px 6px 6px 18px !important;
        padding: 12px 16px !important;
        margin-right: 20% !important;
        max-width: 80% !important;
        border: 1px solid #e5e7eb !important;
    }
    
    .gr-file {
        background: #f9fafb !important;
        border: 1px solid #e5e7eb !important;
        border-radius: 6px !important;
        padding: 12px !important;
    }
    
    .gr-markdown {
        font-size: 16px !important;
        line-height: 1.6 !important;
        color: #111827 !important;
        background: transparent !important;
    }
    
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
        color: #111827 !important;
        line-height: 1.3 !important;
    }
    
    h1 {
        font-size: 2.5em !important;
        font-weight: 700 !important;
    }
    
    .gr-row {
        margin-bottom: 24px !important;
    }
    
    .gr-column {
        padding: 12px !important;
    }
    
    /* Header styling */
    .header-section {
        padding: 24px 0 !important;
        border-bottom: 1px solid #e5e7eb !important;
        margin-bottom: 24px !important;
    }
    
    /* Sidebar styling */
    .sidebar {
        background: #f9fafb !important;
        border-right: 1px solid #e5e7eb !important;
        padding: 24px !important;
        min-height: 100vh !important;
    }
    
    /* Main content */
    .main-content {
        padding: 24px !important;
    }
    """

    with gr.Blocks(css=custom_css, title="PDF Chatbot AI", theme=gr.themes.Default()) as interface:
        # Header
        with gr.Row():
            with gr.Column(scale=3):
                gr.HTML("""
                <div class="header-section" style="text-align: center;">
                    <h1>HoangGPT</h1>
                    <p style="color: #6b7280; font-size: 1.1em; margin-top: 8px;">
                        Trò chuyện thông minh với tài liệu PDF của bạn
                    </p>
                </div>
                """)
        
        # Main layout
        with gr.Row():
            # Sidebar for PDF upload
            with gr.Column(scale=1, elem_classes="sidebar"):
                gr.HTML("<h3 style='margin-bottom: 20px;'>📄 Quản lý tài liệu</h3>")
                pdf_input = gr.File(
                    label="Chọn file PDF", 
                    file_types=[".pdf"], 
                    type="filepath"
                )
                process_btn = gr.Button(
                    "Xử lý & Thêm vào bộ nhớ", 
                    variant="primary"
                )
                status_output = gr.Textbox(
                    label="Trạng thái",
                    lines=4,
                    interactive=False,
                    placeholder="Chờ tải lên file PDF...",
                )
                processed_files_display = gr.Markdown(
                    label="Tài liệu đã xử lý",
                    value="Chưa có tài liệu nào được xử lý."
                )
                clear_memory_btn = gr.Button(
                    "🗑️ Xóa bộ nhớ", 
                    variant="stop",
                    size="lg"
                )

            # Main chat area
            with gr.Column(scale=3, elem_classes="main-content"):
                gr.HTML("<h3 style='margin-bottom: 20px;'>💬 Trò chuyện với tài liệu</h3>")
                chatbot_interface = gr.Chatbot(
                    label="Cuộc trò chuyện",
                    height=600,
                    show_label=False,
                    bubble_full_width=False,
                    avatar_images=(None, None)  # No avatars for clean look
                )
                with gr.Row():
                    query_input = gr.Textbox(
                        label="",
                        placeholder="Hỏi bất kỳ điều gì về tài liệu của bạn...",
                        lines=1,
                        scale=4
                    )
                    send_btn = gr.Button("Gửi", variant="primary", scale=1)

        # Event handlers
        process_btn.click(
            fn=chatbot.process_pdf,
            inputs=[pdf_input],
            outputs=[status_output, processed_files_display]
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

        clear_memory_btn.click(
            fn=chatbot.clear_memory,
            inputs=[],
            outputs=[chatbot_interface, query_input, status_output, processed_files_display]
        )

        # Footer instructions
        gr.HTML("""
        <div style="margin-top: 40px; padding: 24px; background: #f9fafb; border-radius: 8px; border: 1px solid #e5e7eb;">
            <h4 style="margin-bottom: 16px; color: #111827;">Hướng dẫn sử dụng</h4>
            <ul style="color: #6b7280; line-height: 1.6; margin: 0;">
                <li>📁 Tải lên file PDF ở sidebar bên trái</li>
                <li>⚙️ Nhấn "Xử lý & Thêm vào bộ nhớ" để xử lý</li>
                <li>🔄 Lặp lại để thêm nhiều tài liệu</li>
                <li>💬 Đặt câu hỏi ở khung chat bên phải</li>
                <li>🗑️ Nhấn "Xóa bộ nhớ" để bắt đầu lại</li>
            </ul>
        </div>
        """)
    return interface

def main():
    """Hàm chính để chạy ứng dụng"""
    print("Khởi động HoangGPT...")
    GOOGLE_API_KEY = "AIzaSyABczFjqP_eQIV2ZS-9xkUGAsdAbelmZAM"  # Thay bằng API key thực từ https://makersuite.google.com/app/apikey

    try:
        chatbot = PDFChatbot(GOOGLE_API_KEY)
        interface = create_interface(chatbot)
        print("Ứng dụng đã sẵn sàng!")
        print("Mở trình duyệt và truy cập http://127.0.0.1:7860")
        interface.launch(server_name="0.0.0.0", server_port=7860, share=False, show_error=True)
    except Exception as e:
        print(f"Lỗi khi khởi động ứng dụng: {str(e)}")

if __name__ == "__main__":
    main()